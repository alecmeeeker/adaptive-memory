"""
Deterministic feedback parser - provides external signal for memory extraction.

This is the CRITICAL component that makes the memory system work.
Research finding: "Reflection without external feedback degrades performance."

The parser classifies edits WITHOUT using an LLM, providing structured signals
that the memory extractor can act on.
"""

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import List, Optional
import difflib
import re
import json


class EditType(Enum):
    """Classification of edit types."""
    TONE = "tone"                      # Changed formality, warmth, etc.
    FACTUAL = "factual"                # Corrected facts (dates, names, numbers)
    INTENT = "intent"                  # Changed what the email is trying to do
    STRUCTURAL = "structural"          # Reorganized, reformatted
    COMPLETE_REWRITE = "complete_rewrite"  # Draft was unusable
    MINOR = "minor"                    # Typo, small fix
    APPROVAL = "approval"              # User approved without changes
    REJECTION = "rejection"            # User rejected entirely


@dataclass
class EditChange:
    """A specific change identified in the edit."""
    change_type: EditType
    old_text: str
    new_text: str
    location: str  # "greeting", "body", "closing", "signature"
    confidence: float

    def to_dict(self) -> dict:
        return {
            "change_type": self.change_type.value,
            "old_text": self.old_text[:200],  # Truncate for storage
            "new_text": self.new_text[:200],
            "location": self.location,
            "confidence": self.confidence,
        }


@dataclass
class FeedbackSignal:
    """Structured feedback from user action."""
    # Classification
    primary_edit_type: EditType
    edit_magnitude: float  # 0.0 - 1.0 (ratio of text changed)

    # Specific changes
    changes: List[EditChange] = field(default_factory=list)

    # Outcome
    final_action: str = ""  # "sent", "discarded", "saved"

    # Context
    sender_email: str = ""
    sender_fingerprint: str = ""
    draft_id: int = 0
    subject: Optional[str] = None

    # Quality
    parsing_confidence: float = 0.5

    def to_dict(self) -> dict:
        return {
            "primary_edit_type": self.primary_edit_type.value,
            "edit_magnitude": self.edit_magnitude,
            "changes": [c.to_dict() for c in self.changes],
            "final_action": self.final_action,
            "sender_email": self.sender_email,
            "sender_fingerprint": self.sender_fingerprint,
            "draft_id": self.draft_id,
            "subject": self.subject,
            "parsing_confidence": self.parsing_confidence,
        }

    def changes_json(self) -> str:
        """Return changes as JSON for database storage."""
        return json.dumps([c.to_dict() for c in self.changes])


class FeedbackParser:
    """
    Parse user actions into structured feedback signals.

    DETERMINISTIC - no LLM involved.
    Uses difflib and pattern matching to classify edits.
    """

    # Tone indicators
    FORMAL_MARKERS = [
        "Dear", "Sincerely", "Best regards", "Respectfully",
        "Kind regards", "Yours truly", "Cordially", "Regards,"
    ]
    CASUAL_MARKERS = [
        "Hi", "Hey", "Thanks!", "Cheers", "Best,", "Talk soon",
        "Later", "Thx", "TTYL", "!", ":-)", ":)"
    ]

    # Factual patterns (dates, times, numbers, names)
    FACTUAL_PATTERNS = {
        "date": r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
        "time": r"\b\d{1,2}:\d{2}\s*(am|pm|AM|PM)?\b",
        "phone": r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b",
        "money": r"\$\d+(?:,\d{3})*(?:\.\d{2})?\b",
        "percentage": r"\b\d+(?:\.\d+)?%\b",
        "year": r"\b20\d{2}\b",
    }

    # Intent indicators
    INTENT_MARKERS = {
        "request": ["please", "could you", "would you", "can you", "I need", "I'd like"],
        "decline": ["unfortunately", "I'm afraid", "I won't be able", "I can't", "regret"],
        "accept": ["happy to", "glad to", "I'll be there", "looking forward", "yes"],
        "inform": ["I wanted to let you know", "FYI", "just to update", "heads up"],
        "question": ["?", "wondering", "curious", "any thoughts", "what do you think"],
    }

    def __init__(self):
        # Compile regex patterns for efficiency
        self._factual_regexes = {
            name: re.compile(pattern, re.IGNORECASE)
            for name, pattern in self.FACTUAL_PATTERNS.items()
        }

    def parse(
        self,
        original_draft: str,
        edited_draft: str,
        final_action: str,
        sender_email: str,
        sender_fingerprint: str,
        draft_id: int,
        subject: Optional[str] = None,
    ) -> FeedbackSignal:
        """
        Parse the edit and return structured feedback signal.

        Args:
            original_draft: The AI-generated draft
            edited_draft: The user's edited version
            final_action: What the user did (sent, discarded, saved)
            sender_email: Email address of the recipient
            sender_fingerprint: MD5 fingerprint of sender
            draft_id: Database ID of the draft
            subject: Email subject line

        Returns:
            FeedbackSignal with classified edit information
        """
        # Handle special cases
        if not original_draft and not edited_draft:
            return FeedbackSignal(
                primary_edit_type=EditType.MINOR,
                edit_magnitude=0.0,
                final_action=final_action,
                sender_email=sender_email,
                sender_fingerprint=sender_fingerprint,
                draft_id=draft_id,
                subject=subject,
                parsing_confidence=1.0,
            )

        # Approval without changes
        if original_draft == edited_draft:
            return FeedbackSignal(
                primary_edit_type=EditType.APPROVAL,
                edit_magnitude=0.0,
                final_action=final_action,
                sender_email=sender_email,
                sender_fingerprint=sender_fingerprint,
                draft_id=draft_id,
                subject=subject,
                parsing_confidence=1.0,
            )

        # Rejection (edited to empty or very short)
        if edited_draft and len(edited_draft.strip()) < 10:
            return FeedbackSignal(
                primary_edit_type=EditType.REJECTION,
                edit_magnitude=1.0,
                final_action=final_action,
                sender_email=sender_email,
                sender_fingerprint=sender_fingerprint,
                draft_id=draft_id,
                subject=subject,
                parsing_confidence=0.9,
            )

        # Calculate magnitude using sequence matching
        magnitude = self._calculate_magnitude(original_draft, edited_draft)

        # Identify specific changes
        changes = self._identify_changes(original_draft, edited_draft)

        # Classify primary edit type
        primary_type = self._classify_primary_type(changes, magnitude, original_draft, edited_draft)

        # Calculate parsing confidence
        confidence = self._calculate_confidence(changes, magnitude)

        return FeedbackSignal(
            primary_edit_type=primary_type,
            edit_magnitude=magnitude,
            changes=changes,
            final_action=final_action,
            sender_email=sender_email,
            sender_fingerprint=sender_fingerprint,
            draft_id=draft_id,
            subject=subject,
            parsing_confidence=confidence,
        )

    def parse_rejection(
        self,
        rejection_reason: str,
        sender_email: str,
        sender_fingerprint: str,
        draft_id: int,
        subject: Optional[str] = None,
    ) -> FeedbackSignal:
        """Parse a rejection action (user rejected draft entirely)."""
        return FeedbackSignal(
            primary_edit_type=EditType.REJECTION,
            edit_magnitude=1.0,
            changes=[
                EditChange(
                    change_type=EditType.REJECTION,
                    old_text="",
                    new_text=rejection_reason or "Draft rejected",
                    location="body",
                    confidence=1.0,
                )
            ],
            final_action="rejected",
            sender_email=sender_email,
            sender_fingerprint=sender_fingerprint,
            draft_id=draft_id,
            subject=subject,
            parsing_confidence=1.0,
        )

    def _calculate_magnitude(self, original: str, edited: str) -> float:
        """
        Calculate edit magnitude using sequence matching.
        Returns 0.0 (no change) to 1.0 (complete rewrite).
        """
        if not original and not edited:
            return 0.0
        if not original or not edited:
            return 1.0

        # Normalize whitespace for comparison
        original_normalized = " ".join(original.split())
        edited_normalized = " ".join(edited.split())

        matcher = difflib.SequenceMatcher(
            isjunk=None,
            a=original_normalized,
            b=edited_normalized,
            autojunk=False
        )
        return round(1.0 - matcher.ratio(), 2)

    def _identify_changes(
        self,
        original: str,
        edited: str
    ) -> List[EditChange]:
        """Identify and classify specific changes between drafts."""
        changes = []

        # Use difflib to get opcodes
        matcher = difflib.SequenceMatcher(None, original, edited)

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == 'replace':
                old_text = original[i1:i2]
                new_text = edited[j1:j2]

                change_type = self._classify_change(old_text, new_text)
                location = self._determine_location(i1, len(original))

                changes.append(EditChange(
                    change_type=change_type,
                    old_text=old_text,
                    new_text=new_text,
                    location=location,
                    confidence=0.8,
                ))

            elif tag == 'delete':
                changes.append(EditChange(
                    change_type=EditType.STRUCTURAL,
                    old_text=original[i1:i2],
                    new_text="",
                    location=self._determine_location(i1, len(original)),
                    confidence=0.7,
                ))

            elif tag == 'insert':
                changes.append(EditChange(
                    change_type=EditType.STRUCTURAL,
                    old_text="",
                    new_text=edited[j1:j2],
                    location=self._determine_location(j1, len(edited)),
                    confidence=0.7,
                ))

        return changes

    def _classify_change(self, old_text: str, new_text: str) -> EditType:
        """Classify what type of change this is."""

        # Check for factual changes (dates, times, numbers)
        for pattern_name, regex in self._factual_regexes.items():
            if regex.search(old_text) or regex.search(new_text):
                return EditType.FACTUAL

        # Check for tone changes (formal/casual markers)
        old_formal = any(marker.lower() in old_text.lower() for marker in self.FORMAL_MARKERS)
        new_formal = any(marker.lower() in new_text.lower() for marker in self.FORMAL_MARKERS)
        old_casual = any(marker.lower() in old_text.lower() for marker in self.CASUAL_MARKERS)
        new_casual = any(marker.lower() in new_text.lower() for marker in self.CASUAL_MARKERS)

        if old_formal != new_formal or old_casual != new_casual:
            return EditType.TONE

        # Check for intent changes
        old_intents = self._detect_intents(old_text)
        new_intents = self._detect_intents(new_text)
        if old_intents != new_intents:
            return EditType.INTENT

        # Check length change (structural indicator)
        old_len = len(old_text.strip())
        new_len = len(new_text.strip())
        if old_len > 0:
            length_ratio = new_len / old_len
            if length_ratio < 0.5 or length_ratio > 2.0:
                return EditType.STRUCTURAL

        # Default to minor if no clear classification
        return EditType.MINOR

    def _detect_intents(self, text: str) -> set:
        """Detect intent markers in text."""
        intents = set()
        text_lower = text.lower()
        for intent, markers in self.INTENT_MARKERS.items():
            if any(marker.lower() in text_lower for marker in markers):
                intents.add(intent)
        return intents

    def _determine_location(self, position: int, total_length: int) -> str:
        """Determine which part of the email this is."""
        if total_length == 0:
            return "body"

        ratio = position / total_length

        if ratio < 0.15:
            return "greeting"
        elif ratio > 0.85:
            return "closing"
        else:
            return "body"

    def _classify_primary_type(
        self,
        changes: List[EditChange],
        magnitude: float,
        original: str,
        edited: str,
    ) -> EditType:
        """Determine the primary edit type based on all changes."""
        # Complete rewrite threshold
        if magnitude > 0.8:
            return EditType.COMPLETE_REWRITE

        # Very minor changes
        if magnitude < 0.05:
            return EditType.MINOR

        if not changes:
            return EditType.MINOR

        # Count by type
        type_counts: dict[EditType, int] = {}
        for change in changes:
            type_counts[change.change_type] = type_counts.get(change.change_type, 0) + 1

        # Check for dominant intent change (even if other changes exist)
        if EditType.INTENT in type_counts:
            # Intent changes are significant even if not majority
            intent_ratio = type_counts[EditType.INTENT] / len(changes)
            if intent_ratio >= 0.3:
                return EditType.INTENT

        # Return most common type
        return max(type_counts, key=type_counts.get)

    def _calculate_confidence(
        self,
        changes: List[EditChange],
        magnitude: float
    ) -> float:
        """Calculate confidence in our parsing."""
        if not changes:
            return 0.5

        # Average confidence of individual changes
        avg_change_confidence = sum(c.confidence for c in changes) / len(changes)

        # Higher magnitude = clearer signal = higher confidence
        magnitude_bonus = min(magnitude * 0.2, 0.2)

        # More changes = more evidence = higher confidence
        count_bonus = min(len(changes) * 0.05, 0.15)

        return min(1.0, avg_change_confidence + magnitude_bonus + count_bonus)


# Module-level convenience function
_parser: Optional[FeedbackParser] = None

def get_parser() -> FeedbackParser:
    """Get singleton parser instance."""
    global _parser
    if _parser is None:
        _parser = FeedbackParser()
    return _parser

def parse_edit(
    original_draft: str,
    edited_draft: str,
    final_action: str,
    sender_email: str,
    sender_fingerprint: str,
    draft_id: int,
    subject: Optional[str] = None,
) -> FeedbackSignal:
    """Convenience function to parse an edit."""
    return get_parser().parse(
        original_draft=original_draft,
        edited_draft=edited_draft,
        final_action=final_action,
        sender_email=sender_email,
        sender_fingerprint=sender_fingerprint,
        draft_id=draft_id,
        subject=subject,
    )
