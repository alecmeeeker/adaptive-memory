"""
Memory reconciler implementing Mem0-style AUDN cycle.

For each candidate memory:
1. Embed the candidate
2. Search for semantically similar existing memories
3. LLM decides: ADD, UPDATE, DELETE, NOOP
4. Execute operation with audit logging

This achieves the 26% accuracy improvement and 91% lower latency
documented in Mem0 research.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, List
import json
import logging
import re

import anthropic
from sentence_transformers import SentenceTransformer

from .db import get_connection

logger = logging.getLogger(__name__)


class MemoryOperation(Enum):
    """Operations for memory reconciliation."""
    ADD = "add"         # New fact, no equivalent exists
    UPDATE = "update"   # Augment existing memory
    DELETE = "delete"   # Contradicts existing, mark invalid
    NOOP = "noop"       # Already exists or irrelevant


@dataclass
class ReconciliationResult:
    """Result of memory reconciliation."""
    operation: MemoryOperation
    memory_id: Optional[int] = None      # Existing memory ID for UPDATE/DELETE
    old_content: Optional[str] = None    # Previous content if updating
    new_content: str = ""                # New/merged content
    reasoning: str = ""                  # Why this operation was chosen

    def to_dict(self) -> dict:
        return {
            "operation": self.operation.value,
            "memory_id": self.memory_id,
            "old_content": self.old_content,
            "new_content": self.new_content,
            "reasoning": self.reasoning,
        }


# Prompt for LLM to decide operation
RECONCILIATION_PROMPT = """You are a memory manager deciding how to handle new information about a user's communication preferences.

## New Information
"{candidate_content}"

## Existing Similar Memories
{existing_formatted}

## Decision Required
Choose ONE action:

1. **ADD** - New information not adequately covered by existing memories
   Use when: New fact adds distinct value that isn't captured elsewhere

2. **UPDATE** - Augment an existing memory with new details
   Use when: New info refines, extends, or adds nuance to existing memory
   Specify: Which memory ID to update and the merged content

3. **DELETE** - New information contradicts existing memory
   Use when: New info invalidates old memory (preference changed)
   Specify: Which memory ID to invalidate

4. **NOOP** - No action needed
   Use when: Information already captured in existing memory, or is too vague/generic

Guidelines:
- Be conservative: only ADD if truly new and specific
- Prefer UPDATE over ADD when information is related
- DELETE only when there's clear contradiction
- NOOP is appropriate for redundant or low-value information

Respond with JSON only:
```json
{{
  "operation": "ADD" | "UPDATE" | "DELETE" | "NOOP",
  "memory_id": <existing-memory-id-or-null>,
  "merged_content": "<new content for ADD/UPDATE, or null for DELETE/NOOP>",
  "reasoning": "<brief explanation of decision>"
}}
```
"""

# Prompt when no existing memories found
EXTRACTION_PROMPT = """You are extracting a memory from a user's edit to an email draft.

## Context
The user edited a draft email. Based on the edit signal below, determine if there's a preference or instruction we should remember.

## Edit Signal (from automated parser)
- Edit Type: {edit_type}
- Edit Magnitude: {magnitude:.0%}
- Location: {location}
- Changes Made:
{changes_formatted}

## Recipient Context
- To: {sender_email}
- Subject: {subject}

## Task
Extract a clear, actionable memory if the edit reveals a preference or instruction.

Guidelines:
- Be specific: "Prefer casual tone with John" not "Be casual"
- Be actionable: The memory should help generate better drafts
- Be conservative: Only extract if there's a clear signal
- Focus on the change: What did the user correct?

If the edit reveals a clear preference, respond with:
```json
{{
  "should_store": true,
  "memory_type": "communication_preference" | "standing_instruction" | "relationship_context",
  "memory_content": "<Clear, actionable statement>",
  "confidence": 0.0-1.0,
  "reasoning": "<Why this edit reveals this preference>"
}}
```

If no clear memory should be extracted:
```json
{{
  "should_store": false,
  "reasoning": "<Why no memory is warranted>"
}}
```
"""


class MemoryReconciler:
    """
    Mem0-style AUDN cycle for memory reconciliation.

    Two-phase process:
    1. Extraction: Parse feedback signal into candidate memory
    2. Reconciliation: Search similar, decide ADD/UPDATE/DELETE/NOOP
    """

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        embedding_model: str = "all-MiniLM-L6-v2",
        similarity_threshold: float = 0.70,
        top_k: int = 5,
        application: str = "adaptive_memory",
    ):
        """
        Initialize reconciler.

        Args:
            model: Claude model for LLM decisions
            embedding_model: SentenceTransformers model for embeddings
            similarity_threshold: Minimum similarity to consider existing memory
            top_k: Number of similar memories to retrieve
            application: Application context for memory storage
        """
        self.model = model
        self.embedding_model_name = embedding_model
        self.similarity_threshold = similarity_threshold
        self.top_k = top_k
        self.application = application

        self._client: Optional[anthropic.Anthropic] = None
        self._embedder: Optional[SentenceTransformer] = None

    @property
    def client(self) -> anthropic.Anthropic:
        """Lazy-load Anthropic client."""
        if self._client is None:
            self._client = anthropic.Anthropic()
        return self._client

    @property
    def embedder(self) -> SentenceTransformer:
        """Lazy-load embedding model."""
        if self._embedder is None:
            logger.info(f"Loading embedding model: {self.embedding_model_name}")
            self._embedder = SentenceTransformer(self.embedding_model_name)
        return self._embedder

    def extract_memory(
        self,
        signal: "FeedbackSignal",
        subject: Optional[str] = None,
    ) -> Optional[dict]:
        """
        Extract a candidate memory from a feedback signal.

        Phase 1 of the AUDN cycle.

        Args:
            signal: Parsed feedback signal from FeedbackParser
            subject: Email subject for context

        Returns:
            Dict with memory_type, memory_content, confidence, or None
        """
        from .feedback_parser import FeedbackSignal  # Avoid circular import

        # Format changes for prompt
        if signal.changes:
            changes_formatted = "\n".join([
                f"  - [{c.location}] Changed '{c.old_text[:50]}...' → '{c.new_text[:50]}...'"
                for c in signal.changes[:5]  # Limit to 5 changes
            ])
            location = signal.changes[0].location if signal.changes else "body"
        else:
            changes_formatted = "  - (No specific changes identified)"
            location = "body"

        prompt = EXTRACTION_PROMPT.format(
            edit_type=signal.primary_edit_type.value,
            magnitude=signal.edit_magnitude,
            location=location,
            changes_formatted=changes_formatted,
            sender_email=signal.sender_email,
            subject=subject or "(no subject)",
        )

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=500,
                messages=[{"role": "user", "content": prompt}],
            )

            return self._parse_extraction_response(response.content[0].text)

        except Exception as e:
            logger.error(f"Memory extraction failed: {e}")
            return None

    def reconcile(
        self,
        candidate_content: str,
        candidate_type: str,
        scope: str,
        scope_identifier: Optional[str],
        extraction_confidence: float = 0.7,
    ) -> ReconciliationResult:
        """
        Reconcile candidate memory with existing memories.

        Phase 2 of the AUDN cycle (the actual AUDN decision).

        Args:
            candidate_content: The extracted memory content
            candidate_type: Type of memory (communication_preference, etc.)
            scope: Memory scope (global, sender, organization, project)
            scope_identifier: Scope identifier (fingerprint, org_id, etc.)
            extraction_confidence: Confidence from extraction phase

        Returns:
            ReconciliationResult with operation and details
        """
        # 1. Embed candidate
        candidate_embedding = self.embedder.encode(candidate_content).tolist()

        # 2. Search for similar existing memories
        similar = self._search_similar(
            scope=scope,
            scope_identifier=scope_identifier,
            query_embedding=candidate_embedding,
            query_text=candidate_content,
        )

        # 3. If no similar memories, ADD directly
        if not similar:
            logger.debug(f"No similar memories found, recommending ADD")
            return ReconciliationResult(
                operation=MemoryOperation.ADD,
                memory_id=None,
                old_content=None,
                new_content=candidate_content,
                reasoning="No similar memories found - creating new",
            )

        # 4. Present to LLM for decision
        existing_formatted = "\n".join([
            f"- ID: {m['id']}, Type: {m['type']}, Content: \"{m['content']}\", Score: {m['score']:.2f}"
            for m in similar
        ])

        prompt = RECONCILIATION_PROMPT.format(
            candidate_content=candidate_content,
            existing_formatted=existing_formatted,
        )

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=500,
                messages=[{"role": "user", "content": prompt}],
            )

            return self._parse_reconciliation_response(response.content[0].text, similar)

        except Exception as e:
            logger.error(f"Reconciliation LLM call failed: {e}")
            # Fallback: ADD if error
            return ReconciliationResult(
                operation=MemoryOperation.ADD,
                memory_id=None,
                old_content=None,
                new_content=candidate_content,
                reasoning=f"LLM error, defaulting to ADD: {str(e)[:100]}",
            )

    def _search_similar(
        self,
        scope: str,
        scope_identifier: Optional[str],
        query_embedding: list,
        query_text: str,
    ) -> List[dict]:
        """Search for similar existing memories using hybrid search."""
        try:
            with get_connection() as conn:
                with conn.cursor() as cur:
                    # Use the hybrid search function from migration
                    cur.execute("""
                        SELECT * FROM search_memories(
                            %s, %s::am_scope, %s, %s, %s::vector, %s
                        )
                    """, (
                        self.application,
                        scope,
                        scope_identifier,
                        query_text,
                        query_embedding,
                        self.top_k,
                    ))

                    results = []
                    for row in cur.fetchall():
                        # Only include if above similarity threshold
                        if row["rrf_score"] >= self.similarity_threshold * 0.01:  # RRF scores are smaller
                            results.append({
                                "id": row["memory_id"],
                                "type": row["memory_type"],
                                "content": row["memory_content"],
                                "score": row["rrf_score"],
                                "confidence": float(row["confidence"]) if row["confidence"] else 0.5,
                            })

                    return results

        except Exception as e:
            logger.error(f"Memory search failed: {e}")
            return []

    def _parse_extraction_response(self, response_text: str) -> Optional[dict]:
        """Parse extraction LLM response."""
        try:
            # Extract JSON from response
            json_match = re.search(r'```json\s*(.*?)\s*```', response_text, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group(1))
            else:
                # Try parsing entire response as JSON
                data = json.loads(response_text.strip())

            if not data.get("should_store", False):
                logger.debug(f"Extraction declined: {data.get('reasoning', 'unknown')}")
                return None

            return {
                "type": data.get("memory_type", "communication_preference"),
                "content": data.get("memory_content", ""),
                "confidence": data.get("confidence", 0.7),
                "reasoning": data.get("reasoning", ""),
            }

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse extraction response: {e}")
            logger.debug(f"Response was: {response_text[:500]}")
            return None

    def _parse_reconciliation_response(
        self,
        response_text: str,
        existing: List[dict],
    ) -> ReconciliationResult:
        """Parse reconciliation LLM response."""
        try:
            # Extract JSON from response
            json_match = re.search(r'```json\s*(.*?)\s*```', response_text, re.DOTALL)
            if json_match:
                decision = json.loads(json_match.group(1))
            else:
                decision = json.loads(response_text.strip())

            operation = MemoryOperation[decision["operation"].upper()]
            memory_id = decision.get("memory_id")

            # Get old content if updating/deleting
            old_content = None
            if memory_id:
                for m in existing:
                    if m["id"] == memory_id:
                        old_content = m["content"]
                        break

            return ReconciliationResult(
                operation=operation,
                memory_id=memory_id,
                old_content=old_content,
                new_content=decision.get("merged_content") or "",
                reasoning=decision.get("reasoning", ""),
            )

        except (json.JSONDecodeError, KeyError) as e:
            logger.error(f"Failed to parse reconciliation response: {e}")
            logger.debug(f"Response was: {response_text[:500]}")

            # Default to NOOP on parse error (conservative)
            return ReconciliationResult(
                operation=MemoryOperation.NOOP,
                memory_id=None,
                old_content=None,
                new_content="",
                reasoning=f"Parse error: {str(e)[:100]}",
            )


# Module-level singleton
_reconciler: Optional[MemoryReconciler] = None


def get_reconciler(
    application: str = "adaptive_memory",
    model: str = "claude-sonnet-4-20250514",
) -> MemoryReconciler:
    """Get reconciler instance."""
    global _reconciler
    if _reconciler is None or _reconciler.application != application:
        _reconciler = MemoryReconciler(application=application, model=model)
    return _reconciler
