"""
Profile Builder for creating comprehensive sender profiles from email history.

Used for manual deep-profile creation on high-value contacts.
Analyzes bidirectional email history to extract relationship context,
communication patterns, and project involvement using Claude.

Usage:
    from adaptive_memory.profile_builder import ProfileBuilder

    builder = ProfileBuilder()
    profile = builder.build_sender_profile("contact@example.com", depth=50)

    # profile = {
    #     "relationship_context": "...",
    #     "communication_preferences": "...",
    #     "history_notes": "...",
    #     "project_involvement": "...",
    # }
"""

import logging
import json
import re
from typing import Optional
from dataclasses import dataclass

from anthropic import Anthropic

from .db import get_connection

logger = logging.getLogger(__name__)


PROFILE_BUILD_PROMPT = """You are analyzing email history to build a comprehensive profile of a contact for an organization.

## Sender Being Profiled
Email: {sender_email}
Name: {sender_name}
Organization: {sender_org}
Classification: {sender_classification}

## Email History (most recent first)
{email_history}

## Profile Building Task

Based on this email history, create a comprehensive profile with these sections.
Only include sections where you have clear evidence from the emails.

1. **relationship_context**: Who is this person and what's our relationship?
   - Their role/position
   - How the relationship started (if apparent)
   - Key context about who they are
   - Are they a source? Advertiser? Both? Reader? PR contact?

2. **communication_preferences**: How do they communicate?
   - Are they formal or casual?
   - Do they prefer brief or detailed responses?
   - Response time expectations?
   - Any notable communication patterns?

3. **history_notes**: What significant interactions have we had?
   - Past projects/collaborations
   - Important conversations
   - Outcomes of working together
   - Key events or milestones

4. **project_involvement**: What ongoing initiatives involve them?
   - Active stories or investigations
   - Advertising deals or partnerships
   - Events or campaigns
   - Their role in each

Respond in JSON format:
```json
{{
  "relationship_context": "...",
  "communication_preferences": "...",
  "history_notes": "...",
  "project_involvement": "..."
}}
```

IMPORTANT:
- Focus on ACTIONABLE intelligence that helps craft better email responses
- Omit sections that have no clear evidence in the email history
- Be specific - use names, dates, and concrete details from the emails
- Note any dual relationships (e.g., both source AND advertiser)
"""


@dataclass
class SenderInfo:
    """Information about a sender from sender_profiles."""
    name: str
    organization: str
    is_journalist: bool
    is_government: bool
    fingerprint: str

    @property
    def classification(self) -> str:
        """Human-readable classification."""
        parts = []
        if self.is_government:
            parts.append("Government")
        if self.is_journalist:
            parts.append("Journalist")
        if not parts:
            parts.append("Contact")
        return " / ".join(parts)


class ProfileBuilder:
    """
    Builds comprehensive sender profiles from email history using LLM analysis.

    This is for manual deep-profile creation on high-value contacts,
    not for automatic reflection-based learning.
    """

    def __init__(self, model: str = "claude-sonnet-4-20250514"):
        """
        Initialize ProfileBuilder.

        Args:
            model: Claude model to use for analysis
        """
        self.model = model
        self._client: Optional[Anthropic] = None

    @property
    def client(self) -> Anthropic:
        """Lazy-load Anthropic client."""
        if self._client is None:
            self._client = Anthropic()
        return self._client

    def build_sender_profile(
        self,
        sender_email: str,
        depth: int = 50,
    ) -> dict[str, str]:
        """
        Build comprehensive profile from email history.

        Args:
            sender_email: Email address to profile
            depth: Number of emails to analyze (both directions)

        Returns:
            Dict mapping memory_type to content:
            - relationship_context
            - communication_preferences
            - history_notes
            - project_involvement
        """
        # Get sender info from sender_profiles
        sender_info = self._get_sender_info(sender_email)

        # Get bidirectional email history
        history = self._get_email_history(sender_email, depth)

        if not history:
            logger.warning(f"No email history found for {sender_email}")
            return {}

        logger.info(f"Analyzing {len(history)} emails for {sender_email}")

        # Format for prompt
        history_text = self._format_history(history)

        # Call Claude for analysis
        return self._extract_profile(sender_email, sender_info, history_text)

    def _get_sender_info(self, sender_email: str) -> SenderInfo:
        """Get sender profile info from database."""
        query = """
        SELECT name, organization, is_journalist, is_government, fingerprint
        FROM sender_profiles
        WHERE email = %s
        """

        try:
            with get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(query, (sender_email,))
                    row = cur.fetchone()
                    if row:
                        return SenderInfo(
                            name=row["name"] or "Unknown",
                            organization=row["organization"] or "Unknown",
                            is_journalist=row["is_journalist"] or False,
                            is_government=row["is_government"] or False,
                            fingerprint=row["fingerprint"] or "",
                        )
        except Exception as e:
            logger.warning(f"Failed to get sender info for {sender_email}: {e}")

        return SenderInfo(
            name="Unknown",
            organization="Unknown",
            is_journalist=False,
            is_government=False,
            fingerprint="",
        )

    def _get_email_history(self, sender_email: str, depth: int) -> list[dict]:
        """
        Get bidirectional email history for a sender.

        Includes both:
        - Inbound: Emails FROM the sender
        - Outbound: Emails TO the sender (our replies)
        """
        query = """
        WITH bidirectional AS (
            -- Inbound: Emails from the sender
            SELECT
                id, sender_email, sender_name, subject,
                date_received, body_text,
                'inbound' as direction
            FROM classified_emails
            WHERE sender_email = %s
              AND body_text IS NOT NULL
              AND body_text != ''

            UNION ALL

            -- Outbound: Emails to the sender (our replies)
            SELECT
                ce.id, ce.sender_email, ce.sender_name, ce.subject,
                ce.date_received, ce.body_text,
                'outbound' as direction
            FROM classified_emails ce
            WHERE %s = ANY(ce.to_emails)
              AND ce.body_text IS NOT NULL
              AND ce.body_text != ''
        )
        SELECT * FROM bidirectional
        ORDER BY date_received DESC
        LIMIT %s
        """

        try:
            with get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(query, (sender_email, sender_email, depth))
                    return [dict(row) for row in cur.fetchall()]
        except Exception as e:
            logger.error(f"Failed to get email history for {sender_email}: {e}")
            return []

    def _format_history(self, history: list[dict]) -> str:
        """Format email history for the prompt."""
        parts = []

        for email in history[:50]:  # Cap at 50 to prevent token overflow
            direction = "FROM THEM" if email["direction"] == "inbound" else "TO THEM (our reply)"
            date = str(email["date_received"])[:10] if email["date_received"] else "Unknown date"
            subject = email.get("subject", "(no subject)") or "(no subject)"

            body = email.get("body_text", "") or ""

            parts.append(f"""
[{direction}] {date}
Subject: {subject}
---
{body}
---""")

        return "\n".join(parts)

    def _extract_profile(
        self,
        sender_email: str,
        sender_info: SenderInfo,
        history_text: str,
    ) -> dict[str, str]:
        """Call Claude to extract profile from history."""
        prompt = PROFILE_BUILD_PROMPT.format(
            sender_email=sender_email,
            sender_name=sender_info.name,
            sender_org=sender_info.organization,
            sender_classification=sender_info.classification,
            email_history=history_text,
        )

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2000,
                messages=[{"role": "user", "content": prompt}],
            )

            content = response.content[0].text

            # Parse JSON from response
            json_match = re.search(r'```json\s*(.*?)\s*```', content, re.DOTALL)
            if json_match:
                profile = json.loads(json_match.group(1))
            else:
                # Try parsing raw content as JSON
                profile = json.loads(content)

            # Filter to valid memory types with non-empty content
            valid_types = {
                "relationship_context",
                "communication_preferences",
                "history_notes",
                "project_involvement",
            }

            return {k: v for k, v in profile.items() if k in valid_types and v}

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse profile JSON: {e}")
            return {}
        except Exception as e:
            logger.error(f"Profile extraction failed: {e}")
            return {}

    def save_profile(
        self,
        sender_email: str,
        profile: dict[str, str],
        fingerprint: Optional[str] = None,
    ) -> dict[str, int]:
        """
        Save extracted profile as sender memories.

        Args:
            sender_email: Sender's email address
            profile: Dict of memory_type -> content
            fingerprint: Sender fingerprint (will lookup if not provided)

        Returns:
            Dict of memory_type -> memory_id
        """
        from .store import MemoryStore
        import hashlib

        # Get or compute fingerprint
        if not fingerprint:
            sender_info = self._get_sender_info(sender_email)
            fingerprint = sender_info.fingerprint
            if not fingerprint:
                fingerprint = hashlib.md5(sender_email.lower().encode()).hexdigest()

        store = MemoryStore()
        results = {}

        for memory_type, content in profile.items():
            try:
                # Use the store's internal methods to save
                embedding = store.embedder.encode(content).tolist()

                with get_connection() as conn:
                    with conn.cursor() as cur:
                        # Check if memory already exists
                        cur.execute("""
                            SELECT id FROM am_memories
                            WHERE application = %s
                              AND scope = 'sender'::am_scope
                              AND scope_identifier = %s
                              AND memory_type = %s
                              AND is_active = TRUE
                        """, (store.application, fingerprint, memory_type))
                        existing = cur.fetchone()

                        if existing:
                            # Update existing memory
                            cur.execute("""
                                UPDATE am_memories
                                SET memory_content = %s,
                                    embedding = %s::vector,
                                    version = version + 1,
                                    source = 'profile_build',
                                    updated_at = CURRENT_TIMESTAMP
                                WHERE id = %s
                                RETURNING id
                            """, (content, embedding, existing["id"]))
                        else:
                            # Insert new memory
                            cur.execute("""
                                INSERT INTO am_memories (
                                    application, scope, scope_identifier, memory_type,
                                    memory_content, embedding, confidence, source
                                ) VALUES (
                                    %s, 'sender'::am_scope, %s, %s, %s, %s::vector, 0.9, 'profile_build'
                                )
                                RETURNING id
                            """, (
                                store.application,
                                fingerprint,
                                memory_type,
                                content,
                                embedding,
                            ))

                        result = cur.fetchone()
                        conn.commit()
                        results[memory_type] = result["id"]

                        logger.info(f"Saved {memory_type} memory for {sender_email}: {result['id']}")

            except Exception as e:
                logger.error(f"Failed to save {memory_type} for {sender_email}: {e}")

        return results


def build_profile(sender_email: str, depth: int = 50) -> dict[str, str]:
    """
    Convenience function to build a profile.

    Args:
        sender_email: Email address to profile
        depth: Number of emails to analyze

    Returns:
        Profile dict
    """
    builder = ProfileBuilder()
    return builder.build_sender_profile(sender_email, depth)
