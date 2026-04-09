"""
Memory store - main interface for the adaptive memory system.

Combines all components:
- FeedbackParser: Deterministic edit classification
- QualityGate: Filter before LLM
- MemoryReconciler: Mem0-style AUDN
- EffectivenessTracker: Measure outcomes

This is the primary interface that the rest of the application uses.

Scope Hierarchy (from most specific to most general):
1. sender - Individual-level preferences and history
2. organization - Entity-level intelligence, handles turnover
3. project - Multi-stakeholder initiative tracking
4. global - Universal preferences across all emails
"""

from dataclasses import dataclass, field
from typing import Optional, List, Tuple
import logging
import json

from sentence_transformers import SentenceTransformer

from .db import get_connection
from .feedback_parser import FeedbackParser, FeedbackSignal, EditType
from .quality_gate import QualityGate, QualityGateResult
from .reconciler import MemoryReconciler, ReconciliationResult, MemoryOperation
from .effectiveness import EffectivenessTracker

logger = logging.getLogger(__name__)


# Valid memory scopes (in order of specificity)
MEMORY_SCOPES = ["sender", "organization", "project", "global"]

# Valid memory types for organization knowledge (composite content per type)
# Due to unique_active_memory constraint, only ONE active memory per type per org
ORG_MEMORY_TYPES = ["org_identity", "org_contact", "org_metrics", "org_narrative", "org_platforms"]


@dataclass
class MemoryProcessingResult:
    """Result of processing a user edit through the memory pipeline."""
    signal: FeedbackSignal
    gate_result: QualityGateResult
    extraction: Optional[dict] = None
    reconciliation: Optional[ReconciliationResult] = None
    memory_id: Optional[int] = None
    error: Optional[str] = None

    @property
    def success(self) -> bool:
        """Whether a memory was created or updated."""
        return self.memory_id is not None

    def to_dict(self) -> dict:
        return {
            "signal": self.signal.to_dict(),
            "gate_passed": self.gate_result.passes,
            "gate_reason": self.gate_result.reason,
            "extraction": self.extraction,
            "reconciliation": self.reconciliation.to_dict() if self.reconciliation else None,
            "memory_id": self.memory_id,
            "error": self.error,
        }


@dataclass
class Memory:
    """A retrieved memory."""
    id: int
    memory_type: str
    content: str
    scope: str
    scope_identifier: Optional[str]
    confidence: float
    effectiveness: float
    retrieval_score: float

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "memory_type": self.memory_type,
            "content": self.content,
            "scope": self.scope,
            "scope_identifier": self.scope_identifier,
            "confidence": self.confidence,
            "effectiveness": self.effectiveness,
            "retrieval_score": self.retrieval_score,
        }


class MemoryStore:
    """
    Main interface for the adaptive memory system.

    Integrates all components into a cohesive pipeline:
    1. Parse feedback (deterministic)
    2. Quality gate (deterministic)
    3. Extract memory (LLM)
    4. Reconcile (LLM with AUDN)
    5. Store and track effectiveness
    """

    def __init__(
        self,
        application: str = "adaptive_memory",
        model: str = "claude-sonnet-4-20250514",
    ):
        """
        Initialize memory store.

        Args:
            application: Application context for memory storage
            model: Claude model for LLM operations
        """
        self.application = application
        self.model = model

        # Initialize components
        self.parser = FeedbackParser()
        self.gate = QualityGate()
        self.reconciler = MemoryReconciler(
            application=application,
            model=model,
        )
        self.tracker = EffectivenessTracker(application=application)

        # Lazy-loaded embedder
        self._embedder: Optional[SentenceTransformer] = None

    @property
    def embedder(self) -> SentenceTransformer:
        """Lazy-load embedding model (shared with reconciler)."""
        if self._embedder is None:
            self._embedder = self.reconciler.embedder
        return self._embedder

    def process_edit(
        self,
        original_draft: str,
        edited_draft: str,
        final_action: str,
        sender_email: str,
        sender_fingerprint: str,
        draft_id: int,
        subject: Optional[str] = None,
    ) -> MemoryProcessingResult:
        """
        Process a draft edit through the full memory pipeline.

        1. Parse feedback into structured signal
        2. Check quality gate
        3. If passes, extract and reconcile memory
        4. Store with audit logging

        Args:
            original_draft: The AI-generated draft
            edited_draft: The user's edited version
            final_action: What the user did (sent, discarded, saved)
            sender_email: Email address of the recipient
            sender_fingerprint: MD5 fingerprint of sender
            draft_id: Database ID of the draft
            subject: Email subject line

        Returns:
            MemoryProcessingResult with full pipeline details
        """
        # 1. Parse feedback
        signal = self.parser.parse(
            original_draft=original_draft,
            edited_draft=edited_draft,
            final_action=final_action,
            sender_email=sender_email,
            sender_fingerprint=sender_fingerprint,
            draft_id=draft_id,
            subject=subject,
        )

        # Store signal in database
        signal_id = self._store_signal(signal, original_draft, edited_draft)

        # 2. Quality gate
        gate_result = self.gate.check(signal)

        if not gate_result.passes:
            logger.info(
                f"Signal {signal_id} blocked by gate: {gate_result.reason}"
            )
            self._update_signal_gate(signal_id, False, gate_result.reason)
            return MemoryProcessingResult(
                signal=signal,
                gate_result=gate_result,
            )

        self._update_signal_gate(signal_id, True, None)

        # 3. Determine scope
        scope = self._determine_scope(signal)
        scope_identifier = sender_fingerprint if scope == "sender" else None

        # 4. Extract memory (LLM call)
        try:
            extraction = self.reconciler.extract_memory(signal, subject)
        except Exception as e:
            logger.error(f"Memory extraction failed: {e}")
            self._update_signal_error(signal_id, str(e))
            return MemoryProcessingResult(
                signal=signal,
                gate_result=gate_result,
                error=f"Extraction failed: {str(e)[:200]}",
            )

        if not extraction:
            logger.info(f"No memory extracted from signal {signal_id}")
            return MemoryProcessingResult(
                signal=signal,
                gate_result=gate_result,
                extraction=None,
            )

        # 5. Reconcile with existing memories
        try:
            reconciliation = self.reconciler.reconcile(
                candidate_content=extraction["content"],
                candidate_type=extraction["type"],
                scope=scope,
                scope_identifier=scope_identifier,
                extraction_confidence=extraction.get("confidence", 0.7),
            )
        except Exception as e:
            logger.error(f"Memory reconciliation failed: {e}")
            self._update_signal_error(signal_id, str(e))
            return MemoryProcessingResult(
                signal=signal,
                gate_result=gate_result,
                extraction=extraction,
                error=f"Reconciliation failed: {str(e)[:200]}",
            )

        # 6. Apply operation
        memory_id = self._apply_reconciliation(
            reconciliation=reconciliation,
            scope=scope,
            scope_identifier=scope_identifier,
            memory_type=extraction["type"],
            signal_id=signal_id,
            draft_id=draft_id,
            extraction_confidence=extraction.get("confidence", 0.7),
        )

        # 7. Update signal with result
        self._update_signal_memory(signal_id, scope, memory_id)

        logger.info(
            f"Memory pipeline complete: signal={signal_id}, "
            f"operation={reconciliation.operation.value}, memory={memory_id}"
        )

        return MemoryProcessingResult(
            signal=signal,
            gate_result=gate_result,
            extraction=extraction,
            reconciliation=reconciliation,
            memory_id=memory_id,
        )

    def get_memories_for_context(
        self,
        sender_fingerprint: str,
        context_text: str,
        limit: int = 5,
        min_confidence: float = 0.3,
        include_org: bool = True,
        include_project: bool = True,
    ) -> List[Memory]:
        """
        Retrieve relevant memories for draft generation context.

        Searches (in order of specificity):
        1. Sender-specific memories
        2. Organization memories (if sender linked to org)
        3. Project memories (if sender is stakeholder in active projects)
        4. Global memories

        Returns memories sorted by relevance with scope-based priority.

        Args:
            sender_fingerprint: Sender's fingerprint
            context_text: Text to search against (subject + thread context)
            limit: Maximum memories to return
            min_confidence: Minimum confidence threshold
            include_org: Whether to include organization memories
            include_project: Whether to include project memories

        Returns:
            List of Memory objects sorted by relevance
        """
        query_embedding = self.embedder.encode(context_text).tolist()
        memories = []

        # Track seen memory IDs to avoid duplicates
        seen_ids = set()

        with get_connection() as conn:
            with conn.cursor() as cur:
                # 1. Search sender-specific memories (highest priority)
                cur.execute("""
                    SELECT * FROM search_memories(
                        %s, 'sender'::am_scope, %s, %s, %s::vector, %s::integer, %s::numeric
                    )
                """, (
                    self.application,
                    sender_fingerprint,
                    context_text,
                    query_embedding,
                    limit,
                    min_confidence,
                ))

                for row in cur.fetchall():
                    if row["memory_id"] not in seen_ids:
                        seen_ids.add(row["memory_id"])
                        memories.append(Memory(
                            id=row["memory_id"],
                            memory_type=row["memory_type"],
                            content=row["memory_content"],
                            scope="sender",
                            scope_identifier=sender_fingerprint,
                            confidence=float(row["confidence"]),
                            effectiveness=float(row["effectiveness_score"] or 0.5),
                            retrieval_score=float(row["rrf_score"]) + 0.3,  # Boost sender scope
                        ))

                # 2. Search organization memories (if enabled)
                if include_org:
                    org_id = self._get_sender_org_id(sender_fingerprint)
                    if org_id:
                        cur.execute("""
                            SELECT * FROM search_memories(
                                %s, 'organization'::am_scope, %s, %s, %s::vector, %s::integer, %s::numeric
                            )
                        """, (
                            self.application,
                            str(org_id),
                            context_text,
                            query_embedding,
                            limit,
                            min_confidence,
                        ))

                        for row in cur.fetchall():
                            if row["memory_id"] not in seen_ids:
                                seen_ids.add(row["memory_id"])
                                memories.append(Memory(
                                    id=row["memory_id"],
                                    memory_type=row["memory_type"],
                                    content=row["memory_content"],
                                    scope="organization",
                                    scope_identifier=str(org_id),
                                    confidence=float(row["confidence"]),
                                    effectiveness=float(row["effectiveness_score"] or 0.5),
                                    retrieval_score=float(row["rrf_score"]) + 0.2,  # Boost org scope
                                ))

                # 3. Search project memories (if enabled)
                if include_project:
                    project_ids = self._get_sender_project_ids(sender_fingerprint, context_text)
                    for project_id in project_ids[:3]:  # Limit to top 3 projects
                        cur.execute("""
                            SELECT * FROM search_memories(
                                %s, 'project'::am_scope, %s, %s, %s::vector, %s::integer, %s::numeric
                            )
                        """, (
                            self.application,
                            str(project_id),
                            context_text,
                            query_embedding,
                            limit // 2,  # Fewer per project
                            min_confidence,
                        ))

                        for row in cur.fetchall():
                            if row["memory_id"] not in seen_ids:
                                seen_ids.add(row["memory_id"])
                                memories.append(Memory(
                                    id=row["memory_id"],
                                    memory_type=row["memory_type"],
                                    content=row["memory_content"],
                                    scope="project",
                                    scope_identifier=str(project_id),
                                    confidence=float(row["confidence"]),
                                    effectiveness=float(row["effectiveness_score"] or 0.5),
                                    retrieval_score=float(row["rrf_score"]) + 0.1,  # Slight boost
                                ))

                # 4. Search global memories
                cur.execute("""
                    SELECT * FROM search_memories(
                        %s, 'global'::am_scope, NULL, %s, %s::vector, %s::integer, %s::numeric
                    )
                """, (
                    self.application,
                    context_text,
                    query_embedding,
                    limit,
                    min_confidence,
                ))

                for row in cur.fetchall():
                    if row["memory_id"] not in seen_ids:
                        seen_ids.add(row["memory_id"])
                        memories.append(Memory(
                            id=row["memory_id"],
                            memory_type=row["memory_type"],
                            content=row["memory_content"],
                            scope="global",
                            scope_identifier=None,
                            confidence=float(row["confidence"]),
                            effectiveness=float(row["effectiveness_score"] or 0.5),
                            retrieval_score=float(row["rrf_score"]),  # No boost for global
                        ))

        # Sort by retrieval score (already boosted by scope)
        memories.sort(key=lambda m: m.retrieval_score, reverse=True)

        # Return top N after combining scopes
        return memories[:limit]

    def _get_sender_org_id(self, sender_fingerprint: str) -> Optional[int]:
        """Get organization ID for a sender from sender_profiles."""
        try:
            with get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        SELECT ea_organization_id
                        FROM sender_profiles
                        WHERE fingerprint = %s AND ea_organization_id IS NOT NULL
                    """, (sender_fingerprint,))
                    row = cur.fetchone()
                    return row["ea_organization_id"] if row else None
        except Exception as e:
            logger.debug(f"Failed to get org ID for sender {sender_fingerprint}: {e}")
            return None

    def _get_sender_project_ids(
        self,
        sender_fingerprint: str,
        context_text: Optional[str] = None,
    ) -> List[int]:
        """
        Get active project IDs for a sender.

        Uses two strategies:
        1. Projects where sender is a direct stakeholder
        2. Semantic search on context text (if provided)
        """
        project_ids = []
        seen = set()

        try:
            with get_connection() as conn:
                with conn.cursor() as cur:
                    # Strategy 1: Sender is stakeholder
                    cur.execute("""
                        SELECT p.id, p.priority, p.updated_at
                        FROM ea_projects p
                        JOIN ea_project_stakeholders ps ON p.id = ps.project_id
                        WHERE ps.sender_fingerprint = %s
                          AND p.status IN ('planning', 'active', 'on_hold')
                        ORDER BY p.priority, p.updated_at DESC
                        LIMIT 5
                    """, (sender_fingerprint,))

                    for row in cur.fetchall():
                        if row["id"] not in seen:
                            seen.add(row["id"])
                            project_ids.append(row["id"])

                    # Strategy 2: Semantic search on context (if we have text and embedding)
                    if context_text and len(project_ids) < 3:
                        try:
                            cur.execute("""
                                SELECT * FROM search_projects_by_text(%s, ARRAY['planning', 'active', 'on_hold'], 3)
                            """, (context_text,))

                            for row in cur.fetchall():
                                if row["project_id"] not in seen:
                                    seen.add(row["project_id"])
                                    project_ids.append(row["project_id"])
                        except Exception:
                            # Function may not exist yet
                            pass

        except Exception as e:
            logger.debug(f"Failed to get project IDs for sender {sender_fingerprint}: {e}")

        return project_ids

    def format_memories_for_prompt(
        self,
        memories: List[Memory],
    ) -> str:
        """
        Format memories for inclusion in LLM prompt.

        Args:
            memories: List of Memory objects

        Returns:
            Formatted string for prompt inclusion
        """
        if not memories:
            return ""

        lines = ["## Learned Preferences"]
        for mem in memories:
            scope_label = f"[{mem.scope}]" if mem.scope != "global" else "[general]"
            lines.append(f"- {scope_label} {mem.content}")

        return "\n".join(lines)

    def _determine_scope(self, signal: FeedbackSignal) -> str:
        """
        Determine appropriate scope for memory based on signal.

        This is the primary scope - for multi-scope extraction (future),
        use _classify_all_scopes() instead.
        """
        scopes = self._classify_all_scopes(signal)
        return scopes[0] if scopes else "global"

    def _classify_all_scopes(self, signal: FeedbackSignal) -> List[str]:
        """
        Classify which scopes a signal applies to.

        Returns list of applicable scopes in order of specificity.

        Anti-pattern avoided: Multi-scope extraction in single LLM call.
        Instead, returns list of applicable scopes for potential separate extraction.
        """
        scopes = []

        # Check sender scope - most preference-related edits are sender-specific
        if signal.primary_edit_type in (EditType.TONE, EditType.STRUCTURAL, EditType.FACTUAL):
            scopes.append("sender")

        # Check organization scope - some edits may indicate org-level learning
        if signal.sender_fingerprint:
            org_id = self._get_sender_org_id(signal.sender_fingerprint)
            if org_id:
                # Intent changes or routing rules often apply at org level
                # e.g., "Route ad inquiries from Acme Corp to Zach"
                if signal.primary_edit_type in (EditType.INTENT, EditType.FACTUAL):
                    scopes.append("organization")

        # Check project scope - if email references an active project
        if signal.sender_fingerprint and signal.subject:
            project_ids = self._get_sender_project_ids(signal.sender_fingerprint, signal.subject)
            if project_ids:
                # Progress updates or stakeholder notes
                if signal.primary_edit_type in (EditType.FACTUAL, EditType.INTENT):
                    scopes.append("project")

        # Check global scope - complete rewrites often indicate systemic issues
        if signal.primary_edit_type == EditType.COMPLETE_REWRITE:
            scopes.append("global")

        # Default to sender if nothing matched
        if not scopes:
            scopes.append("sender")

        return scopes

    def _store_signal(
        self,
        signal: FeedbackSignal,
        original: str,
        edited: str,
    ) -> int:
        """Store feedback signal in database."""
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO am_feedback_signals (
                        application, draft_id, sender_email, sender_fingerprint,
                        subject, primary_edit_type, edit_magnitude, parsing_confidence,
                        final_action, changes, original_content, edited_content
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s::am_edit_type, %s, %s, %s, %s, %s, %s
                    ) RETURNING id
                """, (
                    self.application,
                    signal.draft_id,
                    signal.sender_email,
                    signal.sender_fingerprint,
                    signal.subject,
                    signal.primary_edit_type.value,
                    signal.edit_magnitude,
                    signal.parsing_confidence,
                    signal.final_action,
                    signal.changes_json(),
                    original[:5000] if original else None,  # Truncate for storage
                    edited[:5000] if edited else None,
                ))
                result = cur.fetchone()
                conn.commit()
                return result["id"]

    def _update_signal_gate(
        self,
        signal_id: int,
        passed: bool,
        reason: Optional[str],
    ) -> None:
        """Update signal with gate result."""
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE am_feedback_signals
                    SET passed_quality_gate = %s, gate_failure_reason = %s
                    WHERE id = %s
                """, (passed, reason, signal_id))
                conn.commit()

    def _update_signal_memory(
        self,
        signal_id: int,
        scope: str,
        memory_id: Optional[int],
    ) -> None:
        """Update signal with memory result."""
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE am_feedback_signals
                    SET triggered_extraction = TRUE,
                        extraction_scope = %s::am_scope,
                        memory_id = %s
                    WHERE id = %s
                """, (scope, memory_id, signal_id))
                conn.commit()

    def _update_signal_error(self, signal_id: int, error: str) -> None:
        """Update signal with error."""
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE am_feedback_signals
                    SET extraction_error = %s
                    WHERE id = %s
                """, (error[:500], signal_id))
                conn.commit()

    def _apply_reconciliation(
        self,
        reconciliation: ReconciliationResult,
        scope: str,
        scope_identifier: Optional[str],
        memory_type: str,
        signal_id: int,
        draft_id: int,
        extraction_confidence: float,
    ) -> Optional[int]:
        """Apply reconciliation operation to database."""
        if reconciliation.operation == MemoryOperation.NOOP:
            logger.debug("NOOP operation - no changes")
            return None

        with get_connection() as conn:
            with conn.cursor() as cur:
                if reconciliation.operation == MemoryOperation.ADD:
                    # Generate embedding for new memory
                    embedding = self.embedder.encode(reconciliation.new_content).tolist()

                    cur.execute("""
                        INSERT INTO am_memories (
                            application, scope, scope_identifier, memory_type,
                            memory_content, embedding, confidence, extraction_confidence,
                            source, learned_from_draft_id, learned_from_signal_id
                        ) VALUES (
                            %s, %s::am_scope, %s, %s, %s, %s::vector, %s, %s,
                            'reflection', %s, %s
                        ) RETURNING id
                    """, (
                        self.application,
                        scope,
                        scope_identifier,
                        memory_type,
                        reconciliation.new_content,
                        embedding,
                        0.80,  # Initial confidence
                        extraction_confidence,
                        draft_id,
                        signal_id,
                    ))
                    result = cur.fetchone()
                    memory_id = result["id"]

                    # Audit log
                    cur.execute("""
                        INSERT INTO am_memory_audit_log (
                            event_type, memory_id, memory_type, scope, scope_identifier,
                            new_value, trigger_type, trigger_id, change_reason
                        ) VALUES (
                            'created', %s, %s, %s::am_scope, %s, %s, 'feedback_signal', %s, %s
                        )
                    """, (
                        memory_id,
                        memory_type,
                        scope,
                        scope_identifier,
                        json.dumps({"content": reconciliation.new_content}),
                        signal_id,
                        reconciliation.reasoning,
                    ))

                    conn.commit()
                    logger.info(f"Created memory {memory_id}: {reconciliation.new_content[:50]}...")
                    return memory_id

                elif reconciliation.operation == MemoryOperation.UPDATE:
                    if not reconciliation.memory_id:
                        logger.error("UPDATE operation without memory_id")
                        return None

                    # Generate embedding for updated content
                    embedding = self.embedder.encode(reconciliation.new_content).tolist()

                    cur.execute("""
                        UPDATE am_memories
                        SET memory_content = %s,
                            embedding = %s::vector,
                            version = version + 1,
                            extraction_confidence = %s,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE id = %s
                        RETURNING id
                    """, (
                        reconciliation.new_content,
                        embedding,
                        extraction_confidence,
                        reconciliation.memory_id,
                    ))

                    # Audit log
                    cur.execute("""
                        INSERT INTO am_memory_audit_log (
                            event_type, memory_id, memory_type, scope, scope_identifier,
                            previous_value, new_value, trigger_type, trigger_id, change_reason
                        ) VALUES (
                            'updated', %s, %s, %s::am_scope, %s, %s, %s, 'feedback_signal', %s, %s
                        )
                    """, (
                        reconciliation.memory_id,
                        memory_type,
                        scope,
                        scope_identifier,
                        json.dumps({"content": reconciliation.old_content}),
                        json.dumps({"content": reconciliation.new_content}),
                        signal_id,
                        reconciliation.reasoning,
                    ))

                    conn.commit()
                    logger.info(f"Updated memory {reconciliation.memory_id}")
                    return reconciliation.memory_id

                elif reconciliation.operation == MemoryOperation.DELETE:
                    if not reconciliation.memory_id:
                        logger.error("DELETE operation without memory_id")
                        return None

                    cur.execute("""
                        UPDATE am_memories
                        SET is_active = FALSE, updated_at = CURRENT_TIMESTAMP
                        WHERE id = %s
                    """, (reconciliation.memory_id,))

                    # Audit log
                    cur.execute("""
                        INSERT INTO am_memory_audit_log (
                            event_type, memory_id, memory_type, scope, scope_identifier,
                            previous_value, trigger_type, trigger_id, change_reason
                        ) VALUES (
                            'deleted', %s, %s, %s::am_scope, %s, %s, 'feedback_signal', %s, %s
                        )
                    """, (
                        reconciliation.memory_id,
                        memory_type,
                        scope,
                        scope_identifier,
                        json.dumps({"content": reconciliation.old_content}),
                        signal_id,
                        reconciliation.reasoning,
                    ))

                    conn.commit()
                    logger.info(f"Deleted (deactivated) memory {reconciliation.memory_id}")
                    return reconciliation.memory_id

        return None

    # =========================================================================
    # Organization Knowledge Methods
    # =========================================================================

    def store_org_knowledge(
        self,
        org_id: int,
        memory_type: str,
        content: str,
        confidence: float = 0.85,
    ) -> Optional[int]:
        """
        Store organization-level knowledge using UPSERT pattern.

        Due to unique_active_memory constraint, only ONE active memory exists
        per (application, scope, scope_identifier, memory_type). This method
        uses INSERT ON CONFLICT UPDATE to handle both insert and update cases.

        Args:
            org_id: Organization database ID (from ea_organizations)
            memory_type: One of: org_identity, org_contact, org_metrics,
                        org_narrative, org_platforms
            content: Composite content for this category (max 2000 chars)
            confidence: 0.0-1.0, defaults to 0.85

        Returns:
            memory_id on success, None on failure

        Database constraints respected:
            - unique_active_memory: Uses UPSERT (INSERT ON CONFLICT UPDATE)
            - source: Always uses 'manual' (constraint only allows specific values)
            - content length: Caller must ensure <= 2000 chars
        """
        if memory_type not in ORG_MEMORY_TYPES:
            logger.error(
                f"Invalid org memory_type: {memory_type}. "
                f"Must be one of {ORG_MEMORY_TYPES}"
            )
            return None

        if len(content) > 2000:
            logger.error(f"Content exceeds 2000 char limit: {len(content)} chars")
            return None

        try:
            # Generate embedding
            embedding = self.embedder.encode(content).tolist()

            with get_connection() as conn:
                with conn.cursor() as cur:
                    # Get existing memory for audit log (if any)
                    cur.execute("""
                        SELECT id, memory_content FROM am_memories
                        WHERE application = %s
                          AND scope = 'organization'::am_scope
                          AND scope_identifier = %s
                          AND memory_type = %s
                          AND is_active = TRUE
                    """, (self.application, str(org_id), memory_type))
                    existing = cur.fetchone()

                    # UPSERT: Insert or update based on unique constraint
                    cur.execute("""
                        INSERT INTO am_memories
                        (application, scope, scope_identifier, memory_type,
                         memory_content, embedding, confidence, source)
                        VALUES (%s, 'organization'::am_scope, %s, %s, %s,
                                %s::vector, %s, 'manual')
                        ON CONFLICT (application, scope, scope_identifier, memory_type)
                        WHERE is_active = TRUE
                        DO UPDATE SET
                            memory_content = EXCLUDED.memory_content,
                            embedding = EXCLUDED.embedding,
                            confidence = EXCLUDED.confidence,
                            updated_at = NOW(),
                            version = am_memories.version + 1
                        RETURNING id
                    """, (
                        self.application, str(org_id), memory_type,
                        content, embedding, confidence
                    ))
                    memory_id = cur.fetchone()["id"]

                    # Audit log
                    if existing:
                        cur.execute("""
                            INSERT INTO am_memory_audit_log
                            (memory_id, event_type, memory_type, scope, scope_identifier,
                             previous_value, new_value, trigger_type, change_reason, actor)
                            VALUES (%s, 'updated', %s, 'organization', %s, %s, %s,
                                    'manual', 'Organization knowledge updated', 'system')
                        """, (
                            memory_id, memory_type, str(org_id),
                            json.dumps({"content": existing["memory_content"]}),
                            json.dumps({"content": content})
                        ))
                        logger.info(f"Updated org memory {memory_id} ({memory_type})")
                    else:
                        cur.execute("""
                            INSERT INTO am_memory_audit_log
                            (memory_id, event_type, memory_type, scope, scope_identifier,
                             new_value, trigger_type, change_reason, actor)
                            VALUES (%s, 'created', %s, 'organization', %s, %s,
                                    'manual', 'Organization knowledge created', 'system')
                        """, (
                            memory_id, memory_type, str(org_id),
                            json.dumps({"content": content})
                        ))
                        logger.info(f"Created org memory {memory_id} ({memory_type})")

                    conn.commit()
                    return memory_id

        except Exception as e:
            logger.error(f"Failed to store org knowledge: {e}")
            return None

    def get_org_memories_for_skill(
        self,
        org_id: int,
        context_text: str,
        memory_type_filter: Optional[str] = None,
        limit: int = 10,
        min_confidence: float = 0.5,
    ) -> List[Memory]:
        """
        Retrieve organization memories for skill execution.

        Used by skills like SmartFormSkill to get org-level knowledge
        for filling forms (metrics, contacts, descriptions).

        Args:
            org_id: Organization database ID
            context_text: Form purpose/field labels for semantic matching
            memory_type_filter: Filter to specific type (org_identity, etc.)
            limit: Max memories to return
            min_confidence: Minimum confidence threshold

        Returns:
            List of Memory objects sorted by relevance
        """
        try:
            query_embedding = self.embedder.encode(context_text).tolist()

            with get_connection() as conn:
                with conn.cursor() as cur:
                    # Use existing search_memories PostgreSQL function
                    # Explicit casts needed for PostgreSQL function parameter types
                    cur.execute("""
                        SELECT * FROM search_memories(
                            %s::varchar, 'organization'::am_scope, %s::varchar, %s::text,
                            %s::vector, %s::integer, %s::numeric
                        )
                    """, (
                        self.application, str(org_id), context_text,
                        query_embedding, limit, min_confidence
                    ))
                    rows = cur.fetchall()

            # Convert to Memory objects with optional type filtering
            memories = []
            for row in rows:
                if memory_type_filter and row["memory_type"] != memory_type_filter:
                    continue
                memories.append(Memory(
                    id=row["memory_id"],
                    memory_type=row["memory_type"],
                    content=row["memory_content"],
                    scope="organization",
                    scope_identifier=str(org_id),
                    confidence=float(row["confidence"]),
                    effectiveness=float(row.get("effectiveness_score") or 0.5),
                    retrieval_score=float(row["rrf_score"]),
                ))

            logger.debug(
                f"Retrieved {len(memories)} org memories for org_id={org_id}"
            )
            return memories

        except Exception as e:
            logger.error(f"Failed to retrieve org memories: {e}")
            return []


# Module-level singleton
_store: Optional[MemoryStore] = None


def get_store(
    application: str = "adaptive_memory",
    model: str = "claude-sonnet-4-20250514",
) -> MemoryStore:
    """Get memory store instance."""
    global _store
    if _store is None or _store.application != application:
        _store = MemoryStore(application=application, model=model)
    return _store
