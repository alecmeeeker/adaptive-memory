"""
Effectiveness tracker - measure if memories improve outcomes.

Links memories to draft outcomes and signals for decay/pruning.
This is critical for preventing memory pollution and error propagation.

Research: "Strict evaluation criteria before storage led to 10% performance boost."
"""

from dataclasses import dataclass
from typing import List, Optional
import logging

from .db import get_connection

logger = logging.getLogger(__name__)


@dataclass
class EffectivenessMetrics:
    """Effectiveness metrics for a single memory."""
    memory_id: int
    times_applied: int
    avg_edit_ratio: float
    acceptance_rate: float
    effectiveness_score: float

    def to_dict(self) -> dict:
        return {
            "memory_id": self.memory_id,
            "times_applied": self.times_applied,
            "avg_edit_ratio": round(self.avg_edit_ratio, 3),
            "acceptance_rate": round(self.acceptance_rate, 3),
            "effectiveness_score": round(self.effectiveness_score, 3),
        }


@dataclass
class SystemMetrics:
    """System-wide effectiveness metrics."""
    total_memories: int
    active_memories: int
    total_applications: int
    avg_effectiveness: float
    memories_above_threshold: int
    memories_below_threshold: int


class EffectivenessTracker:
    """
    Track whether memories actually improve draft quality.

    The tracker:
    1. Records when memories are applied to drafts
    2. Records outcomes (sent, edited, discarded)
    3. Computes effectiveness scores
    4. Signals for decay/pruning of ineffective memories

    Effectiveness formula:
        score = 0.6 * acceptance_rate + 0.4 * (1 - edit_ratio)

    Where:
    - acceptance_rate = (sent + 0.5 * edited_then_sent) / total
    - edit_ratio = average edit magnitude when memory was applied
    """

    def __init__(self, application: str = "adaptive_memory"):
        self.application = application

    def record_application(
        self,
        memory_id: int,
        draft_id: int,
        retrieval_score: float = 0.0,
    ) -> int:
        """
        Record that a memory was applied to a draft.

        Call this when a memory is used in draft generation.

        Args:
            memory_id: ID of the memory being applied
            draft_id: ID of the draft it was applied to
            retrieval_score: Relevance score from hybrid search

        Returns:
            ID of the application record
        """
        with get_connection() as conn:
            with conn.cursor() as cur:
                # Insert application record
                cur.execute("""
                    INSERT INTO am_memory_applications
                    (memory_id, draft_id, retrieval_score)
                    VALUES (%s, %s, %s)
                    RETURNING id
                """, (memory_id, draft_id, retrieval_score))

                result = cur.fetchone()
                application_id = result["id"]

                # Update times_applied on memory
                cur.execute("""
                    UPDATE am_memories
                    SET times_applied = times_applied + 1,
                        last_applied_at = CURRENT_TIMESTAMP
                    WHERE id = %s
                """, (memory_id,))

                # Log to audit
                cur.execute("""
                    INSERT INTO am_memory_audit_log
                    (event_type, memory_id, trigger_type, trigger_id, change_reason)
                    VALUES ('applied', %s, 'draft_generation', %s, 'Memory applied to draft')
                """, (memory_id, draft_id))

                conn.commit()
                logger.debug(f"Recorded application: memory={memory_id}, draft={draft_id}")
                return application_id

    def record_outcome(
        self,
        draft_id: int,
        outcome: str,
        edit_ratio: float,
    ) -> int:
        """
        Record outcome for all memories applied to a draft.

        Call this after the user takes action on a draft.

        Args:
            draft_id: ID of the draft
            outcome: "sent", "edited_then_sent", or "discarded"
            edit_ratio: How much the user edited (0.0 = no edit, 1.0 = complete rewrite)

        Returns:
            Number of memory applications updated
        """
        if outcome not in ("sent", "edited_then_sent", "discarded"):
            raise ValueError(f"Invalid outcome: {outcome}")

        with get_connection() as conn:
            with conn.cursor() as cur:
                # Update application records
                cur.execute("""
                    UPDATE am_memory_applications
                    SET draft_outcome = %s, edit_ratio = %s
                    WHERE draft_id = %s
                    RETURNING memory_id
                """, (outcome, edit_ratio, draft_id))

                memory_ids = [row["memory_id"] for row in cur.fetchall()]
                count = len(memory_ids)

                if not memory_ids:
                    logger.debug(f"No memory applications found for draft {draft_id}")
                    conn.commit()
                    return 0

                # Update acceptance counts if sent without major edits
                if outcome == "sent" or (outcome == "edited_then_sent" and edit_ratio < 0.2):
                    cur.execute("""
                        UPDATE am_memories
                        SET times_led_to_acceptance = times_led_to_acceptance + 1
                        WHERE id = ANY(%s)
                    """, (memory_ids,))

                conn.commit()
                logger.debug(
                    f"Recorded outcome for {count} memories: "
                    f"draft={draft_id}, outcome={outcome}, edit_ratio={edit_ratio:.2f}"
                )
                return count

    def compute_effectiveness(self, memory_id: int) -> Optional[EffectivenessMetrics]:
        """
        Compute effectiveness metrics for a single memory.

        Args:
            memory_id: ID of the memory

        Returns:
            EffectivenessMetrics or None if insufficient data
        """
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT
                        COUNT(*) as times_applied,
                        AVG(edit_ratio) FILTER (WHERE draft_outcome IS NOT NULL) as avg_edit_ratio,
                        AVG(CASE
                            WHEN draft_outcome = 'sent' THEN 1.0
                            WHEN draft_outcome = 'edited_then_sent' THEN 0.5
                            WHEN draft_outcome = 'discarded' THEN 0.0
                            ELSE NULL
                        END) as acceptance_rate
                    FROM am_memory_applications
                    WHERE memory_id = %s AND draft_outcome IS NOT NULL
                """, (memory_id,))

                row = cur.fetchone()

                if not row or row["times_applied"] == 0:
                    return None

                times_applied = row["times_applied"]
                avg_edit_ratio = float(row["avg_edit_ratio"] or 0)
                acceptance_rate = float(row["acceptance_rate"] or 0)

                # Effectiveness formula
                effectiveness = (
                    0.6 * acceptance_rate +
                    0.4 * (1.0 - avg_edit_ratio)
                )

                return EffectivenessMetrics(
                    memory_id=memory_id,
                    times_applied=times_applied,
                    avg_edit_ratio=avg_edit_ratio,
                    acceptance_rate=acceptance_rate,
                    effectiveness_score=effectiveness,
                )

    def get_memories_to_prune(
        self,
        min_applications: int = 5,
        effectiveness_threshold: float = 0.3,
    ) -> List[int]:
        """
        Identify memories that should be pruned due to poor effectiveness.

        Args:
            min_applications: Minimum applications before assessing
            effectiveness_threshold: Below this, recommend pruning

        Returns:
            List of memory IDs to prune
        """
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT
                        ma.memory_id,
                        COUNT(*) as applications,
                        AVG(CASE
                            WHEN ma.draft_outcome = 'sent' THEN 1.0
                            WHEN ma.draft_outcome = 'edited_then_sent' THEN 0.5
                            ELSE 0.0
                        END) as acceptance_rate,
                        AVG(ma.edit_ratio) as avg_edit_ratio
                    FROM am_memory_applications ma
                    JOIN am_memories m ON ma.memory_id = m.id
                    WHERE ma.draft_outcome IS NOT NULL
                      AND m.is_active = TRUE
                      AND m.application = %s
                    GROUP BY ma.memory_id
                    HAVING COUNT(*) >= %s
                """, (self.application, min_applications))

                to_prune = []
                for row in cur.fetchall():
                    acceptance_rate = float(row["acceptance_rate"] or 0)
                    avg_edit_ratio = float(row["avg_edit_ratio"] or 0)
                    effectiveness = 0.6 * acceptance_rate + 0.4 * (1.0 - avg_edit_ratio)

                    if effectiveness < effectiveness_threshold:
                        to_prune.append(row["memory_id"])
                        logger.debug(
                            f"Memory {row['memory_id']} below threshold: "
                            f"effectiveness={effectiveness:.2f}"
                        )

                return to_prune

    def apply_decay(self) -> int:
        """
        Apply confidence decay based on effectiveness.

        Memories with poor acceptance rate get decayed.
        Memories with good acceptance rate get boosted.

        Call this periodically (e.g., nightly).

        Returns:
            Number of memories updated
        """
        with get_connection() as conn:
            with conn.cursor() as cur:
                # Use the database function
                cur.execute("SELECT apply_effectiveness_decay() as count")
                result = cur.fetchone()
                count = result["count"] if result else 0

                if count > 0:
                    # Log decay event
                    cur.execute("""
                        INSERT INTO am_memory_audit_log
                        (event_type, trigger_type, actor, change_reason)
                        VALUES ('decayed', 'decay_job', 'scheduler', %s)
                    """, (f"Applied decay to {count} memories",))

                conn.commit()
                logger.info(f"Applied effectiveness decay to {count} memories")
                return count

    def prune_ineffective(
        self,
        min_applications: int = 5,
        effectiveness_threshold: float = 0.3,
        dry_run: bool = False,
    ) -> List[int]:
        """
        Prune memories with poor effectiveness.

        Args:
            min_applications: Minimum applications before assessing
            effectiveness_threshold: Below this, prune
            dry_run: If True, don't actually prune, just return IDs

        Returns:
            List of pruned memory IDs
        """
        to_prune = self.get_memories_to_prune(
            min_applications=min_applications,
            effectiveness_threshold=effectiveness_threshold,
        )

        if not to_prune:
            return []

        if dry_run:
            logger.info(f"Dry run: would prune {len(to_prune)} memories")
            return to_prune

        with get_connection() as conn:
            with conn.cursor() as cur:
                # Deactivate memories
                cur.execute("""
                    UPDATE am_memories
                    SET is_active = FALSE, updated_at = CURRENT_TIMESTAMP
                    WHERE id = ANY(%s)
                """, (to_prune,))

                # Log to audit
                for memory_id in to_prune:
                    cur.execute("""
                        INSERT INTO am_memory_audit_log
                        (event_type, memory_id, trigger_type, actor, change_reason)
                        VALUES ('pruned', %s, 'effectiveness_prune', 'scheduler',
                                'Pruned due to poor effectiveness')
                    """, (memory_id,))

                conn.commit()
                logger.info(f"Pruned {len(to_prune)} ineffective memories")
                return to_prune

    def get_system_metrics(self) -> SystemMetrics:
        """Get system-wide effectiveness metrics."""
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT
                        COUNT(*) as total_memories,
                        COUNT(*) FILTER (WHERE is_active) as active_memories,
                        SUM(times_applied) as total_applications,
                        AVG(
                            CASE
                                WHEN times_applied = 0 THEN 0.5
                                ELSE times_led_to_acceptance::float / times_applied
                            END
                        ) FILTER (WHERE times_applied > 0) as avg_effectiveness,
                        COUNT(*) FILTER (
                            WHERE is_active
                            AND times_applied >= 3
                            AND times_led_to_acceptance::float / NULLIF(times_applied, 0) >= 0.5
                        ) as memories_above_threshold,
                        COUNT(*) FILTER (
                            WHERE is_active
                            AND times_applied >= 3
                            AND times_led_to_acceptance::float / NULLIF(times_applied, 0) < 0.5
                        ) as memories_below_threshold
                    FROM am_memories
                    WHERE application = %s
                """, (self.application,))

                row = cur.fetchone()

                return SystemMetrics(
                    total_memories=row["total_memories"] or 0,
                    active_memories=row["active_memories"] or 0,
                    total_applications=row["total_applications"] or 0,
                    avg_effectiveness=float(row["avg_effectiveness"] or 0.5),
                    memories_above_threshold=row["memories_above_threshold"] or 0,
                    memories_below_threshold=row["memories_below_threshold"] or 0,
                )


# Module-level singleton
_tracker: Optional[EffectivenessTracker] = None


def get_tracker(application: str = "adaptive_memory") -> EffectivenessTracker:
    """Get tracker instance."""
    global _tracker
    if _tracker is None or _tracker.application != application:
        _tracker = EffectivenessTracker(application=application)
    return _tracker
