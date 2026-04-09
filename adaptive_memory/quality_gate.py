"""
Quality gate - filter signals before LLM memory extraction.

Research finding: "Storing every task performed WORSE than no memory at all."

This gate ensures only high-quality signals pass through to memory extraction,
preventing noise from degrading the memory system.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional
import logging

from .feedback_parser import FeedbackSignal, EditType

logger = logging.getLogger(__name__)


@dataclass
class QualityGateResult:
    """Result of quality gate check."""
    passes: bool
    reason: str
    checks_performed: int = 0
    checks_failed: int = 0

    def __bool__(self) -> bool:
        return self.passes


class QualityGate:
    """
    Filter feedback signals before triggering memory extraction.

    Only pass signals that are likely to yield useful memories.
    This is CRITICAL for preventing error propagation and memory pollution.
    """

    # Default thresholds based on research
    DEFAULT_MIN_MAGNITUDE = 0.10       # Minimum edit size to consider
    DEFAULT_MIN_CONFIDENCE = 0.60      # Minimum parsing confidence
    DEFAULT_DEBOUNCE_MINUTES = 5       # Minimum time between reflections per sender
    DEFAULT_MAX_MAGNITUDE = 0.95       # Above this, likely complete rewrite (different signal)

    # Edit types that should never trigger extraction
    BLOCKED_EDIT_TYPES = {
        EditType.MINOR,      # Too small to learn from
        EditType.APPROVAL,   # No change made
    }

    # Edit types that always pass (high signal value)
    PRIORITIZED_EDIT_TYPES = {
        EditType.TONE,       # Clear preference signal
        EditType.INTENT,     # Clear behavioral signal
    }

    def __init__(
        self,
        min_magnitude: float = DEFAULT_MIN_MAGNITUDE,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        max_magnitude: float = DEFAULT_MAX_MAGNITUDE,
        debounce_minutes: int = DEFAULT_DEBOUNCE_MINUTES,
    ):
        """
        Initialize quality gate with configurable thresholds.

        Args:
            min_magnitude: Minimum edit magnitude (0-1) to pass
            min_confidence: Minimum parsing confidence (0-1) to pass
            max_magnitude: Maximum magnitude (above this = complete rewrite)
            debounce_minutes: Minimum time between extractions per sender
        """
        self.min_magnitude = min_magnitude
        self.min_confidence = min_confidence
        self.max_magnitude = max_magnitude
        self.debounce_minutes = debounce_minutes

        # Track last reflection time per sender (in-memory debounce)
        self._last_reflection: dict[str, datetime] = {}

    def check(self, signal: FeedbackSignal) -> QualityGateResult:
        """
        Check if signal should trigger memory extraction.

        Performs multiple checks in order:
        1. Edit type check (blocked types)
        2. Magnitude check (too small or too large)
        3. Confidence check (parsing quality)
        4. Debounce check (rate limiting per sender)

        Args:
            signal: The parsed feedback signal

        Returns:
            QualityGateResult with pass/fail status and reason
        """
        checks_performed = 0
        checks_failed = 0

        # Check 1: Blocked edit types
        checks_performed += 1
        if signal.primary_edit_type in self.BLOCKED_EDIT_TYPES:
            checks_failed += 1
            logger.debug(
                f"Gate blocked: edit_type={signal.primary_edit_type.value} "
                f"is in blocked list"
            )
            return QualityGateResult(
                passes=False,
                reason=f"Edit type '{signal.primary_edit_type.value}' blocked - no actionable learning",
                checks_performed=checks_performed,
                checks_failed=checks_failed,
            )

        # Check 2: Minimum magnitude (skip very small edits)
        checks_performed += 1
        if signal.edit_magnitude < self.min_magnitude:
            # Exception: prioritized types pass even with low magnitude
            if signal.primary_edit_type not in self.PRIORITIZED_EDIT_TYPES:
                checks_failed += 1
                logger.debug(
                    f"Gate blocked: magnitude={signal.edit_magnitude:.2f} "
                    f"< threshold={self.min_magnitude}"
                )
                return QualityGateResult(
                    passes=False,
                    reason=f"Edit magnitude {signal.edit_magnitude:.2f} below threshold {self.min_magnitude}",
                    checks_performed=checks_performed,
                    checks_failed=checks_failed,
                )

        # Check 3: Maximum magnitude (complete rewrites need different handling)
        checks_performed += 1
        if signal.edit_magnitude > self.max_magnitude:
            # Complete rewrites are valid but flagged differently
            if signal.primary_edit_type != EditType.COMPLETE_REWRITE:
                checks_failed += 1
                logger.debug(
                    f"Gate blocked: magnitude={signal.edit_magnitude:.2f} "
                    f"> threshold={self.max_magnitude} (likely rewrite)"
                )
                return QualityGateResult(
                    passes=False,
                    reason=f"Edit magnitude {signal.edit_magnitude:.2f} suggests complete rewrite",
                    checks_performed=checks_performed,
                    checks_failed=checks_failed,
                )

        # Check 4: Minimum parsing confidence
        checks_performed += 1
        if signal.parsing_confidence < self.min_confidence:
            checks_failed += 1
            logger.debug(
                f"Gate blocked: confidence={signal.parsing_confidence:.2f} "
                f"< threshold={self.min_confidence}"
            )
            return QualityGateResult(
                passes=False,
                reason=f"Parsing confidence {signal.parsing_confidence:.2f} below threshold {self.min_confidence}",
                checks_performed=checks_performed,
                checks_failed=checks_failed,
            )

        # Check 5: Debounce per sender
        checks_performed += 1
        debounce_key = signal.sender_fingerprint or signal.sender_email
        if debounce_key:
            last_time = self._last_reflection.get(debounce_key)
            if last_time:
                elapsed = datetime.now() - last_time
                if elapsed < timedelta(minutes=self.debounce_minutes):
                    checks_failed += 1
                    seconds_remaining = (
                        timedelta(minutes=self.debounce_minutes) - elapsed
                    ).total_seconds()
                    logger.debug(
                        f"Gate blocked: debounce for {debounce_key}, "
                        f"{seconds_remaining:.0f}s remaining"
                    )
                    return QualityGateResult(
                        passes=False,
                        reason=f"Debounced - last reflection {elapsed.seconds}s ago, wait {seconds_remaining:.0f}s",
                        checks_performed=checks_performed,
                        checks_failed=checks_failed,
                    )

        # All checks passed - update debounce tracker
        if debounce_key:
            self._last_reflection[debounce_key] = datetime.now()

        logger.debug(
            f"Gate passed: type={signal.primary_edit_type.value}, "
            f"magnitude={signal.edit_magnitude:.2f}, "
            f"confidence={signal.parsing_confidence:.2f}"
        )

        return QualityGateResult(
            passes=True,
            reason="All checks passed",
            checks_performed=checks_performed,
            checks_failed=0,
        )

    def reset_debounce(self, sender_key: Optional[str] = None) -> None:
        """
        Reset debounce state.

        Args:
            sender_key: Specific sender to reset, or None to reset all
        """
        if sender_key:
            self._last_reflection.pop(sender_key, None)
        else:
            self._last_reflection.clear()

    def get_debounce_status(self, sender_key: str) -> Optional[dict]:
        """
        Get debounce status for a sender.

        Args:
            sender_key: Sender fingerprint or email

        Returns:
            Dict with last_reflection time and seconds_until_ready, or None
        """
        last_time = self._last_reflection.get(sender_key)
        if not last_time:
            return None

        elapsed = datetime.now() - last_time
        remaining = timedelta(minutes=self.debounce_minutes) - elapsed

        return {
            "last_reflection": last_time.isoformat(),
            "elapsed_seconds": elapsed.total_seconds(),
            "seconds_until_ready": max(0, remaining.total_seconds()),
            "ready": remaining.total_seconds() <= 0,
        }


# Module-level singleton
_gate: Optional[QualityGate] = None


def get_gate() -> QualityGate:
    """Get singleton gate instance with default settings."""
    global _gate
    if _gate is None:
        _gate = QualityGate()
    return _gate


def check_signal(signal: FeedbackSignal) -> QualityGateResult:
    """Convenience function to check a signal."""
    return get_gate().check(signal)
