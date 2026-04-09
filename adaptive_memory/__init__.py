"""
Adaptive Memory - Learn from human feedback with quality gates and effectiveness tracking.

Provides intelligent memory management with Mem0-style AUDN reconciliation,
deterministic quality gates, and effectiveness-based decay.

Primary Interface:
    from adaptive_memory import MemoryStore

    store = MemoryStore()

    # Process user edits to learn preferences
    result = store.process_edit(
        original_draft="...",
        edited_draft="...",
        final_action="saved",
        sender_email="user@example.com",
        sender_fingerprint="abc123...",
        draft_id=123,
    )

    # Retrieve memories for context enrichment
    memories = store.get_memories_for_context(
        sender_fingerprint="abc123...",
        context_text="Email subject...",
    )

Components:
    - MemoryStore: Main interface for memory operations (requires psycopg, anthropic)
    - FeedbackParser: Deterministic edit parsing (no LLM, stdlib only)
    - QualityGate: Filter noise before triggering extraction (stdlib only)
    - MemoryReconciler: Mem0-style AUDN cycle (requires anthropic)
    - EffectivenessTracker: Measure memory impact on outcomes (requires psycopg)

"""

# Lightweight imports (stdlib only - always available)
from .feedback_parser import FeedbackParser, FeedbackSignal, EditType
from .quality_gate import QualityGate, check_signal


def __getattr__(name):
    """Lazy imports for components requiring external dependencies."""
    if name in ("MemoryStore", "Memory", "MEMORY_SCOPES"):
        from .store import MemoryStore, Memory, MEMORY_SCOPES
        return {"MemoryStore": MemoryStore, "Memory": Memory, "MEMORY_SCOPES": MEMORY_SCOPES}[name]
    if name in ("MemoryReconciler", "MemoryOperation"):
        from .reconciler import MemoryReconciler, MemoryOperation
        return {"MemoryReconciler": MemoryReconciler, "MemoryOperation": MemoryOperation}[name]
    if name in ("EffectivenessTracker", "get_tracker"):
        from .effectiveness import EffectivenessTracker, get_tracker
        return {"EffectivenessTracker": EffectivenessTracker, "get_tracker": get_tracker}[name]
    if name in ("ProfileBuilder", "build_profile"):
        from .profile_builder import ProfileBuilder, build_profile
        return {"ProfileBuilder": ProfileBuilder, "build_profile": build_profile}[name]
    raise AttributeError(f"module 'adaptive_memory' has no attribute {name!r}")


__all__ = [
    "MemoryStore",
    "Memory",
    "MEMORY_SCOPES",
    "FeedbackParser",
    "FeedbackSignal",
    "EditType",
    "QualityGate",
    "check_signal",
    "MemoryReconciler",
    "MemoryOperation",
    "EffectivenessTracker",
    "get_tracker",
    "ProfileBuilder",
    "build_profile",
]
