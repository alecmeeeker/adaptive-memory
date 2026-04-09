#!/usr/bin/env python3
"""
Adaptive Memory - Full Pipeline Demo (Requires PostgreSQL + Anthropic API)

Demonstrates the complete AUDN memory lifecycle:
1. Parse user edit (deterministic)
2. Quality gate filtering
3. LLM memory extraction
4. AUDN reconciliation (Add/Update/Delete/Noop)
5. Hybrid search with RRF (vector + full-text)
6. Effectiveness tracking

Prerequisites:
    docker-compose up -d
    cp .env.example .env  # add ANTHROPIC_API_KEY
    pip install -r requirements.txt
    python demo/demo_full_pipeline.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()


def check_prerequisites():
    """Verify database and API key are available."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: Set ANTHROPIC_API_KEY in .env file")
        print("  cp .env.example .env")
        print("  # Edit .env and add your key")
        sys.exit(1)

    try:
        from adaptive_memory.db import get_connection
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
        print("[OK] Database connection")
    except Exception as e:
        print(f"ERROR: Cannot connect to database: {e}")
        print("  docker-compose up -d")
        print("  # Wait for PostgreSQL to be ready")
        sys.exit(1)

    # Check if schema is loaded
    try:
        from adaptive_memory.db import get_connection
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) as cnt FROM am_memories")
        print("[OK] Schema loaded")
    except Exception as e:
        print(f"ERROR: Schema not loaded: {e}")
        print("  psql $DB_DSN -f sql/schema.sql")
        sys.exit(1)

    print()


def demo_full_pipeline():
    """Run the complete memory pipeline."""
    from adaptive_memory import MemoryStore

    print("="*60)
    print("  FULL PIPELINE DEMO")
    print("="*60)

    store = MemoryStore()

    # Simulate: AI generates a draft, user edits it
    original_draft = (
        "Dear Mr. Thompson,\n\n"
        "Thank you for reaching out regarding the upcoming community event. "
        "We would be delighted to participate and contribute to the program.\n\n"
        "Best regards"
    )

    edited_draft = (
        "Hey David,\n\n"
        "Thanks for the heads up about the block party! "
        "We're definitely in - count us as a sponsor. "
        "Can you send over the vendor setup details?\n\n"
        "Cheers"
    )

    print("\n  Step 1: Processing user edit through memory pipeline...\n")
    print(f"  Original: {original_draft[:80]}...")
    print(f"  Edited:   {edited_draft[:80]}...")

    result = store.process_edit(
        original_draft=original_draft,
        edited_draft=edited_draft,
        final_action="sent",
        sender_email="david.thompson@example.com",
        sender_fingerprint="fp_david_thompson",
        draft_id=1001,
    )

    print(f"\n  Pipeline result:")
    print(f"    Edit type:      {result.signal.primary_edit_type.value}")
    print(f"    Magnitude:      {result.signal.edit_magnitude:.2f}")
    print(f"    Gate passed:    {result.gate_result.passes}")
    print(f"    Gate reason:    {result.gate_result.reason}")
    if result.extraction:
        print(f"    Extraction:     {result.extraction}")
    if result.reconciliation:
        print(f"    Reconciliation: {result.reconciliation.operation.value}")
    print(f"    Memory ID:      {result.memory_id}")
    print(f"    Success:        {result.success}")

    # Step 2: Retrieve memories for context
    print("\n  Step 2: Retrieving memories for context enrichment...\n")
    memories = store.get_memories_for_context(
        sender_fingerprint="fp_david_thompson",
        context_text="community event planning",
    )

    if memories:
        for mem in memories:
            print(f"    Memory #{mem.id}: [{mem.scope}] {mem.content[:100]}...")
            print(f"      Confidence: {mem.confidence:.2f}, "
                  f"Effectiveness: {mem.effectiveness:.2f}, "
                  f"Score: {mem.retrieval_score:.4f}")
    else:
        print("    No memories found yet (first interaction)")

    print("\n  Step 3: Simulating second edit from same sender...\n")

    # Second interaction - the system should remember the tone preference
    original2 = (
        "Dear Mr. Thompson,\n\n"
        "I am writing to follow up on our previous conversation "
        "about the sponsorship arrangement.\n\n"
        "Sincerely"
    )
    edited2 = (
        "David,\n\n"
        "Quick follow-up on the sponsorship - are we all set?\n\n"
        "Thanks"
    )

    result2 = store.process_edit(
        original_draft=original2,
        edited_draft=edited2,
        final_action="sent",
        sender_email="david.thompson@example.com",
        sender_fingerprint="fp_david_thompson",
        draft_id=1002,
    )

    print(f"    Edit type:      {result2.signal.primary_edit_type.value}")
    print(f"    Gate passed:    {result2.gate_result.passes}")
    if result2.gate_result.passes:
        print(f"    Reconciliation: {result2.reconciliation.operation.value if result2.reconciliation else 'N/A'}")
        if result2.reconciliation and result2.reconciliation.operation.value == "update":
            print(f"    (System recognized this reinforces existing tone preference)")
    else:
        print(f"    Reason:         {result2.gate_result.reason}")
        print(f"    (Debounce or other gate prevented re-extraction)")

    print("\n" + "="*60)
    print("  DEMO COMPLETE")
    print("="*60)
    print("\n  The memory system learned from user edits and can now")
    print("  inform future draft generation with stored preferences.")
    print()


if __name__ == "__main__":
    check_prerequisites()
    demo_full_pipeline()
