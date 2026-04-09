#!/usr/bin/env python3
"""
Adaptive Memory - Feedback Loop Demo (Zero Dependencies)

Demonstrates the deterministic components of the adaptive memory system:
1. FeedbackParser: Classify edits using difflib (no LLM)
2. QualityGate: Filter noise before memory extraction
3. Effectiveness scoring: Track memory utility over time

Run: python demo/demo_feedback_loop.py
Requirements: None (stdlib only)
"""

import sys
import os
import time

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from adaptive_memory.feedback_parser import FeedbackParser, EditType
from adaptive_memory.quality_gate import QualityGate


def print_header(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}\n")


def print_signal(signal, label: str = ""):
    prefix = f"[{label}] " if label else ""
    print(f"  {prefix}Edit Type:   {signal.primary_edit_type.value}")
    print(f"  {prefix}Magnitude:   {signal.edit_magnitude:.2f}")
    print(f"  {prefix}Confidence:  {signal.parsing_confidence:.2f}")
    print(f"  {prefix}Changes:     {len(signal.changes)}")
    for change in signal.changes:
        print(f"    - {change.change_type.value}: '{change.old_text[:50]}' -> '{change.new_text[:50]}'")


def demo_feedback_parser():
    """Demonstrate edit classification without any LLM."""
    print_header("1. FEEDBACK PARSER: Deterministic Edit Classification")

    parser = FeedbackParser()

    # Scenario 1: Tone change
    print("Scenario: User adjusts tone from formal to casual\n")
    original = "Dear Mr. Johnson,\n\nI hope this message finds you well. I am writing to express our sincere interest in your upcoming conference. We would be honored to participate.\n\nBest regards"
    edited = "Hey Marcus,\n\nThat conference sounds awesome! We'd love to be part of it.\n\nCheers"

    signal = parser.parse(original, edited, "sent", "marcus@example.com", "fp_marcus", 1)
    print_signal(signal, "Tone")

    # Scenario 2: Factual correction
    print("\n---")
    print("\nScenario: User corrects facts in the draft\n")
    original = "The meeting is scheduled for March 15, 2026 at 2:00 PM. The budget is $50,000 and we have 12 team members."
    edited = "The meeting is scheduled for March 22, 2026 at 3:30 PM. The budget is $75,000 and we have 15 team members."

    signal = parser.parse(original, edited, "sent", "team@example.com", "fp_team", 2)
    print_signal(signal, "Factual")

    # Scenario 3: Minor typo fix
    print("\n---")
    print("\nScenario: User fixes a small typo\n")
    original = "Thank you for the oportunity to collaborate on this project."
    edited = "Thank you for the opportunity to collaborate on this project."

    signal = parser.parse(original, edited, "sent", "collab@example.com", "fp_collab", 3)
    print_signal(signal, "Minor")

    # Scenario 4: Complete rewrite
    print("\n---")
    print("\nScenario: User completely rewrites the draft\n")
    original = "I wanted to touch base about the quarterly review. Let me know your availability."
    edited = "We need to restructure the entire Q3 reporting framework. I've attached a proposal that reimagines how we approach stakeholder engagement, metrics collection, and executive summaries. Please review sections 2-4 by Friday."

    signal = parser.parse(original, edited, "sent", "exec@example.com", "fp_exec", 4)
    print_signal(signal, "Rewrite")

    # Scenario 5: Approval (no edit)
    print("\n---")
    print("\nScenario: User approves the draft as-is\n")
    original = "Thanks for sending this over. I'll review it by end of day."
    signal = parser.parse(original, original, "sent", "quick@example.com", "fp_quick", 5)
    print_signal(signal, "Approval")

    return parser


def demo_quality_gate():
    """Demonstrate the 5-point quality gate filtering."""
    print_header("2. QUALITY GATE: Filtering Noise Before Memory Extraction")

    parser = FeedbackParser()
    gate = QualityGate()

    test_cases = [
        {
            "name": "Tone edit (should PASS - high signal value)",
            "original": "Dear Sir, I am writing to inform you...",
            "edited": "Hey! Just wanted to let you know...",
            "action": "sent",
            "sender": "tone@example.com",
        },
        {
            "name": "Minor typo (should FAIL - blocked edit type)",
            "original": "Teh meeting is at 3pm",
            "edited": "The meeting is at 3pm",
            "action": "sent",
            "sender": "typo@example.com",
        },
        {
            "name": "Factual correction (should PASS - meaningful change)",
            "original": "The event is on January 5, 2026 at the Manhattan venue with 200 attendees",
            "edited": "The event is on February 12, 2026 at the Brooklyn venue with 350 attendees",
            "action": "sent",
            "sender": "facts@example.com",
        },
        {
            "name": "Approval without changes (should FAIL - no learning signal)",
            "original": "Thanks for the update.",
            "edited": "Thanks for the update.",
            "action": "sent",
            "sender": "approve@example.com",
        },
    ]

    for i, tc in enumerate(test_cases):
        print(f"  Test {i+1}: {tc['name']}")
        signal = parser.parse(
            tc["original"], tc["edited"], tc["action"],
            tc["sender"], f"fp_{tc['sender']}", i + 100
        )
        result = gate.check(signal)
        status = "PASS" if result.passes else "FAIL"
        print(f"    -> [{status}] {result.reason}")
        print(f"       Edit type: {signal.primary_edit_type.value}, "
              f"Magnitude: {signal.edit_magnitude:.2f}, "
              f"Confidence: {signal.parsing_confidence:.2f}")
        print()

    # Demonstrate debounce
    print("  Debounce Test:")
    signal = parser.parse(
        "Hello world", "Hi there!", "sent",
        "debounce@example.com", "fp_debounce", 200
    )
    result1 = gate.check(signal)
    print(f"    First check:  [{('PASS' if result1.passes else 'FAIL')}] {result1.reason}")

    signal2 = parser.parse(
        "Different text", "Changed text here", "sent",
        "debounce@example.com", "fp_debounce", 201
    )
    result2 = gate.check(signal2)
    print(f"    Second check: [{('PASS' if result2.passes else 'FAIL')}] {result2.reason}")
    print(f"    (5-minute debounce per sender prevents over-extraction)")


def demo_effectiveness_simulation():
    """Simulate effectiveness scoring over time (in-memory, no DB)."""
    print_header("3. EFFECTIVENESS TRACKING: Simulated Memory Lifecycle")

    print("  Simulating a memory's lifecycle over 20 applications:\n")
    print("  The effectiveness formula:")
    print("    score = 0.6 * acceptance_rate + 0.4 * (1 - avg_edit_ratio)\n")

    # Simulate a memory that starts useful but becomes less effective
    times_applied = 0
    times_accepted = 0
    edit_ratios = []

    scenarios = [
        # (accepted?, edit_ratio) - early rounds: memory is helpful
        (True, 0.05), (True, 0.08), (True, 0.03), (True, 0.10),
        (True, 0.12), (True, 0.15), (True, 0.20),
        # Middle rounds: context shifts, memory becomes less relevant
        (True, 0.35), (False, 0.45), (True, 0.40),
        (False, 0.50), (True, 0.55), (False, 0.60),
        # Late rounds: memory is no longer useful
        (False, 0.70), (False, 0.75), (True, 0.80),
        (False, 0.85), (False, 0.90), (False, 0.88), (False, 0.92),
    ]

    print(f"  {'Round':>5} | {'Accepted':>8} | {'Edit%':>5} | {'Accept Rate':>11} | {'Eff Score':>9} | {'Action'}")
    print(f"  {'-'*5}-+-{'-'*8}-+-{'-'*5}-+-{'-'*11}-+-{'-'*9}-+-{'-'*20}")

    for i, (accepted, edit_ratio) in enumerate(scenarios):
        times_applied += 1
        if accepted:
            times_accepted += 1
        edit_ratios.append(edit_ratio)

        acceptance_rate = times_accepted / times_applied
        avg_edit_ratio = sum(edit_ratios) / len(edit_ratios)
        effectiveness = 0.6 * acceptance_rate + 0.4 * (1 - avg_edit_ratio)

        # Determine action based on effectiveness
        if effectiveness >= 0.7:
            action = "healthy"
        elif effectiveness >= 0.5:
            action = "monitor"
        elif effectiveness >= 0.3:
            action = "decay confidence"
        else:
            action = "PRUNE CANDIDATE"

        accepted_str = "Yes" if accepted else "No"
        print(f"  {i+1:>5} | {accepted_str:>8} | {edit_ratio:>4.0%} | {acceptance_rate:>10.1%} | {effectiveness:>8.3f} | {action}")

    print(f"\n  Final state: applied={times_applied}, accepted={times_accepted}, "
          f"effectiveness={effectiveness:.3f}")
    print(f"  Memory would be pruned after effectiveness drops below 0.3 threshold")
    print(f"  with 5+ applications (prevents premature pruning of new memories)")


def main():
    print("\n" + "="*60)
    print("  ADAPTIVE MEMORY SYSTEM - Interactive Demo")
    print("  No database. No API keys. Pure deterministic logic.")
    print("="*60)

    demo_feedback_parser()
    demo_quality_gate()
    demo_effectiveness_simulation()

    print_header("DEMO COMPLETE")
    print("  What you just saw:")
    print("  1. FeedbackParser classified 5 edit types using difflib (no LLM)")
    print("  2. QualityGate filtered 4 signals with its 5-point check system")
    print("  3. Effectiveness tracking showed a memory's lifecycle and decay")
    print()
    print("  For the full pipeline with LLM reconciliation and PostgreSQL:")
    print("    docker-compose up -d")
    print("    cp .env.example .env  # add your ANTHROPIC_API_KEY")
    print("    python demo/demo_full_pipeline.py")
    print()


if __name__ == "__main__":
    main()
