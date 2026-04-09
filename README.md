# local-news-ai-memory

An adaptive memory system for AI-powered local newsrooms that learns from human feedback. Instead of naive reflection (which [degrades performance](https://arxiv.org/abs/2410.13266)), this system uses deterministic quality gates, AUDN reconciliation, and effectiveness-based decay to build reliable, long-term institutional knowledge.

Built for a one-person hyperlocal newsroom processing 218,000+ classified emails across 10K sender profiles. In local news, institutional knowledge — source relationships, editorial voice, communication preferences with city agencies — typically exists only in a single publisher's head. This system captures and preserves that knowledge by learning from how the publisher edits AI-generated drafts.

## Key Ideas

**The core problem:** LLM-based reflection (having the model analyze its own outputs) stores noise that compounds over time. Research shows storing every task performed *worse* than no memory at all.

**The solution:** External feedback from human edits, filtered through deterministic quality gates, reconciled via Mem0-style AUDN cycle, with effectiveness tracking that prunes memories that don't improve outcomes.

### Architecture

```
User Edit → FeedbackParser → QualityGate → LLM Extraction → AUDN Reconciler → Memory Store
                (difflib)      (5 checks)     (Claude)        (Add/Update/     (PostgreSQL +
                                                               Delete/Noop)      pgvector)
                                                                    ↓
                                                            Effectiveness Tracker
                                                            (decay + pruning)
```

### Components

| Component | File | LLM? | What It Does |
|-----------|------|------|-------------|
| **FeedbackParser** | `feedback_parser.py` | No | Classifies edits using `difflib.SequenceMatcher` into 8 types (tone, factual, intent, structural, complete_rewrite, minor, approval, rejection). Deterministic — no API calls. |
| **QualityGate** | `quality_gate.py` | No | 5-point filter: blocked edit types, magnitude range (10%-95%), confidence threshold (60%), per-sender debounce (5 min), prioritized type bypass. Prevents memory pollution. |
| **MemoryReconciler** | `reconciler.py` | Yes | Mem0-style AUDN cycle: embeds candidate memory, searches for similar existing memories via hybrid search, then asks Claude to decide Add/Update/Delete/Noop. |
| **EffectivenessTracker** | `effectiveness.py` | No | Scores: `0.6 * acceptance_rate + 0.4 * (1 - edit_ratio)`. Tracks applications and outcomes. Prunes memories below 0.3 effectiveness after 5+ uses. |
| **MemoryStore** | `store.py` | Yes | Orchestrates the full pipeline. Manages 4-level scope hierarchy: sender > organization > project > global. |
| **ProfileBuilder** | `profile_builder.py` | Yes | Builds deep contact profiles from interaction history using Claude. |

### Hybrid Search (Reciprocal Rank Fusion)

Memory retrieval combines vector similarity (pgvector HNSW) with PostgreSQL full-text search using RRF:

```sql
-- From sql/schema.sql
rrf_score = 1/(k + vector_rank) + 1/(k + text_rank)  -- k=60
```

This outperforms pure vector or pure keyword search because semantic similarity catches paraphrases while text search catches exact terms.

### Scope Hierarchy

Memories are scoped from most specific to most general, mapping directly to local newsroom concepts:

1. **sender** — Individual source preferences ("Maria at HPD prefers informal tone, responds faster to short bullet-point emails")
2. **organization** — Institutional knowledge that survives staff turnover ("CB4 meets second Wednesday monthly at Bushwick campus")
3. **project** — Ongoing investigation context ("Bushwick rezoning — these stakeholders are connected, here's what we've confirmed so far")
4. **global** — House style rules and universal editorial standards ("No em-dashes, no 'I hope this finds you well'")

### Effectiveness Formula

```
effectiveness = 0.6 * acceptance_rate + 0.4 * (1 - avg_edit_ratio)
```

- **acceptance_rate**: How often drafts using this memory are sent without rejection
- **avg_edit_ratio**: How much users edit drafts that use this memory
- Memories below 0.3 effectiveness with 5+ applications are pruned
- Confidence decays for poor performers, boosts for strong ones

## Quick Start

### Zero-Dependency Demo (No Database, No API Keys)

```bash
git clone https://github.com/alecmeeeker/local-news-ai-memory.git
cd local-news-ai-memory
python demo/demo_feedback_loop.py
```

This runs the deterministic components (FeedbackParser, QualityGate, effectiveness simulation) entirely in-memory. No setup required.

### Full Pipeline (PostgreSQL + pgvector + Claude)

```bash
# Start PostgreSQL with pgvector
docker-compose up -d

# Install dependencies
pip install -r requirements.txt

# Configure
cp .env.example .env
# Edit .env: add your ANTHROPIC_API_KEY

# Run full demo
python demo/demo_full_pipeline.py
```

### Use in Your Project

```python
from adaptive_memory import MemoryStore

store = MemoryStore()

# Process a user edit to learn preferences
result = store.process_edit(
    original_draft="Dear Sir, I am writing to...",
    edited_draft="Hey! Just wanted to say...",
    final_action="sent",
    sender_email="user@example.com",
    sender_fingerprint="unique_id_123",
    draft_id=1,
)

# result.signal.primary_edit_type -> EditType.TONE
# result.gate_result.passes -> True
# result.success -> True (memory stored)

# Later: retrieve memories for context
memories = store.get_memories_for_context(
    sender_fingerprint="unique_id_123",
    context_text="follow-up email",
)
# -> [Memory(content="Prefers casual tone, first-name basis", ...)]
```

## Research Background

This system draws from and diverges from several approaches:

- **[Mem0](https://github.com/mem0ai/mem0)**: Inspired the AUDN reconciliation cycle (Add/Update/Delete/Noop) which achieves 26% accuracy improvement over naive append. We implement this as a PostgreSQL-backed pipeline rather than an in-memory store.

- **[Letta/MemGPT](https://github.com/letta-ai/letta)**: Pioneered the idea of LLM self-managed memory with hierarchical storage. We diverge by requiring *external* human feedback rather than self-reflection, based on findings that reflection without external signal degrades over time.

- **Quality gate approach**: Directly motivated by research showing that "strict evaluation criteria before storage led to 10% performance boost" — indiscriminate storage is worse than no memory.

## Database Schema

The full schema is in `sql/schema.sql`. Key tables:

- `am_memories` — Core memory storage with vector embeddings (384-dim), tsvector full-text, confidence, effectiveness tracking
- `am_feedback_signals` — Parsed edit signals with gate results
- `am_memory_applications` — Tracks when memories are used and outcomes
- `am_memory_audit_log` — Full event sourcing for debugging

Indexes:
- HNSW (m=24, ef_construction=128) on memory embeddings
- GIN on tsvector for full-text search

## Stack

- Python 3.10+
- PostgreSQL 17 + pgvector
- Claude (Anthropic API) for memory extraction and reconciliation
- SentenceTransformers (all-MiniLM-L6-v2, 384-dim) for embeddings
- psycopg3 for database access

## License

MIT
