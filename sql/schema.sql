-- Migration 060: Adaptive Memory System
-- Purpose: Application-agnostic adaptive memory with effectiveness tracking
-- Designed for: email_assistant NOW, NYCNewsScanner LATER
--
-- Key Design Decisions:
-- - am_ prefix (Adaptive Memory) for cross-application reuse
-- - application column allows email_assistant, nyc_news_scanner, etc.
-- - Hybrid search: vector embeddings + full-text tsvector
-- - Effectiveness tracking: measure if memories improve outcomes
-- - Event sourcing: full audit trail for debugging

-- ============================================================
-- ENUM TYPES
-- ============================================================

DO $$ BEGIN
    CREATE TYPE am_scope AS ENUM ('global', 'sender', 'organization', 'project');
EXCEPTION
    WHEN duplicate_object THEN NULL;
END $$;

DO $$ BEGIN
    CREATE TYPE am_edit_type AS ENUM (
        'tone', 'factual', 'intent', 'structural',
        'complete_rewrite', 'minor', 'approval', 'rejection'
    );
EXCEPTION
    WHEN duplicate_object THEN NULL;
END $$;

DO $$ BEGIN
    CREATE TYPE am_memory_operation AS ENUM ('add', 'update', 'delete', 'noop');
EXCEPTION
    WHEN duplicate_object THEN NULL;
END $$;

-- ============================================================
-- CORE MEMORY TABLE
-- ============================================================

CREATE TABLE IF NOT EXISTS am_memories (
    id SERIAL PRIMARY KEY,

    -- Application context (email_assistant, nyc_news_scanner, etc.)
    application VARCHAR(100) NOT NULL DEFAULT 'email_assistant',

    -- Memory scope hierarchy
    scope am_scope NOT NULL DEFAULT 'global',
    scope_identifier VARCHAR(255),  -- fingerprint, org_id, project_id, or NULL for global

    -- Memory content
    memory_type VARCHAR(100) NOT NULL,  -- communication_preferences, standing_instructions, etc.
    memory_content TEXT NOT NULL,

    -- Embeddings for hybrid search
    embedding VECTOR(384),
    search_vector tsvector GENERATED ALWAYS AS (to_tsvector('english', memory_content)) STORED,

    -- Confidence and decay
    confidence NUMERIC(3,2) DEFAULT 0.80 CHECK (confidence >= 0 AND confidence <= 1),
    extraction_confidence NUMERIC(3,2),

    -- Effectiveness tracking
    times_applied INTEGER DEFAULT 0,
    times_led_to_acceptance INTEGER DEFAULT 0,

    -- Metadata
    version INTEGER DEFAULT 1,
    source VARCHAR(50) DEFAULT 'reflection' CHECK (source IN ('reflection', 'manual', 'migration')),

    -- Learning provenance
    learned_from_draft_id INTEGER,
    learned_from_signal_id INTEGER,

    -- Lifecycle
    is_active BOOLEAN DEFAULT TRUE,
    superseded_by INTEGER REFERENCES am_memories(id),
    expires_at TIMESTAMPTZ,
    last_applied_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,

    -- Content length check
    CONSTRAINT am_memories_content_length CHECK (char_length(memory_content) <= 2000)
);

-- Computed effectiveness score (can't use GENERATED for complex expressions, use view/function)
COMMENT ON TABLE am_memories IS 'Core adaptive memory store with scope hierarchy and effectiveness tracking';

-- Indexes for efficient retrieval
CREATE INDEX IF NOT EXISTS idx_am_memories_scope
    ON am_memories(application, scope, scope_identifier)
    WHERE is_active = TRUE;

CREATE INDEX IF NOT EXISTS idx_am_memories_embedding
    ON am_memories USING hnsw (embedding vector_cosine_ops)
    WITH (m = 24, ef_construction = 128);

CREATE INDEX IF NOT EXISTS idx_am_memories_search
    ON am_memories USING gin(search_vector);

CREATE INDEX IF NOT EXISTS idx_am_memories_type
    ON am_memories(memory_type)
    WHERE is_active = TRUE;

CREATE INDEX IF NOT EXISTS idx_am_memories_confidence
    ON am_memories(confidence DESC)
    WHERE is_active = TRUE;

-- ============================================================
-- FEEDBACK SIGNALS (structured feedback from parser)
-- ============================================================

CREATE TABLE IF NOT EXISTS am_feedback_signals (
    id SERIAL PRIMARY KEY,

    -- Application context
    application VARCHAR(100) NOT NULL DEFAULT 'email_assistant',

    -- Source reference
    draft_id INTEGER,
    sender_email VARCHAR(255),
    sender_fingerprint VARCHAR(32),
    subject TEXT,

    -- Parsed signal
    primary_edit_type am_edit_type NOT NULL,
    edit_magnitude NUMERIC(3,2) NOT NULL CHECK (edit_magnitude >= 0 AND edit_magnitude <= 1),
    parsing_confidence NUMERIC(3,2) NOT NULL CHECK (parsing_confidence >= 0 AND parsing_confidence <= 1),
    final_action VARCHAR(50) NOT NULL,  -- sent, discarded, saved

    -- Detailed changes (Array of EditChange objects)
    changes JSONB NOT NULL DEFAULT '[]',

    -- Original and edited content for debugging
    original_content TEXT,
    edited_content TEXT,

    -- Quality gate result
    passed_quality_gate BOOLEAN,
    gate_failure_reason TEXT,

    -- Processing status
    triggered_extraction BOOLEAN DEFAULT FALSE,
    extraction_scope am_scope,
    memory_id INTEGER REFERENCES am_memories(id),
    extraction_error TEXT,

    -- Timestamps
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

COMMENT ON TABLE am_feedback_signals IS 'Structured feedback parsed from user edit actions';

CREATE INDEX IF NOT EXISTS idx_am_signals_sender
    ON am_feedback_signals(sender_fingerprint);

CREATE INDEX IF NOT EXISTS idx_am_signals_type
    ON am_feedback_signals(primary_edit_type);

CREATE INDEX IF NOT EXISTS idx_am_signals_gate
    ON am_feedback_signals(passed_quality_gate)
    WHERE passed_quality_gate = TRUE;

CREATE INDEX IF NOT EXISTS idx_am_signals_time
    ON am_feedback_signals(created_at DESC);

-- ============================================================
-- MEMORY APPLICATIONS (track effectiveness)
-- ============================================================

CREATE TABLE IF NOT EXISTS am_memory_applications (
    id SERIAL PRIMARY KEY,

    memory_id INTEGER NOT NULL REFERENCES am_memories(id),
    draft_id INTEGER NOT NULL,

    -- When applied
    applied_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,

    -- Outcome (filled after user action)
    draft_outcome VARCHAR(50) CHECK (
        draft_outcome IS NULL OR
        draft_outcome IN ('sent', 'edited_then_sent', 'discarded')
    ),
    edit_ratio NUMERIC(3,2) CHECK (edit_ratio IS NULL OR (edit_ratio >= 0 AND edit_ratio <= 1)),

    -- Context relevance
    retrieval_score NUMERIC(4,3)  -- How relevant was memory to context (from hybrid search)
);

COMMENT ON TABLE am_memory_applications IS 'Track memory usage and outcomes for effectiveness measurement';

CREATE INDEX IF NOT EXISTS idx_am_applications_memory
    ON am_memory_applications(memory_id);

CREATE INDEX IF NOT EXISTS idx_am_applications_draft
    ON am_memory_applications(draft_id);

CREATE INDEX IF NOT EXISTS idx_am_applications_outcome
    ON am_memory_applications(draft_outcome)
    WHERE draft_outcome IS NOT NULL;

-- ============================================================
-- AUDIT LOG (event sourcing for debugging)
-- ============================================================

CREATE TABLE IF NOT EXISTS am_memory_audit_log (
    id SERIAL PRIMARY KEY,

    -- What happened
    event_type VARCHAR(50) NOT NULL,  -- created, updated, deleted, applied, decayed, pruned
    memory_id INTEGER,
    memory_type VARCHAR(100),
    scope am_scope,
    scope_identifier VARCHAR(255),

    -- Change details
    previous_value JSONB,
    new_value JSONB,
    change_reason TEXT,

    -- Provenance
    trigger_type VARCHAR(50),  -- feedback_signal, manual, decay_job, consolidation
    trigger_id INTEGER,
    actor VARCHAR(100) DEFAULT 'system',  -- system, user, scheduler

    -- Timestamps
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

COMMENT ON TABLE am_memory_audit_log IS 'Event sourcing audit trail for memory operations';

CREATE INDEX IF NOT EXISTS idx_am_audit_memory
    ON am_memory_audit_log(memory_id);

CREATE INDEX IF NOT EXISTS idx_am_audit_scope
    ON am_memory_audit_log(scope, scope_identifier);

CREATE INDEX IF NOT EXISTS idx_am_audit_time
    ON am_memory_audit_log(created_at DESC);

CREATE INDEX IF NOT EXISTS idx_am_audit_type
    ON am_memory_audit_log(event_type);

-- ============================================================
-- HYBRID SEARCH FUNCTION (RRF combining vector + text)
-- ============================================================

CREATE OR REPLACE FUNCTION search_memories(
    p_application VARCHAR(100),
    p_scope am_scope,
    p_scope_identifier VARCHAR(255),
    p_query_text TEXT,
    p_query_embedding VECTOR(384),
    p_limit INTEGER DEFAULT 5,
    p_min_confidence NUMERIC DEFAULT 0.3
) RETURNS TABLE (
    memory_id INTEGER,
    memory_type VARCHAR(100),
    memory_content TEXT,
    confidence NUMERIC(3,2),
    effectiveness_score NUMERIC(4,3),
    rrf_score FLOAT
) AS $$
DECLARE
    k CONSTANT INTEGER := 60;  -- RRF constant (standard value)
BEGIN
    RETURN QUERY
    WITH vector_results AS (
        SELECT
            m.id,
            ROW_NUMBER() OVER (ORDER BY m.embedding <=> p_query_embedding) as vector_rank
        FROM am_memories m
        WHERE m.application = p_application
          AND m.scope = p_scope
          AND (m.scope_identifier = p_scope_identifier OR (m.scope_identifier IS NULL AND p_scope_identifier IS NULL))
          AND m.is_active = TRUE
          AND m.confidence >= p_min_confidence
          AND m.embedding IS NOT NULL
        ORDER BY m.embedding <=> p_query_embedding
        LIMIT p_limit * 3
    ),
    text_results AS (
        SELECT
            m.id,
            ROW_NUMBER() OVER (ORDER BY ts_rank(m.search_vector, plainto_tsquery('english', p_query_text)) DESC) as text_rank
        FROM am_memories m
        WHERE m.application = p_application
          AND m.scope = p_scope
          AND (m.scope_identifier = p_scope_identifier OR (m.scope_identifier IS NULL AND p_scope_identifier IS NULL))
          AND m.is_active = TRUE
          AND m.confidence >= p_min_confidence
          AND m.search_vector @@ plainto_tsquery('english', p_query_text)
        ORDER BY ts_rank(m.search_vector, plainto_tsquery('english', p_query_text)) DESC
        LIMIT p_limit * 3
    ),
    rrf_combined AS (
        SELECT
            COALESCE(v.id, t.id) as id,
            COALESCE(1.0 / (k + v.vector_rank), 0) +
            COALESCE(1.0 / (k + t.text_rank), 0) as rrf_score
        FROM vector_results v
        FULL OUTER JOIN text_results t ON v.id = t.id
    )
    SELECT
        m.id,
        m.memory_type,
        m.memory_content,
        m.confidence,
        -- Compute effectiveness score inline
        CASE
            WHEN m.times_applied = 0 THEN 0.5::NUMERIC(4,3)
            ELSE LEAST(1.0, GREATEST(0.0,
                m.times_led_to_acceptance::NUMERIC / m.times_applied::NUMERIC
            ))::NUMERIC(4,3)
        END,
        r.rrf_score::FLOAT
    FROM rrf_combined r
    JOIN am_memories m ON r.id = m.id
    ORDER BY r.rrf_score DESC
    LIMIT p_limit;
END;
$$ LANGUAGE plpgsql;

COMMENT ON FUNCTION search_memories IS 'Hybrid search using Reciprocal Rank Fusion (RRF) of vector and text results';

-- ============================================================
-- VIEWS for monitoring and debugging
-- ============================================================

CREATE OR REPLACE VIEW am_memory_stats AS
SELECT
    application,
    scope,
    COUNT(*) as total_memories,
    COUNT(*) FILTER (WHERE is_active) as active_memories,
    ROUND(AVG(confidence)::numeric, 2) as avg_confidence,
    ROUND(AVG(
        CASE
            WHEN times_applied = 0 THEN 0.5
            ELSE times_led_to_acceptance::NUMERIC / times_applied::NUMERIC
        END
    )::numeric, 2) as avg_effectiveness,
    SUM(times_applied) as total_applications,
    MAX(updated_at) as last_updated
FROM am_memories
GROUP BY application, scope;

COMMENT ON VIEW am_memory_stats IS 'Aggregated statistics per application and scope';

CREATE OR REPLACE VIEW am_recent_signals AS
SELECT
    fs.id,
    fs.application,
    fs.primary_edit_type,
    fs.edit_magnitude,
    fs.passed_quality_gate,
    fs.gate_failure_reason,
    fs.triggered_extraction,
    fs.memory_id,
    m.memory_type,
    m.scope,
    fs.created_at
FROM am_feedback_signals fs
LEFT JOIN am_memories m ON fs.memory_id = m.id
ORDER BY fs.created_at DESC
LIMIT 100;

COMMENT ON VIEW am_recent_signals IS 'Recent feedback signals with linked memory info';

CREATE OR REPLACE VIEW am_ineffective_memories AS
SELECT
    m.id,
    m.application,
    m.scope,
    m.scope_identifier,
    m.memory_type,
    LEFT(m.memory_content, 100) as content_preview,
    m.times_applied,
    m.times_led_to_acceptance,
    CASE
        WHEN m.times_applied = 0 THEN 0.5
        ELSE m.times_led_to_acceptance::NUMERIC / m.times_applied::NUMERIC
    END as effectiveness_score,
    m.confidence,
    m.created_at
FROM am_memories m
WHERE m.is_active = TRUE
  AND m.times_applied >= 5
  AND (m.times_led_to_acceptance::NUMERIC / NULLIF(m.times_applied, 0)::NUMERIC) < 0.3
ORDER BY effectiveness_score ASC;

COMMENT ON VIEW am_ineffective_memories IS 'Memories with poor effectiveness that may need pruning';

-- ============================================================
-- HELPER FUNCTIONS
-- ============================================================

-- Function to compute effectiveness for a single memory
CREATE OR REPLACE FUNCTION compute_memory_effectiveness(p_memory_id INTEGER)
RETURNS NUMERIC(4,3) AS $$
DECLARE
    v_times_applied INTEGER;
    v_times_accepted INTEGER;
BEGIN
    SELECT times_applied, times_led_to_acceptance
    INTO v_times_applied, v_times_accepted
    FROM am_memories
    WHERE id = p_memory_id;

    IF v_times_applied IS NULL OR v_times_applied = 0 THEN
        RETURN 0.5;
    END IF;

    RETURN LEAST(1.0, GREATEST(0.0, v_times_accepted::NUMERIC / v_times_applied::NUMERIC));
END;
$$ LANGUAGE plpgsql;

-- Function to apply effectiveness-based decay to all memories
CREATE OR REPLACE FUNCTION apply_effectiveness_decay()
RETURNS INTEGER AS $$
DECLARE
    v_count INTEGER;
BEGIN
    WITH memory_stats AS (
        SELECT
            memory_id,
            COUNT(*) as applications,
            AVG(CASE
                WHEN draft_outcome = 'sent' THEN 1.0
                WHEN draft_outcome = 'edited_then_sent' THEN 0.5
                ELSE 0.0
            END) as acceptance_rate
        FROM am_memory_applications
        WHERE draft_outcome IS NOT NULL
        GROUP BY memory_id
        HAVING COUNT(*) >= 3
    )
    UPDATE am_memories m
    SET confidence = GREATEST(0.1, confidence * CASE
        WHEN ms.acceptance_rate < 0.3 THEN 0.8  -- Strong decay
        WHEN ms.acceptance_rate < 0.5 THEN 0.9  -- Moderate decay
        WHEN ms.acceptance_rate > 0.8 THEN LEAST(1.0, confidence * 1.1)  -- Boost
        ELSE 1.0  -- No change
    END),
    updated_at = CURRENT_TIMESTAMP
    FROM memory_stats ms
    WHERE m.id = ms.memory_id;

    GET DIAGNOSTICS v_count = ROW_COUNT;
    RETURN v_count;
END;
$$ LANGUAGE plpgsql;

COMMENT ON FUNCTION apply_effectiveness_decay IS 'Apply confidence decay/boost based on memory effectiveness';

-- ============================================================
-- UPDATED_AT TRIGGER
-- ============================================================

CREATE OR REPLACE FUNCTION update_am_memories_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_am_memories_updated_at ON am_memories;
CREATE TRIGGER trg_am_memories_updated_at
    BEFORE UPDATE ON am_memories
    FOR EACH ROW
    EXECUTE FUNCTION update_am_memories_updated_at();
