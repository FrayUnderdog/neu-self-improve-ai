PRAGMA foreign_keys = ON;

-- ==========================================
-- Layer 1: Environment Model
-- ==========================================

CREATE TABLE IF NOT EXISTS state (
    id TEXT PRIMARY KEY NOT NULL,
    row_index INTEGER NOT NULL,
    column_index INTEGER NOT NULL,
    is_terminal BOOLEAN NOT NULL,
    UNIQUE (row_index, column_index)
);

CREATE TABLE IF NOT EXISTS action (
    id TEXT PRIMARY KEY NOT NULL,
    row_offset INTEGER NOT NULL,
    column_offset INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS transition (
    state_id TEXT NOT NULL,
    action_id TEXT NOT NULL,
    next_state_id TEXT NOT NULL,
    reward REAL NOT NULL,
    probability REAL NOT NULL CHECK (probability = 1.0),

    PRIMARY KEY (state_id, action_id),

    FOREIGN KEY (state_id) REFERENCES state(id),
    FOREIGN KEY (action_id) REFERENCES action(id),
    FOREIGN KEY (next_state_id) REFERENCES state(id)
);

-- ==========================================
-- Layer 2: Policy Model
-- ==========================================

CREATE TABLE IF NOT EXISTS policy (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS policy_probability (
    policy_id INTEGER NOT NULL,
    state_id TEXT NOT NULL,
    action_id TEXT NOT NULL,
    probability REAL NOT NULL
        CHECK (probability >= 0 AND probability <= 1),

    PRIMARY KEY (policy_id, state_id, action_id),

    FOREIGN KEY (policy_id) REFERENCES policy(id),
    FOREIGN KEY (state_id, action_id)
        REFERENCES transition(state_id, action_id)
);

-- ==========================================
-- Layer 3: Experiment Model
-- ==========================================

CREATE TABLE IF NOT EXISTS run (
    id INTEGER PRIMARY KEY,
    algorithm TEXT NOT NULL,
    gamma REAL NOT NULL CHECK (gamma >= 0 AND gamma < 1),
    status TEXT NOT NULL DEFAULT 'running'
        CHECK (status IN ('running', 'converged', 'failed'))
);

CREATE TABLE IF NOT EXISTS snapshot (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL,
    iteration INTEGER NOT NULL,
    target_policy_id INTEGER NOT NULL,
    greedy_policy_id INTEGER,
    evaluation_sweeps INTEGER NOT NULL,
    max_delta REAL NOT NULL,

    UNIQUE (run_id, iteration),

    FOREIGN KEY (run_id) REFERENCES run(id),
    FOREIGN KEY (target_policy_id) REFERENCES policy(id),
    FOREIGN KEY (greedy_policy_id) REFERENCES policy(id)
);

CREATE TABLE IF NOT EXISTS state_value (
    snapshot_id INTEGER NOT NULL,
    state_id TEXT NOT NULL,
    value REAL NOT NULL,

    PRIMARY KEY (snapshot_id, state_id),

    FOREIGN KEY (snapshot_id) REFERENCES snapshot(id),
    FOREIGN KEY (state_id) REFERENCES state(id)
);

CREATE TABLE IF NOT EXISTS action_value (
    snapshot_id INTEGER NOT NULL,
    state_id TEXT NOT NULL,
    action_id TEXT NOT NULL,
    value REAL NOT NULL,

    PRIMARY KEY (snapshot_id, state_id, action_id),

    FOREIGN KEY (snapshot_id) REFERENCES snapshot(id),
    FOREIGN KEY (state_id, action_id)
        REFERENCES transition(state_id, action_id)
);
