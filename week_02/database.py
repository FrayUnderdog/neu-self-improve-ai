from pathlib import Path

from sqlalchemy import create_engine, event, select, func
from sqlalchemy.dialects.sqlite import insert

from models import Base
from mdp import (
    STATES,
    ACTIONS,
    TERMINAL_STATE,
    build_transitions,
)


# Use an absolute path so the database can be found
# even when the script runs from another directory.
DB_PATH = Path(__file__).resolve().parent / "warehouse.db"

engine = create_engine(f"sqlite:///{DB_PATH}")

tables = Base.metadata.tables


@event.listens_for(engine, "connect")
def enable_foreign_keys(dbapi_connection, connection_record):
    """Enable SQLite foreign key constraints."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys = ON")
    cursor.close()


def insert_rows(conn, table_name, rows):
    """Insert records without duplicating existing primary keys."""
    table = tables[table_name]

    stmt = insert(table).on_conflict_do_nothing()

    conn.execute(stmt, rows)


def initialize_database():
    """Store the MDP and its initial uniform policy."""

    # A transaction keeps the initialization atomic.
    with engine.begin() as conn:

        # 1. Store states and their grid coordinates.
        state_rows = [
            {
                "id": state,
                "row_index": row,
                "column_index": col,
                "is_terminal": state == TERMINAL_STATE,
            }
            for state, (row, col) in STATES.items()
        ]

        insert_rows(conn, "state", state_rows)

        # 2. Store the four movement directions.
        action_rows = [
            {
                "id": action,
                "row_offset": dr,
                "column_offset": dc,
            }
            for action, (dr, dc) in ACTIONS.items()
        ]

        insert_rows(conn, "action", action_rows)

        # 3. Store the complete environment transition model.
        insert_rows(conn, "transition", build_transitions())

        # 4. Create the initial random policy.
        insert_rows(conn, "policy", [
            {"id": 1, "name": "uniform"}
        ])

        # 5. Assign equal probability to each action.
        probability = 1.0 / len(ACTIONS)

        policy_rows = [
            {
                "policy_id": 1,
                "state_id": state,
                "action_id": action,
                "probability": probability,
            }
            for state in STATES
            if state != TERMINAL_STATE
            for action in ACTIONS
        ]

        insert_rows(conn, "policy_probability", policy_rows)


def verify_database():
    """Check table sizes and policy probabilities."""

    with engine.connect() as conn:

        print("Database initialization results:")

        expected_counts = {
            "state": 5,
            "action": 4,
            "transition": 16,
        }

        for name, expected in expected_counts.items():
            table = tables[name]

            count = conn.scalar(
                select(func.count()).select_from(table)
            )

            print(f"{name}: {count} rows")
            assert count == expected

        # Check only the initial policy.
        policy_prob = tables["policy_probability"]

        rows = conn.execute(
            select(
                policy_prob.c.state_id,
                func.sum(policy_prob.c.probability),
                func.count(),
            )
            .where(policy_prob.c.policy_id == 1)
            .group_by(policy_prob.c.state_id)
        ).all()

        expected_states = set(STATES) - {TERMINAL_STATE}

        assert {row[0] for row in rows} == expected_states

        print("\nInitial policy probabilities:")

        for state, total, count in rows:
            print(f"{state}: {count} actions, total={total:.2f}")

            # Each state must have four action probabilities.
            assert count == len(ACTIONS)

            # The probabilities must sum to one.
            assert abs(total - 1.0) < 1e-9

        print("\nAll database checks passed.")


if __name__ == "__main__":
    initialize_database()
    verify_database()
