import sqlite3
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run_script(*args):
    """Execute a Python command and stop on failure."""

    print(
        "\n>>> python " + " ".join(args),
        flush=True,
    )

    subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        check=True,
    )


def main():

    # Create the database if it does not exist.
    schema = (ROOT / "schema.sql").read_text(
        encoding="utf-8"
    )

    with sqlite3.connect(
        ROOT / "warehouse.db"
    ) as conn:
        conn.executescript(schema)

    run_script("database.py")
    run_script("-m", "unittest", "-v")
    run_script("policy_evaluation.py")
    run_script("policy_iteration.py")
    run_script("experiments.py")

    print("\nAll Week 2 experiments completed successfully.")


if __name__ == "__main__":
    main()
