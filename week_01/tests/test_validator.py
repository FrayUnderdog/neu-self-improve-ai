import copy
import json
import unittest

from pathlib import Path
from main import BASELINE
from validator import evaluate


ROOT = Path(__file__).resolve().parents[1]


class TestValidator(unittest.TestCase):

    def setUp(self):
        # Load fresh configurations for each test.
        self.baseline = copy.deepcopy(BASELINE)

        config_path = ROOT / "configs" / "warehouse_01.json"

        with config_path.open() as f:
            self.warehouse = json.load(f)

    def test_valid_baseline(self):
        # The empty 5x5 environment should be solvable.
        result = evaluate(self.baseline)

        self.assertTrue(result["solvable"])
        self.assertEqual(result["solution_steps"], 5)
        self.assertAlmostEqual(result["reward"], 0.955)

    def test_valid_locked_door(self):
        # The key-door environment should be solvable.
        result = evaluate(self.warehouse)

        self.assertTrue(result["solvable"])
        self.assertEqual(result["locked_door_count"], 1)

        # A valid solution must include pickup and toggle.
        self.assertIn(3, result["solution"])
        self.assertIn(5, result["solution"])

    def test_overlapping_objects(self):
        # Place a wall on the agent's initial position.
        self.baseline["walls"] = [[1, 1]]

        with self.assertRaisesRegex(
            ValueError, "Overlapping objects"
        ):
            evaluate(self.baseline)

    def test_out_of_bounds(self):
        # The goal cannot be placed outside the map.
        self.baseline["goal"] = [100, 100]

        with self.assertRaisesRegex(
            ValueError, "Out of bounds"
        ):
            evaluate(self.baseline)

    def test_unreachable_goal(self):
        # Completely separate the agent and the goal.
        self.baseline["walls"] = [
            [2, 1], [2, 2], [2, 3]
        ]

        with self.assertRaisesRegex(
            ValueError, "unsolvable"
        ):
            evaluate(self.baseline)

    def test_inaccessible_key(self):
        # Move the key behind the locked door.
        self.warehouse["keys"][0]["position"] = [4, 2]

        with self.assertRaisesRegex(
            ValueError, "unsolvable"
        ):
            evaluate(self.warehouse)

    def test_bypassable_door(self):
        # Remove a wall to create a path around the door.
        self.warehouse["walls"].remove([3, 1])

        with self.assertRaisesRegex(
            ValueError, "bypassed"
        ):
            evaluate(self.warehouse)


if __name__ == "__main__":
    unittest.main()