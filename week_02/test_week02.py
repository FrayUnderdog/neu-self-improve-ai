import unittest

from mdp import (
    STATES,
    ACTIONS,
    GAMMA,
    TERMINAL_STATE,
    step,
    build_transitions,
)

from policy_evaluation import evaluate_policy
from policy_iteration import improve_policy


class WarehouseTests(unittest.TestCase):

    def setUp(self):
        self.states = list(STATES)
        self.terminals = {TERMINAL_STATE}
        self.transitions = {}

        for row in build_transitions():
            self.transitions.setdefault(
                row["state_id"], {}
            )[row["action_id"]] = (
                row["next_state_id"],
                row["reward"],
            )

        self.policy = {
            state: {
                action: 1.0 / len(ACTIONS)
                for action in ACTIONS
            }
            for state in STATES
            if state != TERMINAL_STATE
        }

    def evaluate(self, policy):
        return evaluate_policy(
            self.states,
            self.terminals,
            self.transitions,
            policy,
            gamma=GAMMA,
        )

    def test_environment_size(self):
        self.assertEqual(len(STATES), 5)
        self.assertEqual(len(ACTIONS), 4)
        self.assertEqual(len(build_transitions()), 16)

    def test_valid_movement(self):
        self.assertEqual(
            step("S0", "down"), ("S1", -1)
        )

    def test_invalid_movement(self):
        self.assertEqual(
            step("S0", "right"), ("S0", -1)
        )
        self.assertEqual(
            step("S0", "up"), ("S0", -1)
        )

    def test_terminal_state(self):
        self.assertEqual(
            step("S3", "up"), ("G", -1)
        )

        with self.assertRaises(ValueError):
            step("G", "down")

    def test_uniform_policy(self):
        for actions in self.policy.values():
            self.assertAlmostEqual(
                sum(actions.values()), 1.0
            )

    def test_policy_evaluation(self):
        V, Q, sweeps, delta = self.evaluate(self.policy)

        self.assertEqual(V["G"], 0.0)
        self.assertAlmostEqual(
            V["S0"], -8.896365, places=5
        )
        self.assertLess(delta, 1e-9)

        for state, actions in self.policy.items():
            expected = sum(
                p * Q[state][action]
                for action, p in actions.items()
            )

            self.assertAlmostEqual(
                V[state], expected, places=7
            )

    def test_policy_improvement(self):
        V, Q, _, _ = self.evaluate(self.policy)

        improved = improve_policy(Q, self.policy)

        expected_actions = {
            "S0": "down",
            "S1": "right",
            "S2": "right",
            "S3": "up",
        }

        for state, action in expected_actions.items():
            self.assertEqual(
                improved[state][action], 1.0
            )

        new_V, new_Q, _, _ = self.evaluate(improved)

        # Policy improvement must not reduce state values.
        for state in self.states:
            self.assertGreaterEqual(
                new_V[state], V[state] - 1e-7
            )

        self.assertAlmostEqual(
            new_V["S0"], -3.439, places=7
        )

        # The improved policy should now be stable.
        self.assertEqual(
            improve_policy(new_Q, improved),
            improved,
        )


if __name__ == "__main__":
    unittest.main()
