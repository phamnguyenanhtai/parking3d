import unittest

from scripts.evaluate_ppo import evaluate_policy


class FakeModel:
    def predict(self, observation, deterministic):
        return 0, None


class FakeEnv:
    max_steps = 2

    def __init__(self):
        self.episode = 0
        self.step_number = 0

    def reset(self, seed):
        self.episode += 1
        self.step_number = 0
        return 0, {"target_slot": 2}

    def step(self, action):
        self.step_number += 1
        done = self.step_number == self.max_steps
        info = {
            "is_success": done and self.episode == 1,
            "is_collision": self.episode == 2 and self.step_number == 1,
        }
        return 0, 1.0, False, done, info


class EvaluatePpoTests(unittest.TestCase):
    def test_evaluates_complete_episodes_and_aggregates_results(self):
        report = evaluate_policy(FakeModel(), FakeEnv(), episode_count=2, seed=10)

        self.assertEqual(report["episodes_completed"], 2)
        self.assertEqual(report["successes"], 1)
        self.assertEqual(report["success_rate"], 0.5)
        self.assertEqual(report["episodes_with_collision"], 1)
        self.assertEqual(report["mean_return"], 2.0)
        self.assertEqual(
            [result["result"] for result in report["results"]],
            ["success", "collision"],
        )
        self.assertEqual([result["target_slot"] for result in report["results"]], [2, 2])

    def test_rejects_empty_evaluation(self):
        with self.assertRaises(ValueError):
            evaluate_policy(FakeModel(), FakeEnv(), episode_count=0, seed=10)


if __name__ == "__main__":
    unittest.main()
