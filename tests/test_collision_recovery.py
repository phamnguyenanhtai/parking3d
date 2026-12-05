import math
import unittest

from mapark.rl_env import ParkingEnv
from mapark.live_training import resolve_exact_ppo_rollout
from mapark.tile_map import build_runtime_config


class CollisionRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.config = build_runtime_config(
            "configs/maps.json",
            "configs/maps.json",
            "VuongGoc",
        )
        self.config["training"].update(
            collision_mode="recovery",
            max_steps=400,
            decoy_count=0,
        )
        self.env = ParkingEnv(self.config)
        self.env.reset(seed=17)

    def tearDown(self):
        self.env.close()

    def force_wall_collision(self):
        self.env.world.collisions = lambda _obb: [
            {"kind": "wall", "obb": None}
        ]

    def test_collision_penalizes_rolls_back_and_episode_continues(self):
        safe_pose = (
            self.env.car.x,
            self.env.car.y,
            self.env.car.theta,
        )
        self.force_wall_collision()

        _, reward, terminated, truncated, info = self.env.step(0)

        self.assertLess(info["reward_terms"]["collision"], 0)
        self.assertLess(reward, 0)
        self.assertTrue(info["is_collision"])
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertEqual(
            (self.env.car.x, self.env.car.y, self.env.car.theta),
            safe_pose,
        )
        self.assertEqual(self.env.car.v, 0.0)

        self.env.world.collisions = lambda _obb: []
        _, _, terminated, truncated, _ = self.env.step(0)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertNotEqual(
            (self.env.car.x, self.env.car.y, self.env.car.theta),
            safe_pose,
        )

    def test_collision_at_step_400_times_out_without_terminating(self):
        self.env.step_count = 399
        self.force_wall_collision()

        _, _, terminated, truncated, info = self.env.step(0)

        self.assertTrue(info["is_collision"])
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(self.env.step_count, 400)
        self.assertIn("timeout", info["reward_terms"])

    def test_motion_accelerates_and_decelerates_smoothly(self):
        self.env.world.collisions = lambda _obb: []
        forward = self.env._actions.index((1, 0.0))
        stop = self.env.stop_action

        start = (self.env.car.x, self.env.car.y)
        self.env.step(forward)
        first_distance = math.hypot(
            self.env.car.x - start[0],
            self.env.car.y - start[1],
        )
        first_speed = self.env.car.v
        self.env.step(forward)
        second_distance = math.hypot(
            self.env.car.x - start[0],
            self.env.car.y - start[1],
        )

        self.assertGreater(first_speed, 0.0)
        self.assertLess(first_speed, self.env.car.max_speed_fwd)
        self.assertGreater(self.env.car.v, first_speed)
        self.assertGreater(second_distance, first_distance)

        self.env.step(stop)
        self.assertGreater(self.env.car.v, 0.0)
        self.assertLess(self.env.car.v, first_speed * 2)

    def test_exact_ppo_rollout_matches_50000_step_limit(self):
        n_steps, batch_size = resolve_exact_ppo_rollout(
            total_timesteps=50_000,
            n_envs=1,
            requested_n_steps=2048,
            requested_batch_size=256,
        )

        self.assertEqual(25 * n_steps, 50_000)
        self.assertEqual((n_steps * 1) % batch_size, 0)
        self.assertEqual(n_steps, 2000)
        self.assertEqual(batch_size, 250)


if __name__ == "__main__":
    unittest.main()
