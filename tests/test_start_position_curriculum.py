import unittest

from mapark.rl_env import ParkingEnv
from mapark.tile_map import build_runtime_config


class StartPositionCurriculumTests(unittest.TestCase):
    def setUp(self):
        config = build_runtime_config(
            "configs/maps.json",
            "configs/maps.json",
            "VuongGoc",
        )
        config["training"].update(
            decoy_count=0,
            random_target_slot=False,
            random_start_pose=False,
        )
        self.env = ParkingEnv(config)

    def tearDown(self):
        self.env.close()

    def test_map_has_nine_numbered_drivable_start_cells(self):
        self.assertEqual(
            [(position["row"], position["col"]) for position in self.env.start_positions],
            [(8, col) for col in range(9)],
        )
        self.assertEqual(
            [position["id"] for position in self.env.start_positions],
            list(range(1, 10)),
        )
        for position in self.env.start_positions:
            self.env.car.commit(
                (position["x"], position["y"], position["theta"], 0.0, 0.0)
            )
            self.assertFalse(self.env.world.car_collides(self.env.car.obb()))

    def test_start_cell_changes_only_after_each_50_episode_block(self):
        _, info = self.env.reset(seed=17)
        first_id = self.env.start_position_id
        self.assertIn(first_id, range(1, 10))
        self.assertEqual(info["start_position_id"], first_id)
        self.assertEqual(info["start_position_block"], 1)

        for _ in range(49):
            self.env.reset()
        self.assertEqual(self.env.episode_index, 50)
        self.assertEqual(self.env.start_position_id, first_id)

        _, info = self.env.reset()
        second_id = self.env.start_position_id
        self.assertEqual(self.env.episode_index, 51)
        self.assertNotEqual(second_id, first_id)
        self.assertEqual(info["start_position_block"], 2)

        for _ in range(49):
            self.env.reset()
        self.assertEqual(self.env.episode_index, 100)
        self.assertEqual(self.env.start_position_id, second_id)

        _, info = self.env.reset()
        self.assertEqual(self.env.episode_index, 101)
        self.assertNotEqual(self.env.start_position_id, second_id)
        self.assertEqual(info["start_position_block"], 3)

    def test_map_config_keeps_the_target_at_the_same_parking_slot(self):
        for _ in range(5):
            _, info = self.env.reset()
            self.assertEqual(info["target_slot"], 2)

    def test_target_changes_after_30_successes_even_when_decoys_respawn(self):
        config = build_runtime_config(
            "configs/maps.json",
            "configs/maps.json",
            "VuongGoc",
        )
        config["training"].update(
            decoy_count=2,
            decoy_success_target=5,
            random_target_slot=True,
            fixed_layout=False,
            random_start_pose=False,
            start_jitter=[0.0, 0.0, 0.0],
            target_successes_before_switch=30,
        )
        env = ParkingEnv(config)
        try:
            env.reset(seed=17)
            first_target = env.target_index

            for successes in range(1, 31):
                slot = env.world.slots[env.target_index]
                env.car.commit((slot.cx, slot.cy, slot.theta, 0.0, 0.0))
                _, _, terminated, truncated, info = env.step(env.stop_action)

                self.assertTrue(terminated)
                self.assertFalse(truncated)
                self.assertTrue(info["is_success"])
                self.assertEqual(info["target_successes"], successes)

                _, reset_info = env.reset()
                if successes < 30:
                    self.assertEqual(reset_info["target_slot"], first_target)
                else:
                    self.assertNotEqual(reset_info["target_slot"], first_target)
                    self.assertEqual(reset_info["target_successes"], 0)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
