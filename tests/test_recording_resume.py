import tempfile
import unittest
from pathlib import Path

from mapark.recorder import RecordingWrapper, load_episodes
from mapark.rl_env import ParkingEnv
from mapark.tile_map import build_runtime_config


class RecordingResumeTests(unittest.TestCase):
    def test_resume_keeps_episode_and_timestep_numbers_contiguous(self):
        config = build_runtime_config(
            "configs/maps.json",
            "configs/maps.json",
            "VuongGoc",
        )
        config["training"].update(
            decoy_count=0,
            random_target_slot=False,
            random_start_pose=False,
            start_jitter=[0.0, 0.0, 0.0],
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            env = RecordingWrapper(
                ParkingEnv(config),
                temp_dir,
                episode_offset=136,
                timestep_offset=50_000,
            )
            try:
                env.reset(seed=17)
                slot = env.unwrapped.world.slots[env.unwrapped.target_index]
                env.unwrapped.car.commit(
                    (slot.cx, slot.cy, slot.theta, 0.0, 0.0)
                )
                _, _, terminated, truncated, _ = env.step(
                    env.unwrapped.stop_action
                )
                self.assertTrue(terminated)
                self.assertFalse(truncated)
            finally:
                env.close()

            records = load_episodes(Path(temp_dir))

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["episode"], 137)
        self.assertEqual(records[0]["t_start"], 50_000)
        self.assertEqual(records[0]["t_end"], 50_001)


if __name__ == "__main__":
    unittest.main()
