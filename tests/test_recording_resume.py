import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from mapark.recorder import RecordingWrapper, StepRewardLog, load_episodes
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
        self.assertIn("reward_terms", records[0])
        self.assertEqual(len(records[0]["reward_terms"]), records[0]["length"])
        self.assertGreater(records[0]["reward_terms"][0]["success"], 0)
        self.assertGreater(records[0]["rewards"][0], 0)

    def test_success_step_is_reported_in_terminal_and_csv(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            log = StepRewardLog(temp_dir)
            output = io.StringIO()
            try:
                with redirect_stdout(output):
                    log.log(
                        env_id=0,
                        episode_id=1,
                        reward=149.5,
                        info={
                            "reward_terms": {
                                "shaping": -0.5,
                                "step": -0.02,
                                "collision": 0.0,
                                "success": 150.02,
                                "timeout": 0.0,
                            },
                            "is_success": True,
                            "dist": 1.0,
                            "dtheta_deg": 2.0,
                        },
                    )
            finally:
                log.close()

            self.assertIn("[success]", output.getvalue())
            self.assertIn("success_bonus=+150.020", output.getvalue())
            with (Path(temp_dir) / "reward_steps.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(rows[0]["success"], "150.020000")
            self.assertEqual(rows[0]["reward_total"], "149.500000")


if __name__ == "__main__":
    unittest.main()
