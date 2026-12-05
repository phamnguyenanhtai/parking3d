import tempfile
import time
import unittest
from pathlib import Path

from mapark.live_training import LivePPOTrainer
from mapark.tile_map import build_runtime_config
from stable_baselines3 import PPO


class LivePPOTrainerTests(unittest.TestCase):
    def test_live_training_updates_and_saves_exact_timestep_count(self):
        config = build_runtime_config(
            "configs/maps.json",
            "configs/maps.json",
            "VuongGoc",
        )
        config["training"].update(decoy_count=0, random_target_slot=False)
        config["ppo"].update(n_steps=8, batch_size=4, n_epochs=1, net_arch=[8])

        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "live_ppo"
            trainer = LivePPOTrainer(
                config,
                model_path,
                total_timesteps=16,
                seed=17,
                log_every=100,
                checkpoint_every=100,
            )
            latest = None
            trainer.start()
            while trainer._thread.is_alive():
                latest = trainer.poll() or latest
                time.sleep(0.01)
            trainer._thread.join()
            latest = trainer.poll() or latest

            self.assertIsNotNone(latest)
            self.assertEqual(latest["status"], "complete")
            self.assertEqual(latest["step"], 16)
            self.assertTrue(Path(str(model_path) + ".zip").exists())
            self.assertEqual(PPO.load(str(model_path), device="cpu").num_timesteps, 16)

            trainer.close()


if __name__ == "__main__":
    unittest.main()
