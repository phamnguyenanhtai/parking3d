import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from mapark.training_artifacts import (
    StopAfterSuccessStreakCallback,
    export_3d_milestone_gifs,
    pad_gif_frames,
)


class MilestoneGifExportTests(unittest.TestCase):
    @patch("mapark.training_artifacts.subprocess.run")
    def test_exports_three_actual_training_episodes_per_milestone(self, run):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            recording_path = output_dir / "episodes.jsonl"
            recording_path.write_text(
                "".join(
                    '{"type":"episode","episode":%d,"poses":[[0,0,0],[1,1,1]]}\n'
                    % episode
                    for episode in range(1, 5_003)
                ),
                encoding="utf-8",
            )
            requested_episodes = [
                milestone + offset
                for milestone in (10, 100, 300, 630)
                for offset in (0, 1, 2)
            ]
            export_3d_milestone_gifs(
                output_dir,
                (10, 100, 300, 630),
                "configs/maps.json",
                "configs/maps.json",
                map_name="VuongGoc",
                episodes_file=recording_path,
                model_path=output_dir / "model.zip",
            )

        self.assertEqual(run.call_count, 12)
        gif_paths = []
        replay_episode_numbers = []
        for call in run.call_args_list:
            command = call.args[0]
            gif_paths.append(Path(command[command.index("--gif-out") + 1]).name)
            replay_episode_numbers.append(
                int(command[command.index("--episode") + 1])
            )
            self.assertEqual(
                Path(command[command.index("--replay") + 1]), recording_path
            )
            self.assertEqual(
                Path(command[command.index("--model") + 1]),
                output_dir / "model.zip",
            )
            self.assertIn("--map-name", command)
            self.assertEqual(
                command[command.index("--gif-pad-frames") + 1],
                "400",
            )

        self.assertEqual(
            gif_paths,
            [
                f"ep_{episode:03d}.gif" for episode in requested_episodes
            ],
        )
        self.assertEqual(
            replay_episode_numbers,
            requested_episodes,
        )

    @patch("mapark.training_artifacts.subprocess.run")
    def test_skips_milestones_without_three_recorded_episodes(self, run):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            recording_path = output_dir / "episodes.jsonl"
            recording_path.write_text(
                "".join(
                    '{"type":"episode","episode":%d,"poses":[[0,0,0],[1,1,1]]}\n'
                    % episode
                    for episode in range(1, 103)
                ),
                encoding="utf-8",
            )
            output = StringIO()
            with redirect_stdout(output):
                paths = export_3d_milestone_gifs(
                    output_dir,
                    (10, 100, 300, 630),
                    "configs/maps.json",
                    "configs/maps.json",
                    episodes_file=recording_path,
                    model_path=output_dir / "model.zip",
                )

        self.assertEqual(run.call_count, 6)
        self.assertEqual(
            [path.name for path in paths],
            [
                "ep_010.gif",
                "ep_011.gif",
                "ep_012.gif",
                "ep_100.gif",
                "ep_101.gif",
                "ep_102.gif",
            ],
        )
        self.assertIn("skipping episode 300 milestone", output.getvalue())
        self.assertIn("skipping episode 630 milestone", output.getvalue())

    @patch("mapark.training_artifacts.subprocess.run")
    def test_exports_only_exactly_requested_episodes(self, run):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            recording_path = output_dir / "episodes.jsonl"
            recording_path.write_text(
                "".join(
                    '{"type":"episode","episode":%d,"poses":[[0,0,0],[1,1,1]]}\n'
                    % episode
                    for episode in range(1, 1_003)
                ),
                encoding="utf-8",
            )
            paths = export_3d_milestone_gifs(
                output_dir,
                (632, 1_000),
                "configs/maps.json",
                "configs/maps.json",
                episodes_file=recording_path,
                model_path=output_dir / "model.zip",
                runs_per_episode=1,
            )

        self.assertEqual([path.name for path in paths], ["ep_632.gif", "ep_1000.gif"])
        self.assertEqual(run.call_count, 2)
        self.assertEqual(
            [
                int(call.args[0][call.args[0].index("--episode") + 1])
                for call in run.call_args_list
            ],
            [632, 1_000],
        )

    def test_stops_only_after_the_requested_success_streak(self):
        callback = StopAfterSuccessStreakCallback(3, initial_episodes=125)
        callback.locals = {"dones": [True], "infos": [{"is_success": True}]}
        self.assertTrue(callback._on_step())
        callback.locals = {"dones": [True], "infos": [{"is_success": False}]}
        self.assertTrue(callback._on_step())
        for _ in range(2):
            callback.locals = {"dones": [True], "infos": [{"is_success": True}]}
            self.assertTrue(callback._on_step())
        callback.locals = {"dones": [True], "infos": [{"is_success": True}]}
        self.assertFalse(callback._on_step())

    def test_pads_gif_to_exact_frame_count_with_visible_hold_counter(self):
        source = Image.new("RGB", (80, 32), "white")
        frames = pad_gif_frames([source], 400)

        self.assertEqual(len(frames), 400)
        self.assertEqual(source.getpixel((0, 0)), (255, 255, 255))
        self.assertNotEqual(frames[-1].tobytes(), frames[-2].tobytes())
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "padded.gif"
            palette = frames[0].quantize(colors=256, method=Image.Quantize.FASTOCTREE)
            indexed_frames = [
                frame.quantize(palette=palette, dither=Image.Dither.NONE)
                for frame in frames
            ]
            indexed_frames[0].save(
                output_path,
                save_all=True,
                append_images=indexed_frames[1:],
                duration=80,
                loop=0,
                optimize=True,
                disposal=2,
            )
            with Image.open(output_path) as saved_gif:
                self.assertEqual(saved_gif.n_frames, 400)
        with self.assertRaises(ValueError):
            pad_gif_frames(frames, 399)


if __name__ == "__main__":
    unittest.main()
