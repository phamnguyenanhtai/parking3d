import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image

from mapark.recorder import load_episodes
from mapark.training_artifacts import (
    GIF_MILESTONE_EPISODES,
    GIF_PAD_FRAME_COUNT,
    GIF_RUNS_PER_MILESTONE,
)


def verify_run(run_dir):
    """Kiểm tra model, report, episode và GIF đầu ra của pipeline."""
    model_path = run_dir / "ppo_park_tiles.zip"
    report_path = run_dir / "evaluation.json"
    episodes_dir = run_dir / "episodes"
    gifs_dir = run_dir / "gifs"

    for path in (model_path, report_path, episodes_dir, gifs_dir):
        if not path.exists():
            raise FileNotFoundError(f"Pipeline output is missing: {path}")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("episodes_completed") != 20:
        raise ValueError(
            "Expected evaluation.json to contain results for 20 episodes"
        )

    episodes = {
        int(record["episode"]): record for record in load_episodes(episodes_dir)
    }
    expected_numbers = [
        milestone + offset
        for milestone in GIF_MILESTONE_EPISODES
        for offset in range(GIF_RUNS_PER_MILESTONE)
    ]
    for episode_number in expected_numbers:
        record = episodes.get(episode_number)
        if record is None:
            raise ValueError(f"Training episode {episode_number} was not recorded")
        if int(record["target_slot"]) != 2:
            raise ValueError(
                f"Training episode {episode_number} used target slot "
                f"{record['target_slot']}, expected slot 2"
            )

        gif_path = gifs_dir / f"ep_{episode_number:03d}.gif"
        if not gif_path.is_file():
            raise FileNotFoundError(f"Milestone GIF is missing: {gif_path}")
        with Image.open(gif_path) as gif:
            frame_count = getattr(gif, "n_frames", 1)
        if frame_count != GIF_PAD_FRAME_COUNT:
            raise ValueError(
                f"{gif_path} has {frame_count} frames; "
                f"expected {GIF_PAD_FRAME_COUNT}"
            )

    print(
        f"[verify] model, 20 evaluation episodes, and "
        f"{len(expected_numbers)} fixed-slot GIFs ({GIF_PAD_FRAME_COUNT} frames each) verified"
    )


def main():
    """Đọc thư mục run từ CLI và kiểm tra các artifact bắt buộc."""
    parser = argparse.ArgumentParser(
        description="Verify outputs created by scripts/run_pipeline.bat"
    )
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    verify_run(run_dir)


if __name__ == "__main__":
    main()
