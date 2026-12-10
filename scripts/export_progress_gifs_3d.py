import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mapark.training_artifacts import (
    GIF_RUNS_PER_MILESTONE,
    GIF_MILESTONE_EPISODES,
    export_3d_milestone_gifs,
)


def main():
    """Chọn episode mốc và gọi exporter tạo GIF 3D từ bản ghi train."""
    parser = argparse.ArgumentParser(
        description="Export selected recorded training episodes as 3D GIFs"
    )
    parser.add_argument("--map-config", default="configs/maps.json")
    parser.add_argument("--map", default="configs/maps.json")
    parser.add_argument("--map-name", default="VuongGoc")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument(
        "--episodes-file",
        default=None,
        help="Training episode JSONL or directory to replay",
    )
    parser.add_argument(
        "--episodes",
        nargs="+",
        type=int,
        default=None,
        help=(
            "Exact 1-based episode numbers to render as GIFs "
            "(default: render configured milestones and the next two episodes)"
        ),
    )
    parser.add_argument("--model", default=None, help="Compatible model to load for replay")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    episodes = args.episodes or GIF_MILESTONE_EPISODES
    runs_per_episode = 1 if args.episodes else GIF_RUNS_PER_MILESTONE
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    export_3d_milestone_gifs(
        output_dir,
        GIF_MILESTONE_EPISODES,
        args.map_config,
        args.map,
        map_name=args.map_name,
        seed=args.seed,
        episodes_file=args.episodes_file,
        model_path=args.model,
        runs_per_episode=runs_per_episode,
    )


if __name__ == "__main__":
    main()
