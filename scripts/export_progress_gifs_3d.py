import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mapark.training_artifacts import (
    GIF_MILESTONE_EPISODES,
    export_3d_milestone_gifs,
)


def main():
    parser = argparse.ArgumentParser(
        description="Replay three actual training episodes around each episode milestone as 3D GIFs"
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
    parser.add_argument("--model", default=None, help="Compatible model to load for replay")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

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
    )


if __name__ == "__main__":
    main()
