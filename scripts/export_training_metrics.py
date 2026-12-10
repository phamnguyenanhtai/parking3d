"""Export metrics available for a training run to a readable TXT report.

PPO ``.zip`` checkpoints contain the policy and training state, not the custom
reward history. Episode recordings (``episodes/*.jsonl``) and TensorBoard event
files are the sources used here when they exist.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def read_episode_returns(episodes_dir):
    """Đọc return của episode từ các file JSONL trong thư mục recordings."""
    returns = []
    for path in sorted(episodes_dir.glob("*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                value = record.get("ret", record.get("return"))
                if value is not None:
                    returns.append((record.get("episode"), float(value)))
    return returns


def read_tensorboard(event_dir):
    """Đọc scalar metrics từ các event TensorBoard nếu có."""
    event_files = list(event_dir.rglob("events.out.tfevents.*"))
    if not event_files:
        return []
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError as exc:
        raise RuntimeError("TensorBoard is required to read event files") from exc

    rows = []
    for event_file in event_files:
        accumulator = EventAccumulator(str(event_file))
        accumulator.Reload()
        for tag in accumulator.Tags().get("scalars", []):
            if tag.startswith("custom/") or tag in {"rollout/ep_rew_mean", "rollout/ep_rew_std"}:
                for event in accumulator.Scalars(tag):
                    rows.append((event.step, tag, event.value))
    return sorted(rows)


def export_metrics(
    run_dir, output, tensorboard_dir=None, steps_file=None, skip_episodes=False
):
    """Gộp episode, log theo timestep và TensorBoard vào một báo cáo TXT."""
    run_dir = Path(run_dir)
    episodes = [] if skip_episodes else read_episode_returns(run_dir / "episodes")
    events = read_tensorboard(Path(tensorboard_dir) if tensorboard_dir else run_dir)
    lines = [f"Training metrics: {run_dir}", ""]
    if episodes:
        values = np.asarray([value for _, value in episodes], dtype=np.float64)
        lines += [
            f"Recorded episodes: {len(values)}",
            f"Episode return mean: {values.mean():.6f}",
            f"Episode return std:  {values.std():.6f}",
            f"Episode return min:  {values.min():.6f}",
            f"Episode return max:  {values.max():.6f}",
            "",
            "Episode returns:",
            "episode\treturn",
        ]
        lines.extend(f"{episode if episode is not None else '-'}\t{value:.6f}" for episode, value in episodes)
    elif not skip_episodes:
        lines.append("No recorded episode returns found in episodes/*.jsonl.")
    else:
        lines.append("Recorded episode aggregates were omitted from this report.")

    lines.append("")
    step_log = Path(steps_file) if steps_file else run_dir / "training_metrics_steps.txt"
    if step_log.is_file():
        lines += ["Step reward statistics from training callback:", ""]
        lines.extend(step_log.read_text(encoding="utf-8").splitlines())
        lines.append("")

    if events:
        lines += ["TensorBoard scalar metrics:", "timesteps\tmetric\tvalue"]
        lines.extend(f"{step}\t{tag}\t{value:.8g}" for step, tag, value in events)
    else:
        lines.append("No TensorBoard event files found for this run.")
        if not step_log.is_file():
            lines.append(
                "Step reward mean/std and windowed episode metrics cannot be reconstructed from a PPO .zip alone."
            )

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(episodes), len(events), output


def main():
    """Xử lý tham số dòng lệnh và xuất báo cáo metrics của một run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="Training run folder containing episodes/ and/or TensorBoard events")
    parser.add_argument("--output", default=None, help="TXT output path (default: <run-dir>/training_metrics.txt)")
    parser.add_argument("--tensorboard-dir", default=None, help="Optional TensorBoard event directory (this project stores events under runs/)")
    parser.add_argument("--steps-file", default=None, help="Optional callback TXT file containing per-window step statistics")
    parser.add_argument("--skip-episodes", action="store_true", help="Do not aggregate previously recorded episode files")
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    output = Path(args.output) if args.output else run_dir / "training_metrics.txt"
    episode_count, event_count, output = export_metrics(
        run_dir,
        output,
        args.tensorboard_dir,
        args.steps_file,
        args.skip_episodes,
    )
    print(f"Wrote {output} ({episode_count} episode returns, {event_count} TensorBoard scalar values)")


if __name__ == "__main__":
    main()
