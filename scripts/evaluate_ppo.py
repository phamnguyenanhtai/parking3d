import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stable_baselines3 import PPO

from mapark.rl_env import ParkingEnv
from mapark.tile_map import build_runtime_config


def evaluate_policy(model, env, episode_count, seed):
    """Chạy các episode tất định và tổng hợp success, va chạm, return."""
    if episode_count < 1:
        raise ValueError("episode_count must be at least one")

    results = []
    for episode_number in range(1, episode_count + 1):
        observation, reset_info = env.reset(seed=seed + episode_number - 1)
        total_reward = 0.0
        collision_count = 0
        final_info = reset_info

        for step in range(1, env.max_steps + 1):
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, final_info = env.step(
                int(action)
            )
            total_reward += float(reward)
            collision_count += int(bool(final_info.get("is_collision")))
            if terminated or truncated:
                break
        else:
            raise RuntimeError(
                f"Evaluation episode {episode_number} did not finish within "
                f"{env.max_steps} steps"
            )

        success = bool(final_info.get("is_success"))
        results.append(
            {
                "episode": episode_number,
                "target_slot": int(reset_info["target_slot"]),
                "result": (
                    "success"
                    if success
                    else "collision"
                    if collision_count
                    else "timeout"
                ),
                "success": success,
                "steps": step,
                "collisions": collision_count,
                "return": round(total_reward, 4),
            }
        )

    successes = sum(result["success"] for result in results)
    collision_episodes = sum(result["collisions"] > 0 for result in results)
    return {
        "episodes_requested": episode_count,
        "episodes_completed": len(results),
        "successes": successes,
        "success_rate": successes / len(results),
        "episodes_with_collision": collision_episodes,
        "collision_episode_rate": collision_episodes / len(results),
        "mean_return": round(
            sum(result["return"] for result in results) / len(results), 4
        ),
        "results": results,
    }


def resolve_path(path):
    """Giải quyết đường dẫn tương đối theo thư mục gốc project."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def main():
    """Nạp model/cấu hình, chạy đánh giá và ghi report JSON."""
    parser = argparse.ArgumentParser(
        description="Evaluate a trained PPO model without opening a viewer"
    )
    parser.add_argument("--map-config", default="configs/maps.json")
    parser.add_argument("--map", default="configs/maps.json")
    parser.add_argument("--map-name", default="VuongGoc")
    parser.add_argument("--model", required=True, help="Trained PPO .zip model")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=9000)
    parser.add_argument("--collision-mode", choices=("recovery", "normal"))
    parser.add_argument("--output", required=True, help="Evaluation report JSON")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least one")

    model_path = resolve_path(args.model)
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found: {model_path}")

    config = build_runtime_config(args.map_config, args.map, args.map_name)
    if args.collision_mode is not None:
        config["training"]["collision_mode"] = args.collision_mode

    env = ParkingEnv(config)
    try:
        model = PPO.load(str(model_path), device="cpu")
        report = evaluate_policy(model, env, args.episodes, args.seed)
    finally:
        env.close()

    report["model"] = str(model_path)
    report["seed"] = args.seed
    report["map_name"] = args.map_name
    report["collision_mode"] = config["training"].get("collision_mode", "recovery")
    output_path = resolve_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"[eval] episodes={report['episodes_completed']} "
        f"successes={report['successes']} "
        f"success_rate={report['success_rate']:.1%} "
        f"episodes_with_collision={report['episodes_with_collision']} "
        f"mean_return={report['mean_return']:.2f}"
    )
    print(f"[eval] report saved -> {output_path}")


if __name__ == "__main__":
    main()
