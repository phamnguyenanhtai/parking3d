import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv

from mapark.rl_env import ParkingEnv
from mapark.tile_map import build_runtime_config
from mapark.training_artifacts import render_reward_comparison


def train_mode(config, output_path, timesteps, seed, reuse_existing=False):
    """Train hoặc nạp model cho một chế độ xử lý va chạm."""
    model_path = Path(str(output_path) + ".zip")
    if reuse_existing and model_path.is_file():
        model = PPO.load(str(model_path), device="cpu")
        print(f"[collision-study] reused {model_path}", flush=True)
        return model

    ppo_cfg = config["ppo"]
    env = make_vec_env(
        lambda: ParkingEnv(config),
        n_envs=1,
        seed=seed,
        vec_env_cls=DummyVecEnv,
    )
    try:
        model = PPO(
            "MlpPolicy",
            env,
            verbose=0,
            seed=seed,
            learning_rate=float(ppo_cfg.get("learning_rate", 3e-4)),
            n_steps=int(ppo_cfg.get("n_steps", 2048)),
            batch_size=int(ppo_cfg.get("batch_size", 256)),
            n_epochs=int(ppo_cfg.get("n_epochs", 10)),
            gamma=float(ppo_cfg.get("gamma", 0.99)),
            gae_lambda=float(ppo_cfg.get("gae_lambda", 0.95)),
            clip_range=float(ppo_cfg.get("clip_range", 0.2)),
            ent_coef=float(ppo_cfg.get("ent_coef", 0.01)),
            policy_kwargs=dict(net_arch=list(ppo_cfg.get("net_arch", [64, 64]))),
        )
        model.learn(total_timesteps=timesteps, progress_bar=False)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(output_path))
    finally:
        env.close()
    print(f"[collision-study] saved {output_path}.zip", flush=True)
    return model


def main():
    """Huấn luyện hai collision mode rồi xuất GIF so sánh hành vi."""
    parser = argparse.ArgumentParser(
        description="Train and compare collision recovery and normal modes"
    )
    parser.add_argument("--map-config", default="configs/parking_map_config.json")
    parser.add_argument("--map", default="maps/map_and_objects_11.json")
    parser.add_argument("--map-name", default=None)
    parser.add_argument(
        "--timesteps",
        type=int,
        default=100_000,
        help="Training timesteps for each collision mode",
    )
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output-dir", default="models/collision_mode_comparison")
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Load scenario models already present in output-dir instead of retraining",
    )
    args = parser.parse_args()

    base_config = build_runtime_config(args.map_config, args.map, args.map_name)
    recovery_config = copy.deepcopy(base_config)
    recovery_config["training"]["collision_mode"] = "recovery"
    normal_config = copy.deepcopy(base_config)
    normal_config["training"]["collision_mode"] = "normal"

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    model_recovery = train_mode(
        recovery_config,
        output_dir / "ppo_collision_recovery",
        args.timesteps,
        args.seed,
        args.reuse_existing,
    )
    model_normal = train_mode(
        normal_config,
        output_dir / "ppo_collision_normal",
        args.timesteps,
        args.seed,
        args.reuse_existing,
    )

    render_recovery_config = copy.deepcopy(recovery_config)
    render_normal_config = copy.deepcopy(normal_config)
    for render_config in (render_recovery_config, render_normal_config):
        render_config["training"]["random_target_slot"] = False
        render_config["training"]["fixed_layout"] = {
            "enabled": True,
            "target_slot": 2,
        }

    gif_path = output_dir / "reward_comparison.gif"
    render_reward_comparison(
        model_recovery,
        model_normal,
        render_recovery_config,
        render_normal_config,
        gif_path,
        seed=args.seed,
        labels=["COLLISION RECOVERY", "NORMAL COLLISION"],
    )
    print(f"[collision-study] comparison GIF -> {gif_path}", flush=True)


if __name__ == "__main__":
    main()
