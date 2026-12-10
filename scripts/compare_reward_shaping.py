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


def train_scenario(config, output_path, timesteps, seed):
    """Huấn luyện và lưu một PPO model với cấu hình reward được chỉ định."""
    ppo_cfg = config["ppo"]
    env = make_vec_env(
        lambda: ParkingEnv(config),
        n_envs=1,
        seed=seed,
        vec_env_cls=DummyVecEnv,
    )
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
    env.close()
    print(f"[reward-study] saved {output_path}.zip", flush=True)
    return model


def main():
    """Huấn luyện hai cấu hình reward và tạo GIF so sánh."""
    parser = argparse.ArgumentParser(
        description="Train and compare PPO with/without step and motion penalties"
    )
    parser.add_argument("--map-config", default="configs/parking_map_config.json")
    parser.add_argument("--map", default="maps/map_and_objects_11.json")
    parser.add_argument("--map-name", default=None)
    parser.add_argument("--timesteps", type=int, default=100_000,
                        help="Training timesteps for each reward scenario")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output-dir", default="models/reward_shaping")
    args = parser.parse_args()

    base_config = build_runtime_config(args.map_config, args.map, args.map_name)
    without_penalties = copy.deepcopy(base_config)
    without_penalties["training"]["step_penalty"] = 0.0
    without_penalties["training"]["idle_penalty"] = 0.0
    with_penalties = copy.deepcopy(base_config)

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    model_without = train_scenario(
        without_penalties,
        output_dir / "ppo_no_step_motion_penalty",
        args.timesteps,
        args.seed,
    )
    model_with = train_scenario(
        with_penalties,
        output_dir / "ppo_with_step_motion_penalty",
        args.timesteps,
        args.seed,
    )

    gif_path = output_dir / "reward_comparison.gif"
    render_reward_comparison(
        model_without,
        model_with,
        without_penalties,
        with_penalties,
        gif_path,
        seed=args.seed,
    )
    print(f"[reward-study] comparison GIF -> {gif_path}", flush=True)


if __name__ == "__main__":
    main()
