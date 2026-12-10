import argparse
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from mapark.callbacks import RewardStatsCallback
from mapark.live_training import resolve_exact_ppo_rollout
from mapark.recorder import RecordingWrapper, load_episodes, write_meta
from mapark.rl_env import ParkingEnv
from mapark.tile_map import build_runtime_config
from mapark.training_artifacts import (
    EpisodeMilestoneCallback,
    StopAfterSuccessStreakCallback,
)


def resolve(path):
    """Giải quyết đường dẫn tương đối theo gốc của dự án."""
    p = Path(path)
    return p if p.is_absolute() else (ROOT / p)


class LayoutLogger(BaseCallback):
    """Ghi lại mỗi layout của từng env: decoy nằm ở slot nào, tồn tại từ bước nào đến bước nào,
    tốn bao nhiêu episode và đỗ thành công bao nhiêu lần. Ghi ra file JSONL (mỗi dòng một layout)."""

    def __init__(self, path, append=False):
        """Khởi tạo callback ghi thống kê layout theo từng môi trường."""
        super().__init__()
        self.path = Path(path)
        self.append = append
        self.cur = {}
        self.f = None

    def _on_training_start(self):
        """Mở file log layout mới hoặc nối tiếp file cũ khi resume."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "a" if self.append else "w", encoding="utf-8")

    def _close_layout(self, i):
        """Ghi và đóng bản ghi layout hiện tại của một môi trường."""
        rec = self.cur.pop(i, None)
        if rec is not None and self.f is not None:
            rec["t_end"] = int(self.num_timesteps)
            self.f.write(json.dumps(rec) + "\n")
            self.f.flush()

    def _on_step(self):
        """Theo dõi layout, số episode và số lần đỗ thành công theo env."""
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for i, info in enumerate(infos):
            li = info.get("layout_index")
            if li is None:
                continue
            if i not in self.cur or self.cur[i]["layout"] != li:
                self._close_layout(i)
                try:
                    decoys = [int(x) for x in self.training_env.get_attr("decoy_slots", indices=[i])[0]]
                except Exception:
                    decoys = None
                self.cur[i] = {
                    "env": i, "layout": int(li), "decoy_slots": decoys,
                    "t_start": int(self.num_timesteps), "episodes": 0, "successes": 0,
                }
            if i < len(dones) and dones[i]:
                self.cur[i]["episodes"] += 1
                if info.get("is_success"):
                    self.cur[i]["successes"] += 1
        return True

    def _on_training_end(self):
        """Ghi nốt layout đang mở và đóng file log."""
        for i in list(self.cur):
            self._close_layout(i)
        if self.f is not None:
            self.f.close()


class StopAtTimestepsCallback(BaseCallback):
    """Stop rollout collection at an exact absolute timestep count."""

    def __init__(self, target_timesteps):
        """Đặt giới hạn timestep tuyệt đối cho callback dừng train."""
        super().__init__()
        self.target_timesteps = int(target_timesteps)

    def _on_step(self):
        """Tiếp tục rollout cho tới khi đạt timestep đích."""
        return self.num_timesteps < self.target_timesteps


def main():
    """Đọc cấu hình, tạo/resume PPO, chạy huấn luyện và lưu model/checkpoint."""
    parser = argparse.ArgumentParser(description="Train PPO for ParkSim2D")
    parser.add_argument(
        "--map-config",
        default="configs/parking_map_config.json",
        help="Tile/object/agent config JSON",
    )
    parser.add_argument(
        "--map",
        default="maps/map_and_objects_11.json",
        help="Map JSON (21x21 tiles/objects)",
    )
    parser.add_argument("--map-name", default=None, help="Map name in JSON")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument(
        "--stop-at-timesteps",
        type=int,
        default=0,
        help="Optional exact absolute timestep limit (can stop within a PPO rollout)",
    )
    parser.add_argument(
        "--collision-mode",
        choices=("recovery", "normal"),
        default=None,
        help="Collision handling mode (default: recovery)",
    )
    parser.add_argument("--episodes", type=int, default=5_002,
                        help="Stop after this many completed episodes (0 = timestep limit)")
    parser.add_argument(
        "--stop-after-success-streak",
        type=int,
        default=0,
        help="Stop after N consecutive successful episodes (requires --n-envs 1)",
    )
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--model-out", default=None)
    parser.add_argument(
        "--metrics-out",
        default=None,
        help="Optional TXT path for reward and episode statistics",
    )
    parser.add_argument(
        "--resume-model",
        default=None,
        help="Continue from a saved PPO model in the same run directory",
    )
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed cho PPO và các env (mặc định None như cũ, không tái lập được)")
    parser.add_argument("--record-every", type=int, default=1,
                        help="Ghi lại 1 trong mỗi N episode (1 = ghi tất cả)")
    parser.add_argument("--no-record", action="store_true", help="Tắt ghi episode")
    parser.add_argument(
        "--no-milestone-artifacts",
        action="store_true",
        help="Disable episode milestone model checkpoints",
    )
    parser.add_argument("--ckpt-every", type=int, default=10_000,
                        help="Lưu checkpoint mỗi N timesteps (tính theo tổng của mọi env)")
    args = parser.parse_args()

    cfg = build_runtime_config(args.map_config, args.map, args.map_name)
    spec = cfg["map_spec"]
    tr = cfg["training"]
    ppo_cfg = cfg["ppo"]
    if args.collision_mode is not None:
        tr["collision_mode"] = args.collision_mode

    n_envs = args.n_envs or int(tr.get("n_envs", 4))
    if args.stop_after_success_streak < 0:
        parser.error("--stop-after-success-streak must not be negative")
    if args.stop_after_success_streak and n_envs != 1:
        parser.error("--stop-after-success-streak requires --n-envs 1")
    total_timesteps = args.timesteps or int(tr.get("total_timesteps", 500_000))
    log_every = int(tr.get("log_every_steps", 10_000))

    print(
        f"[map] {cfg['map_name']}: {spec['grid']['rows']}x{spec['grid']['cols']}"
        f" cell={spec['grid']['cell_size']}"
        f" slots={len(spec['slots'])} obstacles={len(spec['obstacles'])}"
        f" car={spec['car']['length']}x{spec['car']['width']}",
        flush=True,
    )

    # Windows: 1 env dùng DummyVecEnv cho chắc; nhiều env dùng SubprocVecEnv
    vec_cls = DummyVecEnv if n_envs == 1 else SubprocVecEnv
    # Mỗi lần train nên có thư mục riêng (vd --model-out models/run2/ppo_park_tiles)
    # để checkpoint, layouts.jsonl và episodes/ không đè lên lần train trước.
    out = resolve(args.model_out or tr.get("model_out", "models/ppo_park_tiles"))
    out.parent.mkdir(parents=True, exist_ok=True)

    initial_episodes = 0
    initial_timesteps = 0
    model = None
    if args.resume_model:
        resume_path = resolve(args.resume_model)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume model not found: {resume_path}")
        if resume_path.parent.resolve() != out.parent.resolve():
            raise ValueError(
                "--resume-model and --model-out must use the same run directory"
            )
        recorded_episodes = load_episodes(out.parent / "episodes")
        if recorded_episodes:
            initial_episodes = max(
                int(record.get("episode", 0)) for record in recorded_episodes
            )
        else:
            print(
                f"[resume] no episode recordings found in {out.parent / 'episodes'}; "
                "episode counter will start at 0",
                flush=True,
            )
        if args.episodes and args.episodes <= initial_episodes:
            raise ValueError(
                f"--episodes must be greater than the {initial_episodes} "
                "episodes already recorded"
            )
        model = PPO.load(str(resume_path), device="cpu")
        # Checkpoints may carry a TensorBoard path from a different machine/user.
        model.tensorboard_log = str(ROOT / "runs")
        initial_timesteps = int(model.num_timesteps)
        if model.n_envs != n_envs:
            raise ValueError(
                f"Resume model uses {model.n_envs} env(s), but --n-envs is {n_envs}"
            )
        n_steps = int(model.n_steps)
        batch_size = int(model.batch_size)
    else:
        n_steps, batch_size = resolve_exact_ppo_rollout(
            total_timesteps,
            n_envs,
            ppo_cfg.get("n_steps", 2048),
            ppo_cfg.get("batch_size", 256),
        )
    rollout_size = n_steps * n_envs

    wrapper_kwargs = None
    if not args.no_record:
        wrapper_kwargs = dict(
            out_dir=str(out.parent / "episodes"),
            n_envs=n_envs,
            record_every=args.record_every,
        )
        if args.resume_model:
            wrapper_kwargs.update(
                episode_offset=initial_episodes,
                timestep_offset=initial_timesteps // n_envs,
            )

    env = make_vec_env(
        lambda: ParkingEnv(cfg),
        n_envs=n_envs,
        seed=args.seed,
        vec_env_cls=vec_cls,
        wrapper_class=None if args.no_record else RecordingWrapper,
        wrapper_kwargs=wrapper_kwargs,
    )

    # Ghi lại mọi thứ cần để biết lần train này chạy thế nào
    import gymnasium, numpy, stable_baselines3, torch
    write_meta(out.parent / "run_meta.json", {
        "argv": sys.argv,
        "args": vars(args),
        "n_envs": n_envs,
        "total_timesteps": total_timesteps,
        "initial_timesteps": initial_timesteps,
        "initial_episodes": initial_episodes,
        "map_name": cfg.get("map_name"),
        "training": tr,
        "ppo": ppo_cfg,
        "versions": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "stable_baselines3": stable_baselines3.__version__,
            "torch": torch.__version__,
            "gymnasium": gymnasium.__version__,
            "numpy": numpy.__version__,
        },
    })

    if model is None:
        model = PPO(
            "MlpPolicy",
            env,
            verbose=0,
            seed=args.seed,
            learning_rate=float(ppo_cfg.get("learning_rate", 3e-4)),
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=int(ppo_cfg.get("n_epochs", 10)),
            gamma=float(ppo_cfg.get("gamma", 0.99)),
            gae_lambda=float(ppo_cfg.get("gae_lambda", 0.95)),
            clip_range=float(ppo_cfg.get("clip_range", 0.2)),
            ent_coef=float(ppo_cfg.get("ent_coef", 0.01)),
            policy_kwargs=dict(net_arch=list(ppo_cfg.get("net_arch", [64, 64]))),
            tensorboard_log=str(ROOT / "runs"),
        )
    else:
        model.set_env(env)

    models_dir = out.parent

    # save_freq của SB3 đếm số lần gọi callback (mỗi lần = n_envs timesteps),
    # nên phải chia cho n_envs mới ra đúng "mỗi N timesteps".
    callback_list = [
        CheckpointCallback(
            save_freq=max(args.ckpt_every // n_envs, 1),
            save_path=str(models_dir),
            name_prefix="ppo_park",
        ),
        RewardStatsCallback(
            log_every=log_every,
            log_path=resolve(args.metrics_out)
            if args.metrics_out
            else models_dir / "training_metrics_steps.txt",
        ),
        LayoutLogger(models_dir / "layouts.jsonl", append=bool(args.resume_model)),
    ]
    if args.stop_at_timesteps:
        if args.stop_at_timesteps <= initial_timesteps:
            parser.error("--stop-at-timesteps must exceed the resumed model timestep")
        callback_list.append(StopAtTimestepsCallback(args.stop_at_timesteps))
    if not args.no_milestone_artifacts:
        callback_list.append(
            EpisodeMilestoneCallback(
                models_dir,
                episode_limit=args.episodes,
                initial_episodes=initial_episodes,
            )
        )
    if args.stop_after_success_streak:
        callback_list.append(
            StopAfterSuccessStreakCallback(
                args.stop_after_success_streak,
                initial_episodes=initial_episodes,
            )
        )

    callbacks = CallbackList(callback_list)

    print(
        f"[train] envs={n_envs} total_timesteps={total_timesteps}"
        f" log_every={log_every}"
        f" rollout={rollout_size} n_steps={n_steps} batch_size={batch_size}"
        f" decoys={tr.get('decoy_count', 0)}"
        f" success/layout={tr.get('decoy_success_target', 20)}"
        f" seed={args.seed} ckpt_every={args.ckpt_every} out_dir={out.parent}",
        flush=True,
    )

    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        reset_num_timesteps=not bool(args.resume_model),
    )

    model.save(str(out))
    print(f"[train] saved -> {out}.zip", flush=True)


if __name__ == "__main__":
    main()
