import copy
import queue
import threading
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from mapark.callbacks import RewardStatsCallback
from mapark.rl_env import ParkingEnv


def resolve_exact_ppo_rollout(total_timesteps, n_envs, requested_n_steps, requested_batch_size):
    """Điều chỉnh rollout và batch để chia hết, giúp dừng đúng timestep yêu cầu."""
    if total_timesteps < 2 or n_envs < 1:
        raise ValueError("PPO training requires at least two timesteps and one environment")
    if total_timesteps % n_envs:
        raise ValueError("total_timesteps must be divisible by n_envs to stop exactly")

    steps_per_env = total_timesteps // n_envs
    n_steps = min(int(requested_n_steps), steps_per_env)
    while n_steps > 1 and steps_per_env % n_steps:
        n_steps -= 1
    if n_steps < 2:
        raise ValueError("total_timesteps is too small for a PPO rollout")

    rollout_size = n_steps * n_envs
    batch_size = min(int(requested_batch_size), rollout_size)
    while batch_size > 1 and rollout_size % batch_size:
        batch_size -= 1
    if batch_size < 2:
        raise ValueError("PPO rollout must contain at least two samples")
    return n_steps, batch_size


class LivePPOTrainer:
    """Huấn luyện PPO nền và đồng bộ policy mới cho viewer đang chạy."""

    def __init__(
        self,
        config,
        model_path,
        total_timesteps,
        seed,
        log_every=10_000,
        checkpoint_every=10_000,
    ):
        """Tạo learner, viewer và môi trường với cùng cấu hình PPO."""
        self.config = config
        self.model_path = Path(model_path)
        self.total_timesteps = int(total_timesteps)
        self.seed = seed
        self.checkpoint_every = max(1, int(checkpoint_every))
        ppo_cfg = dict(config.get("ppo", {}))
        self.n_steps, self.batch_size = resolve_exact_ppo_rollout(
            self.total_timesteps,
            1,
            ppo_cfg.get("n_steps", 2048),
            ppo_cfg.get("batch_size", 256),
        )
        self.rollout_size = self.n_steps
        self.env = DummyVecEnv([lambda: Monitor(ParkingEnv(config))])
        self.env.seed(seed)

        model_options = {
            "learning_rate": float(ppo_cfg.get("learning_rate", 3e-4)),
            "n_steps": self.n_steps,
            "batch_size": self.batch_size,
            "n_epochs": int(ppo_cfg.get("n_epochs", 10)),
            "gamma": float(ppo_cfg.get("gamma", 0.99)),
            "gae_lambda": float(ppo_cfg.get("gae_lambda", 0.95)),
            "clip_range": float(ppo_cfg.get("clip_range", 0.2)),
            "ent_coef": float(ppo_cfg.get("ent_coef", 0.01)),
            "policy_kwargs": dict(net_arch=list(ppo_cfg.get("net_arch", [64, 64]))),
            "device": "cpu",
            "seed": seed,
            "verbose": 0,
        }
        self.learner = PPO("MlpPolicy", self.env, **model_options)
        self.viewer = PPO("MlpPolicy", self.env, **model_options)
        self.viewer.policy.load_state_dict(copy.deepcopy(self.learner.policy.state_dict()))

        self._updates = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread = None
        self._stats = RewardStatsCallback(log_every=log_every)

    def start(self):
        """Khởi chạy vòng huấn luyện trong thread nền."""
        if self._thread is not None:
            raise RuntimeError("Live PPO training has already been started")
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._train, name="live-ppo-training", daemon=True)
        self._thread.start()

    def poll(self):
        """Nhận trạng thái mới nhất và cập nhật policy mà viewer sử dụng."""
        latest = None
        while True:
            try:
                latest = self._updates.get_nowait()
            except queue.Empty:
                break
        if latest is not None and latest["parameters"] is not None:
            self.viewer.policy.load_state_dict(latest["parameters"])
        if latest is None:
            return None
        return {key: value for key, value in latest.items() if key != "parameters"}

    def close(self):
        """Yêu cầu dừng learner và chờ thread đóng môi trường."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        else:
            self.env.close()

    def _publish(self, status, error=None):
        """Đẩy trạng thái, timestep và bản sao trọng số mới sang viewer."""
        update = {
            "step": int(self.learner.num_timesteps),
            "status": status,
            "ent_coef": float(self.learner.ent_coef),
            "error": error,
            "parameters": copy.deepcopy(self.learner.policy.state_dict()),
        }
        while not self._stop.is_set():
            try:
                self._updates.put(update, timeout=0.2)
                return
            except queue.Full:
                continue

    def _train(self):
        """Chạy các rollout PPO, lưu checkpoint và lưu model cuối khi hoàn tất."""
        base_ent_coef = float(self.config.get("ppo", {}).get("ent_coef", 0.01))
        try:
            self._publish("training")
            while self.learner.num_timesteps < self.total_timesteps and not self._stop.is_set():
                remaining = self.total_timesteps - self.learner.num_timesteps
                if remaining < self.rollout_size:
                    raise RuntimeError("PPO rollout schedule would exceed the requested timestep limit")
                progress = 1.0 - self.learner.num_timesteps / self.total_timesteps
                self.learner.ent_coef = base_ent_coef * max(0.0, progress)
                self.learner.learn(
                    total_timesteps=self.rollout_size,
                    reset_num_timesteps=False,
                    callback=self._stats,
                    progress_bar=False,
                )
                step = int(self.learner.num_timesteps)
                if self.checkpoint_every and step % self.checkpoint_every == 0:
                    self.learner.save(
                        str(self.model_path.parent / f"ppo_park_{step}_steps")
                    )
                self._publish("training")

            if not self._stop.is_set():
                if self.learner.num_timesteps != self.total_timesteps:
                    raise RuntimeError(
                        f"Expected {self.total_timesteps} steps, got {self.learner.num_timesteps}"
                    )
                self.learner.ent_coef = 0.0
                self.learner.save(str(self.model_path))
                self._publish("complete")
            else:
                self._publish("stopped")
        except Exception as error:
            self._publish("error", f"{type(error).__name__}: {error}")
            raise
        finally:
            self.env.close()
