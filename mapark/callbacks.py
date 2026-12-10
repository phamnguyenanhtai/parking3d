"""Callback huấn luyện cho ParkSim2D.

- RewardStatsCallback: cứ mỗi `log_every` step in mean/std reward (theo step)
  và mean/std episode return + success rate của các episode kết thúc trong cửa sổ.
- TargetReturnCallback: khi mean return của `window` episode gần nhất đạt
  `target_return`, chạy thêm `extra_episodes` episode rồi dừng train.
"""

import math

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class RewardStatsCallback(BaseCallback):
    """Gom reward, tỷ lệ thành công và va chạm để in/ghi thống kê huấn luyện."""

    def __init__(self, log_every=10_000, log_path=None, verbose=1):
        """Thiết lập chu kỳ báo cáo và đường dẫn file metrics tùy chọn."""
        super().__init__(verbose)
        self.log_every = max(1, int(log_every))
        self.log_path = log_path
        self._log_file = None
        self._next_log = self.log_every

        self._r_sum = 0.0
        self._r_sq = 0.0
        self._r_n = 0

        self._ep_returns = []
        self._ep_success = 0
        self._ep_collided = 0
        self._ep_count = 0
        self._episode_collision_flags = {}
        self._episode_step_counts = {}
        self._episode_cumulative = {}
        self._step_detail_file = None
        self._step_detail_writer = None

    def _on_training_start(self):
        """Mở file metrics và ghi header khi bắt đầu train."""
        if self.log_path is not None:
            from pathlib import Path

            path = Path(self.log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = path.open("a", encoding="utf-8")
            if path.stat().st_size == 0:
                self._log_file.write(
                    "timesteps\treward_step_mean\treward_step_std\t"
                    "ep_return_mean\tep_return_std\tsuccess_rate_pct\t"
                    "episodes_with_collision_pct\tepisodes\n"
                )
                self._log_file.flush()

            detail_path = path.with_name(path.stem + "_reward_steps.tsv")
            self._step_detail_file = detail_path.open("a", encoding="utf-8")
            if detail_path.stat().st_size == 0:
                self._step_detail_file.write(
                    "timesteps\tenv\tepisode_step\tep_return_so_far\t"
                    "shaping\tstep_penalty\tcollision\tsuccess\ttimeout\t"
                    "reward_total\tdist\tdtheta_deg\tcollision_kinds\n"
                )
                self._step_detail_file.flush()

    def _on_step(self):
        """Thu thập reward và thông tin episode sau mỗi bước PPO."""
        rewards = np.asarray(self.locals.get("rewards", []), dtype=np.float64)
        if rewards.size:
            self._r_sum += float(rewards.sum())
            self._r_sq += float(np.square(rewards).sum())
            self._r_n += int(rewards.size)

        for i, info in enumerate(self.locals.get("infos", [])):
            episode_id = int(info.get("episode_index", i))
            count_key = (i, episode_id)
            episode_step = self._episode_step_counts.get(count_key, 0) + 1
            self._episode_step_counts[count_key] = episode_step
            cumulative = self._episode_cumulative.get(count_key, 0.0)
            reward = float(rewards[i]) if i < rewards.size else 0.0
            cumulative += reward
            self._episode_cumulative[count_key] = cumulative
            terms = info.get("reward_terms", {})
            shaping = float(terms.get("shaping", 0.0))
            step_penalty = float(terms.get("step", 0.0))
            collision = float(terms.get("collision", 0.0))
            success = float(terms.get("success", 0.0))
            timeout = float(terms.get("timeout", 0.0))
            kinds = ",".join(info.get("collision_kinds", []))

            print(
                "[reward]"
                f" step={self.num_timesteps:6d}"
                f" env={i}"
                f" ep={episode_id} ep_step={episode_step:3d}"
                f" | shaping={shaping:+8.3f}"
                f" step={step_penalty:+8.3f}"
                f" collision={collision:+8.3f}"
                f" success={success:+8.3f}"
                f" timeout={timeout:+8.3f}"
                f" | total={reward:+8.3f}"
                f" cum={cumulative:+9.3f}",
                flush=True,
            )

            if self._step_detail_file is not None:
                self._step_detail_file.write(
                    f"{self.num_timesteps}\t{i}\t{episode_step}\t{cumulative:.6f}\t"
                    f"{shaping:.6f}\t{step_penalty:.6f}\t{collision:.6f}\t"
                    f"{success:.6f}\t{timeout:.6f}\t{reward:.6f}\t"
                    f"{float(info.get('dist', 0.0)):.6f}\t"
                    f"{float(info.get('dtheta_deg', 0.0)):.6f}\t{kinds}\n"
                )
                self._step_detail_file.flush()

            event = info.get("decoy_event")
            if event == "spawn":
                print(
                    "[decoy] first success -> spawn decoys for next episode",
                    flush=True,
                )
            elif event == "respawn":
                print(
                    f"[decoy] layout {info.get('layout_index')} mastered:"
                    f" {info.get('completed_successes')} successes -> respawn decoys",
                    flush=True,
                )

            if info.get("is_collision"):
                self._episode_collision_flags[i] = True
            ep = info.get("episode")
            if ep is None:
                continue
            self._ep_returns.append(float(ep["r"]))
            self._ep_count += 1
            if info.get("is_success"):
                self._ep_success += 1
                print(
                    "[success]"
                    f" step={self.num_timesteps} env={i}"
                    f" episode={episode_id} episode_return={float(ep['r']):+.3f}"
                    f" success_bonus={success:+.3f}"
                    f" final_step_reward={reward:+.3f}"
                    f" | dist={float(info.get('dist', 0.0)):.2f}"
                    f" dtheta={float(info.get('dtheta_deg', 0.0)):.2f}deg",
                    flush=True,
                )
            if self._episode_collision_flags.pop(i, False):
                self._ep_collided += 1
            self._episode_step_counts.pop(count_key, None)
            self._episode_cumulative.pop(count_key, None)

        if self.num_timesteps >= self._next_log:
            self._report()
            while self._next_log <= self.num_timesteps:
                self._next_log += self.log_every
        return True

    def _report(self):
        """Tính, in và lưu thống kê của cửa sổ train hiện tại."""
        if self._r_n:
            step_mean = self._r_sum / self._r_n
            var = max(0.0, self._r_sq / self._r_n - step_mean ** 2)
            step_std = math.sqrt(var)
        else:
            step_mean = step_std = float("nan")

        if self._ep_returns:
            ep_mean = float(np.mean(self._ep_returns))
            ep_std = float(np.std(self._ep_returns))
            success = 100.0 * self._ep_success / self._ep_count
            collision = 100.0 * self._ep_collided / self._ep_count
        else:
            ep_mean = ep_std = success = collision = float("nan")

        print(
            f"[train] step={self.num_timesteps:>7d}"
            f" | reward/step mean={step_mean:+.3f} std={step_std:.3f}"
            f" | ep_return mean={ep_mean:+.1f} std={ep_std:.1f}"
            f" | success={success:.1f}%"
            f" | episodes_with_collision={collision:.1f}%"
            f" ({self._ep_success}/{self._ep_count} episodes)",
            flush=True,
        )

        if self._log_file is not None:
            self._log_file.write(
                f"{self.num_timesteps}\t{step_mean:.8g}\t{step_std:.8g}\t"
                f"{ep_mean:.8g}\t{ep_std:.8g}\t{success:.8g}\t"
                f"{collision:.8g}\t{self._ep_count}\n"
            )
            self._log_file.flush()

        if self.logger is not None:
            self.logger.record("custom/reward_step_mean", step_mean)
            self.logger.record("custom/reward_step_std", step_std)
            if self._ep_returns:
                self.logger.record("custom/ep_return_mean", ep_mean)
                self.logger.record("custom/ep_return_std", ep_std)
                self.logger.record("custom/success_rate", success / 100.0)
                self.logger.record("custom/episodes_with_collision", collision / 100.0)
            self.logger.dump(self.num_timesteps)

        self._r_sum = 0.0
        self._r_sq = 0.0
        self._r_n = 0
        self._ep_returns = []
        self._ep_success = 0
        self._ep_collided = 0
        self._ep_count = 0

    def _on_training_end(self):
        """Ghi nốt thống kê còn lại và đóng file khi train kết thúc."""
        if self._r_n or self._ep_returns:
            self._report()
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        if self._step_detail_file is not None:
            self._step_detail_file.close()
            self._step_detail_file = None


class TargetReturnCallback(BaseCallback):
    """Dừng train sau khi đạt target và chạy thêm `extra_episodes` episode."""

    def __init__(
        self,
        target_return,
        window=100,
        extra_episodes=100,
        verbose=1,
    ):
        """Cấu hình ngưỡng return, cửa sổ đo và số episode train thêm."""
        super().__init__(verbose)
        self.target_return = float(target_return)
        self.window = max(1, min(int(window), 100))  # ep_info_buffer maxlen = 100
        self.extra_episodes = max(0, int(extra_episodes))

        self.episodes_seen = 0
        self.hit_episode = None
        self.best_mean = float("-inf")

    def _on_step(self):
        """Dừng train sau khi đạt return mục tiêu và hoàn thành episode bổ sung."""
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.episodes_seen += 1

        buf = self.model.ep_info_buffer
        if buf is not None and len(buf) >= self.window:
            mean_return = float(np.mean([ep["r"] for ep in buf]))
            self.best_mean = max(self.best_mean, mean_return)
            if self.hit_episode is None and mean_return >= self.target_return:
                self.hit_episode = self.episodes_seen
                print(
                    f"[target] mean return {mean_return:.1f} >= {self.target_return:.1f}"
                    f" at episode {self.episodes_seen};"
                    f" running {self.extra_episodes} extra episodes...",
                    flush=True,
                )

        if (
            self.hit_episode is not None
            and self.episodes_seen >= self.hit_episode + self.extra_episodes
        ):
            print(
                f"[target] ran "
                f"{self.episodes_seen - self.hit_episode} extra episodes"
                f" (best mean return={self.best_mean:.1f}); stopping training.",
                flush=True,
            )
            return False
        return True
