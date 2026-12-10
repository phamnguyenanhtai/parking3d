"""Ghi lại từng episode để phát lại CHÍNH XÁC, không cần chạy lại model.

Đặt file này vào thư mục `mapark/` (cạnh rl_env.py).

Mỗi episode là một dòng JSON trong `episodes_<uid>.jsonl`:
  layout, decoy_slots, target_slot, pose xuất phát,
  poses[(x, y, theta, v, steer)] sau từng bước (poses[0] là trước bước đầu),
  actions, rewards, result (success / collision / timeout / aborted),
  t_start / t_end = timestep toàn cục của lần train (các env chạy lockstep nên
  timestep toàn cục = số bước của một env * n_envs).

Phát lại từ file này luôn đúng 100% vì dùng lại dữ liệu đã ghi, không tính lại.
"""
import csv
import json
import os
import uuid
from pathlib import Path

import gymnasium as gym


def write_meta(path, meta):
    """Ghi file meta JSON (tham số, seed, phiên bản thư viện...)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=str)


class StepRewardLog:
    """Ghi và in bảng cộng/trừ reward cho từng bước mô phỏng."""

    FIELD_NAMES = ("shaping", "step", "collision", "success", "timeout")

    def __init__(self, out_dir, enabled=True):
        self.dir = Path(out_dir)
        self.enabled = bool(enabled)
        self.path = self.dir / "reward_steps.csv"
        self._file = None
        self._writer = None
        self._step = 0
        self._episode_steps = {}
        self._cumulative = {}

        if self.enabled:
            self.dir.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open("a", encoding="utf-8", newline="")
            self._writer = csv.writer(self._file)
            if self.path.stat().st_size == 0:
                self._writer.writerow([
                    "global_step", "env", "episode_step", "episode",
                    "shaping", "step_penalty", "collision", "success",
                    "timeout", "reward_total", "cumulative_reward",
                    "dist", "dtheta_deg", "collision_kinds",
                ])
                self._file.flush()
            print(
                "[reward-log] Bang cong/tru tung buoc:"
                f" {self.path}",
                flush=True,
            )

    def log(self, env_id, episode_id, reward, info):
        """In một dòng bảng và ghi dòng tương ứng vào CSV."""
        if not self.enabled:
            return

        self._step += 1
        episode_step = self._episode_steps.get((env_id, episode_id), 0) + 1
        self._episode_steps[(env_id, episode_id)] = episode_step
        terms = info.get("reward_terms", {})
        values = {
            name: float(terms.get(name, 0.0)) for name in self.FIELD_NAMES
        }
        total = float(reward)
        cumulative_key = (env_id, episode_id)
        self._cumulative[cumulative_key] = (
            self._cumulative.get(cumulative_key, 0.0) + total
        )
        cumulative_value = self._cumulative[cumulative_key]
        kinds = ",".join(info.get("collision_kinds", []))

        print(
            "[reward]"
            f" step={self._step:6d}"
            f" env={env_id}"
            f" ep={episode_id} ep_step={episode_step:3d}"
            f" | shaping={values['shaping']:+8.3f}"
            f" step={values['step']:+8.3f}"
            f" collision={values['collision']:+8.3f}"
            f" success={values['success']:+8.3f}"
            f" timeout={values['timeout']:+8.3f}"
            f" | total={total:+8.3f}"
            f" cum={cumulative_value:+9.3f}",
            flush=True,
        )
        self._writer.writerow([
            self._step,
            env_id,
            episode_step,
            episode_id,
            f"{values['shaping']:.6f}",
            f"{values['step']:.6f}",
            f"{values['collision']:.6f}",
            f"{values['success']:.6f}",
            f"{values['timeout']:.6f}",
            f"{total:.6f}",
            f"{cumulative_value:.6f}",
            f"{float(info.get('dist', 0.0)):.6f}",
            f"{float(info.get('dtheta_deg', 0.0)):.6f}",
            kinds,
        ])
        self._file.flush()

        if info.get("is_success"):
            print(
                "[success]"
                f" env={env_id} ep={episode_id}"
                f" ep_step={episode_step}"
                f" | success_bonus={values['success']:+.3f}"
                f" final_step_reward={total:+.3f}"
                f" episode_return={cumulative_value:+.3f}"
                f" | dist={float(info.get('dist', 0.0)):.2f}"
                f" dtheta={float(info.get('dtheta_deg', 0.0)):.2f}deg",
                flush=True,
            )
            self._episode_steps.pop((env_id, episode_id), None)
            self._cumulative.pop(cumulative_key, None)

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None


class EpisodeLog:
    """Bộ ghi dùng được cho cả env lúc train (qua RecordingWrapper) lẫn viewer."""

    def __init__(
        self,
        out_dir,
        tag=None,
        n_envs=1,
        record_every=1,
        episode_offset=0,
        timestep_offset=0,
    ):
        """Tạo bộ ghi JSONL với offset episode/timestep cho train tiếp nối."""
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.uid = tag or f"{os.getpid()}_{uuid.uuid4().hex[:4]}"
        self.path = self.dir / f"episodes_{self.uid}.jsonl"
        self.n_envs = max(1, int(n_envs))
        self.every = max(1, int(record_every))
        self.episode_offset = max(0, int(episode_offset))
        self.f = None
        self.ep = 0
        self.total_steps = max(0, int(timestep_offset))
        self.cur = None
        self.poses, self.actions, self.rewards = [], [], []
        self.reward_terms = []

    @staticmethod
    def _pose(u):
        """Lấy pose hiện tại của xe và làm tròn để ghi gọn vào JSONL."""
        c = u.car
        return [round(float(c.x), 2), round(float(c.y), 2), round(float(c.theta), 4),
                round(float(c.v), 3), round(float(c.steer), 4)]

    def begin(self, env, info, extra=None):
        """Gọi ngay sau env.reset()."""
        if self.cur is not None:          # episode trước chưa kết thúc (bị reset giữa chừng)
            self._flush("aborted")
        self.ep += 1
        episode_number = self.episode_offset + self.ep
        if (episode_number - 1) % self.every:
            self.cur = None
            return
        u = env.unwrapped
        w = u.world
        self.cur = {
            "type": "episode",
            "uid": self.uid,
            "episode": episode_number,
            "layout": getattr(u, "layout_index", None),
            "layout_successes": getattr(u, "layout_successes", None),
            "decoy_slots": [int(i) for i in (getattr(w, "decoy_slots", None) or [])],
            "target_slot": int(info.get("target_slot", getattr(u, "target_index", 0))),
            "t_start": self.total_steps * self.n_envs,
        }
        if extra:
            self.cur.update(extra)
        self.poses = [self._pose(u)]
        self.actions, self.rewards, self.reward_terms = [], [], []

    def step(self, env, action, reward, terminated, truncated, info):
        """Gọi ngay sau env.step(). Trả về bản ghi nếu episode vừa kết thúc."""
        self.total_steps += 1
        if self.cur is None:
            return None
        self.poses.append(self._pose(env.unwrapped))
        self.actions.append(int(action))
        self.rewards.append(round(float(reward), 3))
        self.reward_terms.append({
            key: round(float(value), 6)
            for key, value in info.get("reward_terms", {}).items()
        })
        if terminated or truncated:
            if info.get("is_success"):
                result = "success"
            elif info.get("is_collision"):
                result = "collision"
            else:
                result = "timeout"
            self.cur["collision_kinds"] = list(info.get("collision_kinds", []))
            return self._flush(result)
        return None

    def _flush(self, result):
        """Hoàn tất episode hiện tại và append bản ghi JSONL ra đĩa."""
        rec = self.cur
        rec.update(
            result=result,
            length=len(self.actions),
            ret=round(sum(self.rewards), 3),
            t_end=self.total_steps * self.n_envs,
            poses=self.poses,
            actions=self.actions,
            rewards=self.rewards,
            reward_terms=self.reward_terms,
        )
        if self.f is None:
            self.f = open(self.path, "a", encoding="utf-8")
        self.f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self.f.flush()
        self.cur = None
        return rec

    def close(self):
        """Đánh dấu episode dở dang và đóng file ghi nếu đang mở."""
        if self.cur is not None:
            self._flush("aborted")
        if self.f is not None:
            self.f.close()
            self.f = None


class RecordingWrapper(gym.Wrapper):
    """Dùng với make_vec_env(..., wrapper_class=RecordingWrapper, wrapper_kwargs={...})."""

    def __init__(
        self,
        env,
        out_dir,
        n_envs=1,
        record_every=1,
        episode_offset=0,
        timestep_offset=0,
    ):
        """Bọc Gymnasium env để tự ghi episode khi reset/step/close."""
        super().__init__(env)
        self.log = EpisodeLog(
            out_dir,
            n_envs=n_envs,
            record_every=record_every,
            episode_offset=episode_offset,
            timestep_offset=timestep_offset,
        )

    def reset(self, **kwargs):
        """Reset môi trường và bắt đầu bản ghi cho episode mới."""
        obs, info = self.env.reset(**kwargs)
        self.log.begin(self.env, info)
        return obs, info

    def step(self, action):
        """Chuyển action tới env rồi ghi trạng thái/reward của bước đó."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.log.step(self.env, action, reward, terminated, truncated, info)
        return obs, reward, terminated, truncated, info

    def close(self):
        """Đóng bản ghi episode trước khi đóng môi trường gốc."""
        self.log.close()
        return super().close()


def load_episodes(path):
    """Đọc một file hoặc cả thư mục chứa episodes_*.jsonl, sắp theo timestep lúc train."""
    p = Path(path)
    files = [p] if p.is_file() else sorted(p.rglob("episodes_*.jsonl"))
    eps = []
    for fp in files:
        with open(fp, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:   # dòng cuối bị cắt do dừng đột ngột
                    continue
                if r.get("type") == "episode" and len(r.get("poses", [])) > 1:
                    eps.append(r)
    eps.sort(key=lambda r: (r.get("t_end", 0), str(r.get("uid", ""))))
    return eps