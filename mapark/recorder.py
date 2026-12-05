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

    @staticmethod
    def _pose(u):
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
        self.actions, self.rewards = [], []

    def step(self, env, action, reward, terminated, truncated, info):
        """Gọi ngay sau env.step(). Trả về bản ghi nếu episode vừa kết thúc."""
        self.total_steps += 1
        if self.cur is None:
            return None
        self.poses.append(self._pose(env.unwrapped))
        self.actions.append(int(action))
        self.rewards.append(round(float(reward), 3))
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
        rec = self.cur
        rec.update(
            result=result,
            length=len(self.actions),
            ret=round(sum(self.rewards), 3),
            t_end=self.total_steps * self.n_envs,
            poses=self.poses,
            actions=self.actions,
            rewards=self.rewards,
        )
        if self.f is None:
            self.f = open(self.path, "a", encoding="utf-8")
        self.f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self.f.flush()
        self.cur = None
        return rec

    def close(self):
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
        super().__init__(env)
        self.log = EpisodeLog(
            out_dir,
            n_envs=n_envs,
            record_every=record_every,
            episode_offset=episode_offset,
            timestep_offset=timestep_offset,
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.log.begin(self.env, info)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.log.step(self.env, action, reward, terminated, truncated, info)
        return obs, reward, terminated, truncated, info

    def close(self):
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