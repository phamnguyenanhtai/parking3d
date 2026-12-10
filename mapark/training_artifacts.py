import subprocess
import sys
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback

from mapark.recorder import load_episodes


MILESTONE_EPISODES = (20, 100, 300, 500)
GIF_MILESTONE_EPISODES = (10, 100, 300, 630)
GIF_RUNS_PER_MILESTONE = 3
GIF_PAD_FRAME_COUNT = 400
GIF_MAX_EDGE = 560
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def pad_gif_frames(frames, target_frame_count):
    """Lặp khung hình cuối để GIF có đúng số frame mong muốn."""
    target_frame_count = int(target_frame_count)
    if target_frame_count < 0:
        raise ValueError("target_frame_count must not be negative")
    if target_frame_count == 0:
        return frames
    if not frames:
        raise ValueError("Cannot pad an empty GIF")
    if len(frames) > target_frame_count:
        raise ValueError(
            f"GIF already has {len(frames)} frames; cannot pad to {target_frame_count}"
        )

    from PIL import ImageDraw

    padded_frames = list(frames)
    while len(padded_frames) < target_frame_count:
        frame = padded_frames[-1].copy()
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, frame.height - 18, frame.width, frame.height), fill=(0, 0, 0))
        draw.text(
            (5, frame.height - 16),
            f"HOLD {len(padded_frames) + 1}/{target_frame_count}",
            fill=(255, 255, 255),
        )
        padded_frames.append(frame)
    return padded_frames


def _pygame_modules():
    """Khởi tạo Pygame ở chế độ headless và nạp PIL để xuất GIF."""
    import os

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    from PIL import Image

    pygame.init()
    return pygame, Image


def _frame(env, pygame, font, lines):
    """Vẽ một khung 2D kèm các dòng HUD dùng cho GIF so sánh."""
    from mapark.sensors import sense_all
    from render2d.app import draw_world

    width, height = int(env.world.width), int(env.world.height)
    surface = pygame.Surface((width, height))
    env.world.sensors = sense_all(env.world, env.car, max_range=env.sensor_range)
    draw_world(surface, env.world)
    y = 8
    for line in lines:
        text = font.render(line, True, (255, 255, 255))
        bg = pygame.Surface((text.get_width() + 12, text.get_height() + 6), pygame.SRCALPHA)
        bg.fill((0, 0, 0, 175))
        surface.blit(bg, (8, y))
        surface.blit(text, (14, y + 3))
        y += text.get_height() + 9
    return surface


def _to_image(surface, pygame, image_module):
    """Chuyển surface Pygame thành ảnh PIL và giới hạn kích thước cạnh."""
    image = image_module.frombytes(
        "RGB", surface.get_size(), pygame.image.tostring(surface, "RGB")
    )
    scale = min(1.0, GIF_MAX_EDGE / max(image.size))
    if scale < 1.0:
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image = image.resize(size, image_module.Resampling.LANCZOS)
    return image


def _save_gif(frames, path):
    """Lưu danh sách ảnh thành GIF động."""
    if not frames:
        raise ValueError("Cannot write an animated GIF without frames")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=70,
        loop=0,
        optimize=True,
        disposal=2,
    )


def render_reward_comparison(
    model_without_penalties,
    model_with_penalties,
    config_without_penalties,
    config_with_penalties,
    path,
    seed=123,
    capture_every=2,
    labels=None,
):
    """Tạo GIF so sánh hành vi của hai model với hai cấu hình reward."""
    from mapark.rl_env import ParkingEnv

    capture_every = max(1, int(capture_every))
    pygame, image_module = _pygame_modules()
    envs = [
        ParkingEnv(config_without_penalties),
        ParkingEnv(config_with_penalties),
    ]
    models = [model_without_penalties, model_with_penalties]
    labels = labels or ["NO STEP/MOTION PENALTY", "WITH STEP/MOTION PENALTY"]
    if len(labels) != 2:
        raise ValueError("Reward comparison requires exactly two panel labels")
    font = pygame.font.SysFont("consolas", 24)
    states = []
    for env in envs:
        obs, _ = env.reset(seed=seed)
        states.append(
            {
                "obs": obs,
                "done": False,
                "steps": 0,
                "collisions": 0,
                "reward": 0.0,
                "info": {},
            }
        )

    width = max(int(env.world.width) for env in envs)
    height = max(int(env.world.height) for env in envs)

    def comparison_frame():
        """Ghép hai môi trường thành một frame so sánh đặt cạnh nhau."""
        panels = []
        for label, env, state in zip(labels, envs, states):
            info = state["info"]
            lines = [
                label,
                f"Step: {state['steps']}  Collisions: {state['collisions']}",
                f"Reward: {state['reward']:.2f}",
            ]
            if info.get("is_success"):
                lines.append("PARKED")
            panel = _frame(env, pygame, font, lines)
            canvas = pygame.Surface((width, height))
            canvas.fill((245, 245, 245))
            canvas.blit(panel, (0, 0))
            panels.append(_to_image(canvas, pygame, image_module))
        combined = image_module.new("RGB", (panels[0].width + panels[1].width, max(p.height for p in panels)))
        combined.paste(panels[0], (0, 0))
        combined.paste(panels[1], (panels[0].width, 0))
        return combined

    frames = [comparison_frame()]
    for step in range(1, max(env.max_steps for env in envs) + 1):
        for env, model, state in zip(envs, models, states):
            if state["done"]:
                continue
            action, _ = model.predict(state["obs"], deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            state["obs"] = obs
            state["steps"] = step
            state["reward"] += float(reward)
            state["collisions"] += int(bool(info.get("is_collision")))
            state["info"] = info
            state["done"] = bool(terminated or truncated)
        if step % capture_every == 0 or all(state["done"] for state in states):
            frames.append(comparison_frame())
        if all(state["done"] for state in states):
            break

    _save_gif(frames, path)
    for env in envs:
        env.close()
    pygame.quit()


def export_3d_milestone_gifs(
    output_dir,
    episodes,
    map_config,
    map_path,
    map_name=None,
    seed=None,
    episodes_file=None,
    model_path=None,
    runs_per_episode=GIF_RUNS_PER_MILESTONE,
):
    """Xuất GIF 3D cho các episode mốc đã có dữ liệu ghi lại."""
    episodes = tuple(int(episode) for episode in episodes)
    runs_per_episode = int(runs_per_episode)
    if runs_per_episode < 1:
        raise ValueError("runs_per_episode must be at least 1")
    if any(episode < 1 for episode in episodes):
        raise ValueError("Episode numbers must be 1-based positive integers")
    output_dir = Path(output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    script = PROJECT_ROOT / "scripts" / "run_3d.py"

    if episodes_file is not None:
        recording_path = Path(episodes_file)
        if not recording_path.is_absolute():
            recording_path = PROJECT_ROOT / recording_path
        if not recording_path.exists():
            raise FileNotFoundError(f"Episode recording not found: {recording_path}")
    else:
        recordings_dir = output_dir / "episodes"
        candidates = sorted(recordings_dir.glob("episodes_*.jsonl"))
        if not candidates:
            raise FileNotFoundError(
                f"No recorded training episodes found in {recordings_dir}"
            )
        if len(candidates) != 1:
            raise ValueError(
                f"Found {len(candidates)} episode logs in {recordings_dir}; "
                "pass episodes_file to select the training run"
            )
        recording_path = candidates[0]

    recording_count = len(load_episodes(recording_path))
    reached_milestones = []
    for milestone in episodes:
        last_episode = milestone + runs_per_episode - 1
        if last_episode <= recording_count:
            reached_milestones.append(milestone)
        else:
            print(
                f"[gif] skipping episode {milestone} milestone: "
                f"recording has {recording_count} episodes; need {last_episode}",
                flush=True,
            )

    if model_path is not None:
        replay_model = Path(model_path)
        if not replay_model.is_absolute():
            replay_model = PROJECT_ROOT / replay_model
    else:
        training_dir = (
            recording_path.parent
            if recording_path.is_dir()
            else recording_path.parent.parent
        )
        replay_model = training_dir / "ppo_park_tiles.zip"

    gif_paths = []
    for episode in reached_milestones:
        for actual_episode in range(episode, episode + runs_per_episode):
            gif_path = output_dir / f"ep_{actual_episode:03d}.gif"
            command = [
                sys.executable,
                str(script),
                "--map-config",
                str(map_config),
                "--map",
                str(map_path),
                "--model",
                str(replay_model),
                "--env",
                "1",
                "--replay",
                str(recording_path),
                "--episode",
                str(actual_episode),
                "--gif-out",
                str(gif_path),
                "--gif-every",
                "2",
                "--gif-pad-frames",
                str(GIF_PAD_FRAME_COUNT),
                "--seed",
                str(123 if seed is None else seed),
            ]
            if map_name:
                command.extend(["--map-name", str(map_name)])
            subprocess.run(command, cwd=PROJECT_ROOT, check=True)
            gif_paths.append(gif_path)
    if not gif_paths:
        print(
            f"[gif] no requested episode has {runs_per_episode} recorded "
            "episode(s)",
            flush=True,
        )
    return gif_paths


class EpisodeMilestoneCallback(BaseCallback):
    """Lưu checkpoint PPO khi đạt các mốc episode định trước."""

    def __init__(self, output_dir, episode_limit=500, initial_episodes=0):
        """Khởi tạo bộ đếm episode và mốc checkpoint tiếp theo."""
        super().__init__()
        self.output_dir = Path(output_dir)
        self.episode_limit = max(0, int(episode_limit))
        self.completed_episodes = max(0, int(initial_episodes))
        self.milestone_index = sum(
            milestone <= self.completed_episodes for milestone in MILESTONE_EPISODES
        )
        self.saved_milestones = []

    def _on_step(self):
        """Cập nhật số episode và lưu model khi vừa chạm mốc."""
        dones = self.locals.get("dones", [])
        self.completed_episodes += sum(bool(done) for done in dones)

        while (
            self.milestone_index < len(MILESTONE_EPISODES)
            and self.completed_episodes >= MILESTONE_EPISODES[self.milestone_index]
        ):
            milestone = MILESTONE_EPISODES[self.milestone_index]
            model_path = self.output_dir / f"ppo_park_ep_{milestone:03d}"
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.model.save(str(model_path))
            self.saved_milestones.append(milestone)
            print(f"[milestone] episodes={milestone} model={model_path}.zip", flush=True)
            self.milestone_index += 1

        return not self.episode_limit or self.completed_episodes < self.episode_limit

    def _on_training_end(self):
        """Báo các mốc chưa đạt nếu quá trình train dừng sớm."""
        if self.episode_limit and self.completed_episodes < self.episode_limit:
            print(
                f"[milestone] training ended at {self.completed_episodes}/"
                f"{self.episode_limit} episodes; uncreated milestones were not reached",
                flush=True,
            )


class StopAfterSuccessStreakCallback(BaseCallback):
    """Dừng train khi policy đạt đủ episode thành công liên tiếp."""

    def __init__(self, streak_length, initial_episodes=0):
        """Thiết lập số episode thành công liên tiếp để dừng train."""
        super().__init__()
        self.streak_length = int(streak_length)
        if self.streak_length < 1:
            raise ValueError("streak_length must be at least 1")
        self.completed_episodes = max(0, int(initial_episodes))
        self.success_streak = 0

    def _on_step(self):
        """Theo dõi episode kết thúc và dừng khi đủ chuỗi thành công."""
        dones = self.locals.get("dones", [])
        infos = self.locals.get("infos", [])
        for done, info in zip(dones, infos):
            if not done:
                continue
            self.completed_episodes += 1
            if info.get("is_success"):
                self.success_streak += 1
            else:
                self.success_streak = 0

            if self.success_streak >= self.streak_length:
                print(
                    f"[success-streak] {self.streak_length} consecutive successes "
                    f"through episode {self.completed_episodes}; stopping training",
                    flush=True,
                )
                return False
        return True
