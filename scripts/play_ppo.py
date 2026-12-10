import argparse
import sys
from pathlib import Path

import pygame

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stable_baselines3 import PPO

from mapark.rl_env import ParkingEnv
from mapark.sensors import sense_all
from mapark.tile_map import build_runtime_config
from render2d.app import draw_world

# Keep the same action timing as the 3D renderer:
# two frames correspond to one environment step at x1.
SPEED_STEPS = [1, 2, 4, 8, 16]
FRAMES_PER_STEP = 2
FPS = 60
HOLD_FRAMES = 60


def main():
    """Tải model PPO và chạy mô phỏng Pygame để đánh giá policy."""
    parser = argparse.ArgumentParser(description="Run a trained PPO agent")
    parser.add_argument(
        "--map-config",
        default="configs/maps.json",
        help="Tile/object/agent config JSON",
    )
    parser.add_argument(
        "--map",
        default="configs/maps.json",
        help="Map JSON (21x21 tiles/objects)",
    )
    parser.add_argument("--map-name", default=None, help="Map name in JSON")
    parser.add_argument(
        "--model",
        default=None,
        help="Path to model .zip (default: same model as 3D)",
    )
    parser.add_argument(
        "--speed",
        type=int,
        default=1,
        choices=SPEED_STEPS,
        help="Steps per frame at startup",
    )
    parser.add_argument("--seed", type=int, default=0,
                        help="Environment seed for repeatable reset sequences")
    action_mode = parser.add_mutually_exclusive_group()
    action_mode.add_argument(
        "--stochastic",
        dest="deterministic",
        action="store_false",
        help="Sample actions from the policy distribution",
    )
    action_mode.add_argument(
        "--deterministic",
        dest="deterministic",
        action="store_true",
        help="Always choose the most likely action",
    )
    parser.set_defaults(deterministic=False)
    args = parser.parse_args()

    cfg = build_runtime_config(args.map_config, args.map, args.map_name)
    tr = cfg["training"]
    model_path = Path(
        args.model
        or "models/run_collision_recovery_live/ppo_park_tiles.zip"
    )
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    if not model_path.exists() and model_path.suffix != ".zip":
        model_path = model_path.with_suffix(".zip")
    if not model_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy model PPO: {model_path}\n"
            "Chạy thêm --model models/<ten-model>.zip"
        )

    env = ParkingEnv(cfg)
    model = PPO.load(str(model_path), device="cpu")
    model_obs_dim = int(model.observation_space.shape[0])
    env_obs_dim = int(env.observation_space.shape[0])
    if model_obs_dim != env_obs_dim:
        raise ValueError(
            f"Model {model_path} expects {model_obs_dim} observations, "
            f"but this environment produces {env_obs_dim}. "
            "Choose a model trained with the same 15-observation/11-action environment."
        )
    model_action_dim = int(model.action_space.n)
    env_action_dim = int(env.action_space.n)
    if model_action_dim != env_action_dim:
        raise ValueError(
            f"Model {model_path} has {model_action_dim} actions, "
            f"but this environment has {env_action_dim} actions."
        )

    pygame.init()
    screen = pygame.display.set_mode(
        (int(env.world.width), int(env.world.height))
    )
    pygame.display.set_caption(
        f"ParkSim2D — PPO ({model_path.name})"
        "  [SPACE] pause  [↑/↓] speed  [N] no-render  [R] reset"
        "  [ESC] quit"
    )
    font = pygame.font.SysFont("consolas", 16)
    clock = pygame.time.Clock()

    try:
        obs, info = env.reset(seed=args.seed)
    except TypeError:
        obs, info = env.reset()
    total_reward = 0.0
    last_reward_terms = {}
    status = "Running"
    last_result = ""

    speed_idx = SPEED_STEPS.index(args.speed)
    paused = False
    render_world = True
    episodes_done = 0
    successes = 0
    acc = 0.0
    hold = 0

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    try:
                        obs, info = env.reset(seed=args.seed)
                    except TypeError:
                        obs, info = env.reset()
                    total_reward = 0.0
                    last_reward_terms = {}
                    status = "Reset"
                    last_result = ""
                    acc = 0.0
                    hold = 0
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key in (pygame.K_UP, pygame.K_RIGHT, pygame.K_EQUALS, pygame.K_PLUS):
                    speed_idx = min(speed_idx + 1, len(SPEED_STEPS) - 1)
                elif event.key in (pygame.K_DOWN, pygame.K_LEFT, pygame.K_MINUS):
                    speed_idx = max(speed_idx - 1, 0)
                elif event.key == pygame.K_n:
                    render_world = not render_world

        if not paused and hold == 0:
            acc += SPEED_STEPS[speed_idx] / FRAMES_PER_STEP

        if hold > 0:
            if not paused:
                hold -= 1
                if hold == 0:
                    try:
                        obs, info = env.reset(seed=args.seed + episodes_done)
                    except TypeError:
                        obs, info = env.reset()
                    total_reward = 0.0
                    last_reward_terms = {}
                    status = "Running"
                    acc = 0.0
        else:
            while acc >= 1.0:
                acc -= 1.0
                action, _ = model.predict(obs, deterministic=args.deterministic)
                obs, reward, terminated, truncated, info = env.step(int(action))
                total_reward += reward
                last_reward_terms = info.get("reward_terms", {})
                if terminated or truncated:
                    episodes_done += 1
                    if info.get("is_success"):
                        successes += 1
                        status = "PARKED"
                    elif info.get("is_collision"):
                        status = "COLLIDED"
                    else:
                        status = "Timeout"
                    last_result = f"return={total_reward:.1f}"
                    acc = 0.0
                    hold = HOLD_FRAMES
                    break

        clock.tick(FPS)

        if not render_world:
            continue

        env.world.sensors = sense_all(
            env.world, env.car, max_range=env.sensor_range
        )
        draw_world(screen, env.world)

        hud1 = font.render(
            f"reward={total_reward:.2f}  slot={info.get('target_slot')}"
            f"  ep={info.get('episode_index')}  layout={info.get('layout_index')}"
            f"  layout_succ={info.get('layout_successes')}"
            f"  total_succ={info.get('total_successes')}",
            True,
            (30, 30, 30),
        )
        screen.blit(hud1, (10, 10))
        hud2 = font.render(f"{status}  {last_result}", True, (30, 30, 30))
        screen.blit(hud2, (10, 30))
        hud_terms = font.render(
            "step reward: "
            + "  ".join(
                f"{name}={value:+.2f}"
                for name, value in last_reward_terms.items()
            ),
            True,
            (30, 30, 30),
        )
        screen.blit(hud_terms, (10, 50))
        hud3 = font.render(
            f"x{SPEED_STEPS[speed_idx]} steps/frame"
            f"  episodes={episodes_done}  parked={successes}"
            f"  {'DET' if args.deterministic else 'STOCH'}"
            f"  seed={args.seed}"
            f"  {'PAUSED' if paused else ''}"
            f"  {'(no render)' if not render_world else ''}",
            True,
            (0, 90, 190),
        )
        screen.blit(hud3, (10, 70))
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
