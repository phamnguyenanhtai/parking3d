import argparse
import math
import os
import sys
import tempfile
from pathlib import Path

import __main__
from stable_baselines3 import PPO
from ursina import *
import random as pyrandom
import numpy as np
import re as pyre
import atexit
import time as pytime

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mapark.recorder import EpisodeLog, StepRewardLog, load_episodes, write_meta
from mapark.live_training import LivePPOTrainer
from mapark.rl_env import ParkingEnv
from mapark.sensors import sense_all
from mapark.tile_map import build_runtime_config
from mapark.training_artifacts import pad_gif_frames

SPEED_STEPS = [1, 2, 4, 8, 16]
FRAMES_PER_STEP = 2   # x1 = 1 bước env cho mỗi 2 frame render (nội suy ở giữa)
HOLD_FRAMES = 60      # giữ khung hình cuối episode (đỗ xong / va chạm) rồi mới reset

WALL_CHARS = ("G", "H", "#")
WALL_HEIGHT = 0.25    # chiều cao tile tường theo tỉ lệ so với ts


def rgb255(r, g, b, a=1.0):
    """Màu theo thang 0-255 (Ursina bản mới dùng thang 0-1)."""
    return Color(r / 255, g / 255, b / 255, a)


def hex_to_ursina(c, default=color.gray):
    """Chấp nhận '#RRGGBB', '#RGB', tên màu ('gray') hoặc list/tuple [r,g,b]."""
    try:
        if c is None:
            return default
        if isinstance(c, (list, tuple)) and len(c) >= 3:
            vals = [float(v) for v in c[:3]]
            if max(vals) > 1:
                vals = [v / 255.0 for v in vals]
            return Color(vals[0], vals[1], vals[2], 1)
        if isinstance(c, str):
            s = c.strip().lstrip("#")
            if len(s) == 3:
                s = "".join(ch * 2 for ch in s)
            if len(s) >= 6:
                return Color(
                    int(s[0:2], 16) / 255.0,
                    int(s[2:4], 16) / 255.0,
                    int(s[4:6], 16) / 255.0,
                    1,
                )
            named = getattr(color, c.strip().lower(), None)
            if named is not None:
                return named
    except (ValueError, TypeError):
        pass
    return default


def to_3d_pos(x2d, y2d, y_height=0.0):
    """Đổi tọa độ mặt phẳng 2D sang trục X/Z của Ursina."""
    return Vec3(x2d, y_height, -y2d)


def lerp_angle(a, b, t):
    """Nội suy góc theo cung ngắn nhất để xe quay mượt khi render."""
    d = (b - a + math.pi) % (2 * math.pi) - math.pi
    return a + d * t


def _print_ascii_table(title, headers, rows):
    widths = [max([len(str(header)), *(len(str(row[i])) for row in rows)]) for i, header in enumerate(headers)]
    border = "+-" + "-+-".join("-" * width for width in widths) + "-+"

    def print_header():
        print(border, flush=True)
        print("| " + " | ".join(str(value).ljust(widths[i]) for i, value in enumerate(headers)) + " |", flush=True)
        print(border, flush=True)

    print(f"\n{title}", flush=True)
    print_header()
    for row_index, row in enumerate(rows, start=1):
        if row_index > 1 and (row_index - 1) % 20 == 0:
            print(f"--- {title}: rows {row_index}-{min(row_index + 19, len(rows))} ---", flush=True)
            print_header()
        print("| " + " | ".join(str(value).ljust(widths[i]) for i, value in enumerate(row)) + " |", flush=True)
    print(border, flush=True)


def print_episode_step_table(episode_number, rows, sensor_names, slots):
    """Print grouped, labeled PPO data tables for one complete episode."""
    print(f"\n========== EPISODE {episode_number}: PPO STEP DATA ({len(rows)} steps) ==========", flush=True)
    _print_ascii_table(
        "A) XE VA O DO (toa do pixel)",
        ("Step", "Xe X", "Xe Y", "Xe goc deg", "ID o dich", "Dich X", "Dich Y", "Khoang cach"),
        [(r["step"], f"{r['car_x']:.2f}", f"{r['car_y']:.2f}", f"{r['car_theta_deg']:.1f}",
          r["target_id"], f"{r['target_x']:.2f}", f"{r['target_y']:.2f}", f"{r['target_dist']:.2f}") for r in rows],
    )
    sensor_labels = {
        "F": "F tien", "FR": "FR cheo phai", "R": "R phai", "BR": "BR lui-phai",
        "B": "B lui", "BL": "BL lui-trai", "L": "L trai", "FL": "FL cheo-trai",
    }
    _print_ascii_table(
        "B) CAM BIEN (khoang cach toi vat can, pixel)",
        ("Step", *(f"{name}: {sensor_labels.get(name, name)}" for name in sensor_names)),
        [(r["step"], *(f"{r['sensors'][name]:.2f}" for name in sensor_names)) for r in rows],
    )
    _print_ascii_table(
        "C) ACTION VA DIEM PPO (diem moi step)",
        ("Step", "Action ID", "Action (ga, lai)", "Tong reward", "Shaping", "Phat buoc",
         "Phat va cham", "Thuong do", "Phat timeout"),
        [(r["step"], r["action_id"], r["action_name"],
          *(f"{r['reward_terms'].get(key, 0.0):+.3f}" for key in
            ("total", "shaping", "step", "collision", "success", "timeout"))) for r in rows],
    )
    _print_ascii_table(
        "D) TOA DO CAC O DO (pixel)",
        ("ID o", "X", "Y", "Goc deg", "Dai", "Rong"),
        [(i, f"{s.cx:.2f}", f"{s.cy:.2f}", f"{math.degrees(s.theta):.1f}",
          f"{max(s.w, s.h):.2f}", f"{min(s.w, s.h):.2f}") for i, s in enumerate(slots)],
    )
    print(f"========== END EPISODE {episode_number} ==========", flush=True)


def apply_runtime_overrides(cfg, args):
    """Áp dụng các tùy chọn CLI ghi đè cấu hình môi trường lúc chạy viewer."""
    tr = cfg["training"]
    if args.collision_mode is not None:
        tr["collision_mode"] = args.collision_mode
    if args.random_target:
        tr.pop("fixed_layout", None)
        tr["random_target_slot"] = True
    if args.target_switch is not None:
        tr["target_successes_before_switch"] = int(args.target_switch)
        tr["random_target_slot"] = True
    if args.start_switch is not None:
        tr["start_position_successes_before_switch"] = int(args.start_switch)
    return cfg


def main():
    """Khởi chạy viewer Ursina, PPO inference/live training hoặc replay episode."""
    parser = argparse.ArgumentParser(description="Run PPO agent in 3D with Ursina")
    parser.add_argument("--map-config", default="configs/parking_map_config.json")
    parser.add_argument("--map", default="configs/maps.json")
    parser.add_argument("--map-name", default=None,
                        help="Nên truyền đúng map lúc train, ví dụ VuongGoc")
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--train-live",
        action="store_true",
        help="Train a fresh PPO model while visualizing its changing policy",
    )
    parser.add_argument(
        "--print-ppo-table",
        action="store_true",
        help="Print per-step PPO tables after each episode (also enabled by --train-live)",
    )
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--model-out", default=None,
                        help="Output path used by --train-live")
    parser.add_argument("--ckpt-every", type=int, default=10_000)
    parser.add_argument(
        "--collision-mode",
        choices=("recovery", "normal"),
        default=None,
        help="recovery rolls back after collision; normal keeps the contact pose",
    )
    parser.add_argument(
        "--random-target",
        action="store_true",
        help="Tắt fixed_layout và bật random ô đích khi chạy viewer",
    )
    parser.add_argument(
        "--target-switch",
        type=int,
        default=None,
        help="Đổi ô đích ngẫu nhiên sau mỗi N lần đỗ thành công",
    )
    parser.add_argument(
        "--start-switch",
        type=int,
        default=None,
        help="Đổi vị trí xuất phát sau mỗi N lần đỗ thành công",
    )
    parser.add_argument("--gif-out", default=None,
                        help="Render one 3D episode and save it as an animated GIF")
    parser.add_argument("--gif-every", type=int, default=4,
                        help="Capture one 3D GIF frame every N environment steps")
    parser.add_argument(
        "--gif-pad-frames",
        type=int,
        default=0,
        help="Pad the GIF to exactly N frames by holding the final scene",
    )
    parser.add_argument("--shadows", action="store_true", help="Bật đổ bóng (nặng hơn)")
    action_mode = parser.add_mutually_exclusive_group()
    action_mode.add_argument(
        "--stochastic",
        dest="deterministic",
        action="store_false",
        help="Sample actions from the policy distribution (default)",
    )
    action_mode.add_argument(
        "--deterministic",
        dest="deterministic",
        action="store_true",
        help="Always choose the most likely action",
    )
    parser.set_defaults(deterministic=False)
    parser.add_argument("--window-title", default="ParkSim3D — PPO Visualization")
    parser.add_argument("--window-size", default=None, metavar="WIDTHxHEIGHT")
    parser.add_argument("--window-position", default=None, metavar="X,Y")
    parser.add_argument("--env", type=int, default=None,
                        help="Chọn sẵn env 1..N (bỏ qua menu chọn env)")
    parser.add_argument("--ckpt", default=None,
                        help="Đường dẫn một checkpoint cụ thể để mở đầu (mặc định: model final)")
    parser.add_argument("--layout", type=int, default=None,
                        help="Nhảy tới layout số N ngay khi vào (tái lập được nếu decoy_seed != 0)")
    parser.add_argument("--lock-layout", action="store_true",
                        help="Giữ nguyên layout, không đổi sau 20 lần đỗ thành công")
    parser.add_argument("--replay", default=None,
                        help="Phát lại episode đã ghi: một file episodes_*.jsonl hoặc cả thư mục (vd models/run2/episodes)")
    parser.add_argument("--episode", type=int, default=None, help="(replay) bắt đầu từ episode số N (1-based)")
    parser.add_argument("--at-step", type=int, default=None,
                        help="(replay) bắt đầu từ episode đầu tiên kết thúc sau timestep này của lần train")
    parser.add_argument("--replay-filter", default="all", choices=["all", "success", "collision", "timeout"],
                        help="(replay) chỉ phát các episode có kết quả này")
    parser.add_argument("--record-dir", default="recordings", help="Thư mục ghi lại các lần xem trực tiếp")
    parser.add_argument("--no-record", action="store_true", help="Không ghi lại lần xem trực tiếp")
    parser.add_argument("--seed", type=int, default=0,
                        help="Seed gốc; env k dùng seed gốc + k nên chạy lại sẽ ra cùng chuỗi episode")
    args = parser.parse_args()
    if args.gif_pad_frames < 0:
        parser.error("--gif-pad-frames must not be negative")
    if args.target_switch is not None and args.target_switch < 1:
        parser.error("--target-switch must be at least 1")
    if args.start_switch is not None and args.start_switch < 1:
        parser.error("--start-switch must be at least 1")

    def parse_window_pair(value, separator, option):
        """Đọc cặp số từ tham số cửa sổ hoặc báo lỗi CLI nếu sai định dạng."""
        if value is None:
            return None
        try:
            pair = tuple(int(part) for part in value.split(separator))
        except ValueError:
            parser.error(f"{option} must contain two integers separated by '{separator}'")
        if len(pair) != 2:
            parser.error(f"{option} must contain two integers separated by '{separator}'")
        return pair

    window_size = parse_window_pair(args.window_size, "x", "--window-size")
    window_position = parse_window_pair(args.window_position, ",", "--window-position")
    if window_size is not None and min(window_size) <= 0:
        parser.error("--window-size values must be positive")

    if args.train_live and (args.model or args.ckpt or args.replay or args.gif_out):
        parser.error("--train-live cannot be combined with --model, --ckpt, --replay, or --gif-out")
    if args.train_live:
        args.env = args.env or 1
        args.no_record = True

    if args.gif_out:
        args.no_record = True
        args.env = args.env or 1
        gif_path = Path(args.gif_out)
        if not gif_path.is_absolute():
            gif_path = ROOT / gif_path
        args.gif_out = str(gif_path)

    # Resolve đường dẫn mặc định theo ROOT (không phụ thuộc cwd)
    for a in ("map_config", "map"):
        p = Path(getattr(args, a))
        if not p.is_absolute():
            setattr(args, a, str(ROOT / p))

    cfg = build_runtime_config(args.map_config, args.map, args.map_name)
    apply_runtime_overrides(cfg, args)
    tr = cfg["training"]
    default_model_out = "models/run_collision_recovery_live/ppo_park_tiles"
    model_path = Path(
        args.model_out if args.train_live and args.model_out
        else default_model_out if args.train_live
        else args.model or tr.get("model_out", "models/ppo_park_tiles")
    )
    if not model_path.is_absolute():
        model_path = ROOT / model_path

    env = ParkingEnv(cfg)
    live_trainer = None
    if args.train_live:
        live_trainer = LivePPOTrainer(
            cfg,
            model_path,
            total_timesteps=args.timesteps,
            seed=args.seed,
            log_every=int(tr.get("log_every_steps", 10_000)),
            checkpoint_every=args.ckpt_every,
        )
        model = live_trainer.viewer
        n_envs = 1
    else:
        model = PPO.load(str(model_path), device="cpu")
        n_envs = max(1, min(9, int(getattr(model, "n_envs", 4) or 4)))

    # --- Danh sách checkpoint trong cùng thư mục với model ---
    def step_of(p):
        """Lấy số timestep từ tên file checkpoint để sắp xếp model."""
        m = pyre.search(r"_(\d+)_steps\.zip$", p.name)
        return int(m.group(1)) if m else 0

    if args.train_live:
        ckpts = [(f"LIVE (0/{args.timesteps:,} steps)", model_path)]
        ckpt_idx0 = 0
    else:
        ckpts = [
            (f"{step_of(p):,} steps", p)
            for p in sorted(model_path.parent.glob("*_steps.zip"), key=step_of)
        ]
        final_zip = model_path if model_path.suffix == ".zip" else Path(str(model_path) + ".zip")
        matching_model = [i for i, (_, checkpoint) in enumerate(ckpts)
                          if checkpoint.resolve() == final_zip.resolve()]
        if matching_model:
            ckpt_idx0 = matching_model[0]
        else:
            ckpts.append((f"FINAL ({int(model.num_timesteps):,} steps)", final_zip))
            ckpt_idx0 = len(ckpts) - 1
        if args.ckpt:
            cp = Path(args.ckpt)
            cp = cp if cp.is_absolute() else ROOT / cp
            found = [i for i, (_, q) in enumerate(ckpts) if q.resolve() == cp.resolve()]
            if found:
                ckpt_idx0 = found[0]
            else:
                ckpts.append((cp.stem, cp))
                ckpt_idx0 = len(ckpts) - 1
    orig_success_target = max(1, int(tr.get("decoy_success_target", 20)))

    def rp(x):
        """Giải quyết đường dẫn replay tương đối theo gốc project."""
        q = Path(x)
        return q if q.is_absolute() else ROOT / q

    # --- Chế độ phát lại: nạp episode đã ghi ---
    replay_eps = None
    if args.replay:
        replay_eps = load_episodes(rp(args.replay))
        if args.replay_filter != "all":
            replay_eps = [e for e in replay_eps if e.get("result") == args.replay_filter]
        if not replay_eps:
            sys.exit(f"[lỗi] Không có episode nào để phát lại trong {args.replay} "
                     f"(filter={args.replay_filter})")
        print(f"[replay] loaded {len(replay_eps)} episodes from {args.replay}")

    # --- Ghi lại lần xem trực tiếp để sau này phát lại đúng 100% ---
    recorder = None
    if replay_eps is None and not args.no_record:
        run_dir = rp(args.record_dir) / ("play_" + pytime.strftime("%Y%m%d_%H%M%S"))
        recorder = EpisodeLog(run_dir, tag="viewer")
        import gymnasium, platform, stable_baselines3, torch
        write_meta(run_dir / "meta.json", {
            "argv": sys.argv,
            "args": vars(args),
            "model_path": str(model_path),
            "checkpoints": [(lbl, str(q)) for lbl, q in ckpts],
            "training": tr,
            "ppo": cfg.get("ppo"),
            "versions": {
                "python": platform.python_version(),
                "stable_baselines3": stable_baselines3.__version__,
                "torch": torch.__version__,
                "gymnasium": gymnasium.__version__,
                "numpy": np.__version__,
            },
        })
        print(f"[record] ghi vào {run_dir}")

    reward_log_dir = (
        run_dir
        if replay_eps is None and not args.no_record
        else rp(args.record_dir) / ("reward_" + pytime.strftime("%Y%m%d_%H%M%S"))
    )
    reward_log = StepRewardLog(reward_log_dir, enabled=replay_eps is None)
    atexit.register(reward_log.close)

    # --- Kiểm tra env khớp với model đã train ---
    exp_shape = model.observation_space.shape
    got_shape = getattr(getattr(env, "observation_space", None), "shape", None)
    if got_shape is not None and tuple(exp_shape) != tuple(got_shape):
        sys.exit(
            f"[lỗi] Observation của env {tuple(got_shape)} khác model {tuple(exp_shape)}. "
            f"Hãy chạy đúng map lúc train (vd --map-name VuongGoc)."
        )
    exp_n = getattr(model.action_space, "n", None)
    got_n = getattr(getattr(env, "action_space", None), "n", None)
    if exp_n is not None and got_n is not None and exp_n != got_n:
        sys.exit(f"[lỗi] Số action của env ({got_n}) khác model ({exp_n}).")

    app = Ursina(title=args.window_title, borderless=False)
    if window_size is not None:
        window.size = window_size
    if window_position is not None:
        window.position = window_position
    window.color = rgb255(180, 210, 240)

    DirectionalLight(y=100, z=50, shadows=args.shadows)
    AmbientLight(color=rgb255(160, 160, 160, 0.5))

    ts = getattr(env.world, "cell_size", 40)
    car_h = ts * 0.45

    tiles_raw = getattr(env.world, "tiles_raw", None)
    objects_raw = getattr(env.world, "objects_raw", None)
    legend = getattr(env.world, "legend", None)
    tiled = bool(tiles_raw and legend)

    if tiled:
        tile_specs = legend.get("tiles", {})
        obj_specs = legend.get("objects", {})

        def tile_is_wall(ch):
            """Xác định ký hiệu tile nào cần dựng thành tường 3D."""
            spec = tile_specs.get(ch) or {}
            return bool(spec.get("solid", False)) or ch in WALL_CHARS

        # --- Tiles ---
        for r, row in enumerate(tiles_raw):
            for c, ch in enumerate(row):
                spec = tile_specs.get(ch)
                if not spec:
                    continue
                cx = (c + 0.5) * ts
                cy = (r + 0.5) * ts
                is_wall = tile_is_wall(ch)
                h = ts * WALL_HEIGHT if is_wall else 1.0
                Entity(
                    model="cube",
                    color=hex_to_ursina(spec.get("color")),
                    position=to_3d_pos(cx, cy, h / 2 - (1.0 if not is_wall else 0)),
                    scale=(ts * 0.99, h, ts * 0.99),
                )

        # --- Objects (bush, lamp...) ---
        o = getattr(env.world, "obj_size", ts * 0.6)
        for r, row in enumerate(objects_raw or []):
            for c, ch in enumerate(row):
                spec = obj_specs.get(ch)
                if not spec:
                    continue
                cx = (c + 0.5) * ts
                cy = (r + 0.5) * ts
                base = ts * WALL_HEIGHT if tile_is_wall(tiles_raw[r][c]) else 0
                Entity(
                    model="cube",
                    color=hex_to_ursina(spec.get("color"), color.dark_gray),
                    position=to_3d_pos(cx, cy, base + ts * 0.4),
                    scale=(o, ts * 0.8, o),
                )
    else:
        Entity(
            model="plane",
            scale=(env.world.width, 1, env.world.height),
            position=to_3d_pos(env.world.width / 2, env.world.height / 2, 0),
            color=color.light_gray,
        )

    # --- Parking slots ---
    slot_entities = []
    for slot in env.world.slots:
        s_ent = Entity(
            model="cube",
            position=to_3d_pos(slot.cx, slot.cy, 0.2),
            scale=(env.car.length * 1.15, 0.4, env.car.width * 1.25),
            rotation_y=math.degrees(slot.theta),
            color=color.azure,
        )
        slot_entities.append(s_ent)

    start_markers = []
    for start_position in env.start_positions:
        marker = Text(
            text=str(start_position["id"]),
            parent=scene,
            position=to_3d_pos(start_position["x"], start_position["y"], 2.0),
            origin=(0, 0),
            scale=max(2.0, ts * 0.06),
            color=rgb255(30, 30, 30),
            background=True,
        )
        marker.billboard = True
        start_markers.append((int(start_position["id"]), marker))

    # --- Car (đáy xe chạm mặt đất) ---
    car_col = hex_to_ursina(getattr(env.world, "car_color", None), rgb255(60, 130, 220))
    car_root = Entity()
    Entity(
        parent=car_root,
        model="cube",
        color=car_col,
        position=(0, car_h * 0.25, 0),
        scale=(env.car.length, car_h * 0.5, env.car.width),
    )
    Entity(
        parent=car_root,
        model="cube",
        color=color.white,
        position=(-env.car.length * 0.08, car_h * 0.7, 0),
        scale=(env.car.length * 0.55, car_h * 0.4, env.car.width * 0.85),
    )
    Entity(
        parent=car_root,
        model="cube",
        color=color.yellow,
        position=(env.car.length * 0.5, car_h * 0.3, 0),
        scale=(env.car.length * 0.05, car_h * 0.2, env.car.width * 0.8),
    )

    decoy_entities = []
    # Tia sensor dày hơn để nhìn thấy được từ camera xa
    beam_thick = max(2.0, ts * 0.05)
    sensor_beams = [
        Entity(model="cube", scale=(1, beam_thick, beam_thick), color=color.lime, enabled=False)
        for _ in range(len(ParkingEnv.SENSOR_ORDER))
    ]

    # --- Camera ---
    cam = EditorCamera()
    cam.move_speed = ts * 8  # mặc định 10 quá chậm với map rộng hàng nghìn đơn vị
    OVERVIEW_TARGET_Z = -env.world.width * 1.1

    def set_overview_cam():
        """Đặt camera nhìn toàn bộ bản đồ từ trên cao."""
        cam.position = Vec3(env.world.width / 2, 0, -env.world.height / 2)
        cam.rotation_x = 55
        cam.rotation_y = 0
        cam.target_z = -env.world.width * 2.8 if args.gif_out else OVERVIEW_TARGET_Z

    set_overview_cam()

    hud_text = Text(
        text="Loading...",
        position=(-0.85, 0.46),
        scale=1.4 if args.gif_out else 1.1,
        color=color.black,
        background=True,
    )

    state = {
        "obs": None,
        "info": {},
        "reward_terms": {},
        "episode_step_rows": [],
        "last_step_sensors": {},
        "replay_reward_terms": None,
        "replay_reward_estimated": False,
        "replay_step_reward": 0.0,
        "total_reward": 0.0,
        "status": "Running",
        "speed_idx": 0,
        "paused": False,
        "episodes": 0,
        "successes": 0,
        "collisions": 0,
        "parked": False,
        "follow_cam": False,
        "deterministic": not args.train_live and args.deterministic,
        "acc": 0.0,
        "hold": 0,          # >0: đang giữ khung hình cuối episode
        "prev_pose": None,
        "cur_pose": None,
        "training_step": 0,
        "training_status": "starting" if args.train_live else "",
        "training_ent_coef": float(tr.get("ent_coef", 0.01)),
    }
    gif_state = {
        "frames": [],
        "initial_pending": bool(args.gif_out),
        "initial_wait": True,
        "last_step": -1,
        "terminal": False,
        "finalize": False,
        "temp_path": None,
    }

    def capture_gif_frame():
        """Chụp framebuffer 3D và thêm frame đã thu nhỏ vào bộ đệm GIF."""
        from PIL import Image
        from panda3d.core import Filename, PNMImage

        screenshot = PNMImage()
        if not app.win.getScreenshot(screenshot):
            raise RuntimeError("Panda3D could not capture the 3D framebuffer")
        if not screenshot.write(Filename.fromOsSpecific(str(gif_state["temp_path"]))):
            raise RuntimeError("Panda3D could not write a temporary GIF frame")
        with Image.open(gif_state["temp_path"]) as image:
            frame = image.convert("RGB")
        max_edge = 640
        scale = min(1.0, max_edge / max(frame.size))
        if scale < 1.0:
            frame = frame.resize(
                (max(1, round(frame.width * scale)), max(1, round(frame.height * scale))),
                Image.Resampling.LANCZOS,
            )
        gif_state["frames"].append(frame)

    def save_gif():
        """Ghi các frame đã chụp thành GIF tại đường dẫn được yêu cầu."""
        from PIL import Image

        frames = pad_gif_frames(gif_state["frames"], args.gif_pad_frames)
        if not frames:
            raise RuntimeError("No 3D frames were captured for the GIF")
        output = Path(args.gif_out)
        output.parent.mkdir(parents=True, exist_ok=True)
        palette = frames[0].quantize(colors=256, method=Image.Quantize.FASTOCTREE)
        indexed_frames = [
            frame.quantize(palette=palette, dither=Image.Dither.NONE)
            for frame in frames
        ]
        indexed_frames[0].save(
            output,
            save_all=True,
            append_images=indexed_frames[1:],
            duration=80,
            loop=0,
            optimize=True,
            disposal=2,
        )
        print(f"[gif] saved 3D render: {output} ({len(indexed_frames)} frames)", flush=True)

    def snap_pose():
        """Đặt pose trước/sau trùng nhau, dùng sau reset để không nội suy xuyên map."""
        p = (env.car.x, env.car.y, env.car.theta)
        state["prev_pose"] = p
        state["cur_pose"] = p
        state["acc"] = 0.0

    def sync_decoys():
        """Vẽ xe decoy đúng như env dựng: một xe cỡ xe agent đặt tại mỗi slot trong decoy_slots."""
        for d in decoy_entities:
            destroy(d)
        decoy_entities.clear()
        for i in (getattr(env.world, "decoy_slots", None) or []):
            slot = env.world.slots[i]
            d_ent = Entity(
                model="cube",
                color=rgb255(130, 130, 140),
                position=to_3d_pos(slot.cx, slot.cy, car_h * 0.4),
                scale=(env.car.length, car_h * 0.8, env.car.width),
                rotation_y=math.degrees(slot.theta),
            )
            decoy_entities.append(d_ent)

    def do_reset(status="Running", seed=None):
        """Reset episode và đồng bộ pose, decoy, recorder với viewer."""
        try:
            state["obs"], state["info"] = env.reset(seed=seed)
        except TypeError:  # env.reset không nhận seed
            state["obs"], state["info"] = env.reset()
        state["total_reward"] = 0.0
        state["reward_terms"] = {}
        state["episode_step_rows"] = []
        state["collisions"] = 0
        state["parked"] = False
        state["status"] = status
        state["hold"] = 0
        sync_decoys()
        snap_pose()
        if recorder is not None:
            recorder.begin(env, state["info"], extra={
                "source": "viewer",
                "env_k": state["env_id"],
                "seed": args.seed + state["env_id"],
                "ckpt": state["model_label"],
                "deterministic": state["deterministic"],
            })

    state.update(env_id=0, menu=False, ckpt=ckpt_idx0, model_label=ckpts[ckpt_idx0][0],
                 lock_layout=args.lock_layout, rep=None)

    def apply_lock():
        """Giữ nguyên layout decoy khi tùy chọn khóa layout đang bật."""
        env.decoy_success_target = 10**9 if state["lock_layout"] else orig_success_target

    def jump_layout(n):
        """Chọn layout decoy theo chỉ số rồi reset môi trường."""
        n = max(1, int(n))
        if getattr(env, "fixed_layout", False):
            print("[view] fixed_layout=True nên không đổi layout được")
            return
        if not getattr(env, "decoy_seed", 0):
            print("[view] decoy_seed=0: layout bốc ngẫu nhiên, không trùng đúng layout N lúc train")
        env.layout_index = n - 1   # reset kế tiếp sẽ tăng lên n và sinh decoy theo layout n
        env.force_decoy_layout()
        do_reset(f"Layout {n}")

    def switch_env(k):
        """Tạo lại env số k (0-based) với seed riêng: mỗi env cho một chuỗi episode cố định."""
        nonlocal env
        seed = args.seed + k
        pyrandom.seed(seed)
        np.random.seed(seed)
        try:
            model.set_random_seed(seed)   # seed torch để chế độ Stoch cũng lặp lại được
        except Exception:
            pass
        try:
            env.close()
        except Exception:
            pass
        env = ParkingEnv(cfg)
        apply_lock()
        state["env_id"] = k
        state["episodes"] = 0
        state["successes"] = 0
        do_reset("Running", seed=seed)
        print(f"[view] env {k + 1}/{n_envs} seed={seed} obs={tuple(env.observation_space.shape)} "
              f"layout={env.layout_index} decoy_slots={getattr(env.world, 'decoy_slots', [])} "
              f"deterministic={state['deterministic']}")

    def load_ckpt(i):
        """Nạp checkpoint tương thích và reset env để so sánh cùng điều kiện."""
        nonlocal model
        if live_trainer is not None:
            return
        i %= len(ckpts)
        label, path = ckpts[i]
        try:
            m = PPO.load(str(path), device="cpu")
        except Exception as e:
            print(f"[view] không load được {path}: {e}")
            return
        if tuple(m.observation_space.shape) != tuple(env.observation_space.shape):
            print(f"[view] {path.name} không khớp env, bỏ qua")
            return
        model = m
        state["ckpt"] = i
        state["model_label"] = label
        # Tạo lại env cùng seed => checkpoint mới gặp đúng tình huống của checkpoint trước, dễ so sánh
        switch_env(state["env_id"])

    def set_world_layout(ids):
        """Dựng lại decoy của episode đã ghi (để vẽ và để sensor thấy đúng)."""
        ids = [int(i) for i in ids]
        try:
            from Unimportant.geometry import OBB
            obbs = []
            for i in ids:
                sl = env.world.slots[i]
                obbs.append(OBB(sl.cx, sl.cy, env.car.length, env.car.width, sl.theta))
            env.world.set_decoys(obbs)
        except Exception as e:
            print(f"[replay] không dựng được decoy cho sensor: {e}")
        env.world.decoy_slots = ids

    def rep_load(i):
        """Nạp trạng thái đầu episode được ghi để phát lại chính xác."""
        rep = state["rep"]
        rep["i"] = i % len(rep["eps"])
        rep["k"] = 0
        ep = rep["eps"][rep["i"]]
        set_world_layout(ep.get("decoy_slots") or [])
        env.target_index = int(ep.get("target_slot", 0))
        env.world.target_index = env.target_index
        env.car.commit(tuple(ep["poses"][0]))
        state["replay_start_position_id"] = None
        if env.start_positions:
            x, y = ep["poses"][0][:2]
            closest_start = min(
                env.start_positions,
                key=lambda start: math.hypot(start["x"] - x, start["y"] - y),
            )
            if math.hypot(closest_start["x"] - x, closest_start["y"] - y) <= ts * 0.5:
                state["replay_start_position_id"] = int(closest_start["id"])
        state["info"] = {"target_slot": env.target_index}
        state["total_reward"] = 0.0
        state["reward_terms"] = {}
        state["replay_reward_terms"] = None
        state["replay_reward_estimated"] = False
        state["replay_step_reward"] = 0.0
        state["parked"] = False
        state["status"] = "Replay"
        state["hold"] = 0
        sync_decoys()
        snap_pose()

    def replay_step_reward_terms(episode, reward_index):
        """Lấy breakdown đã lưu hoặc tính lại success bonus cho episode cũ."""
        recorded_terms = episode.get("reward_terms") or []
        if reward_index < len(recorded_terms) and recorded_terms[reward_index]:
            return recorded_terms[reward_index], False

        if (
            episode.get("result") != "success"
            or reward_index != len(episode.get("rewards", [])) - 1
        ):
            return None, False

        pose = episode["poses"][reward_index + 1]
        slot = env.world.slots[int(episode.get("target_slot", 0))]
        dist = math.hypot(slot.cx - float(pose[0]), slot.cy - float(pose[1]))
        if env.symmetric_heading:
            dtheta = abs(
                ((float(pose[2]) - slot.theta + math.pi / 2) % math.pi)
                - math.pi / 2
            )
        else:
            dtheta = abs(
                ((float(pose[2]) - slot.theta + math.pi) % (2 * math.pi))
                - math.pi
            )
        precision = 0.5 * (1.0 - dist / env.success_dist) + 0.5 * (
            1.0 - dtheta / env.success_theta
        )
        precision = max(0.0, min(1.0, precision))
        return {
            "shaping": 0.0,
            "step": 0.0,
            "collision": 0.0,
            "success": env.success_base + env.success_bonus * precision,
            "timeout": 0.0,
        }, True

    def replay_tick():
        """Tiến replay theo tốc độ hiện tại và áp dụng pose/reward đã ghi."""
        rep = state["rep"]
        ep = rep["eps"][rep["i"]]
        poses = ep["poses"]
        n = len(poses) - 1
        if state["hold"] > 0:
            if not state["paused"]:
                state["hold"] -= 1
                if state["hold"] == 0:
                    rep_load(rep["i"] + 1)
            return
        if not state["paused"]:
            state["acc"] += SPEED_STEPS[state["speed_idx"]] / FRAMES_PER_STEP
        m = 0
        while state["acc"] >= 1.0 and rep["k"] < n and m < 32:
            state["acc"] -= 1.0
            m += 1
            rep["k"] += 1
            reward_index = rep["k"] - 1
            step_reward = float(ep["rewards"][reward_index])
            state["total_reward"] += step_reward
            reward_terms, estimated = replay_step_reward_terms(ep, reward_index)
            state["replay_reward_terms"] = reward_terms
            state["replay_reward_estimated"] = estimated
            state["replay_step_reward"] = step_reward
            if reward_terms is None:
                print(
                    "[replay-reward]"
                    f" episode={ep.get('episode', rep['i'] + 1)}"
                    f" step={rep['k']} total={step_reward:+.3f}"
                    " | breakdown=not-recorded",
                    flush=True,
                )
            elif estimated:
                print(
                    "[replay-reward]"
                    f" episode={ep.get('episode', rep['i'] + 1)}"
                    f" step={rep['k']}"
                    f" | success~{float(reward_terms['success']):+.3f}"
                    f" | total={step_reward:+.3f}"
                    " | other components not recorded",
                    flush=True,
                )
            else:
                print(
                    "[replay-reward]"
                    f" episode={ep.get('episode', rep['i'] + 1)}"
                    f" step={rep['k']}"
                    f" | shaping={float(reward_terms.get('shaping', 0.0)):+.3f}"
                    f" step={float(reward_terms.get('step', 0.0)):+.3f}"
                    f" collision={float(reward_terms.get('collision', 0.0)):+.3f}"
                    f" success={float(reward_terms.get('success', 0.0)):+.3f}"
                    f" timeout={float(reward_terms.get('timeout', 0.0)):+.3f}"
                    f" | total={step_reward:+.3f}"
                    + (" | success bonus reconstructed from current config" if estimated else ""),
                    flush=True,
                )
            state["prev_pose"] = state["cur_pose"]
            state["cur_pose"] = tuple(poses[rep["k"]][:3])
        env.car.commit(tuple(poses[rep["k"]]))
        if rep["k"] >= n:
            state["parked"] = ep["result"] == "success"
            state["status"] = {"success": "PARKED!", "collision": "COLLIDED!"}.get(
                ep["result"], str(ep["result"]).capitalize())
            state["prev_pose"] = state["cur_pose"]
            state["acc"] = 0.0
            state["hold"] = HOLD_FRAMES
            if args.gif_out:
                gif_state["terminal"] = True

    # --- Menu chọn env ---
    menu = Entity(parent=camera.ui)
    Text(parent=menu, text="Chon env de xem", origin=(0, 0), y=0.3, scale=2, color=color.black)

    def pick_env(k):
        """Chọn môi trường trong menu và đóng menu chọn env."""
        switch_env(k)
        menu.enabled = False
        state["menu"] = False

    for k in range(n_envs):
        b = Button(parent=menu, text=f"Env {k + 1}", scale=(0.25, 0.08), x=0, y=0.18 - k * 0.1,
                   color=color.azure)
        b.on_click = (lambda kk=k: pick_env(kk))

    start = max(0, min(n_envs - 1, (args.env - 1) if args.env else 0))
    if args.ckpt:
        load_ckpt(ckpt_idx0)
    switch_env(start)
    if replay_eps is not None:
        state["rep"] = {"eps": replay_eps, "i": 0, "k": 0}
        i0 = 0
        if args.episode:
            i0 = args.episode - 1
        elif args.at_step is not None:
            i0 = next((j for j, e in enumerate(replay_eps) if e.get("t_end", 0) >= args.at_step),
                      len(replay_eps) - 1)
        rep_load(i0)
        menu.enabled = False
    else:
        if args.layout:
            jump_layout(args.layout)
        if args.env:
            menu.enabled = False
        else:
            state["menu"] = True

    def input(key):
        """Xử lý phím điều khiển viewer, replay, tốc độ và checkpoint."""
        if state["rep"] is not None and key in ("n", "b", "r", "[", "]", "l", "tab",
                                                *[str(i) for i in range(1, 10)]):
            if key == "n":
                rep_load(state["rep"]["i"] + 1)
            elif key == "b":
                rep_load(state["rep"]["i"] - 1)
            elif key == "r":
                rep_load(state["rep"]["i"])
            return
        if key == "escape":
            if recorder is not None:
                recorder.close()
            application.quit()
        elif key == "r":
            do_reset("Reset")
        elif key == "space":
            state["paused"] = not state["paused"]
        elif key in ("up arrow", "right arrow"):
            state["speed_idx"] = min(state["speed_idx"] + 1, len(SPEED_STEPS) - 1)
        elif key in ("down arrow", "left arrow"):
            state["speed_idx"] = max(state["speed_idx"] - 1, 0)
        elif key == "c":
            state["follow_cam"] = not state["follow_cam"]
            if not state["follow_cam"]:
                set_overview_cam()
        elif key == "[" and not state["menu"] and live_trainer is None:
            load_ckpt(state["ckpt"] - 1)
        elif key == "]" and not state["menu"] and live_trainer is None:
            load_ckpt(state["ckpt"] + 1)
        elif key == "n" and not state["menu"]:
            jump_layout(env.layout_index + 1)
        elif key == "b" and not state["menu"]:
            jump_layout(env.layout_index - 1)
        elif key == "l":
            state["lock_layout"] = not state["lock_layout"]
            apply_lock()
        elif key in [str(i) for i in range(1, n_envs + 1)] and not state["menu"]:
            switch_env(int(key) - 1)
        elif key == "tab":
            state["menu"] = True
            menu.enabled = True
        elif key == "m":  # đổi từ D sang M để không đụng WASD của free-cam
            state["deterministic"] = not state["deterministic"]

    def finish_episode(info):
        """Cập nhật trạng thái HUD và giữ frame cuối trước khi reset."""
        state["episodes"] += 1
        state["parked"] = bool(info.get("is_success", info.get("success", False)))
        if state["parked"]:
            state["successes"] += 1
            state["status"] = "PARKED!"
        elif info.get("is_collision", info.get("collision", False)):
            state["status"] = "COLLIDED!"
        else:
            state["status"] = "Timeout"
        if args.train_live or args.print_ppo_table:
            print_episode_step_table(
                state["episodes"], state["episode_step_rows"],
                ParkingEnv.SENSOR_ORDER, env.world.slots,
            )
        # Giữ nguyên pose cuối và reward để người xem kịp nhìn
        state["prev_pose"] = state["cur_pose"]
        state["acc"] = 0.0
        state["hold"] = HOLD_FRAMES
        if args.gif_out:
            gif_state["terminal"] = True

    def update():
        """Vòng cập nhật mỗi frame: nhận model mới, step env/replay và render."""
        if gif_state["finalize"]:
            capture_gif_frame()
            save_gif()
            application.quit()
            return

        if live_trainer is not None:
            update_info = live_trainer.poll()
            if update_info is not None:
                state["training_step"] = update_info["step"]
                state["training_status"] = update_info["status"]
                state["training_ent_coef"] = update_info["ent_coef"]
                state["model_label"] = (
                    f"LIVE ({state['training_step']:,}/{args.timesteps:,} steps)"
                )
                if update_info["error"]:
                    state["status"] = update_info["error"]

        if state["menu"]:
            return
        if gif_state["initial_pending"]:
            if gif_state["initial_wait"]:
                gif_state["initial_wait"] = False
            else:
                capture_gif_frame()
                gif_state["initial_pending"] = False

        if state["rep"] is not None:
            replay_tick()
        else:
            # --- Đang giữ khung hình cuối ---
            if state["hold"] > 0:
                if not state["paused"]:
                    state["hold"] -= 1
                    if state["hold"] == 0:
                        do_reset()
            elif not state["paused"]:
                state["acc"] += SPEED_STEPS[state["speed_idx"]] / FRAMES_PER_STEP

            # --- Chạy các bước env ---
            n = 0
            while state["hold"] == 0 and state["acc"] >= 1.0 and n < 32:
                state["acc"] -= 1.0
                n += 1
                action, _ = model.predict(state["obs"], deterministic=state["deterministic"])
                obs, reward, terminated, truncated, info = env.step(int(action))
                if recorder is not None:
                    recorder.step(env, int(action), reward, terminated, truncated, info)
                state["obs"] = obs
                state["info"] = info
                state["reward_terms"] = info.get("reward_terms", {})
                state["total_reward"] += reward
                if args.train_live or args.print_ppo_table:
                    sensor_readings = sense_all(env.world, env.car, max_range=env.sensor_range)
                    state["last_step_sensors"] = {
                        name: float(sensor_readings[name][0])
                        for name in ParkingEnv.SENSOR_ORDER
                    }
                    target_id = int(info.get("target_slot", env.target_index))
                    target_slot = env.world.slots[target_id]
                    throttle, steer_input = env._actions[int(action)]
                    throttle_name = {1: "forward", -1: "reverse", 0: "stop"}[throttle]
                    step_terms = dict(info.get("reward_terms", {}))
                    step_terms["total"] = float(reward)
                    state["episode_step_rows"].append({
                        "step": int(env.step_count),
                        "action_id": int(action),
                        "action_name": f"{throttle_name}, steer={steer_input:+.1f}",
                        "car_x": float(env.car.x),
                        "car_y": float(env.car.y),
                        "car_theta_deg": math.degrees(env.car.theta),
                        "target_id": target_id,
                        "target_x": float(target_slot.cx),
                        "target_y": float(target_slot.cy),
                        "target_dist": float(info.get("dist", math.hypot(
                            target_slot.cx - env.car.x, target_slot.cy - env.car.y
                        ))),
                        "sensors": dict(state["last_step_sensors"]),
                        "reward_terms": step_terms,
                    })
                state["collisions"] += int(bool(info.get("is_collision")))
                state["prev_pose"] = state["cur_pose"]
                state["cur_pose"] = (env.car.x, env.car.y, env.car.theta)
                reward_log.log(
                    state["env_id"],
                    int(getattr(env, "episode_index", 0)),
                    reward,
                    info,
                )

                if terminated or truncated:
                    finish_episode(info)
                    break

        # --- Nội suy pose để hiển thị mượt ---
        alpha = min(state["acc"], 1.0)
        px, py, pt = state["prev_pose"]
        qx, qy, qt = state["cur_pose"]
        ix = px + (qx - px) * alpha
        iy = py + (qy - py) * alpha
        it = lerp_angle(pt, qt, alpha)

        car_root.position = to_3d_pos(ix, iy, 0)
        car_root.rotation_y = math.degrees(it)

        target_idx = state["info"].get("target_slot", getattr(env.world, "target_index", 0))
        for i, s_ent in enumerate(slot_entities):
            if i == target_idx:
                s_ent.color = color.lime if state["parked"] else color.orange
            else:
                s_ent.color = rgb255(90, 180, 220, 0.5)
        active_start_id = (
            state.get("replay_start_position_id")
            if state["rep"] is not None
            else env.start_position_id
        )
        for start_id, marker in start_markers:
            marker.color = (
                color.orange
                if start_id == active_start_id
                else rgb255(30, 30, 30)
            )

        # --- Tia sensor ---
        env.world.sensors = sense_all(env.world, env.car, max_range=env.sensor_range)
        p1 = to_3d_pos(ix, iy, car_h * 0.4)
        for beam, name in zip(sensor_beams, ParkingEnv.SENSOR_ORDER):
            try:
                dist, endpoint, kind = env.world.sensors[name]
                p2 = to_3d_pos(float(endpoint[0]), float(endpoint[1]), car_h * 0.4)
            except (KeyError, TypeError, IndexError, ValueError):
                beam.enabled = False
                continue
            length = (p2 - p1).length()
            if length > 0.1:
                beam.enabled = True
                beam.position = (p1 + p2) / 2
                beam.scale = (length, beam_thick, beam_thick)
                beam.color = color.red if kind in ("obstacle", "wall", "decoy") else color.lime
                beam.look_at(p2)
                beam.rotation_y += 90
            else:
                beam.enabled = False

        # --- Camera bám theo xe ---
        if state["follow_cam"]:
            cam.position = to_3d_pos(ix, iy, car_h * 0.5)
            cam.rotation_y = math.degrees(it) + 90  # nhìn theo hướng xe
            cam.rotation_x = 30
            cam.target_z = -ts * 4

        mode_str = "Det" if state["deterministic"] else "Stoch"
        hold_str = " (holding)" if state["hold"] > 0 else ""
        last_terms = state["reward_terms"]
        reward_detail = (
            f"Last: shaping={float(last_terms.get('shaping', 0.0)):+.3f}"
            f" step={float(last_terms.get('step', 0.0)):+.3f}"
            f" collision={float(last_terms.get('collision', 0.0)):+.3f}"
            f" success={float(last_terms.get('success', 0.0)):+.3f}"
            f" timeout={float(last_terms.get('timeout', 0.0)):+.3f}"
        )
        if args.train_live:
            sensor_detail = "Sensors px: " + " ".join(
                f"{name}={state['last_step_sensors'].get(name, 0.0):.1f}"
                for name in ParkingEnv.SENSOR_ORDER
            )
            target_id = state["info"].get("target_slot")
            if target_id is not None and 0 <= int(target_id) < len(env.world.slots):
                target = env.world.slots[int(target_id)]
                target_detail = f"Target slot {target_id}: x={target.cx:.1f}, y={target.cy:.1f}"
            else:
                target_detail = "Target slot: unavailable"
            hud_text.text = (
                f"Training: {state['training_step']:,}/{args.timesteps:,} steps"
                f" | entropy: {state['training_ent_coef']:.4f}"
                f" | {state['training_status']}\n"
                f"Episode: {state['episodes']} | Parked: {state['successes']}"
                f" | Collisions: {state['collisions']}"
                f" | Start cell: {env.start_position_id}/9\n"
                f"Reward: {state['total_reward']:.2f} | {reward_detail}\n"
                f"{sensor_detail}\n{target_detail}\n"
                f"Status: {state['status']}{hold_str}"
                f" | Mode: {mode_str}\n"
                f"Speed: x{SPEED_STEPS[state['speed_idx']]}"
                " | [SPACE] Pause [Arrows] Speed [M] Det/Stoch [C] Follow Cam"
            )
        elif args.gif_out:
            if state["rep"] is not None:
                replay = state["rep"]
                episode = replay["eps"][replay["i"]]
                episode_number = replay["i"] + 1
                frame_count = len(episode["poses"]) - 1
                hud_text.text = (
                    f"Training episode: {episode_number}/{len(replay['eps'])}\n"
                    f"Replay frame: {replay['k']}/{frame_count}\n"
                    f"Outcome: {episode.get('result', 'unknown')} | "
                    f"Return: {state['total_reward']:.2f}\n"
                    f"Start cell: {state.get('replay_start_position_id') or '-'} | "
                    f"Target slot: {episode.get('target_slot', '-')}"
                )
            else:
                hud_text.text = (
                    f"Episode progress: {env.step_count}/{env.max_steps}\n"
                    f"Reward: {state['total_reward']:.2f} | "
                    f"Collisions: {state['collisions']}\n"
                    f"Model: {state['model_label']} | Env: {state['env_id'] + 1}/{n_envs}"
                )
        elif state["rep"] is not None:
            rep = state["rep"]
            ep = rep["eps"][rep["i"]]
            replay_terms = state["replay_reward_terms"]
            if replay_terms is None:
                replay_reward_detail = "Last RW breakdown: not saved in this recording"
            elif state["replay_reward_estimated"]:
                replay_reward_detail = (
                    "Last RW: success bonus~"
                    f"{float(replay_terms.get('success', 0.0)):+.2f}"
                    f" | stored total={state['replay_step_reward']:+.2f}"
                    " (reconstructed; other parts not saved)"
                )
            else:
                replay_reward_detail = (
                    f"Last RW: shaping={float(replay_terms.get('shaping', 0.0)):+.2f}"
                    f" step={float(replay_terms.get('step', 0.0)):+.2f}"
                    f" collision={float(replay_terms.get('collision', 0.0)):+.2f}"
                    f" success={float(replay_terms.get('success', 0.0)):+.2f}"
                    f" timeout={float(replay_terms.get('timeout', 0.0)):+.2f}"
                )
            hud_text.text = (
                f"TRAINING EPISODE {rep['i'] + 1} | "
                f"{ep['result']} | return {ep['ret']:.1f} | src {ep.get('uid')}\n"
                f"Reward so far: {state['total_reward']:.2f} | Status: {state['status']}{hold_str} | "
                f"frame {rep['k']}/{len(ep['poses']) - 1}\n"
                f"{replay_reward_detail}\n"
                f"Layout: {ep.get('layout')} | Target slot: {ep.get('target_slot')} | "
                f"Decoys: {ep.get('decoy_slots')}\n"
                f"Speed: x{SPEED_STEPS[state['speed_idx']]}\n"
                f"[SPACE] Pause  [Arrows] Speed  [N/B] Next/Prev episode  [R] Restart episode  [C] Follow Cam"
            )
        else:
            lay_tgt = "LOCK" if state["lock_layout"] else orig_success_target
            decoy_ids = list(getattr(env.world, "decoy_slots", None) or [])
            target_switch_str = (
                f" ({env.target_successes}/{env.target_successes_before_switch})"
                if env.random_target_slot
                else ""
            )
            hud_text.text = (
                f"Reward: {state['total_reward']:.2f} | {reward_detail}\n"
                f"Status: {state['status']}{hold_str} | Mode: {mode_str}\n"
                f"Model: {state['model_label']} ({state['ckpt'] + 1}/{len(ckpts)}) | Env: {state['env_id'] + 1}/{n_envs}\n"
                f"Layout: {env.layout_index} ({env.layout_successes}/{lay_tgt}) | Target slot: {target_idx}{target_switch_str} | Decoys: {decoy_ids}\n"
                f"Start cell: {env.start_position_id}/9 | "
                f"Start switch: {env.start_position_successes}/{env.start_position_successes_before_switch} successes\n"
                f"Speed: x{SPEED_STEPS[state['speed_idx']]} | Episodes: {state['episodes']} | Parked: {state['successes']}\n"
                f"[SPACE] Pause  [Arrows] Speed  [R] Reset  [M] Det/Stoch  [1-{n_envs}] Env  [TAB] Menu  "
                f"[ / ] Checkpoint  [N/B] Layout +/-  [L] Lock layout  [C] Follow Cam"
            )

        if args.gif_out:
            step = (
                int(state["rep"]["k"])
                if state["rep"] is not None
                else int(getattr(env, "step_count", 0))
            )
            capture_every = max(1, int(args.gif_every))
            if (
                step > 0
                and step != gif_state["last_step"]
                and (step % capture_every == 0 or gif_state["terminal"])
            ):
                capture_gif_frame()
                gif_state["last_step"] = step
            if gif_state["terminal"]:
                gif_state["finalize"] = True

    __main__.update = update
    __main__.input = input
    if live_trainer is not None:
        live_trainer.start()
    if args.gif_out:
        fd, temp_path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        gif_state["temp_path"] = Path(temp_path)
    try:
        app.run()
    finally:
        if live_trainer is not None:
            live_trainer.close()
        if gif_state["temp_path"] is not None:
            gif_state["temp_path"].unlink(missing_ok=True)


if __name__ == "__main__":
    main()
