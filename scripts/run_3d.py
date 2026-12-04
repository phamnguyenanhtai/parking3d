import argparse
import math
import sys
from pathlib import Path

import __main__
from stable_baselines3 import PPO
from ursina import *
import random as pyrandom
import numpy as np
import re as pyre
import time as pytime

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mapark.recorder import EpisodeLog, load_episodes, write_meta
from mapark.rl_env import ParkingEnv
from mapark.sensors import sense_all
from mapark.tile_map import build_runtime_config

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
    return Vec3(x2d, y_height, -y2d)


def lerp_angle(a, b, t):
    d = (b - a + math.pi) % (2 * math.pi) - math.pi
    return a + d * t


def main():
    parser = argparse.ArgumentParser(description="Run PPO agent in 3D with Ursina")
    parser.add_argument("--map-config", default="configs/parking_map_config.json")
    parser.add_argument("--map", default="configs/maps.json")
    parser.add_argument("--map-name", default=None,
                        help="Nên truyền đúng map lúc train, ví dụ VuongGoc")
    parser.add_argument("--model", default=None)
    parser.add_argument("--shadows", action="store_true", help="Bật đổ bóng (nặng hơn)")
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

    # Resolve đường dẫn mặc định theo ROOT (không phụ thuộc cwd)
    for a in ("map_config", "map"):
        p = Path(getattr(args, a))
        if not p.is_absolute():
            setattr(args, a, str(ROOT / p))

    cfg = build_runtime_config(args.map_config, args.map, args.map_name)
    tr = cfg["training"]
    model_path = Path(args.model or tr.get("model_out", "models/ppo_park_tiles"))
    if not model_path.is_absolute():
        model_path = ROOT / model_path

    env = ParkingEnv(cfg)
    model = PPO.load(str(model_path), device="cpu")
    n_envs = max(1, min(9, int(getattr(model, "n_envs", 4) or 4)))

    # --- Danh sách checkpoint trong cùng thư mục với model ---
    def step_of(p):
        m = pyre.search(r"_(\d+)_steps\.zip$", p.name)
        return int(m.group(1)) if m else 0

    ckpts = [
        (f"{step_of(p):,} steps", p)
        for p in sorted(model_path.parent.glob("*_steps.zip"), key=step_of)
    ]
    final_zip = model_path if model_path.suffix == ".zip" else Path(str(model_path) + ".zip")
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
        print(f"[replay] {len(replay_eps)} episode từ {args.replay}")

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

    app = Ursina(title="ParkSim3D — PPO Visualization", borderless=False)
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
        cam.position = Vec3(env.world.width / 2, 0, -env.world.height / 2)
        cam.rotation_x = 55
        cam.rotation_y = 0
        cam.target_z = OVERVIEW_TARGET_Z

    set_overview_cam()

    hud_text = Text(
        text="Loading...",
        position=(-0.85, 0.46),
        scale=1.1,
        color=color.black,
        background=True,
    )

    state = {
        "obs": None,
        "info": {},
        "total_reward": 0.0,
        "status": "Running",
        "speed_idx": 0,
        "paused": False,
        "episodes": 0,
        "successes": 0,
        "follow_cam": False,
        "deterministic": True,
        "acc": 0.0,
        "hold": 0,          # >0: đang giữ khung hình cuối episode
        "prev_pose": None,
        "cur_pose": None,
    }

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
        try:
            state["obs"], state["info"] = env.reset(seed=seed)
        except TypeError:  # env.reset không nhận seed
            state["obs"], state["info"] = env.reset()
        state["total_reward"] = 0.0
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
        env.decoy_success_target = 10**9 if state["lock_layout"] else orig_success_target

    def jump_layout(n):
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
        nonlocal model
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
        rep = state["rep"]
        rep["i"] = i % len(rep["eps"])
        rep["k"] = 0
        ep = rep["eps"][rep["i"]]
        set_world_layout(ep.get("decoy_slots") or [])
        env.target_index = int(ep.get("target_slot", 0))
        env.world.target_index = env.target_index
        env.car.commit(tuple(ep["poses"][0]))
        state["info"] = {"target_slot": env.target_index}
        state["total_reward"] = 0.0
        state["status"] = "Replay"
        state["hold"] = 0
        sync_decoys()
        snap_pose()

    def replay_tick():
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
            state["total_reward"] += ep["rewards"][rep["k"] - 1]
            state["prev_pose"] = state["cur_pose"]
            state["cur_pose"] = tuple(poses[rep["k"]][:3])
        env.car.commit(tuple(poses[rep["k"]]))
        if rep["k"] >= n:
            state["status"] = {"success": "PARKED!", "collision": "COLLIDED!"}.get(
                ep["result"], str(ep["result"]).capitalize())
            state["prev_pose"] = state["cur_pose"]
            state["acc"] = 0.0
            state["hold"] = HOLD_FRAMES

    # --- Menu chọn env ---
    menu = Entity(parent=camera.ui)
    Text(parent=menu, text="Chon env de xem", origin=(0, 0), y=0.3, scale=2, color=color.black)

    def pick_env(k):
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
        elif key == "[" and not state["menu"]:
            load_ckpt(state["ckpt"] - 1)
        elif key == "]" and not state["menu"]:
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
        state["episodes"] += 1
        if info.get("is_success", info.get("success", False)):
            state["successes"] += 1
            state["status"] = "PARKED!"
        elif info.get("is_collision", info.get("collision", False)):
            state["status"] = "COLLIDED!"
        else:
            state["status"] = "Timeout"
        # Giữ nguyên pose cuối và reward để người xem kịp nhìn
        state["prev_pose"] = state["cur_pose"]
        state["acc"] = 0.0
        state["hold"] = HOLD_FRAMES

    def update():
        if state["menu"]:
            return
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
                state["total_reward"] += reward
                state["prev_pose"] = state["cur_pose"]
                state["cur_pose"] = (env.car.x, env.car.y, env.car.theta)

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
            s_ent.color = color.orange if i == target_idx else rgb255(90, 180, 220, 0.5)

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
        if state["rep"] is not None:
            rep = state["rep"]
            ep = rep["eps"][rep["i"]]
            hud_text.text = (
                f"REPLAY {rep['i'] + 1}/{len(rep['eps'])} | {ep['result']} | return {ep['ret']:.1f} | "
                f"train step {ep.get('t_end', 0):,} | src {ep.get('uid')}\n"
                f"Reward so far: {state['total_reward']:.2f} | Status: {state['status']}{hold_str} | "
                f"frame {rep['k']}/{len(ep['poses']) - 1}\n"
                f"Layout: {ep.get('layout')} | Target slot: {ep.get('target_slot')} | "
                f"Decoys: {ep.get('decoy_slots')}\n"
                f"Speed: x{SPEED_STEPS[state['speed_idx']]}\n"
                f"[SPACE] Pause  [Arrows] Speed  [N/B] Next/Prev episode  [R] Restart episode  [C] Follow Cam"
            )
        else:
            lay_tgt = "LOCK" if state["lock_layout"] else orig_success_target
            decoy_ids = list(getattr(env.world, "decoy_slots", None) or [])
            hud_text.text = (
                f"Reward: {state['total_reward']:.2f} | Status: {state['status']}{hold_str} | Mode: {mode_str}\n"
                f"Model: {state['model_label']} ({state['ckpt'] + 1}/{len(ckpts)}) | Env: {state['env_id'] + 1}/{n_envs}\n"
                f"Layout: {env.layout_index} ({env.layout_successes}/{lay_tgt}) | Target slot: {target_idx} | Decoys: {decoy_ids}\n"
                f"Speed: x{SPEED_STEPS[state['speed_idx']]} | Episodes: {state['episodes']} | Parked: {state['successes']}\n"
                f"[SPACE] Pause  [Arrows] Speed  [R] Reset  [M] Det/Stoch  [1-{n_envs}] Env  [TAB] Menu  "
                f"[ / ] Checkpoint  [N/B] Layout +/-  [L] Lock layout  [C] Follow Cam"
            )

    __main__.update = update
    __main__.input = input
    app.run()


if __name__ == "__main__":
    main()