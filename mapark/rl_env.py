import math
import random

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from mapark.car import BicycleCar
from Unimportant.geometry import OBB
from mapark.map_loader import load_map, world_from_map
from mapark.sensors import sense_all
from mapark.world import World


class ParkingEnv(gym.Env):
    """Môi trường đỗ xe, action rời rạc.

    Thiết kế reward (mọi hằng số chỉnh được trong config["training"]):

    1. Shaping dạng potential, CHUẨN HOÁ THEO KHOẢNG CÁCH BAN ĐẦU:
           Phi(s) = -(k_d * min(dist / d_ref, 2) + k_a * near(dist) * dtheta / dtheta_max)
           r_shaping = Phi(s') - Phi(s)
       Tổng shaping của cả episode = Phi(cuối) - Phi(đầu) <= k_d + k_a.

    2. Va chạm bị phạt; collision_mode chọn khôi phục pose an toàn hoặc giữ
       pose va chạm. Cả hai chế độ đều tiếp tục episode.

    3. Phạt đứng yên ngoài vùng đỗ (idle_penalty) để ngăn agent đứng im chờ timeout.

    4. Thành công = trong ngưỡng vị trí + góc + DỪNG (action stop) liên tiếp
       `park_hold_steps` bước.
    """

    metadata = {"render_modes": []}

    SENSOR_ORDER = ["F", "FR", "R", "BR", "B", "BL", "L", "FL"]
    OBS_DIM = 15

    def __init__(self, config, max_steps=400, dt=0.15):
        """Tạo môi trường Gymnasium từ cấu hình map, xe, reward và PPO."""
        super().__init__()
        self.config = config
        self.train_cfg = dict(config.get("training", {}))
        tc = self.train_cfg
        self.max_steps = int(tc.get("max_steps", max_steps))
        self.dt = float(tc.get("dt", dt))
        self.collision_mode = str(tc.get("collision_mode", "recovery"))
        if self.collision_mode not in ("recovery", "normal"):
            raise ValueError(
                "training.collision_mode must be 'recovery' or 'normal'"
            )

        # --- Map ---
        if config.get("map_spec"):
            self.world = world_from_map(config["map_spec"])
            self.start_pose = self.world.start_pose
        elif config.get("map"):
            self.world = world_from_map(load_map(config["map"]))
            self.start_pose = self.world.start_pose
        else:
            self.world = self._build_world()
            c = config["car"]
            self.start_pose = (
                float(c["start"][0]),
                float(c["start"][1]),
                float(c["start"][2]),
            )
        self.car = self.world.car
        self.start_positions = list(getattr(self.world, "start_positions", []) or [])
        self.start_position_resample_episodes = max(
            1, int(tc.get("start_position_resample_episodes", 50))
        )
        self.start_position_successes_before_switch = max(
            1, int(tc.get("start_position_successes_before_switch", 20))
        )
        self._start_position_block = -1
        self._pending_start_switch = False
        self.start_position_successes = 0
        self._selected_start_position = None
        self.start_position_id = None
        self.num_slots = len(self.world.slots)
        if self.num_slots == 0:
            raise ValueError("Map cần ít nhất một slot đỗ")

        # --- Decoy / layout ---
        # Mặc định bật sẵn decoy (3 xe) và sinh ngay từ lần reset đầu tiên
        self.decoy_count = int(tc.get("decoy_count", 3))
        self.decoy_seed = int(tc.get("decoy_seed", 0))
        self.decoy_success_target = max(1, int(tc.get("decoy_success_target", 20)))
        self.decoy_on_reset = bool(tc.get("decoy_on_reset", True))
        self.decoy_count = max(0, min(self.decoy_count, self.num_slots - 1))

        # --- Điều kiện thành công ---
        self.success_dist = float(tc.get("success_dist", 24.0))
        self.success_theta = math.radians(float(tc.get("success_theta_deg", 18.0)))
        self.require_stop = bool(tc.get("require_stop", True))
        self.park_hold_steps = max(1, int(tc.get("park_hold_steps", 1)))
        self.symmetric_heading = bool(tc.get("symmetric_heading", True))
        self._dth_max = math.pi / 2 if self.symmetric_heading else math.pi
        self.target_successes_before_switch = max(
            1, int(tc.get("target_successes_before_switch", 30))
        )
        self.target_successes = 0
        self._pending_target_switch = False

        # --- Quan sát ---
        self.sensor_range = float(tc.get("sensor_range", 180.0))
        diag = math.hypot(float(self.world.width), float(self.world.height))
        self.obs_dist_scale = float(tc.get("obs_dist_scale", diag))

        # --- Layout cố định ---
        fl = tc.get("fixed_layout", False)
        if isinstance(fl, dict):
            self.fixed_layout = bool(fl.get("enabled", True))
            self._fixed_cfg = fl
        else:
            self.fixed_layout = bool(fl)
            self._fixed_cfg = {}

        # --- Xuất phát ---
        default_jitter = [0.0, 0.0, 0.0] if self.fixed_layout else [30.0, 30.0, 0.3]
        jitter = tc.get("start_jitter", default_jitter)
        self.start_jitter = (float(jitter[0]), float(jitter[1]), float(jitter[2]))
        self.random_start_pose = bool(tc.get("random_start_pose", True))

        default_random_target = "map" in config
        self.random_target_slot = bool(tc.get("random_target_slot", default_random_target))
        self._locked_target_index = None
        self._prev_target_index = None

        self.episode_index = 0
        self.target_index = 0
        self.decoy_spawned = False
        self.decoy_slots = []
        self.layout_index = 0
        self.layout_successes = 0
        self.total_successes = 0
        self._pending_decoy_spawn = False
        self.fixed_target = None
        if self.fixed_layout:
            self._apply_fixed_layout()

        # --- Action: {tiến, lùi} x các mức lái + 1 action dừng ---
        steer_levels = tc.get("steer_levels", [-1.0, -0.5, 0.0, 0.5, 1.0])
        self._steer_levels = tuple(float(s) for s in steer_levels)
        self._actions = []
        for throttle in (1, -1):
            for s in self._steer_levels:
                self._actions.append((throttle, s))
        self._actions.append((0, 0.0))
        self.stop_action = len(self._actions) - 1
        self.action_space = spaces.Discrete(len(self._actions))
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.OBS_DIM,), dtype=np.float32
        )

        # --- Reward ---
        self.k_d = float(tc.get("shaping_dist", 15.0))
        self.k_a = float(tc.get("shaping_angle", 5.0))
        self.shaping_cap = self.k_d + self.k_a
        self.step_penalty = float(tc.get("step_penalty", -0.02))
        self.idle_penalty = float(tc.get("idle_penalty", -0.08))
        self.timeout_penalty = float(tc.get("timeout_penalty", -5.0))
        self.success_base = float(tc.get("success_base", 100.0))
        self.success_bonus = float(tc.get("success_bonus", 50.0))
        self._custom_angle_radius = tc.get("angle_shaping_radius", None)
        self.angle_radius = float(
            self._custom_angle_radius
            if self._custom_angle_radius is not None
            else 6.0 * self.success_dist
        )

        # Sàn phạt va chạm: luôn lớn hơn tổng shaping tối đa => va chạm luôn lỗ.
        margin = float(tc.get("collision_margin", 2.0))
        self.collision_floor = -(self.shaping_cap + margin)
        self.collision_reward = min(
            float(tc.get("collision_reward", -22.0)), self.collision_floor
        )
        default_kind = {
            "wall": -22.0,
            "tile:G": -22.0,
            "tile:H": -22.0,
            "object:B": -22.0,
            "object:L": -22.0,
            "decoy": -22.0,
            "obstacle": -22.0,
            "boundary": -22.0,
        }
        default_kind.update(
            {str(k): float(v) for k, v in tc.get("collision_rewards", {}).items()}
        )
        self.collision_rewards = {
            k: min(v, self.collision_floor) for k, v in default_kind.items()
        }
    # ------------------------------------------------------------------
    # Dựng world (config kiểu cũ)
    # ------------------------------------------------------------------
    def _build_world(self):
        """Dựng thế giới từ cấu hình YAML kiểu cũ gồm xe, vật cản và slot."""
        w = self.config["world"]
        world = World(w["width"], w["height"])
        c = self.config["car"]
        world.car = BicycleCar(
            *c["start"],
            length=c["length"],
            width=c["width"],
            wheelbase=c["wheelbase"],
        )
        for o in self.config["obstacles"]:
            world.add_obstacle(
                OBB(o["cx"], o["cy"], o["w"], o["h"], o.get("theta", 0.0))
            )
        for s in self.config["slots"]:
            world.add_slot(
                OBB(s["cx"], s["cy"], s["w"], s["h"], s.get("theta", 0.0))
            )
        return world

    # ------------------------------------------------------------------
    # Hình học / potential
    # ------------------------------------------------------------------
    def _heading_error(self, slot):
        """Sai số góc có dấu giữa xe và slot (rad)."""
        if self.symmetric_heading:
            return ((self.car.theta - slot.theta + math.pi / 2) % math.pi) - math.pi / 2
        return ((self.car.theta - slot.theta + math.pi) % (2 * math.pi)) - math.pi

    def _potential(self, dist, dth_abs):
        """Tính potential khoảng cách/hướng dùng để tạo reward shaping."""
        d_term = min(dist / self._d_ref, 2.0)
        near = max(0.0, 1.0 - dist / self.angle_radius)
        return -(self.k_d * d_term + self.k_a * near * dth_abs / self._dth_max)

    # ------------------------------------------------------------------
    # Layout (decoy + target)
    # ------------------------------------------------------------------
    def _slot_from_tile(self, row, col):
        """Đổi toạ độ ô lưới (hàng, cột) của tile 'P' thành chỉ số slot."""
        ts = float(getattr(self.world, "cell_size", 0) or 0)
        if ts <= 0:
            raise ValueError("world không có cell_size, không dùng được *_tile")
        row, col = int(row), int(col)
        raw = getattr(self.world, "tiles_raw", None)
        if raw and not (0 <= row < len(raw) and 0 <= col < len(raw[row])):
            raise ValueError(f"Tile (hàng {row}, cột {col}) nằm ngoài bản đồ")
        if raw and raw[row][col] != "P":
            raise ValueError(
                f"Tile (hàng {row}, cột {col}) là '{raw[row][col]}', không phải ô đỗ 'P'"
            )
        tx, ty = (col + 0.5) * ts, (row + 0.5) * ts
        best, best_d = None, float("inf")
        for i, sl in enumerate(self.world.slots):
            d = math.hypot(sl.cx - tx, sl.cy - ty)
            if d < best_d:
                best, best_d = i, d
        if best is None or best_d > ts:
            raise ValueError(
                f"Không có slot nào trong bán kính 1 ô quanh tile (hàng {row}, cột {col}); "
                f"gần nhất: slot {best}, cách {best_d:.1f}"
            )
        return best

    def _apply_fixed_layout(self):
        """Dựng layout cố định MỘT LẦN: target + decoy không bao giờ đổi."""
        fc = self._fixed_cfg
        n = self.num_slots
        if "target_tile" in fc:
            target = self._slot_from_tile(*fc["target_tile"])
        else:
            target = int(fc.get("target_slot", 0))
        if not 0 <= target < n:
            raise ValueError(f"fixed_layout.target_slot={target} ngoài [0, {n - 1}]")

        if "decoy_tiles" in fc:
            decoys = [self._slot_from_tile(r, c) for r, c in fc["decoy_tiles"]]
        else:
            decoys = fc.get("decoy_slots")
        if decoys is None:
            k = min(self.decoy_count, n - 1)
            pool = [i for i in range(n) if i != target]
            decoys = random.Random(self.decoy_seed).sample(pool, k)
        decoys = sorted({int(i) for i in decoys})
        if any(not 0 <= i < n for i in decoys):
            raise ValueError(f"fixed_layout.decoy_slots={decoys} có chỉ số ngoài [0, {n - 1}]")
        if target in decoys:
            raise ValueError("fixed_layout: target_slot không được trùng decoy_slots")

        obbs = []
        for i in decoys:
            slot = self.world.slots[i]
            obbs.append(OBB(slot.cx, slot.cy, self.car.length, self.car.width, slot.theta))
        self.world.set_decoys(obbs)
        self.world.decoy_slots = decoys
        self.decoy_slots = decoys
        self.decoy_spawned = bool(decoys)
        self.fixed_target = target
        self._locked_target_index = target
        self.layout_index = 1

    def force_decoy_layout(self):
        """Đổi layout ở lần reset kế tiếp (dùng cho demo/eval). Bỏ qua nếu layout cố định."""
        if not self.fixed_layout:
            self._pending_decoy_spawn = True

    def _layout_rng(self):
        """Tạo RNG tái lập cho layout decoy khi có seed cố định."""
        if self.decoy_seed:
            return random.Random(self.decoy_seed * 1_000_003 + self.layout_index)
        return random.Random(int(self.np_random.integers(0, 2**31 - 1)))

    def _reset_layout(self):
        """Random lại decoy nhưng giữ nguyên target đang được học."""
        self.layout_successes = 0
        self._pending_decoy_spawn = False

        if self.decoy_count <= 0 or self.num_slots <= 1:
            self.world.set_decoys([])
            self.world.decoy_slots = []
            self.decoy_slots = []
            self.decoy_spawned = False
            return

        self.layout_index += 1
        rng = self._layout_rng()
        k = min(self.decoy_count, self.num_slots - 1)
        candidates = list(range(self.num_slots))
        if self._locked_target_index is not None:
            candidates.remove(self._locked_target_index)
        ids = sorted(rng.sample(candidates, k))

        decoys = []
        for i in ids:
            slot = self.world.slots[i]
            decoys.append(
                OBB(slot.cx, slot.cy, self.car.length, self.car.width, slot.theta)
            )
        self.world.set_decoys(decoys)
        self.world.decoy_slots = ids
        self.decoy_slots = ids
        self.decoy_spawned = True

    def _pick_target_slot(self):
        """Chọn slot đích trong các slot trống, tránh lặp đích trước nếu có thể."""
        if not self.random_target_slot:
            if 0 not in self.decoy_slots:
                return 0
            free = self.world.free_slot_indices()
            return int(free[0]) if free else 0
        free = list(self.world.free_slot_indices())
        if not free:
            free = list(range(self.num_slots))
        if len(free) > 1 and self._prev_target_index is not None:
            choices = [i for i in free if i != self._prev_target_index]
            if choices:
                free = choices
        return int(free[int(self.np_random.integers(len(free)))])

    def _lock_target_slot(self):
        """Giữ slot đích hiện tại hoặc chọn slot mới nếu đích đã bị decoy chiếm."""
        if self._locked_target_index is None or self._locked_target_index in self.decoy_slots:
            self._locked_target_index = self._pick_target_slot()
        return self._locked_target_index

    def _on_success(self, info):
        """Cập nhật bộ đếm thành công và đánh dấu các lần đổi layout/đích."""
        self.total_successes += 1
        self.layout_successes += 1
        self.target_successes += 1
        self.start_position_successes += 1
        if self.start_position_successes >= self.start_position_successes_before_switch:
            self._pending_start_switch = True
        if (
            self.random_target_slot
            and self.target_successes >= self.target_successes_before_switch
        ):
            self._pending_target_switch = True
        if not self.fixed_layout and self.layout_successes >= self.decoy_success_target:
            info["decoy_event"] = "respawn"
            info["layout_completed"] = True
            info["completed_successes"] = self.layout_successes
            self._pending_decoy_spawn = True
        info["layout_index"] = self.layout_index
        info["layout_successes"] = self.layout_successes
        info["total_successes"] = self.total_successes
        info["target_successes"] = self.target_successes
        info["target_successes_before_switch"] = self.target_successes_before_switch
        info["start_position_successes"] = self.start_position_successes
        info["start_position_successes_before_switch"] = self.start_position_successes_before_switch
        info["start_switch_pending"] = self._pending_start_switch
        info["target_switch_pending"] = self._pending_target_switch
        info["decoy_spawned"] = self.decoy_spawned

    # ------------------------------------------------------------------
    # Quan sát
    # ------------------------------------------------------------------
    def _get_obs(self):
        """Tạo vector quan sát 15 chiều đã chuẩn hóa cho policy PPO."""
        car = self.car
        sensors = sense_all(self.world, car, max_range=self.sensor_range)

        sensor_vals = []
        for name in self.SENSOR_ORDER:
            dist = sensors[name][0]
            sensor_vals.append(1.0 - min(dist, self.sensor_range) / self.sensor_range)

        v_norm = max(-1.0, min(1.0, car.v / car.max_speed_fwd))
        steer_norm = max(-1.0, min(1.0, car.steer / car.max_steer))

        slot = self.world.slots[self.target_index]
        dx = slot.cx - car.x
        dy = slot.cy - car.y
        c, s = math.cos(-car.theta), math.sin(-car.theta)
        lx = c * dx - s * dy
        ly = s * dx + c * dy
        dist = math.hypot(dx, dy)
        ang = math.atan2(ly, lx)

        dth = self._heading_error(slot)
        k = 2.0 if self.symmetric_heading else 1.0

        obs = sensor_vals + [
            v_norm,
            steer_norm,
            math.cos(ang),
            math.sin(ang),
            min(1.0, dist / self.obs_dist_scale),
            math.cos(k * dth),
            math.sin(k * dth),
        ]
        return np.array(obs, dtype=np.float32)

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def _select_start_position(self):
        """Chọn vị trí xuất phát trong curriculum, tránh lặp vị trí liên tiếp."""
        if not self.start_positions or self._fixed_cfg.get("start_pose") is not None:
            self._selected_start_position = None
            self.start_position_id = None
            return

        candidates = [
            position for position in self.start_positions
            if position["id"] != self.start_position_id
        ]
        if not candidates:
            candidates = self.start_positions
        index = int(self.np_random.integers(len(candidates)))
        self._selected_start_position = candidates[index]
        self.start_position_id = int(self._selected_start_position["id"])

    def _draw_car_pose(self):
        """Đặt xe ở pose xuất phát, thử jitter ngẫu nhiên mà không đè vật cản."""
        fixed_pose = self._fixed_cfg.get("start_pose")
        if fixed_pose is not None:
            base_x, base_y, base_theta = fixed_pose
        elif self._selected_start_position is not None:
            base_x = self._selected_start_position["x"]
            base_y = self._selected_start_position["y"]
            base_theta = self._selected_start_position["theta"]
        else:
            base_x, base_y, base_theta = self.start_pose
        if not self.random_start_pose:
            self.car.commit((base_x, base_y, base_theta, 0.0, 0.0))
            return
        jx, jy, jt = self.start_jitter
        for _ in range(30):
            x = base_x + float(self.np_random.uniform(-jx, jx))
            y = base_y + float(self.np_random.uniform(-jy, jy))
            theta = base_theta + float(self.np_random.uniform(-jt, jt))
            self.car.commit((x, y, theta, 0.0, 0.0))
            if not self.world.car_collides(self.car.obb()):
                return
        self.car.commit((base_x, base_y, base_theta, 0.0, 0.0))

    def reset(self, *, seed=None, options=None):
        """Khởi tạo episode: chọn layout/đích/start và trả quan sát ban đầu."""
        super().reset(seed=seed)
        self.episode_index += 1

        if self._pending_start_switch:
            self._pending_start_switch = False
            self.start_position_successes = 0
            self._select_start_position()
        elif self._selected_start_position is None and self.start_positions:
            self._select_start_position()

        if self._pending_target_switch:
            self._prev_target_index = self._locked_target_index
            self._locked_target_index = None
            self._pending_target_switch = False
            self.target_successes = 0

        if not self.fixed_layout and (
            self._pending_decoy_spawn or (self.decoy_on_reset and self.layout_index == 0)
        ):
            self._reset_layout()

        self.target_index = self._lock_target_slot()
        self.world.target_index = self.target_index
        self._draw_car_pose()

        slot = self.world.slots[self.target_index]
        dist0 = math.hypot(slot.cx - self.car.x, slot.cy - self.car.y)
        self._d_ref = max(dist0, 4.0 * self.success_dist)
        if self._custom_angle_radius is None:
            self.angle_radius = max(0.5 * self._d_ref, 6.0 * self.success_dist)
        self.prev_phi = self._potential(dist0, abs(self._heading_error(slot)))
        self._hold = 0
        self.step_count = 0

        info = {
            "target_slot": self.target_index,
            "episode_index": self.episode_index,
            "decoy_spawned": self.decoy_spawned,
            "layout_index": self.layout_index,
            "layout_successes": self.layout_successes,
            "target_successes": self.target_successes,
            "target_successes_before_switch": self.target_successes_before_switch,
            "total_successes": self.total_successes,
            "start_position_id": self.start_position_id,
            "start_position_successes": self.start_position_successes,
            "start_position_successes_before_switch": self.start_position_successes_before_switch,
            "start_position_block": (
                self._start_position_block + 1
                if self.start_position_id is not None
                else None
            ),
        }
        return self._get_obs(), info

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------
    def step(self, action):
        """Thực hiện action và trả quan sát mới, reward, cờ kết thúc cùng info."""
        action = int(action)
        throttle_dir, steer_level = self._actions[action]
        old = (self.car.x, self.car.y, self.car.theta, self.car.v, self.car.steer)

        n_sub = 3
        sub_dt = self.dt / n_sub
        hits = []
        for _ in range(n_sub):
            self.car.commit(self.car.propose(sub_dt, throttle_dir, steer_level))
            hits = self.world.collisions(self.car.obb())
            if hits:
                break

        collided = bool(hits)
        if collided:
            if self.collision_mode == "recovery":
                self.car.commit(old)
            self.car.v = 0.0

        self.step_count += 1

        slot = self.world.slots[self.target_index]
        dist = math.hypot(slot.cx - self.car.x, slot.cy - self.car.y)
        dth = abs(self._heading_error(slot))

        # Shaping: cộng điểm khi xe tiến gần/đúng hướng ô đỗ, trừ điểm khi đi xa hoặc lệch hướng.
        phi = self._potential(dist, dth)
        r_shaping = phi - self.prev_phi  # REWARD: cộng/trừ shaping theo thay đổi khoảng cách và hướng.
        self.prev_phi = phi

        in_zone = (not collided) and dist < self.success_dist and dth < self.success_theta

        # Mỗi bước bị trừ step_penalty; nếu chọn dừng ngoài vùng đỗ thì trừ thêm idle_penalty.
        step_cost = self.step_penalty  # REWARD TRỪ: điểm phạt áp dụng cho mỗi bước.
        if action == self.stop_action and not in_zone:
            step_cost += self.idle_penalty  # REWARD TRỪ THÊM: đứng yên khi chưa vào vùng đỗ.

        # Khởi tạo các khoản reward; khoản nào không xảy ra trong bước này giữ bằng 0.
        terms = {
            "shaping": r_shaping,
            "step": step_cost,
            "collision": 0.0,
            "success": 0.0,
            "timeout": 0.0,
        }

        terminated = False
        truncated = False
        info = {
            "target_slot": self.target_index,
            "episode_index": self.episode_index,
            "decoy_spawned": self.decoy_spawned,
            "layout_index": self.layout_index,
            "layout_successes": self.layout_successes,
            "target_successes": self.target_successes,
            "target_successes_before_switch": self.target_successes_before_switch,
            "start_position_successes": self.start_position_successes,
            "start_position_successes_before_switch": self.start_position_successes_before_switch,
            "total_successes": self.total_successes,
            "is_success": False,
            "is_collision": False,
            "collision_kinds": [],
            "collision_reward": 0.0,
            "dist": dist,
            "dtheta_deg": math.degrees(dth),
        }

        # Va chạm: trừ mức phạt nặng nhất trong các loại va chạm; không cộng dồn nhiều loại.
        if collided:
            kinds = sorted({h["kind"] for h in hits})
            penalties = [self.collision_rewards.get(k, self.collision_reward) for k in kinds]
            total = min(min(penalties), self.collision_floor)
            terms["collision"] = total  # REWARD TRỪ: phạt va chạm; lấy mức nặng nhất, không cộng dồn.
            info["is_collision"] = True
            info["collision_kinds"] = kinds
            info["collision_reward"] = total
        # --- Thành công: đúng vị trí + đúng góc + dừng liên tiếp ---
        if self.require_stop:
            if in_zone and action == self.stop_action:
                self._hold += 1
            else:
                self._hold = 0
            parked = self._hold >= self.park_hold_steps
        else:
            parked = in_zone

        if parked:
            # Thưởng nền cộng thưởng độ chính xác: đỗ càng gần tâm và càng đúng hướng thì thưởng càng cao.
            precision = 0.5 * (1.0 - dist / self.success_dist) + 0.5 * (
                1.0 - dth / self.success_theta
            )
            precision = max(0.0, min(1.0, precision))
            terms["success"] = self.success_base + self.success_bonus * precision  # REWARD CỘNG: thưởng đỗ thành công, đỗ càng chuẩn điểm càng cao.
            terminated = True
            info["is_success"] = True
            self._on_success(info)

        # --- Timeout ---
        if self.step_count >= self.max_steps:
            truncated = True
            if not terminated:
                # Chỉ trừ timeout_penalty nếu hết bước mà chưa đỗ thành công.
                terms["timeout"] = self.timeout_penalty  # REWARD TRỪ: hết bước mà chưa đỗ thành công.

        # Reward của bước hiện tại = tổng shaping + step + collision + success + timeout.
        reward = sum(terms.values())  # REWARD TỔNG: cộng tất cả khoản cộng/trừ của bước hiện tại.
        info["reward_terms"] = terms
        return self._get_obs(), float(reward), terminated, truncated, info