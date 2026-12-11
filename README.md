# ParkSim2D — xe tự đỗ 2D (Hybrid A* + PPO)

Mô phỏng 2D bài toán xe tự đỗ, gồm 2 hướng tiếp cận:

- **Hybrid A\*** sinh đường đi + **Pure Pursuit** bám đường (demo trực quan).
- **PPO / Stable-Baselines3** học lái trực tiếp từ cảm biến (13 chiều quan sát).

## Tính năng mới (bản map 21×21)

1. **Map nạp từ JSON 21×21** (`maps/parking_21x21.json`): lưới tường, 10 ô đỗ,
   vị trí xe xuất phát, vật cản — tất cả định nghĩa trong JSON.
2. **Xe decoy theo success**: ban đầu bãi trống; episode đỗ thành công đúng
   hướng đầu tiên sẽ spawn `decoy_count` (5) xe vào các slot ngẫu nhiên. Sau đó
   đủ `decoy_success_target` (20) episode đỗ thành công thì đổi layout decoy
   (spawn lại ngẫu nhiên). Ô đích được giữ nguyên và chỉ đổi sau mỗi 30 lần đỗ
   thành công tại ô đó.
3. **In thống kê mỗi 10.000 step**: mean/std reward theo step, mean/std episode
   return, success rate (số episode kết thúc trong cửa sổ). Mỗi bước cũng in
   từng thành phần reward; khi đỗ thành công, terminal in thêm `[success]` với
   điểm thưởng, tổng reward episode, khoảng cách và sai lệch góc. Bản ghi từng
   bước được lưu trong `*_reward_steps.tsv` khi train hoặc `reward_steps.csv`
   khi chạy viewer. Replay episode mới hiển thị lại breakdown đã lưu; episode
   cũ chỉ có tổng reward, riêng success bonus được ước tính từ pose và config
   đang chạy, các thành phần cũ không được lưu sẽ được ghi rõ.
4. **Huấn luyện liên tục**: mặc định train đến 5.002 episode hoàn tất, không
   dừng giữa các cột mốc. Cấu hình dùng một env và tối đa 2.000.800 timestep
   (5.002 episode × 400 bước) để episode trong log khớp với mốc GIF. `--timesteps`
   dừng theo tổng timestep được yêu cầu.
5. **Collision recovery**: va chạm nhận reward phạt, xe rollback về pose an toàn
   ngay trước bước va chạm và dừng vận tốc; episode tiếp tục để agent thử lại,
   chỉ kết thúc khi đỗ thành công hoặc hết 400 bước. Xe tăng/giảm tốc và đánh lái
   theo động học bicycle để chuyển động mượt hơn. Thống kê huấn luyện ghi tỉ lệ
   đỗ thành công và tỉ lệ episode có va chạm theo từng cửa sổ. Có thể chọn
   `normal` để giữ pose va chạm thay vì rollback.
6. **Live training 3D**: `run_3d.py --train-live` khởi tạo policy ngẫu nhiên,
   cập nhật PPO trong khi xe chạy; hệ số entropy giảm dần theo timestep và HUD
   hiển thị tiến độ, số lần đỗ và va chạm. Model lưu mỗi 10.000 bước và ở mốc
   hoàn tất. Khi chạy model đã train, viewer mặc định lấy mẫu hành động theo
   phân phối xác suất của policy như lúc train; dùng `--deterministic` để luôn
   chọn hành động có xác suất cao nhất.
7. **Curriculum 9 ô xuất phát**: trên map `VuongGoc`, xe xuất phát tại một trong
   9 ô ở hàng đường dưới cùng (đánh số 1–9 từ trái sang phải); giữ vị trí đó
   trong 50 episode rồi chọn ngẫu nhiên vị trí mới, không lặp ô của block trước.
   Viewer 3D đánh dấu số ô và làm nổi bật ô xuất phát hiện tại.
8. **GIF learning curve 3D**: chỉ có các mốc episode 10, 100, 300, 630;
   mỗi mốc xuất ba episode thực tế liên tiếp, tổng cộng tối đa 12 GIF
   (ví dụ `ep_630.gif`–`ep_632.gif`). Mỗi GIF được đồng bộ đúng 400 frame;
   nếu episode kết thúc sớm, cảnh cuối được giữ đến frame 400. Mốc chưa đạt
   được sẽ được báo và bỏ qua. Có thể chỉ định episode riêng bằng
   `--episodes 632 1000`; chế độ này chỉ xuất đúng các episode được chọn.
   Cấu hình `VuongGoc` cố định đích tại slot 2 (`target_slot: 2`) để so sánh
   tiến trình học trên cùng một ô đỗ. HUD ghi số
   episode, không nhầm với timestep train. Map không bị thay đổi.

## Cài đặt

```powershell
# Python 3.11 (đã có stable-baselines3)
.venv311\Scripts\python.exe -m pip install -r requirements.txt
```

## Chạy

```powershell
# Train trên map 21x21 (mặc định)
.venv311\Scripts\python.exe scripts\train_ppo.py

# Train cố định ô đỗ VuongGoc trong 50.000 bước
.venv311\Scripts\python.exe scripts\train_ppo.py --map-config configs\maps.json --map configs\maps.json --map-name VuongGoc --timesteps 50000 --episodes 0 --n-envs 1 --model-out models\run_fixed_slot_50000_steps\ppo_park_tiles

# Tiếp tục train tới khi gặp 3 episode đỗ thành công liên tiếp
.venv311\Scripts\python.exe scripts\train_ppo.py --map-config configs\maps.json --map configs\maps.json --map-name VuongGoc --timesteps 2000000 --episodes 5002 --n-envs 1 --stop-after-success-streak 3 --resume-model models\run_fixed_slot_50000_steps\ppo_park_tiles.zip --model-out models\run_fixed_slot_50000_steps\ppo_park_tiles

# Train ít bước để thử
.venv311\Scripts\python.exe scripts\train_ppo.py --timesteps 12000 --n-envs 1

# Chạy đúng 50.000 timestep với collision recovery trên map VuongGoc
.venv311\Scripts\python.exe scripts\train_ppo.py --map-config configs\maps.json --map configs\maps.json --map-name VuongGoc --timesteps 50000 --n-envs 1 --episodes 0 --collision-mode recovery --no-milestone-artifacts --no-record --model-out models\run_collision_recovery_50000\ppo_park_tiles

# So sánh hai reward shaping và xuất GIF song song
.venv311\Scripts\python.exe scripts\compare_reward_shaping.py

# So sánh collision recovery và normal; GIF chung ở output-dir\reward_comparison.gif
.venv311\Scripts\python.exe scripts\compare_collision_modes.py --map-config configs\maps.json --map configs\maps.json --map-name VuongGoc

# Chọn chế độ va chạm khi train hoặc chạy viewer 3D
.venv311\Scripts\python.exe scripts\train_ppo.py --collision-mode recovery
.venv311\Scripts\python.exe scripts\run_3d.py --collision-mode normal
# Chạy model với hành động lấy mẫu ngẫu nhiên (mặc định), hoặc ép chọn hành động xác suất cao nhất
.venv311\Scripts\python.exe scripts\run_3d.py --model models\run_fixed_slot_50000_steps\ppo_park_tiles.zip
.venv311\Scripts\python.exe scripts\run_3d.py --model models\run_fixed_slot_50000_steps\ppo_park_tiles.zip --deterministic
# In bảng PPO theo từng bước sau mỗi episode bằng model mặc định tương thích
.venv311\Scripts\python.exe scripts\run_3d.py --print-ppo-table --env 1

# Huấn luyện từ đầu và xem xe học trực tiếp trong 3D (đúng 50.000 timestep)
.venv311\Scripts\python.exe scripts\run_3d.py --train-live --map-config configs\maps.json --map configs\maps.json --map-name VuongGoc --timesteps 50000 --collision-mode recovery --seed 17

# Train lại trên map hiện tại đến đúng 50.000 timestep và ghi episode thực tế
.venv311\Scripts\python.exe scripts\train_ppo.py --map-config configs\maps.json --map configs\maps.json --map-name VuongGoc --timesteps 50000 --n-envs 1 --episodes 0 --collision-mode recovery --no-milestone-artifacts --model-out models\run_current_map_50000_recorded\ppo_park_tiles

# Tiếp tục model và log hiện có đến episode 9.002 (mỗi episode tối đa 400 bước)
.venv311\Scripts\python.exe scripts\train_ppo.py --map-config configs\maps.json --map configs\maps.json --map-name VuongGoc --timesteps 3546400 --n-envs 1 --episodes 9002 --collision-mode recovery --resume-model models\run_current_map_50000_recorded\ppo_park_tiles.zip --model-out models\run_current_map_50000_recorded\ppo_park_tiles

# Xuất GIF cho các mốc episode đã đạt được trong lần train slot cố định
.venv311\Scripts\python.exe scripts\export_progress_gifs_3d.py --map-config configs\maps.json --map configs\maps.json --map-name VuongGoc --output-dir models\run_fixed_slot_50000_steps\gifs --episodes-file models\run_fixed_slot_50000_steps\episodes --model models\run_fixed_slot_50000_steps\ppo_park_tiles.zip

# Chỉ xuất đúng episode 632 và 1000 từ cùng lần train
.venv311\Scripts\python.exe scripts\export_progress_gifs_3d.py --map-config configs\maps.json --map configs\maps.json --map-name VuongGoc --output-dir models\run_fixed_slot_50000_steps\gifs --episodes-file models\run_fixed_slot_50000_steps\episodes --model models\run_fixed_slot_50000_steps\ppo_park_tiles.zip --episodes 632 1000

# Đánh giá model đã train, lưu success rate và collision rate vào JSON
.venv311\Scripts\python.exe scripts\evaluate_ppo.py --map-config configs\maps.json --map configs\maps.json --map-name VuongGoc --model models\run_fixed_slot_50000_steps\ppo_park_tiles.zip --episodes 20 --seed 9000 --output models\run_fixed_slot_50000_steps\evaluation.json

# So sánh 3D hai mốc học bằng một lần nhấp trên Windows
scripts\run_pipeline.bat

# Chạy agent đã train
.venv311\Scripts\python.exe scripts\play_ppo.py --model models\ppo_park_21x21

# Demo Hybrid A* + Pure Pursuit (SPACE = plan, ENTER = follow, D = decoy, R = reset)
.venv311\Scripts\python.exe scripts\run_demo.py

# Chạy 2D và 3D với cùng seed, map, model và action mode
.venv311\Scripts\python.exe scripts\play_ppo.py --map-config configs\maps.json --map configs\maps.json --map-name VuongGoc --model models\run_fixed_slot_50000_steps\ppo_park_tiles.zip --seed 9000 --deterministic
.venv311\Scripts\python.exe scripts\run_3d.py --map-config configs\maps.json --map configs\maps.json --map-name VuongGoc --model models\run_fixed_slot_50000_steps\ppo_park_tiles.zip --seed 9000 --deterministic

# Sinh lại map JSON
.venv311\Scripts\python.exe scripts\make_map.py
```

### So sánh hai mốc học 3D bằng một lần nhấp (Windows)

Chạy `scripts\run_pipeline.bat`. Script chỉ mở hai viewer 3D cạnh nhau trên
map `VuongGoc`, cùng chế độ va chạm `recovery` và seed `17`:

1. Bên trái: checkpoint học sớm 10.000 bước, chạy Stoch để xe vẫn thử di chuyển.
2. Bên phải: phát lại các episode đỗ thành công đã ghi trong lần train cuối.

Pipeline không huấn luyện lại, đánh giá, hay xuất GIF; vì vậy mở nhanh và không
ghi đè model. Nó dùng sẵn `models\run_fixed_slot_50000_steps\`; cần có cả
`ppo_park_10000_steps.zip`, `ppo_park_tiles.zip` và thư mục `episodes`. Bản bên
phải phát lại liên tiếp các episode thành công thực tế, không lấy hành động mới
từ model. Khi xe đỗ thành công, ô đích chuyển xanh sáng trong lúc cảnh cuối được
giữ lại. Hai viewer có thể đóng riêng.

Lưu ý Windows: `SubprocVecEnv` cần chạy trong terminal thường (không bị sandbox
chặn named pipe). Nếu lỗi, dùng `--n-envs 1` (tự chuyển sang `DummyVecEnv`).

## Định dạng map JSON

```jsonc
{
  "grid": { "cols": 21, "rows": 21, "cell_size": 40 },  // world = 840x840 px
  "car": { "x": 100, "y": 720, "theta": 0.0,
           "length": 44, "width": 20, "wheelbase": 28 },
  "layout": ["#####################", "..."],           // '#' tường, '.' trống
  "obstacles": [ { "cx": 300, "cy": 150, "w": 140, "h": 40, "theta": 0.0 } ],
  "slots": [ { "cx": 520, "cy": 220, "w": 28, "h": 60, "theta": 1.5708 } ]
}
```

- Toạ độ tính bằng pixel, gốc trên-trái.
- Tường ở viền lưới được bỏ qua (World đã chặn biên); tường bên trong được gộp
  theo hàng thành OBB để raycast nhanh.
- `slots` là các ô đỗ; xe decoy được đặt đúng tâm slot, cùng hướng slot.

## Cấu hình chính (`configs/parking_21x21.yaml`)

| Khoá | Ý nghĩa |
|---|---|
| `map` | Đường dẫn map JSON |
| `training.decoy_count` | Số xe decoy (5) |
| `training.decoy_success_target` | Số success để đổi layout decoy (20) |
| `training.decoy_seed` | Seed cho layout decoy |
| `training.random_target_slot` | Chọn đích ngẫu nhiên trong slot trống (map mới: `true`; config cũ mặc định `false` = slot 0) |
| `training.success_dist` | Khoảng cách tâm xe ↔ tâm slot để tính success (15 px) |
| `training.success_theta_deg` | Sai lệch hướng tối đa để tính success (20°) |
| `training.start_jitter` | Random hoá vị trí/hướng xuất phát |
| `training.start_position_tiles` | Danh sách ô xuất phát `[row, col]`; thứ tự danh sách là số hiển thị 1–9 |
| `training.start_position_resample_episodes` | Số episode giữ một ô xuất phát trước khi random ô khác (50) |
| `training.target_successes_before_switch` | Số lần đỗ thành công tại ô hiện tại trước khi chọn ô đích khác (30) |
| `training.log_every_steps` | Chu kỳ in mean/std (10.000) |
| `training.target_return` | (Tuỳ chọn) chỉ dùng khi chạy legacy `--episodes 0` |
| `training.target_window` | Số episode lấy trung bình khi dùng `target_return` |
| `training.extra_episodes` | Số episode chạy thêm sau khi đạt target return |
| `training.model_out` | Đường dẫn model lưu cuối |
| `ppo.*` | Siêu tham số PPO |

## Cấu trúc

```
mapark/
  car.py            # bicycle model
  world.py          # world, slot, decoy, va chạm
  sensors.py        # 8 tia cảm biến ego-centric
  map_loader.py     # nạp map JSON -> World
  rl_env.py         # Gymnasium env (13 obs, 6 action)
  callbacks.py      # in thống kê, log mốc spawn/respawn decoy
  path_follower.py  # pure pursuit
render2d/app.py     # vẽ map/sensor/path + demo
scripts/            # train / play / demo / make_map
configs/            # default.yaml (kiểu cũ), parking_21x21.yaml
maps/               # map JSON 21x21
```
