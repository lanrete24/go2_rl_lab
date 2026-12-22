# Unitree Go2 RL 项目全流程问题与解决方案总结

本文系统梳理了从 **WSL2 + 远程 RTX 3080 双机搭建**、**多地形跑酷与跳跃**、**自然犬类步态（方法 1+2 vs 方法 3 AMP）**，到 **WSL2 语音控制 + DeepSeek API + 8 项物理特技** 全过程中遇到的典型工程/算法问题及其根因与解决方案。

```mermaid
flowchart LR
    A["1. 双机与环境搭建"] --> B["2. PPO 基础收敛与防偏航"]
    B --> C["3. 交互控制与相机优化"]
    C --> D["4. 自然步态：方法 1+2"]
    D --> E["5. 自然步态：方法 3 (AMP)"]
    E --> F["6. WSL2 语音 + DeepSeek + TTS"]
    F --> G["7. 360° 转圈与 8 项物理特技"]
```

---

## 一、双机环境、驱动与框架兼容问题

| 问题现象 | 根因分析 | 解决方案 |
| :--- | :--- | :--- |
| **WSL2 运行 Genesis 报 `Arch=[Arch.cuda] is not supported`** | WSL2 的 CUDA 驱动库 `libcuda.so` 位于 `/usr/lib/wsl/lib`，默认未加入 `LD_LIBRARY_PATH`。 | 在本地 `go2_rl` Conda 环境的 `etc/conda/activate.d/wsl_cuda.sh` 中自动注入 `LD_LIBRARY_PATH="/usr/lib/wsl/lib:$LD_LIBRARY_PATH"`。 |
| **远程 3080 为公用实验室主机，存在误改环境与磁盘风险；本地 D 盘仅剩 ~80 GB** | 公共机器有其他项目环境（`Aero-ARiADNE`、`env_isaaclab`）；完整训练日志与中间 checkpoint 体积较大。 | 远程所有代码与独立 Conda 环境严格隔离在 `/home/marmotlab/lanrete/` 下，不动任何全局配置；通过 [remote.sh](../scripts/remote.sh) 训练后**仅拉取** `config.yaml`、最终 `model_*.pt` 和 `policy.onnx`（每次 ~8 MB）。 |
| **`.env.remote` 中 `REMOTE_DIR=~/lanrete/...` 同步到错误路径** | 本地 `source .env.remote` 时 `~` 在本地被展开成了 `/home/lanrete/...` 而非远程 `/home/marmotlab/...`。 | `.env.remote` 中全部改用远程绝对路径 `/home/marmotlab/lanrete/...`；同时在 `remote.sh` 排除 `.env` 防止本地 API Key 同步到公用主机。 |
| **远程大文件下载慢/校验失败，且 `torch` 自动升级到 `2.15 (cu13)` 报错** | 远程主机位于新加坡，走国内源极慢；远程驱动 `580.82` 不支持 CUDA 13。 | 切回官方 PyPI 源，锁定 `torch==2.10.0`（`cu128`），大包采用分块校验下载确保 SHA256 一致。 |
| **Genesis 1.4.5 与 `rsl-rl-lib 6.1.0` 接口不匹配** | Genesis `ViewerOptions` 用 `refresh_rate`（非 `max_FPS`）；`RigidOptions` 不可与 `SimOptions` 重复设 `dt`；`go2.urdf` 将固定足端合并到 `*_calf`；`rsl-rl 6.x` 要求 `VecEnv` 返回 `TensorDict`。 | 按新版 API 统一封装环境；用 `calf_pos + transform_by_quat([0,0,-0.213], calf_quat)` 精确计算足端世界坐标；返回前对 `TensorDict` 执行 `.clone()` 避免原地覆盖。 |
| **启动提示 `Mesh is not watertight` / `qpos0 exceeds joint limits`** | 宇树官方 URDF 视觉网格非水密且零位关节角落在小腿限位外。 | 经核实属于 Genesis 加载 `go2.urdf` 时的正常提示，不影响刚体碰撞与物理仿真。 |

---

## 二、RL 基础收敛、站立与防偏航问题

| 问题现象 | 根因分析 | 解决方案 |
| :--- | :--- | :--- |
| **早期本地试训 Go2 原地上下抽搐、完全没有前向速度 `vx`** | 1) `rsl-rl` 的 `schedule: adaptive` 在 12-DOF 上按维度求和计算 KL，导致学习率迅速锁死到 `1e-5`；2) 盲走策略缺少特权信息，难以跨越地形；3) 初始步数过少。 | 1) 改为 **Asymmetric Actor-Critic**（Actor 用 5 帧本体历史，Critic 额外读取真实线速度与地形高程扫描）；2) 全面改用 `schedule: fixed`（`lr = 0.00025~0.0004`）；3) 迁移到远程 RTX 3080（`75,000~140,000 steps/s`）充分训练。 |
| **`feet_slip` 偶尔出现 `-232.7` 极端负值尖峰** | 环境复位瞬间机器人瞬移回出生点，有限差分 `(new_feet_pos - old_feet_pos) / dt` 产生极大虚假足端速度。 | 在 [go2_parkour_env.py](../src/go2_rl/envs/go2_parkour_env.py) `reset_idx(done_ids)` 后立即刷新 `feet_pos[done_ids]` 并将 `feet_vel[done_ids]` 清零。 |
| **只给 `vx` 指令时 Go2 沿 y 轴漂移、走不直** | 随机速度采样中纯直线占比低，且 `ang_vel_sigma` 过宽、缺少专门的直行横向/偏航惩罚。 | 新增 `_reward_straight_line_drift`、收窄 `ang_vel_sigma` 至 `0.06~0.08`、提高纯直线采样占比至 `32%~35%`；在键盘与语音控制器中加入松键自动航向锁定（`heading lock`）。 |
| **静止无输入时一直原地小跳（`v2`），加大惩罚后又变成四肢劈叉瘫倒（`v3`）** | `only_positive_rewards: true` 会将总奖励截断在 `0.0`：只加重负惩罚会导致梯度全零；且 `foot_clearance` 未屏蔽静止状态。 | 设计正向 `stand_pose`（综合姿态、水平度、高度、静止度）配合温和负惩罚 `stand_still`，并将 `foot_clearance` 严格门控在运动状态，实现静止倾角 `< 0.6°`、抬脚 `< 1 mm`。 |

---

## 三、交互控制与第三人称视觉问题

| 问题现象 | 根因分析 | 解决方案 |
| :--- | :--- | :--- |
| **转弯后第三人称相机画面出现明显横滚倾角（地平线歪斜）** | Genesis 的 `set_camera_pose(pos=..., lookat=...)` 内部会覆盖相机自身的 `_camera_up` 向量，转向时累计横滚漂移。 | 在 [camera.py](../src/go2_rl/utils/camera.py) 中直接用 `pos_lookat_up_to_T(cam_pos, lookat, [0, 0, 1])` 显式构造 4×4 位姿矩阵并传入 `pose=`，经 720°+ 旋转验证倾角漂移为 `0.00e+00`。 |
| **回放试玩每隔 20 秒自动重置回原点** | 训练环境设定的 `episode_length_s = 20.0` 超时复位在推理回放时同样生效。 | 在所有环境类中增加 `eval_mode=True` 开关，交互回放时关闭 `time_outs` 复位，仅在真正摔倒或按 `Backspace` 时复位。 |
| **键盘按键与 Genesis 默认快捷键冲突，且长按触发系统连发导致误判双击冲刺** | Genesis `DefaultControlsPlugin` 占用了 `W/A/S/D` 等键；OS 键盘按住会连续触发 `PRESS` 事件。 | 在 [keyboard.py](../src/go2_rl/utils/keyboard.py) 改用无冲突键位（方向键 + `Q/E` + `Space` + `Backspace`），并通过 `_pressed` 集合过滤重复 `PRESS`，稳定实现单按 `1.4 m/s` 小跑、双击 `↑` `2.0 m/s` 冲刺。 |

---

## 四、自然犬类步态优化：方法 1+2 与方法 3（AMP）

### 1. 方法 1+2（对角小跑时钟 + 物理能耗正则）

| 问题现象 | 根因分析 | 解决方案 |
| :--- | :--- | :--- |
| **基线模型（`go2_parkour_v4`）学会的是四足弹簧跳（`all4_air` 达 31–47%）** | 无步态约束时四足同蹬最容易跨台阶且推力大。 | 引入速度自适应对角相位时钟 `(FR+RL) vs (FL+RR)`、禁止行走期四足同离地及机械功率/力矩正则（[go2_trot_parkour.yaml](../configs/go2_trot_parkour.yaml)），对角小跑占比跃升至 `67–78%`，功耗下降 ~30%。 |
| **初版小跑策略髋关节外八（`12.2°`）且空格高跳未充分唤醒** | 早期 `hip_pos` 权重偏温和，且自动跳跃间隔偏长（`5–9s`），跳跃梯度占比偏低。 | 二阶段精调 `go2_trot_parkour_v2`：加大 `hip_pos (-1.8)`、缩短训练跳跃间隔至 `[3.5, 5.5]s` 并加重起跳/滞空奖励，巡航外八降至 `6.9°`，原地/行进空格跳均达 `0.58–0.68 m`。 |

### 2. 方法 3（AMP 对抗运动先验）的 4 次关键攻关

| 阶段 / 问题现象 | 根因分析 | 解决方案 |
| :--- | :--- | :--- |
| **① 动捕与机器人几何域差（A1 vs Go2 连杆长度差 ~6.5%）** | 开源真实犬类动捕（`escontra/AMP_for_hardware`）基于 Unitree A1，足端坐标比 Go2 短 `1.7–3.7 cm`，直接训练会导致判别器瞬间识别真假。 | 在 [prepare_amp_motions.py](../scripts/prepare_amp_motions.py) 中用 Genesis `go2.urdf` 正向运动学重算每帧 Go2 精确足端位置，补充左右镜像翻转消除偏航偏差，并做 1.3× 疾跑步频增广。 |
| **② 41 维 AMP 状态导致判别器过拟合饱和（`D = ±0.92`，`amp_style` 跌至 `0.18`）** | 41 维包含平地 `rel_z`、竖直速度和易受刚体接触脉冲影响的 `dof_vel`，判别器靠“平地动捕 vs 台阶仿真”的噪声轻易作弊。 | 精简为 **24 维地形无关肢体帧对**（`dof_pos(12) + feet_pos_base(12)`），判别器收紧为 `[256, 128]` + 强 R1 梯度惩罚 `grad_pen=10.0` + 归一化噪声 `0.05`（[amp_discriminator.py](../src/go2_rl/imitation/amp_discriminator.py)），全程稳定在 `D = ±0.50` 健康博弈点。 |
| **③ 策略陷入“原地站立摸鱼 + 等空格跳”局部最优（实测 `vx = 0.00`）** | 缺少参考状态初始化（RSI），且静止姿态也能骗到部分风格奖励，加上过高的早期跳跃奖励导致策略拒绝迈步。 | 接入正统 **AMP 参考状态初始化（`rsi_prob=0.50`）**（[amp_motion_loader.py](../src/go2_rl/imitation/amp_motion_loader.py)）、对风格奖励加严苛速度门控 `exp(-vel_err / 0.60)`、放宽 `tracking_sigma=0.35`，成功在不加手工步态时钟的情况下涌现自然犬类小跑。 |
| **④ 左右平移/转圈姿势难看、右后腿（RR）翘起 `-32°~-57°`、走停四肢不回正** | 1) 前向小跑 AMP 误作用于纯平移，反向惩罚侧移；2) 关掉平移/转圈 AMP 后缺少抬脚奖励，且 `v1` 遗留的不对称局部最优靠小学习率续训抹不掉；3) 停步瞬间即强惩罚抬脚，机器狗不敢迈出回正步。 | 1) AMP 严格门控在 `vx >= 0.25`；2) 非前向平移/转圈新增 `non_fwd_foot_clearance`、`non_fwd_feet_air_time`、`non_fwd_posture` 与单腿悬空超时惩罚 `leg_air_timeout (-6.0)`；3) 静止奖励加入左右对称约束并允许错脚时迈出回正步后再锁死静止；4) 从第 0 轮干净从头训练 **`go2_amp_parkour_v4`**（[go2_amp_parkour_v4.yaml](../configs/go2_amp_parkour_v4.yaml)），彻底根治翘腿，平移/转圈四足清晰抬腿 `6–13 cm`，走停前后左右腿镜像对称误差仅 `0.3°–2°`。 |

---

## 五、WSL2 语音模块、DeepSeek API 与 8 项物理特技

| 问题现象 | 根因分析 | 解决方案 |
| :--- | :--- | :--- |
| **语音识别/大模型推理不能拖慢 50 Hz 物理仿真，且需避免抢占显存与回声自激** | 同步调用 ASR/LLM/TTS 会让仿真卡死数秒；GPU 版 Whisper 会和 Genesis 争抢显存；播报声会被麦克风重新录入。 | 在 [assistant.py](../src/go2_rl/voice/assistant.py) 采用完全异步后台线程 + 线程安全 `VoiceMotionController` 动作队列；用 CPU `int8` `faster-whisper`（实测 `497 ms`）+ `ffmpeg -f pulse` 直采 WSLg 麦克风 + 半双工 `is_speaking` 静音锁 + `< 10 ms` 本地急停快速通道，且键盘随时拥有最高安全打断优先级。 |
| **TTS 语音输出严重卡顿，“几乎一帧一帧输出”** | `ffplay` 走 SDL2 极小缓冲（~20 ms）且需对 `edge-tts` 的 `24 kHz 单声道 MP3` 实时重采样；同时与 WSLg 麦克风采集、Genesis 3D 渲染挤占同一条 WSLg RDP 通道，引发持续欠载。 | 在 [audio_io.py](../src/go2_rl/voice/audio_io.py) 中，WSL2 环境下将 MP3 转为 `48 kHz 立体声 WAV`，经由常驻 Windows PowerShell `SoundPlayer` 进程一次性加载到 Windows 内存走 **Windows 原生 WASAPI 直通**播放（彻底绕开 WSLg RDP 音频桥接），实现零卡顿；原生 Linux 下回退为 `ffmpeg -f pulse -buffer_duration 250`。 |
| **语音说“转个圈”输出 `turn(+360°)` 但 Go2 原地不动** | `turn_deg` 对目标偏航角做了 `[-π, +π]` 包裹，导致 `+360°` 与当前朝向重合、误差瞬间为 `0°`；同时部分 AMP 策略纯 `vx=0` 起步转向偏慢。 | 在 [motion_queue.py](../src/go2_rl/voice/motion_queue.py) 中自动将任意 `> 180°` 的转向拆分为多个 `180°` 半圈，改用**连续累加增量偏航角**消除 ±180° 符号跳变，并加入自适应微步辅助。 |
| **如何安全加入空翻、跳舞等特技且兼容最早的平地/基线模型** | 速度跟踪策略本身无法完成空中翻转或三足平衡挥手；早期模型（`kp=20, scale=0.25`）与跑酷/空翻模型（`kp=28/70`）PD 参数不同。 | 整合 Genesis 官方开源 `single.pt` / `double.pt` 后空翻与在 RTX 3080 上基于开源动捕训练的 6 合 1 物理平衡特技策略 `go2_dance_skills`（`hopturn`、`runningman`、`sidestep_dance`、`wave`、`bow`、`sit`，关节模仿 `95.0%`、0 摔倒）；通过 [skill_manager.py](../src/go2_rl/skills/skill_manager.py) 在特技起止时**自动保存、热切换并还原**环境的 `kp/kd/action_scale` 与倾角终止阈值，实现包括最早模型在内的全系列模型无缝复用。 |

---

## 六、最终可用模型速查

| 定位 | 模型目录 | 核心特色 | 启动命令 |
| :--- | :--- | :--- | :--- |
| **纯 AMP 旗舰版（推荐）** | `runs/go2_amp_parkour_v4` | 无手工步态时钟、纯真实犬类动捕小跑、四足对称回正、平移/转圈与空格跳全面均衡 | `python scripts/play.py --exp-name go2_amp_parkour_v4 --keyboard --voice` |
| **方法 1+2 省电规整版** | `runs/go2_trot_parkour_v2` | 对角时钟节律最工整、能耗最低（`178–280 W`）、开环走直线极稳 | `python scripts/play.py --exp-name go2_trot_parkour_v2 --keyboard --voice` |
| **基线对照版** | `runs/go2_parkour_v4` | 无步态约束（自然涌现四足弹跳），用于与自然步态对比 | `python scripts/play.py --exp-name go2_parkour_v4 --keyboard --voice` |
| **最早平地对照版** | `runs/go2_rtx3080` | 纯平地速度跟踪，同样兼容语音、DeepSeek 与全部 8 项物理特技 | `python scripts/play.py --exp-name go2_rtx3080 --keyboard --voice` |
