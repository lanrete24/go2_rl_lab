# Go2 RL Lab

基于 **Genesis 物理引擎 + RSL-RL (PPO)** 的 Unitree Go2 四足机器狗强化学习实验项目，打通了 **本机 WSL2（实时 3D 交互仿真与语音控制）+ 远程 Linux GPU（大规模并行训练）** 双机工作流，包含：

- **复杂混合地形跑酷与按需跳跃**：36m×36m 台阶、金字塔台阶、离散石块与波浪地形，支持最高 `2.0 m/s` 冲刺、防偏航直线行走、平稳站定与空格键按需高跳。
- **三种步态学习方法同地形对照**：
  1. **基线（无步态约束）** `runs/go2_parkour_v4`：自然涌现四足弹跳。
  2. **方法 1+2（对角小跑时钟 + 物理能耗正则）** `runs/go2_trot_parkour_v2`：对角节律最工整、能耗最低。
  3. **方法 3（纯 AMP 对抗运动先验）** `runs/go2_amp_parkour_v4`：无手工步态时钟，从真实犬类动捕对抗学习涌现自然小跑，同时具备对称站定、四足平移与原地转圈。
- **WSL2 原生语音控制 + DeepSeek API 对话与动作规划**：`ffmpeg` 直采 WSLg 麦克风 + CPU `int8` `faster-whisper` 离线中文识别 + DeepSeek Function Calling + Windows 原生 WASAPI 零卡顿语音播报，并保留终端文字输入与键盘最高优先级接管。
- **8 项物理特技动作热切换**：整合 Genesis 官方单/双后空翻与基于开源舞蹈动捕训练的 6 合 1 物理平衡 RL 特技（鬼步舞、旋转跳、摇摆舞、三足挥手打招呼、鞠躬/伸懒腰、坐下），支持语音多步串联与历史模型全兼容。

---

## 核心预训练模型（仓库已内置，克隆后可直接运行）

| 模型目录 | 方法 / 定位 | 关键表现（混合障碍地形，0 摔倒） |
| :--- | :--- | :--- |
| **`runs/go2_amp_parkour_v4`** | **方法 3：纯 AMP 旗舰版（推荐）** | 无手工时钟，`1.2 m/s` 偏航 `-2.3°` / 对角小跑 `60.4%` / 髋外偏 `3.2°`；平移/转圈四足抬腿 `6–13 cm`；走停对称回正；空格跳 `0.67 m` |
| **`runs/go2_trot_parkour_v2`** | **方法 1+2：对角时钟 + 能耗正则** | 对角小跑 `73.6%–77.6%`、最省电（`178–280 W`）、开环走直线极稳；空格跳 `0.68 m` |
| **`runs/go2_parkour_v4`** | **基线对照版（无步态约束）** | 自然涌现四足弹簧跳（`all4_air` 31–47%），用于与自然犬类步态效果对比 |
| **`runs/go2_dance_skills`** | **6 合 1 物理平衡舞蹈与互动特技** | 关节模仿率 `95.0%`、足端模仿 `95.9%`、100% 零摔倒（`hopturn` / `runningman` / `sidestep_dance` / `wave` / `bow` / `sit`） |
| **`assets/skills/backflip/`** | **Genesis 官方后空翻策略** | `single.pt` 单后空翻（`0.77 m` / `-358°` / 0 摔倒）与 `double.pt` 双后空翻 |

---

## 快速开始（WSL2 Ubuntu 22.04）

### 1. 安装依赖

```bash
conda create -n go2_rl python=3.11 -y
conda activate go2_rl
pip install -e .
# 如需语音识别、DeepSeek API 与 TTS 播报：
pip install openai edge-tts faster-whisper python-dotenv
```

> **WSL2 CUDA 提示**：若运行 Genesis 报 `Arch=[Arch.cuda] is not supported`，请确保 `export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"`。

### 2. 配置 DeepSeek API Key（可选，用于完整语音对话与复杂动作规划）

```bash
cp .env.example .env
# 编辑 .env 填入你的 DEEPSEEK_API_KEY（不填也可使用离线基础动作词）
```

### 3. 一键启动 3D 交互试玩（键盘 + 语音 + 终端文字 + 8 项特技）

```bash
# 推荐：纯 AMP 旗舰模型 + 键盘 + WSL2 语音 + 终端文字输入
python scripts/play.py --exp-name go2_amp_parkour_v4 --keyboard --voice

# 仅使用终端文字输入（不开麦克风、秒启动；加 --no-tts 可静音）
python scripts/play.py --exp-name go2_amp_parkour_v4 --keyboard --text

# 对比方法 1+2 与基线模型
python scripts/play.py --exp-name go2_trot_parkour_v2 --keyboard --voice
python scripts/play.py --exp-name go2_parkour_v4 --keyboard --voice
```

**交互方式**：
- **键盘（最高安全优先级，随时打断语音动作）**：`↑` 慢走/小跑（最高 `1.4 m/s`）、双击 `↑` 冲刺（最高 `2.0 m/s`）、`↓` 后退、`←/→` 转向（松手自动锁定直行航向）、`Q/E` 左右平移、`Space` 跳跃、`Backspace` 复位。
- **语音 / 终端自然语言示例**：
  - `介绍一下你自己`（DeepSeek 语音对话）
  - `转个圈`（自动拆分为 `turn(+180°) -> turn(+180°)`）
  - `给我来个后空翻`
  - `先跳一段鬼步舞，再跟我打个招呼`
  - `往前小跑两秒，停下来伸个懒腰再坐下`
- **终端快捷命令**：`/stop` `/jump` `/reset` `/backflip` `/double` `/dance` `/hopturn` `/sidestep` `/wave` `/bow` `/sit` `/mute` `/clear`。

---

## 训练与双机协作

### 本地或单机训练

```bash
# 1. 重定向真实犬类动捕与舞蹈动捕（assets/motions/ 已附带预生成数据，需要重算时运行）
python scripts/prepare_amp_motions.py
python scripts/prepare_skill_motions.py

# 2. 训练方法 3（AMP 旗舰模型）
python scripts/train.py --config configs/go2_amp_parkour_v4.yaml --exp-name go2_amp_parkour_v4 --num-envs 2048 --export-onnx

# 3. 训练方法 1+2（对角小跑时钟 + 能耗正则）
python scripts/train.py --config configs/go2_trot_parkour.yaml --exp-name go2_trot_parkour --num-envs 2048 --export-onnx

# 4. 训练 6 合 1 物理平衡舞蹈与特技策略
python scripts/train.py --config configs/go2_dance_skills.yaml --exp-name go2_dance_skills --num-envs 2048 --export-onnx
```

### 远程 GPU 服务器双机工作流

在项目根目录创建 `.env.remote`（已列入 `.gitignore`）：

```bash
REMOTE_HOST=<your-ssh-host-alias>
REMOTE_DIR=/path/to/remote/go2_rl_lab
REMOTE_PYTHON=/path/to/remote/envs/go2_rl/bin/python
```

随后可使用 [scripts/remote.sh](scripts/remote.sh)：

```bash
./scripts/remote.sh sync                                              # 同步代码与轻量数据
./scripts/remote.sh train go2_amp_parkour_v4 2048 1600 configs/go2_amp_parkour_v4.yaml
./scripts/remote.sh tb 6006                                           # 转发远程 TensorBoard
./scripts/remote.sh pull go2_amp_parkour_v4 model_1599.pt             # 仅拉取所需权重
./scripts/remote.sh status                                            # 查看远程 GPU 状态
```

---

## 项目目录结构

```text
go2_rl_lab/
├── src/go2_rl/
│   ├── envs/          # Go2ParkourEnv / Go2SkillsEnv / Go2VelocityEnv / Go2JumpEnv / Terrain
│   ├── imitation/     # AMPMotionLoader / AMPDiscriminator (LSGAN + R1) / MotionLib
│   ├── skills/        # SkillManager（8 项空翻/舞蹈/互动特技运行时 PD 热切换）
│   ├── voice/         # WSL2 音频采集 & WASAPI 播报 / faster-whisper / DeepSeek / 动作队列
│   ├── utils/         # 零倾角第三人称相机 / 原生键盘控制 / YAML 配置工具
│   └── sim2sim/       # MuJoCo ONNX Sim2Sim 验证脚手架
├── scripts/           # train.py / play.py / prepare_*_motions.py / remote.sh / export_onnx.py
├── configs/           # 全阶段训练与环境 YAML 配置
├── assets/            # 开源犬类 & 舞蹈动捕 (.txt / Go2 .npz) + 官方后空翻权重
├── runs/              # 4 组核心可即用预训练权重（.pt + .onnx + config.yaml）
└── docs/              # 全流程工程踩坑与解决方案复盘（docs/troubleshooting_summary.md）
```

详细的问题排查与演进复盘请参阅：[docs/troubleshooting_summary.md](docs/troubleshooting_summary.md)。
