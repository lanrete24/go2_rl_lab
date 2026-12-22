"""DeepSeek API conversational + Function Calling motion planner for Unitree Go2.

Features:
- Instant local reflex fast-path (<10 ms) for safety stops ("停/别动/stop") & quick single-word jump/reset.
- DeepSeek (`deepseek-chat`) OpenAI-compatible Function Calling to simultaneously hold natural
  multi-turn conversation AND translate complex Chinese/English instructions into multi-step MotionSteps.
- Graceful offline rule-based motion fallback if DEEPSEEK_API_KEY is not configured yet.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .motion_queue import MotionStep

SYSTEM_PROMPT = (
    "你是宇树 Unitree Go2 四足机器狗的具身智能语音助手，当前正运行在 Genesis 物理仿真环境中。\n"
    "你可以：\n"
    "1. 与用户进行自然、友好、简洁的中文或英文对话（回复尽量控制在 1-3 句口语，适合语音播报，避免使用 Markdown 符号和列表）。\n"
    "2. 当用户发出移动、转向、跑跳、空翻、跳舞、打招呼、鞠躬/伸懒腰、坐下、停止、复位等控制意图时，调用工具 `execute_motion_plan` 生成一个或多个按顺序执行的动作步骤，并在 `reply` 字段中给出简短自然的口语回应。\n"
    "运动与特技参数参考：\n"
    "- 慢走: vx=0.6~0.8；正常小跑: vx=1.1~1.4；全速冲刺/奔跑: vx=1.8~2.0；后退: vx=-0.6~-0.8\n"
    "- 左侧移: vy=+0.4；右侧移: vy=-0.4\n"
    "- 原地转向指定角度用 action='turn_deg'（正角度左转，负角度右转；注意：转一圈 360° 必须拆成两个 180° 步骤，例如 [turn_deg(180), turn_deg(180)]！）\n"
    "- 边走边转用 action='move' 同时设置 vx 和 wz（正左负右）\n"
    "- 跳跃用 action='jump'（若要边跑边跳，可先 move 再 jump 并在 jump 里带上相同 vx）\n"
    "- 特技与舞蹈用 action='skill' 并指定 skill_name：\n"
    "  * 'backflip': 单后空翻（翻跟头/空翻默认选这个）\n"
    "  * 'double_backflip': 连续双后空翻\n"
    "  * 'runningman': 鬼步舞/太空步（用户说'跳舞/跳支舞'时可优先选它或 hopturn / sidestep_dance）\n"
    "  * 'hopturn': 街舞旋转跳\n"
    "  * 'sidestep_dance': 左右摇摆舞\n"
    "  * 'wave': 抬右前爪打招呼/挥手/握手/拜年\n"
    "  * 'bow': 鞠躬致意/伸懒腰\n"
    "  * 'sit': 乖巧坐下\n"
    "- 若用户没说移动持续时间，默认 duration_s=2.5 秒（绝不无限前进）。\n"
    "- 纯聊天、问答、闲聊时不要调用工具，直接自然回复即可。"
)

MOTION_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "execute_motion_plan",
            "description": "按顺序控制 Go2 机器狗执行一个或多个运动/舞蹈/空翻/互动特技动作，并附带一句口语回复。",
            "parameters": {
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "description": "按执行顺序排列的动作列表",
                        "items": {
                            "type": "object",
                            "properties": {
                                "action": {
                                    "type": "string",
                                    "enum": ["move", "turn_deg", "jump", "skill", "stop", "reset"],
                                },
                                "skill_name": {
                                    "type": "string",
                                    "enum": [
                                        "backflip",
                                        "double_backflip",
                                        "hopturn",
                                        "runningman",
                                        "sidestep_dance",
                                        "wave",
                                        "bow",
                                        "sit",
                                    ],
                                    "description": "action='skill' 专用：要执行的空翻/舞蹈/互动特技名称",
                                },
                                "vx": {
                                    "type": "number",
                                    "description": "前后线速度 m/s，范围 [-0.8, 2.0]，前正后负",
                                },
                                "vy": {
                                    "type": "number",
                                    "description": "左右横移速度 m/s，范围 [-0.45, 0.45]，左正右负",
                                },
                                "wz": {
                                    "type": "number",
                                    "description": "偏航角速度 rad/s，范围 [-1.2, 1.2]，左转正右转负",
                                },
                                "angle_deg": {
                                    "type": "number",
                                    "description": "turn_deg 专用：原地旋转角度（度），单步不超过 180°，转一圈请拆成两个 180°",
                                },
                                "duration_s": {
                                    "type": "number",
                                    "description": "动作持续秒数，范围 [0.3, 10.0]，默认 2.5",
                                },
                            },
                            "required": ["action"],
                        },
                    },
                    "reply": {
                        "type": "string",
                        "description": "给用户的简短自然中文/英文口语回应，用于语音播报",
                    },
                },
                "required": ["steps", "reply"],
            },
        },
    }
]


class DeepSeekGo2Agent:
    """Conversational DeepSeek brain + fast-path reflex parser for Go2."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = "deepseek-chat",
        max_history_turns: int = 10,
        project_root: str | Path | None = None,
    ) -> None:
        root = Path(project_root) if project_root else Path.cwd()
        load_dotenv(root / ".env", override=False)

        self.api_key = (api_key or os.getenv("DEEPSEEK_API_KEY") or "").strip()
        self.base_url = (base_url or os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").strip()
        self.model = model
        self.max_history_turns = int(max_history_turns)
        self.history: list[dict[str, Any]] = []

        self._client = None
        if self.api_key:
            from openai import OpenAI

            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=20.0)

    @property
    def llm_enabled(self) -> bool:
        return self._client is not None

    def clear_history(self) -> None:
        self.history.clear()

    def _trim_history(self) -> None:
        max_msgs = self.max_history_turns * 3
        if len(self.history) > max_msgs:
            # Ensure trimmed history starts cleanly at a user message
            trimmed = self.history[-max_msgs:]
            while trimmed and trimmed[0].get("role") != "user":
                trimmed.pop(0)
            self.history = trimmed

    @staticmethod
    def _fast_reflex(text: str) -> tuple[str, list[MotionStep]] | None:
        """Ultra-low-latency (<10 ms) safety reflex for unambiguous single-intent stop/jump/reset."""
        t = re.sub(r"[\s，。！？!?,.\-~]+", "", text.lower())
        if not t:
            return None
        if t in {"停", "停下", "停止", "别动", "站住", "立正", "刹车", "stop", "halt", "freeze"}:
            return "好的，立刻停下。", [MotionStep(action="stop")]
        if t in {"跳", "跳一下", "起跳", "跳起来", "蹦一下", "jump", "hop"}:
            return "起跳！", [MotionStep(action="jump", duration_s=1.05)]
        if t in {"复位", "重置", "回原点", "回到原点", "reset"}:
            return "好的，回到原点。", [MotionStep(action="reset")]
        return None

    @staticmethod
    def _offline_fallback(text: str) -> tuple[str, list[MotionStep]]:
        """Basic keyword fallback when DEEPSEEK_API_KEY is not set."""
        t = text.lower()
        steps: list[MotionStep] = []
        if any(k in t for k in ["双后空翻", "两圈空翻", "double backflip", "double flip"]):
            steps.append(MotionStep(action="skill", skill_name="double_backflip"))
            reply = "离线模式：准备双后空翻！"
        elif any(k in t for k in ["后空翻", "空翻", "翻跟头", "backflip", "flip"]):
            steps.append(MotionStep(action="skill", skill_name="backflip"))
            reply = "离线模式：看我来个后空翻！"
        elif any(k in t for k in ["鬼步舞", "太空步", "runningman"]):
            steps.append(MotionStep(action="skill", skill_name="runningman"))
            reply = "离线模式：给你来一段鬼步舞！"
        elif any(k in t for k in ["旋转跳", "街舞", "hopturn"]):
            steps.append(MotionStep(action="skill", skill_name="hopturn"))
            reply = "离线模式：旋转跳来啦！"
        elif any(k in t for k in ["摇摆舞", "摇摆", "sidestep"]):
            steps.append(MotionStep(action="skill", skill_name="sidestep_dance"))
            reply = "离线模式：左右摇摆舞走起！"
        elif any(k in t for k in ["跳舞", "跳支舞", "跳个舞", "蹦迪", "dance"]):
            steps.append(MotionStep(action="skill", skill_name="runningman"))
            reply = "离线模式：音乐响起，给你跳支舞！"
        elif any(k in t for k in ["打招呼", "挥手", "招手", "伸爪", "握手", "拜年", "wave", "hello paw"]):
            steps.append(MotionStep(action="skill", skill_name="wave"))
            reply = "离线模式：你好呀，给你挥挥爪子！"
        elif any(k in t for k in ["鞠躬", "伸懒腰", "趴下伸展", "行礼", "bow", "stretch"]):
            steps.append(MotionStep(action="skill", skill_name="bow"))
            reply = "离线模式：舒舒服服伸个懒腰！"
        elif any(k in t for k in ["坐下", "乖乖坐", "sit"]):
            steps.append(MotionStep(action="skill", skill_name="sit"))
            reply = "离线模式：好的，乖乖坐下。"
        elif any(k in t for k in ["冲刺", "快跑", "全速", "奔跑", "sprint", "run fast"]):
            steps.append(MotionStep(action="move", vx=1.9, duration_s=2.5))
            reply = "离线模式：全速冲刺两秒半。"
        elif any(k in t for k in ["前进", "往前", "向前", "小跑", "走两步", "forward", "walk"]):
            steps.append(MotionStep(action="move", vx=1.2, duration_s=2.5))
            reply = "离线模式：向前小跑两秒半。"
        elif any(k in t for k in ["后退", "往后", "倒退", "back"]):
            steps.append(MotionStep(action="move", vx=-0.6, duration_s=2.0))
            reply = "离线模式：向后退两秒。"
        elif any(k in t for k in ["左转", "向左转", "turn left"]):
            steps.append(MotionStep(action="turn_deg", angle_deg=90.0))
            reply = "离线模式：向左转九十度。"
        elif any(k in t for k in ["右转", "向右转", "turn right"]):
            steps.append(MotionStep(action="turn_deg", angle_deg=-90.0))
            reply = "离线模式：向右转九十度。"
        elif any(k in t for k in ["转圈", "转个圈", "转一圈", "原地转", "spin"]):
            steps.append(MotionStep(action="turn_deg", angle_deg=180.0))
            steps.append(MotionStep(action="turn_deg", angle_deg=180.0))
            reply = "离线模式：原地转一整圈！"
        elif any(k in t for k in ["左移", "向左走", "strafe left"]):
            steps.append(MotionStep(action="move", vy=0.4, duration_s=2.0))
            reply = "离线模式：向左横移两秒。"
        elif any(k in t for k in ["右移", "向右走", "strafe right"]):
            steps.append(MotionStep(action="move", vy=-0.4, duration_s=2.0))
            reply = "离线模式：向右横移两秒。"
        elif any(k in t for k in ["跳", "jump"]):
            steps.append(MotionStep(action="jump", duration_s=1.05))
            reply = "离线模式：起跳！"
        elif any(k in t for k in ["停", "站", "stop"]):
            steps.append(MotionStep(action="stop"))
            reply = "离线模式：立刻停下。"
        else:
            reply = "未配置 DEEPSEEK_API_KEY，当前支持离线动作词（前进/冲刺/后退/左转/右转/转圈/跳/后空翻/跳舞/打招呼/鞠躬/坐下/停）。请在 .env 中填入 API Key 开启完整对话。"
        return reply, steps

    @staticmethod
    def _parse_steps(raw_steps: list[dict[str, Any]]) -> list[MotionStep]:
        out: list[MotionStep] = []
        for item in raw_steps[:8]:  # Cap chain length for safety
            if not isinstance(item, dict):
                continue
            out.append(
                MotionStep(
                    action=str(item.get("action", "stop")),
                    vx=float(item.get("vx", 0.0)),
                    vy=float(item.get("vy", 0.0)),
                    wz=float(item.get("wz", 0.0)),
                    angle_deg=float(item.get("angle_deg", 0.0)),
                    duration_s=float(item.get("duration_s", 2.5)),
                    skill_name=str(item.get("skill_name", "")),
                )
            )
        return out

    def process(self, user_text: str) -> tuple[str, list[MotionStep]]:
        """Process a user utterance -> (spoken_reply_text, motion_steps)."""
        text = user_text.strip()
        if not text:
            return "", []

        # 1. Instant local safety/reflex fast-path
        reflex = self._fast_reflex(text)
        if reflex is not None:
            return reflex

        # 2. Offline fallback if no API key
        if self._client is None:
            return self._offline_fallback(text)

        # 3. Call DeepSeek chat completions with Function Calling
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *self.history, {"role": "user", "content": text}]
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=MOTION_TOOLS,
                tool_choice="auto",
                temperature=0.4,
                max_tokens=300,
            )
        except Exception as exc:
            # Fall back gracefully so motion control never dies on transient network errors
            fb_reply, fb_steps = self._offline_fallback(text)
            if fb_steps:
                return f"DeepSeek 连接异常，已切离线执行：{fb_reply}", fb_steps
            return f"DeepSeek API 调用失败：{exc}", []

        msg = resp.choices[0].message
        self.history.append({"role": "user", "content": text})

        if msg.tool_calls:
            all_steps: list[MotionStep] = []
            replies: list[str] = []
            # Record assistant tool_call message + tool outputs for valid multi-turn history
            self.history.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                        }
                        for tc in msg.tool_calls
                    ],
                }
            )
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                if tc.function.name == "execute_motion_plan":
                    steps = self._parse_steps(args.get("steps", []))
                    all_steps.extend(steps)
                    r = str(args.get("reply", "")).strip()
                    if r:
                        replies.append(r)
                self.history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps({"status": "queued", "num_steps": len(all_steps)}, ensure_ascii=False),
                    }
                )
            self._trim_history()
            reply_text = " ".join(replies).strip() or (msg.content or "好的，收到！").strip()
            return reply_text, all_steps

        reply_text = (msg.content or "").strip()
        self.history.append({"role": "assistant", "content": reply_text})
        self._trim_history()
        return reply_text, []
