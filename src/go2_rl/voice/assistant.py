"""High-level coordinator combining WSL2 voice recognition, terminal text REPL, DeepSeek API, and TTS."""

from __future__ import annotations

import queue
import sys
import threading

import numpy as np

from .audio_io import EdgeTTSPlayer, LocalWhisperASR, WSLAudioRecorder
from .deepseek_agent import DeepSeekGo2Agent
from .motion_queue import MotionStep, VoiceMotionController


class Go2VoiceAssistant:
    """Runs asynchronous voice/text I/O and DeepSeek planning alongside the 50 Hz Genesis loop."""

    def __init__(
        self,
        motion_ctrl: VoiceMotionController,
        enable_voice: bool = True,
        enable_text: bool = True,
        enable_tts: bool = True,
        asr_model: str = "base",
        tts_voice: str = "zh-CN-XiaoxiaoNeural",
        deepseek_model: str = "deepseek-chat",
        api_key: str | None = None,
        project_root: str | None = None,
    ) -> None:
        self.motion_ctrl = motion_ctrl
        self.enable_voice = enable_voice
        self.enable_text = enable_text

        self._is_speaking = threading.Event()
        self._stop_event = threading.Event()
        self._utterance_queue: queue.Queue[tuple[str, str | np.ndarray] | None] = queue.Queue()

        self.agent = DeepSeekGo2Agent(
            api_key=api_key,
            model=deepseek_model,
            project_root=project_root,
        )
        self.tts = EdgeTTSPlayer(
            is_speaking_event=self._is_speaking,
            voice=tts_voice,
            enabled=enable_tts,
        )
        self.asr = LocalWhisperASR(model_size=asr_model) if enable_voice else None
        self.recorder = (
            WSLAudioRecorder(
                on_utterance=self._enqueue_audio,
                is_speaking_event=self._is_speaking,
            )
            if enable_voice
            else None
        )

        self._brain_thread: threading.Thread | None = None
        self._text_thread: threading.Thread | None = None

    def _enqueue_audio(self, audio: np.ndarray) -> None:
        self._utterance_queue.put(("audio", audio))

    def submit_text(self, text: str) -> None:
        """Programmatically or interactively submit a text command/chat line."""
        t = text.strip()
        if t:
            self._utterance_queue.put(("text", t))

    def start(self) -> None:
        self._stop_event.clear()
        self.tts.start()

        if self.asr is not None:
            # Load Whisper model before opening mic so initial utterances aren't delayed
            self.asr.load()

        self._brain_thread = threading.Thread(target=self._brain_loop, name="go2-voice-brain", daemon=True)
        self._brain_thread.start()

        if self.recorder is not None:
            self.recorder.start()

        if self.enable_text:
            self._text_thread = threading.Thread(target=self._text_repl_loop, name="go2-text-repl", daemon=True)
            self._text_thread.start()

        mode_tags = []
        if self.enable_voice:
            mode_tags.append("WSL2麦克风语音")
        if self.enable_text:
            mode_tags.append("终端文字输入")
        llm_status = f"DeepSeek({self.agent.model})" if self.agent.llm_enabled else "离线关键词模式(未检测到 DEEPSEEK_API_KEY)"
        tts_status = f"开({self.tts.voice} / {self.tts.backend_name})" if self.tts.enabled else "关"
        print(f"[Voice] 已启动 [{' + '.join(mode_tags)}] | 大脑: {llm_status} | 语音播报: {tts_status}")
        if self.enable_text:
            print(
                "[Voice] 终端快捷命令: /stop /jump /reset /backflip /double /dance /hopturn /sidestep /wave /bow /sit /mute /clear"
            )

    def stop(self) -> None:
        self._stop_event.set()
        if self.recorder is not None:
            self.recorder.stop()
        self._utterance_queue.put(None)
        self.tts.stop()
        if self._brain_thread is not None and self._brain_thread.is_alive():
            self._brain_thread.join(timeout=2.0)

    def _handle_slash(self, cmd: str) -> bool:
        c = cmd.strip().lower()
        if not c.startswith("/"):
            return False
        if c == "/stop":
            self.tts.cancel_current()
            self.motion_ctrl.emergency_stop()
            print("[Go2] 已急停。")
        elif c == "/jump":
            self.motion_ctrl.trigger_jump_now()
            print("[Go2] 触发跳跃！")
        elif c == "/reset":
            self.motion_ctrl.trigger_reset_now()
            print("[Go2] 复位至原点。")
        elif c == "/mute":
            self.tts.enabled = not self.tts.enabled
            if not self.tts.enabled:
                self.tts.cancel_current()
            print(f"[Go2] 语音播报已{'开启' if self.tts.enabled else '静音'}。")
        elif c == "/clear":
            self.agent.clear_history()
            print("[Go2] 已清空 DeepSeek 多轮对话上下文。")
        elif c in {"/backflip", "/flip"}:
            self.motion_ctrl.set_plan([MotionStep(action="skill", skill_name="backflip")])
            print("[动作队列] skill(backflip)")
        elif c in {"/double", "/double_backflip"}:
            self.motion_ctrl.set_plan([MotionStep(action="skill", skill_name="double_backflip")])
            print("[动作队列] skill(double_backflip)")
        elif c in {"/dance", "/runningman"}:
            self.motion_ctrl.set_plan([MotionStep(action="skill", skill_name="runningman")])
            print("[动作队列] skill(runningman)")
        elif c == "/hopturn":
            self.motion_ctrl.set_plan([MotionStep(action="skill", skill_name="hopturn")])
            print("[动作队列] skill(hopturn)")
        elif c in {"/sidestep", "/sidestep_dance"}:
            self.motion_ctrl.set_plan([MotionStep(action="skill", skill_name="sidestep_dance")])
            print("[动作队列] skill(sidestep_dance)")
        elif c == "/wave":
            self.motion_ctrl.set_plan([MotionStep(action="skill", skill_name="wave")])
            print("[动作队列] skill(wave)")
        elif c == "/bow":
            self.motion_ctrl.set_plan([MotionStep(action="skill", skill_name="bow")])
            print("[动作队列] skill(bow)")
        elif c == "/sit":
            self.motion_ctrl.set_plan([MotionStep(action="skill", skill_name="sit")])
            print("[动作队列] skill(sit)")
        elif c == "/help":
            print(
                "[Go2] 快捷命令: /stop /jump /reset /backflip /double /dance /hopturn /sidestep /wave /bow /sit /mute /clear"
            )
        else:
            print(f"[Go2] 未知快捷命令: {cmd}（输入 /help 查看）")
        return True

    def _format_steps(self, steps: list[MotionStep]) -> str:
        parts = []
        for s in steps:
            if s.action == "move":
                parts.append(f"move(vx={s.vx:.1f}, vy={s.vy:.1f}, wz={s.wz:.1f}, {s.duration_s:.1f}s)")
            elif s.action == "turn_deg":
                parts.append(f"turn({s.angle_deg:+.0f}°)")
            elif s.action == "skill":
                parts.append(f"skill({s.skill_name})")
            else:
                parts.append(s.action)
        return " -> ".join(parts)

    def _brain_loop(self) -> None:
        while not self._stop_event.is_set():
            item = self._utterance_queue.get()
            if item is None or self._stop_event.is_set():
                break
            kind, payload = item
            if kind == "audio":
                assert self.asr is not None and isinstance(payload, np.ndarray)
                text = self.asr.transcribe(payload)
                if not text:
                    continue
                print(f"\n[语音识别] 你: {text}", flush=True)
            else:
                text = str(payload)

            if self._handle_slash(text):
                continue

            reply, steps = self.agent.process(text)
            if steps:
                # Interrupt any previous TTS when executing urgent stop
                if len(steps) == 1 and steps[0].action == "stop":
                    self.tts.cancel_current()
                queued_steps = self.motion_ctrl.set_plan(steps)
                print(f"[动作队列] {self._format_steps(queued_steps)}", flush=True)
            if reply:
                print(f"[Go2 回复] {reply}", flush=True)
                self.tts.speak(reply)

    def _text_repl_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                line = sys.stdin.readline()
            except Exception:
                break
            if not line:
                # EOF (e.g. non-interactive stdin); exit text thread cleanly without crashing sim
                break
            text = line.strip()
            if text:
                self.submit_text(text)
