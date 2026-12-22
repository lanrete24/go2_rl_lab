"""WSL2-native audio capture (WSLg PulseAudio via ffmpeg), local faster-whisper ASR, and edge-tts playback.

Designed specifically for WSL2 + Genesis GPU workloads:
- Automatically binds `PULSE_SERVER=unix:/mnt/wslg/PulseServer` when available (no portaudio needed).
- Runs `faster-whisper` with `int8` on CPU so it never competes with Genesis CUDA simulation memory.
- Uses half-duplex speaking lock (`is_speaking`) to prevent Go2 from hearing its own TTS output.
"""

from __future__ import annotations

import asyncio
import collections
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np


def is_wsl2() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text(errors="ignore").lower()
    except OSError:
        return False


def ensure_wslg_pulse_env() -> dict[str, str]:
    """Ensure PULSE_SERVER points to WSLg's PulseAudio socket if running under WSL2."""
    env = os.environ.copy()
    wslg_sock = Path("/mnt/wslg/PulseServer")
    if wslg_sock.exists() and not env.get("PULSE_SERVER"):
        env["PULSE_SERVER"] = f"unix:{wslg_sock}"
        os.environ["PULSE_SERVER"] = env["PULSE_SERVER"]
    return env


class LocalWhisperASR:
    """CPU int8 faster-whisper speech recognizer optimized for Chinese/English Go2 commands."""

    DEFAULT_PROMPT = (
        "以下是控制宇树Go2四足机器狗的普通话语音指令或日常对话，"
        "可能包含前进、后退、左转、右转、侧移、小跑、冲刺、跳跃、停下、复位。"
    )

    def __init__(
        self,
        model_size: str = "base",
        language: str | None = "zh",
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:
        self.model_size = model_size
        self.language = language
        self.device = device
        self.compute_type = compute_type
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        from faster_whisper import WhisperModel

        print(f"[Voice/ASR] Loading faster-whisper '{self.model_size}' ({self.device}/{self.compute_type})...")
        self._model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)
        print(f"[Voice/ASR] Model '{self.model_size}' ready.")

    def transcribe(self, audio_f32: np.ndarray) -> str:
        """Transcribe 16 kHz mono float32 audio array in [-1, 1] into text."""
        if self._model is None:
            self.load()
        segments, _ = self._model.transcribe(
            audio_f32,
            language=self.language,
            beam_size=2,
            vad_filter=True,
            initial_prompt=self.DEFAULT_PROMPT,
            condition_on_previous_text=False,
        )
        text = "".join(seg.text for seg in segments).strip()
        # Filter common Whisper silence hallucinations
        if text in {"字幕由", "谢谢观看", "请不吝点赞", "感谢观看", "Thank you.", "you"}:
            return ""
        return text


class WSLAudioRecorder:
    """Continuous 16 kHz microphone listener using ffmpeg + WSLg PulseAudio with adaptive RMS VAD."""

    SAMPLE_RATE = 16000
    CHUNK_MS = 30
    CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_MS // 1000  # 480 samples
    CHUNK_BYTES = CHUNK_SAMPLES * 2  # int16 mono = 960 bytes

    def __init__(
        self,
        on_utterance: Callable[[np.ndarray], None],
        is_speaking_event: threading.Event,
        silence_end_s: float = 0.85,
        min_speech_s: float = 0.30,
        max_speech_s: float = 10.0,
        min_rms_thresh: float = 0.015,
        pulse_source: str = "default",
    ) -> None:
        self.on_utterance = on_utterance
        self.is_speaking_event = is_speaking_event
        self.silence_end_chunks = max(1, int(silence_end_s / (self.CHUNK_MS / 1000.0)))
        self.min_speech_chunks = max(1, int(min_speech_s / (self.CHUNK_MS / 1000.0)))
        self.max_speech_chunks = max(1, int(max_speech_s / (self.CHUNK_MS / 1000.0)))
        self.min_rms_thresh = float(min_rms_thresh)
        self.pulse_source = pulse_source

        self._stop_event = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="wsl-audio-recorder", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                proc.kill()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run_loop(self) -> None:
        env = ensure_wslg_pulse_env()
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "pulse",
            "-i",
            self.pulse_source,
            "-ar",
            str(self.SAMPLE_RATE),
            "-ac",
            "1",
            "-f",
            "s16le",
            "pipe:1",
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                bufsize=self.CHUNK_BYTES * 4,
            )
        except FileNotFoundError:
            print("[Voice/Mic] ERROR: ffmpeg not found. Microphone voice capture disabled.")
            return

        assert self._proc.stdout is not None
        pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=10)  # 300 ms pre-roll
        speech_buf: list[np.ndarray] = []
        in_speech = False
        silence_chunks = 0
        noise_floor = self.min_rms_thresh * 0.5
        cooldown_until = 0.0

        print("[Voice/Mic] WSLg PulseAudio microphone listening (speak anytime; auto-mutes during TTS).")

        while not self._stop_event.is_set():
            raw = self._proc.stdout.read(self.CHUNK_BYTES)
            if not raw or len(raw) < self.CHUNK_BYTES:
                if self._proc.poll() is not None:
                    err_msg = (self._proc.stderr.read().decode(errors="ignore") if self._proc.stderr else "").strip()
                    if not self._stop_event.is_set():
                        print(f"[Voice/Mic] Audio capture stopped unexpectedly: {err_msg or 'EOF'}")
                    break
                continue

            now = time.monotonic()
            # Half-duplex echo suppression while TTS is playing (+250 ms tail)
            if self.is_speaking_event.is_set():
                cooldown_until = now + 0.25
                in_speech = False
                speech_buf.clear()
                silence_chunks = 0
                pre_roll.clear()
                continue
            if now < cooldown_until:
                continue

            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(samples * samples) + 1e-12))

            if not in_speech:
                # Slowly track ambient noise floor when quiet
                noise_floor = 0.96 * noise_floor + 0.04 * min(rms, 0.05)
                thresh = max(self.min_rms_thresh, noise_floor * 2.6)
                pre_roll.append(samples)
                if rms >= thresh:
                    in_speech = True
                    silence_chunks = 0
                    speech_buf = list(pre_roll)
            else:
                speech_buf.append(samples)
                thresh = max(self.min_rms_thresh * 0.75, noise_floor * 2.0)
                if rms < thresh:
                    silence_chunks += 1
                else:
                    silence_chunks = 0

                if silence_chunks >= self.silence_end_chunks or len(speech_buf) >= self.max_speech_chunks:
                    if len(speech_buf) >= self.min_speech_chunks + min(silence_chunks, 6):
                        audio = np.concatenate(speech_buf, axis=0)
                        try:
                            self.on_utterance(audio)
                        except Exception as exc:
                            print(f"[Voice/Mic] Utterance handler error: {exc}")
                    in_speech = False
                    speech_buf.clear()
                    silence_chunks = 0
                    pre_roll.clear()


class EdgeTTSPlayer:
    """Asynchronous neural TTS speaker.

    On WSL2, WSLg's RDP-bridged PulseAudio server often stutters when Genesis 3D rendering,
    microphone capture, and SDL2 (`ffplay`) playback share the same RDP audio channel.
    To guarantee zero-stutter playback on WSL2, we convert Edge-TTS MP3 to 48 kHz stereo PCM WAV
    and play it directly from Windows host RAM via a persistent PowerShell `SoundPlayer` worker
    (native Windows WASAPI). On native Linux, we fall back to `ffmpeg -f pulse` with a 250 ms
    buffer (bypassing SDL2).
    """

    _PS_WORKER_SCRIPT = (
        "$ErrorActionPreference='SilentlyContinue';"
        "while($null -ne ($line=[Console]::In.ReadLine())){"
        "$line=$line.Trim();"
        "if($line -eq 'EXIT'){break}"
        "if($line -ne ''){"
        "try{"
        "$p=New-Object System.Media.SoundPlayer $line;"
        "$p.Load();"
        "$p.PlaySync();"
        "$p.Dispose();"
        "[Console]::Out.WriteLine('DONE');"
        "[Console]::Out.Flush();"
        "}catch{"
        "[Console]::Out.WriteLine('ERR:'+$_.Exception.Message);"
        "[Console]::Out.Flush();"
        "}}}"
    )

    def __init__(
        self,
        is_speaking_event: threading.Event,
        voice: str = "zh-CN-XiaoxiaoNeural",
        rate: str = "+5%",
        enabled: bool = True,
    ) -> None:
        self.is_speaking_event = is_speaking_event
        self.voice = voice
        self.rate = rate
        self.enabled = enabled
        self.use_win_host_audio = bool(is_wsl2() and shutil.which("powershell.exe") and shutil.which("wslpath"))
        self.backend_name = "Windows原生WASAPI直通" if self.use_win_host_audio else "PulseAudio(48kHz/250ms)"

        self._queue: queue.Queue[str | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._play_proc: subprocess.Popen | None = None
        self._ps_worker: subprocess.Popen | None = None
        self._proc_lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._worker, name="edge-tts-player", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.cancel_current()
        self._close_ps_worker()
        self._queue.put(None)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def speak(self, text: str) -> None:
        if not self.enabled or not text.strip():
            return
        # Drop stale queued replies so Go2 always speaks the latest response
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put(text.strip())

    def cancel_current(self) -> None:
        with self._proc_lock:
            if self._play_proc is not None and self._play_proc.poll() is None:
                try:
                    self._play_proc.terminate()
                except Exception:
                    pass
            # If Windows persistent SoundPlayer is currently speaking, kill it to stop audio immediately
            if self.is_speaking_event.is_set() and self._ps_worker is not None and self._ps_worker.poll() is None:
                try:
                    self._ps_worker.terminate()
                except Exception:
                    pass
                self._ps_worker = None

    def _ensure_ps_worker(self) -> subprocess.Popen:
        with self._proc_lock:
            if self._ps_worker is None or self._ps_worker.poll() is not None:
                self._ps_worker = subprocess.Popen(
                    ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", self._PS_WORKER_SCRIPT],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                )
            return self._ps_worker

    def _close_ps_worker(self) -> None:
        with self._proc_lock:
            worker = self._ps_worker
            self._ps_worker = None
        if worker is not None and worker.poll() is None:
            try:
                if worker.stdin is not None:
                    worker.stdin.write("EXIT\n")
                    worker.stdin.flush()
                worker.wait(timeout=1.5)
            except Exception:
                worker.kill()

    def _synthesize_to_file(self, text: str, mp3_path: Path) -> None:
        import edge_tts

        async def _run() -> None:
            comm = edge_tts.Communicate(text=text, voice=self.voice, rate=self.rate)
            await comm.save(str(mp3_path))

        asyncio.run(_run())

    def _play_win_wasapi(self, mp3_path: Path) -> None:
        wav_path = mp3_path.with_suffix(".wav")
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(mp3_path),
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    str(wav_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            win_path = subprocess.check_output(["wslpath", "-w", str(wav_path)], text=True).strip()
            worker = self._ensure_ps_worker()
            assert worker.stdin is not None and worker.stdout is not None
            self.is_speaking_event.set()
            worker.stdin.write(win_path + "\n")
            worker.stdin.flush()
            resp = worker.stdout.readline().strip()
            if resp.startswith("ERR:"):
                raise RuntimeError(resp)
        finally:
            self.is_speaking_event.clear()
            if wav_path.exists():
                try:
                    wav_path.unlink()
                except OSError:
                    pass

    def _play_linux_pulse(self, mp3_path: Path, env: dict[str, str]) -> None:
        play_env = env.copy()
        play_env["PULSE_LATENCY_MSEC"] = "200"
        self.is_speaking_event.set()
        try:
            proc = subprocess.Popen(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(mp3_path),
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-f",
                    "pulse",
                    "-buffer_duration",
                    "250",
                    "go2_tts",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=play_env,
            )
            with self._proc_lock:
                self._play_proc = proc
            proc.wait()
        finally:
            with self._proc_lock:
                self._play_proc = None
            self.is_speaking_event.clear()

    def _worker(self) -> None:
        env = ensure_wslg_pulse_env()
        while not self._stop_event.is_set():
            item = self._queue.get()
            if item is None or self._stop_event.is_set():
                break
            if not self.enabled:
                continue

            tmp_path: Path | None = None
            try:
                fd, raw_path = tempfile.mkstemp(prefix="go2_tts_", suffix=".mp3")
                os.close(fd)
                tmp_path = Path(raw_path)
                self._synthesize_to_file(item, tmp_path)

                if self.use_win_host_audio:
                    self._play_win_wasapi(tmp_path)
                else:
                    self._play_linux_pulse(tmp_path, env)
            except Exception as exc:
                if not self._stop_event.is_set():
                    print(f"[Voice/TTS] Playback skipped ({exc})")
            finally:
                self.is_speaking_event.clear()
                if tmp_path is not None and tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
