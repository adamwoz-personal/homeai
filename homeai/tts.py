# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Text-to-speech via Piper, played through ALSA.

Piper writes WAV to stdout and ``aplay`` consumes it from stdin, so speech
starts before synthesis finishes and there is no temporary file.

The ``speaking`` flag exists so the capture thread can mute the microphone
while audio is playing. Without that, the assistant hears its own voice,
retriggers the wake word, and can loop indefinitely. This is the interim
measure until PipeWire echo cancellation is configured.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import audio_out
from .config import TtsConfig
from .tts_engine import PcmChunk, PiperEngine, normalise_engine

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SpeechResult:
    ok: bool
    error: str = ""
    # Time from call to the first PCM sample reaching the sound card. This,
    # not total elapsed time, is the latency a listener actually perceives:
    # everything after it is Jarvis talking, which is not a delay.
    first_audio_ms: float = 0.0
    # Total wall clock, including the full spoken duration.
    total_ms: float = 0.0
    # True when playback was cut short by the stop callback. Distinguished
    # from failure: an interruption is the user getting what they wanted.
    interrupted: bool = False
    chunks_spoken: int = 0


@dataclass(frozen=True)
class SpeechClip:
    """A reply synthesised without playing it, for the phone (ANDROID_APP_V1_PLAN steps 7-8): int16 mono PCM and the
    mouth keyframes ``[t_ms, viseme, weight]`` over the whole clip."""
    pcm: bytes
    sample_rate: int
    visemes: list

    @property
    def duration_ms(self) -> int:
        return int(round(len(self.pcm) // 2 * 1000 / self.sample_rate)) if self.sample_rate else 0


CLIP_MAX_CHARS = 2000      # about 2.5 minutes of speech; longer replies are clipped for the phone's voice


class Speaker:
    def __init__(self, cfg: TtsConfig, output_device: str, engine: PiperEngine | None = None,
                 publish: Callable[[str, dict], object] | None = None) -> None:
        self._cfg = cfg
        self._output_device = output_device
        self._device = output_device        # what this attempt plays to (audio_out fallback changes it)
        self._env: dict[str, str] | None = None
        self.recoveries = audio_out.Recoveries()
        self._find_sink = audio_out.find_sink
        self._suspend = audio_out.suspend
        self._lock = threading.Lock()
        self._speaking = threading.Event()
        self.engine_name = normalise_engine(cfg.engine)
        self._engine = engine or (PiperEngine(cfg) if self.engine_name == "inprocess" else None)
        # Event-bus publisher (EventBus.publish); None when the avatar is off.
        self.publish = publish

    def warm(self) -> None:
        """Load the in-process voice now so the first reply isn't slower. No-op for subprocess."""
        if self._engine is not None:
            try:
                self._engine.load()
            except Exception:  # noqa: BLE001 - say() reports the failure properly
                log.exception("in-process piper failed to load")

    def _emit(self, etype: str, data: dict) -> None:
        if self.publish is None:
            return
        try:
            self.publish(etype, data)
        except Exception:  # noqa: BLE001 - the avatar must never break speech
            log.warning("event publish failed", exc_info=True)

    def _aplay_cmd(self, rate: int) -> list[str]:
        return ["aplay", "-q", "-D", self._device, "-f", "S16_LE",
                "-r", str(rate), "-c", "1"]

    @property
    def speaking(self) -> bool:
        """True while audio is being played. Read by the capture thread."""
        return self._speaking.is_set()

    def _piper_path(self) -> str | None:
        """Prefer the configured (venv) binary; fall back to PATH."""
        if self._cfg.binary.exists():
            return str(self._cfg.binary)
        return shutil.which("piper")

    def available(self) -> tuple[bool, str]:
        if self._engine is not None:
            if shutil.which("aplay") is None:
                return False, "aplay not found (install alsa-utils)"
            return self._engine.available()
        if not self._piper_path():
            return False, f"piper executable not found: {self._cfg.binary}"
        if shutil.which("aplay") is None:
            return False, "aplay not found (install alsa-utils)"
        if not self._cfg.model_path.exists():
            return False, f"piper voice model missing: {self._cfg.model_path}"
        return True, ""

    def say(self, text: str, should_stop=None) -> SpeechResult:
        """Synthesise and play ``text``. Blocks until playback completes.

        If ``should_stop`` is given it is polled while audio is playing, and
        playback is killed as soon as it returns True. This is what makes an
        interruption feel immediate rather than landing at the end of the
        sentence currently being spoken.
        """
        if not text or not text.strip():
            return SpeechResult(ok=False, error="nothing to say")

        ok, problem = self.available()
        if not ok:
            return SpeechResult(ok=False, error=problem)

        # One utterance at a time; overlapping speech is unintelligible.
        with self._lock:
            self._speaking.set()
            try:
                result = self._play(text, should_stop)
                if audio_out.is_busy(result.error):
                    result = self._recover(text, should_stop, result)
                return result
            finally:
                self._speaking.clear()

    def _play(self, text: str, should_stop=None) -> SpeechResult:
        if self._engine is not None:
            return self._run_inprocess(text, should_stop)
        return self._run_pipeline(text, should_stop)

    def _recover(self, text: str, should_stop, failed: SpeechResult) -> SpeechResult:
        """The speaker is held by something else (PipeWire, 2026-12-04): free it, else play through PipeWire.
        Busy fails at open, before any sound, so playing the text again repeats nothing."""
        sink = self._find_sink(self._output_device)
        if sink and self._suspend(sink):
            result = self._play(text, should_stop)
            if not audio_out.is_busy(result.error):
                log.warning("speaker was busy; suspended PipeWire sink %s and spoke", sink)
                self.recoveries.add(audio_out.Recovery(audio_out.now(), sink, "suspended" if result.ok else "failed"))
                return result
        self._device, self._env = audio_out.PIPEWIRE_DEVICE, {**os.environ, **audio_out.fallback_env(sink)}
        try:
            result = self._play(text, should_stop)
        finally:
            self._device, self._env = self._output_device, None
        log.warning("speaker %s busy; spoke through PipeWire (sink %s): %s", self._output_device, sink,
                    "ok" if result.ok else result.error)
        self.recoveries.add(audio_out.Recovery(audio_out.now(), sink, "pipewire" if result.ok else "failed"))
        return result if result.ok else failed

    def _run_pipeline(self, text: str, should_stop=None) -> SpeechResult:
        started = time.monotonic()
        # '--output-raw' streams headerless PCM. The alternative, writing a WAV
        # to stdout, fails because a WAV header needs a length that is not
        # known until synthesis finishes and stdout cannot be seeked.
        piper_cmd = [
            self._piper_path(),
            "--model", str(self._cfg.model_path),
            "--output-raw",
        ]
        aplay_cmd = self._aplay_cmd(self._cfg.sample_rate())

        piper = None
        aplay = None
        try:
            piper = subprocess.Popen(
                piper_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            aplay = subprocess.Popen(
                aplay_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                env=self._env,
            )

            piper.stdin.write(text.encode("utf-8"))
            piper.stdin.close()

            # Relay piper -> aplay in Python so the arrival of the first PCM
            # chunk can be timed. Chunks are forwarded immediately, so this
            # stays a streaming pipeline and does not buffer whole utterances.
            first_audio: list[float] = []

            def relay() -> None:
                try:
                    while True:
                        chunk = piper.stdout.read(4096)
                        if not chunk:
                            break
                        if not first_audio:
                            first_audio.append(time.monotonic())
                        aplay.stdin.write(chunk)
                        aplay.stdin.flush()
                except (OSError, BrokenPipeError, ValueError):
                    pass
                finally:
                    try:
                        aplay.stdin.close()
                    except (OSError, ValueError):
                        pass

            pump = threading.Thread(target=relay, name="tts-relay", daemon=True)
            pump.start()

            interrupted = self._await_playback(aplay, should_stop)
            if interrupted:
                # Kill rather than wait: aplay holds only a short ALSA buffer,
                # so terminating it cuts the voice off within a fraction of a
                # second. Waiting for the sentence to finish is what made the
                # first field test feel like the interrupt had not worked.
                for proc in (aplay, piper):
                    if proc and proc.poll() is None:
                        proc.kill()
                self._emit("speech_stop", {"reason": "interrupted"})
                pump.join(timeout=2)
                return SpeechResult(
                    ok=True,
                    interrupted=True,
                    first_audio_ms=(first_audio[0] - started) * 1000.0 if first_audio else 0.0,
                    total_ms=(time.monotonic() - started) * 1000.0,
                )

            pump.join(timeout=5)
            piper.wait(timeout=5)

            if first_audio:
                first_audio_ms = (first_audio[0] - started) * 1000.0
            else:
                first_audio_ms = 0.0

        except subprocess.TimeoutExpired:
            for proc in (aplay, piper):
                if proc and proc.poll() is None:
                    proc.kill()
            return SpeechResult(ok=False, error="tts pipeline timed out")
        except (OSError, BrokenPipeError) as exc:
            for proc in (aplay, piper):
                if proc and proc.poll() is None:
                    proc.kill()
            return SpeechResult(ok=False, error=f"tts pipeline failed: {exc}")

        if aplay.returncode != 0:
            detail = (aplay.stderr.read().decode(errors="replace").strip() if aplay.stderr else "")
            return SpeechResult(ok=False, error=f"aplay exited {aplay.returncode}: {detail}")

        return SpeechResult(
            ok=True,
            first_audio_ms=first_audio_ms,
            total_ms=(time.monotonic() - started) * 1000.0,
        )

    def _publish_utterance(self, chunk: PcmChunk, start_mono: float, index: int, uid: str) -> None:
        if self.publish is None:
            return
        try:
            from .avatar import timeline
            data = timeline.chunk_utterance(f"{uid}-{index}", start_mono, chunk.pcm,
                                            chunk.sample_rate, chunk.alignments)
        except Exception:  # noqa: BLE001 - lip sync is optional, speech is not
            log.warning("utterance timeline failed", exc_info=True)
            return
        self._emit("utterance", data)

    def _run_inprocess(self, text: str, should_stop=None) -> SpeechResult:
        """Synthesise with the loaded voice and feed aplay; publish a timeline per chunk.

        Each chunk's playback start is the first PCM write + the measured output
        lag + the samples already written: chained by sample count, because the
        producer writes far faster than real time and aplay plays back to back.
        """
        started = time.monotonic()
        rate = self._cfg.sample_rate()
        lag_s = self._cfg.avatar_lag_ms / 1000.0
        uid = uuid.uuid4().hex[:8]
        try:
            aplay = subprocess.Popen(self._aplay_cmd(rate), stdin=subprocess.PIPE,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=self._env)
        except OSError as exc:
            return SpeechResult(ok=False, error=f"tts pipeline failed: {exc}")

        first_audio: list[float] = []
        errors: list[str] = []
        cancel = threading.Event()

        def produce() -> None:
            written = 0
            try:
                for index, chunk in enumerate(self._engine.synthesize(text)):
                    if cancel.is_set():
                        break
                    if chunk.sample_rate != rate:
                        raise RuntimeError(f"voice rate {chunk.sample_rate} != aplay rate {rate}")
                    if not first_audio:
                        first_audio.append(time.monotonic())
                    self._publish_utterance(chunk, first_audio[0] + lag_s + written / rate,
                                            index, uid)
                    aplay.stdin.write(chunk.pcm)
                    aplay.stdin.flush()
                    written += chunk.num_samples
            except (BrokenPipeError, ValueError):
                pass                                # aplay killed on barge-in
            except Exception as exc:  # noqa: BLE001 - reported as a failed SpeechResult
                if not cancel.is_set():
                    log.exception("in-process synthesis failed")
                    errors.append(f"{type(exc).__name__}: {exc}")
            finally:
                try:
                    aplay.stdin.close()
                except (OSError, ValueError):
                    pass

        pump = threading.Thread(target=produce, name="tts-inprocess", daemon=True)
        pump.start()

        def first_ms() -> float:
            return (first_audio[0] - started) * 1000.0 if first_audio else 0.0

        try:
            interrupted = self._await_playback(aplay, should_stop)
        except subprocess.TimeoutExpired:
            cancel.set()
            aplay.kill()
            pump.join(timeout=2)
            return SpeechResult(ok=False, error="tts pipeline timed out")
        if interrupted:
            cancel.set()
            if aplay.poll() is None:
                aplay.kill()
            self._emit("speech_stop", {"reason": "interrupted"})
            pump.join(timeout=2)
            return SpeechResult(ok=True, interrupted=True, first_audio_ms=first_ms(),
                                total_ms=(time.monotonic() - started) * 1000.0)
        pump.join(timeout=5)
        if errors:
            return SpeechResult(ok=False, error=f"tts synthesis failed: {errors[0]}",
                                first_audio_ms=first_ms())
        if aplay.returncode != 0:
            detail = aplay.stderr.read().decode(errors="replace").strip() if aplay.stderr else ""
            return SpeechResult(ok=False, error=f"aplay exited {aplay.returncode}: {detail}")
        return SpeechResult(ok=True, first_audio_ms=first_ms(),
                            total_ms=(time.monotonic() - started) * 1000.0)

    def _await_playback(self, aplay, should_stop) -> bool:
        """Wait for playback, returning True if it should be cut short.

        Polls at 50ms, which is imperceptible to a listener but cheap.
        """
        if should_stop is None:
            aplay.wait(timeout=self._cfg.timeout_s)
            return False

        deadline = time.monotonic() + self._cfg.timeout_s
        while True:
            try:
                aplay.wait(timeout=0.05)
                return False
            except subprocess.TimeoutExpired:
                pass
            if should_stop():
                return True
            if time.monotonic() > deadline:
                raise subprocess.TimeoutExpired(cmd="aplay", timeout=self._cfg.timeout_s)

    def clip(self, text: str) -> SpeechClip | None:
        """Synthesise ``text`` with the loaded voice, without playing it. None when there is no in-process voice
        or synthesis fails (the phone then animates by text length)."""
        text = (text or "").strip()[:CLIP_MAX_CHARS]
        if self._engine is None or not text:
            return None
        from .avatar.timeline import visemes_from_alignments
        pcm, visemes, written, rate = bytearray(), [], 0, 0
        try:
            for chunk in self._engine.synthesize(text):
                if rate and chunk.sample_rate != rate:
                    raise RuntimeError("voice changed rate mid-clip")
                rate = chunk.sample_rate
                if chunk.alignments:
                    offset = int(round(written * 1000 / rate))
                    visemes += [[t + offset, v, w] for t, v, w in visemes_from_alignments(chunk.alignments, rate)]
                pcm += chunk.pcm
                written += chunk.num_samples
        except Exception:  # noqa: BLE001 - the phone falls back to a plain talking animation
            log.exception("clip synthesis failed")
            return None
        return SpeechClip(bytes(pcm), rate, visemes) if rate else None

    def say_safe(self, text: str, should_stop=None) -> SpeechResult:
        """Speak, logging rather than raising. For use on failure paths where
        an exception would be worse than silence."""
        try:
            result = self.say(text, should_stop=should_stop)
        except Exception as exc:  # noqa: BLE001 - must never kill the daemon
            log.exception("unexpected TTS failure")
            return SpeechResult(ok=False, error=str(exc))
        if not result.ok:
            log.error("TTS failed: %s", result.error)
        return result


    def say_chunked(self, text: str, should_stop=None) -> SpeechResult:
        """Speak sentence by sentence, checking for an interrupt between chunks.

        Chunking is what makes a long answer interruptible at all: previously
        a 68-second reply was a single `aplay` call with no seam to stop at.

        ``should_stop`` is polled both *between* chunks and *during* playback
        of each chunk, so an interruption takes effect within about 50ms
        instead of at the next sentence boundary.

        Field evidence for why mid-chunk polling is required: with
        between-chunk polling only, a barge-in detected at 14:48:40.9 did not
        silence Jarvis until 14:48:48.6 -- 7.7 seconds later, because the
        first chunk was 9.9 seconds of audio. The user reasonably concluded
        the interrupt had failed and spoke again, and their follow-up was
        talked over and discarded as noise.
        """
        from .speech import chunk_for_speech

        started = time.perf_counter()
        chunks = chunk_for_speech(text)
        if not chunks:
            return SpeechResult(ok=True, total_ms=0.0)

        first_audio_ms = 0.0
        spoken = 0

        for index, chunk in enumerate(chunks):
            # Checked before each chunk except the first: the first has not
            # produced any sound yet, so stopping there would be silence.
            if index and should_stop is not None:
                try:
                    if should_stop():
                        log.info("speech interrupted after %d of %d chunks",
                                 spoken, len(chunks))
                        return SpeechResult(
                            ok=True,
                            first_audio_ms=first_audio_ms,
                            total_ms=(time.perf_counter() - started) * 1000.0,
                            interrupted=True,
                            chunks_spoken=spoken,
                        )
                except Exception:  # noqa: BLE001 - a bad callback must not mute us
                    log.warning("stop callback raised; continuing", exc_info=True)

            result = self.say_safe(chunk, should_stop=should_stop)
            if result.interrupted:
                log.info("speech interrupted during chunk %d of %d",
                         index + 1, len(chunks))
                return SpeechResult(
                    ok=True,
                    first_audio_ms=first_audio_ms or result.first_audio_ms,
                    total_ms=(time.perf_counter() - started) * 1000.0,
                    interrupted=True,
                    chunks_spoken=spoken,
                )
            if not result.ok:
                # Partial speech beats silence, so report what was said.
                return SpeechResult(
                    ok=False,
                    error=result.error,
                    first_audio_ms=first_audio_ms,
                    total_ms=(time.perf_counter() - started) * 1000.0,
                    chunks_spoken=spoken,
                )

            spoken += 1
            if index == 0:
                first_audio_ms = result.first_audio_ms

        return SpeechResult(
            ok=True,
            first_audio_ms=first_audio_ms,
            total_ms=(time.perf_counter() - started) * 1000.0,
            chunks_spoken=spoken,
        )
