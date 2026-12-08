# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""Tests for the whisper.cpp wrapper and configuration validation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from homeai.config import AudioConfig, Config, SttConfig
from homeai.stt import Transcriber, clean_transcript, write_wav


class TestCleanTranscript:
    def test_strips_bracketed_non_speech(self) -> None:
        assert clean_transcript("[BLANK_AUDIO] hello there") == "hello there"
        assert clean_transcript("(door closes) come in") == "come in"

    def test_collapses_whitespace(self) -> None:
        assert clean_transcript("  hello   world \n") == "hello world"

    def test_pure_annotation_becomes_empty(self) -> None:
        assert clean_transcript("[BLANK_AUDIO]") == ""
        assert clean_transcript("(silence)") == ""

    def test_punctuation_only_becomes_empty(self) -> None:
        """Whisper sometimes emits bare punctuation for noise."""
        assert clean_transcript("...") == ""
        assert clean_transcript(" . , ! ") == ""

    def test_empty_input(self) -> None:
        assert clean_transcript("") == ""
        assert clean_transcript(None) == ""

    def test_preserves_real_speech(self) -> None:
        assert clean_transcript("What is the weather today?") == "What is the weather today?"


class TestWriteWav:
    def test_writes_readable_wav_from_float(self, tmp_path: Path) -> None:
        import wave

        audio = np.zeros(1600, dtype=np.float32)
        path = tmp_path / "t.wav"
        write_wav(path, audio, 16000)

        assert path.exists()
        with wave.open(str(path), "rb") as handle:
            assert handle.getnchannels() == 1
            assert handle.getframerate() == 16000
            assert handle.getsampwidth() == 2
            assert handle.getnframes() == 1600

    def test_accepts_int16_directly(self, tmp_path: Path) -> None:
        audio = np.zeros(800, dtype=np.int16)
        path = tmp_path / "t.wav"
        write_wav(path, audio, 16000)
        assert path.exists()

    def test_clips_out_of_range_floats(self, tmp_path: Path) -> None:
        """Values beyond [-1, 1] must not wrap around into loud noise."""
        import wave

        audio = np.array([5.0, -5.0], dtype=np.float32)
        path = tmp_path / "t.wav"
        write_wav(path, audio, 16000)

        with wave.open(str(path), "rb") as handle:
            data = np.frombuffer(handle.readframes(2), dtype=np.int16)
        assert data[0] == 32767
        assert data[1] == -32767


class TestTranscriberAvailability:
    def test_reports_missing_binary(self, tmp_path: Path) -> None:
        cfg = replace(SttConfig(), binary=tmp_path / "nope", model=tmp_path / "also-nope")
        ok, problem = Transcriber(cfg).available()
        assert ok is False
        assert "binary not found" in problem

    def test_reports_missing_model(self, tmp_path: Path) -> None:
        binary = tmp_path / "whisper-cli"
        binary.touch()
        cfg = replace(SttConfig(), binary=binary, model=tmp_path / "absent.bin")
        ok, problem = Transcriber(cfg).available()
        assert ok is False
        assert "model not found" in problem

    def test_transcribe_returns_error_not_raise(self, tmp_path: Path) -> None:
        cfg = replace(SttConfig(), binary=tmp_path / "nope", model=tmp_path / "nope")
        result = Transcriber(cfg).transcribe_file(tmp_path / "x.wav")
        assert result.ok is False
        assert result.error

    def test_split_multibyte_character_is_dropped_not_raised(self, tmp_path: Path) -> None:
        # whisper.cpp printed half a UTF-8 character on a real room clip (2026-11-13): the strict decode
        # raised UnicodeDecodeError out of transcribe_file.
        binary = tmp_path / "whisper-cli"
        binary.write_text("#!/bin/sh\nprintf 'cold after midnight \\342\\200'\n")
        binary.chmod(0o755)
        model = tmp_path / "m.bin"
        model.touch()
        result = Transcriber(replace(SttConfig(), binary=binary, model=model)).transcribe_file(tmp_path / "x.wav")
        assert result.ok is True and result.text == "cold after midnight"

    def test_parakeet_runs_parakeet_cli_beside_whisper_on_the_cpu(self, tmp_path: Path) -> None:
        from homeai.stt import make_transcriber
        (tmp_path / "whisper-cli").touch()
        log = tmp_path / "args"
        binary = tmp_path / "parakeet-cli"
        binary.write_text(f"#!/bin/sh\necho \"$@\" > {log}\necho ' (laughs) Yeah, not there yet. '\n")
        binary.chmod(0o755)
        model = tmp_path / "parakeet.bin"
        model.touch()
        cfg = replace(SttConfig(), binary=tmp_path / "whisper-cli", parakeet_model=model)
        stt = make_transcriber(cfg, "parakeet")
        result = stt.transcribe_file(tmp_path / "x.wav")
        assert result.ok and result.text == "Yeah, not there yet." and stt.engine == "parakeet"
        args = log.read_text().split()
        assert args[args.index("-m") + 1] == str(model) and "-ng" in args and str(tmp_path / "x.wav") in args

    def test_parakeet_silence_is_noise_like_whisper(self, tmp_path: Path) -> None:
        from homeai.stt import make_transcriber
        binary = tmp_path / "parakeet-cli"
        binary.write_text("#!/bin/sh\necho ''\n")
        binary.chmod(0o755)
        model = tmp_path / "parakeet.bin"
        model.touch()
        stt = make_transcriber(replace(SttConfig(), binary=tmp_path / "whisper-cli", parakeet_model=model), "parakeet")
        assert "minimum length" in stt.transcribe_file(tmp_path / "x.wav").error

    def test_unknown_engine_is_refused_and_whisper_is_the_default(self) -> None:
        from homeai.stt import make_transcriber
        assert make_transcriber(SttConfig()).engine == "whisper"
        with pytest.raises(ValueError):
            make_transcriber(SttConfig(), "parakeat")

    def test_empty_audio_rejected(self) -> None:
        result = Transcriber(SttConfig()).transcribe_audio(np.array([], dtype=np.float32), 16000)
        assert result.ok is False
        assert "empty" in result.error


class TestConfigValidation:
    def test_flags_missing_token_for_http(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("HOMEAI_AGENT_TOKEN", raising=False)
        monkeypatch.setenv("HOMEAI_AGENT_TRANSPORT", "http")
        problems = Config().validation_errors()
        assert any("HOMEAI_AGENT_TOKEN" in p for p in problems)

    def test_cli_transport_needs_no_token(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # A fresh install has no gateway pairing; the daemon must still start.
        monkeypatch.delenv("HOMEAI_AGENT_TOKEN", raising=False)
        monkeypatch.setenv("HOMEAI_AGENT_TRANSPORT", "cli")
        problems = Config().validation_errors()
        assert not any("HOMEAI_AGENT_TOKEN" in p for p in problems)

    def test_flags_wrong_sample_rate(self) -> None:
        cfg = Config(audio=replace(AudioConfig(), sample_rate=44100))
        assert any("16000" in p for p in cfg.validation_errors())

    def test_flags_stereo(self) -> None:
        cfg = Config(audio=replace(AudioConfig(), channels=2))
        assert any("mono" in p for p in cfg.validation_errors())

    def test_reports_all_problems_not_just_first(self) -> None:
        cfg = Config(audio=replace(AudioConfig(), sample_rate=8000, channels=2))
        problems = cfg.validation_errors()
        assert len(problems) >= 2, "user should see every problem at once"

    def test_env_override_respected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("HOMEAI_WAKE_THRESHOLD", "0.9")
        from homeai.config import WakeConfig

        assert WakeConfig().threshold == pytest.approx(0.9)

    def test_malformed_env_falls_back_to_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A typo in an env var must not crash the service at boot."""
        monkeypatch.setenv("HOMEAI_SAMPLE_RATE", "not-a-number")
        assert AudioConfig().sample_rate == 16000

    def test_ring_frames_derived(self) -> None:
        cfg = replace(AudioConfig(), sample_rate=16000, ring_seconds=30)
        assert cfg.ring_frames == 480000


def test_a_whisper_prompt_is_passed_only_when_set(monkeypatch, tmp_path):
    """Local names (tools/bench_whisper_prompt.py, 2026-12-08: 'Sautee Nacoochee' was heard as 'Satay Nakuchi')."""
    from homeai.config import SttConfig
    from homeai.stt import Transcriber
    monkeypatch.delenv("HOMEAI_WHISPER_PROMPT", raising=False)
    cmd = Transcriber(SttConfig())._command(tmp_path / "a.wav")
    assert "--prompt" not in cmd
    monkeypatch.setenv("HOMEAI_WHISPER_PROMPT", "Sautee Nacoochee, Lilburn, Georgia.")
    cmd = Transcriber(SttConfig())._command(tmp_path / "a.wav")
    assert cmd[cmd.index("--prompt") + 1] == "Sautee Nacoochee, Lilburn, Georgia."
    assert cmd[cmd.index("-f") + 1] == str(tmp_path / "a.wav")             # the prompt never displaces the file
