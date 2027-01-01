"""VAD stage.

Contract: AudioClip in -> list[SpeechSegment] out (silence trimmed).
Implementations: silero (default) and passthrough (test/trace helper).
Model choice and thresholds come from config.
"""

import numpy as np

from .base import AudioClip, SpeechSegment, StageError


class VadError(StageError):
    pass


class PassthroughVad:
    """Returns the whole clip as one segment. Useful for tracing/tests."""

    name = "passthrough"

    def __init__(self, cfg: dict):
        pass

    def detect(self, clip: AudioClip) -> list[SpeechSegment]:
        return [
            SpeechSegment(
                samples=clip.samples,
                sample_rate=clip.sample_rate,
                start_s=0.0,
                end_s=clip.duration_s,
            )
        ]


class SileroVad:
    """Silero VAD: AudioClip in -> speech segments out."""

    name = "silero"

    def __init__(self, cfg: dict):
        self.threshold = float(cfg.get("threshold", 0.5))
        self.min_speech_ms = int(cfg.get("min_speech_ms", 100))
        self.min_silence_ms = int(cfg.get("min_silence_ms", 300))
        self.sample_rate = int(cfg.get("sample_rate", 16000))
        self._model = None
        self._get_speech_timestamps = None

    def _load(self):
        if self._model is not None:
            return
        try:
            from silero_vad import load_silero_vad
        except ImportError as e:
            raise VadError("silero-vad is not installed") from e
        loaded = load_silero_vad()
        if isinstance(loaded, tuple):  # older API returns (model, utils)
            self._model, utils = loaded
            self._get_speech_timestamps = utils.get_speech_timestamps
        else:
            self._model = loaded
            from silero_vad.utils_vad import get_speech_timestamps

            self._get_speech_timestamps = get_speech_timestamps

    def detect(self, clip: AudioClip) -> list[SpeechSegment]:
        if clip.sample_rate != self.sample_rate:
            raise VadError(
                f"Silero VAD needs {self.sample_rate} Hz audio, got {clip.sample_rate} Hz"
            )
        self._load()
        import torch

        audio = torch.from_numpy(np.ascontiguousarray(clip.samples, dtype=np.float32))
        timestamps = self._get_speech_timestamps(
            audio,
            self._model,
            sampling_rate=self.sample_rate,
            threshold=self.threshold,
            min_speech_duration_ms=self.min_speech_ms,
            min_silence_duration_ms=self.min_silence_ms,
        )
        segments = []
        for ts in timestamps:
            start, end = int(ts["start"]), int(ts["end"])
            segments.append(
                SpeechSegment(
                    samples=clip.samples[start:end],
                    sample_rate=clip.sample_rate,
                    start_s=start / clip.sample_rate,
                    end_s=end / clip.sample_rate,
                )
            )
        return segments