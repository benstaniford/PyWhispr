"""The last few dictations on disk, for working out why one came out wrong.

When a transcript differs from what was said, the question is where it went
wrong: the microphone, silence trimming, the model, or one of the correction
passes. Each recording keeps:

- ``captured.wav``: what the microphone delivered.
- ``heard.wav``: what the model was given, written only when silence trimming
  changed the audio.
- ``transcript.txt``: an ``[audio]`` block, then the text after each stage, in
  order. A stage that changed nothing is omitted. The audio block answers "is it
  my microphone": which device, how loud (a peak far below 0 dBFS is a quiet
  mic or the wrong one), how much clipped (distortion), and how many input
  status warnings PortAudio raised (overflows drop samples, which drops words).

Only the newest ``KEEP`` are kept. They live next to ``config.toml``, not in the
log directory, because the log is what users send us and this is their speech.
Nothing here is logged beyond the fact that a write failed.

A failure to save never affects the dictation itself.
"""

from __future__ import annotations

import logging
import shutil
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

from pywhispr import config
from pywhispr.stt.base import SAMPLE_RATE

KEEP = 10

log = logging.getLogger(__name__)


def recordings_dir() -> Path:
    return config.config_path().parent / "recordings"


class Recording:
    """One saved dictation. A Recording with no ``path`` records nothing."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self._last: str | None = None

    def note(self, stage: str, text: str) -> str:
        """Append ``text`` under ``stage`` if it differs from the previous stage. Returns ``text``."""
        if self.path is None or text == self._last:
            return text
        self._last = text
        try:
            with open(self.path / "transcript.txt", "a", encoding="utf-8") as f:
                f.write(f"[{stage}]\n{text}\n\n")
        except OSError:
            log.warning("Could not write the saved transcript", exc_info=True)
        return text


def save(captured: np.ndarray, heard: np.ndarray, details: dict | None = None) -> Recording:
    """Save one dictation's audio and drop all but the newest ``KEEP``."""
    try:
        root = recordings_dir()
        path = root / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        path.mkdir(parents=True)
        _write_wav(path / "captured.wav", captured)
        if len(heard) != len(captured):
            _write_wav(path / "heard.wav", heard)
        lines = {**(details or {}), **audio_stats(captured, heard)}
        (path / "transcript.txt").write_text(
            "[audio]\n" + "".join(f"{k}: {v}\n" for k, v in lines.items()) + "\n",
            encoding="utf-8",
        )
        _prune(root)
        return Recording(path)
    except Exception:
        log.warning("Could not save the recording", exc_info=True)
        return Recording()


def audio_stats(captured: np.ndarray, heard: np.ndarray) -> dict[str, str]:
    """Duration, level and clipping of the captured audio, as display strings."""
    if not len(captured):
        return {"captured": "0.0s"}

    def dbfs(x: float) -> str:
        return f"{20 * np.log10(x):.1f} dBFS" if x > 0 else "silent"

    a = np.abs(captured.astype(np.float64))
    return {
        "captured": f"{len(captured) / SAMPLE_RATE:.1f}s",
        "after silence trim": f"{len(heard) / SAMPLE_RATE:.1f}s",
        "peak": dbfs(float(a.max())),
        "rms": dbfs(float(np.sqrt(np.mean(a * a)))),
        "clipped samples": f"{np.mean(a >= 0.999) * 100:.2f}%",
    }


def _write_wav(path: Path, audio: np.ndarray) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def _prune(root: Path) -> None:
    # Names are timestamps, so name order is age order.
    for old in sorted(p for p in root.iterdir() if p.is_dir())[:-KEEP]:
        shutil.rmtree(old, ignore_errors=True)
