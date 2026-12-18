"""Speech-to-text backend interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np

SAMPLE_RATE = 16000

# The most audio the model is given in one call. onnx-asr documents 20–30 s as the
# limit for these models, and past it words go missing without any error: a 148 s
# dictation of speech plus room noise came back with a third of its words, every
# one of them audible in what the model was given.
MAX_PIECE_S = 20.0
# A cut goes at the quietest 100 ms in the last few seconds before the limit, so it
# lands in a pause rather than through a word.
CUT_SEARCH_S = 5.0


def split_at_pauses(
    audio: np.ndarray, max_s: float = MAX_PIECE_S, search_s: float = CUT_SEARCH_S
) -> list[np.ndarray]:
    """Cut ``audio`` into pieces of at most ``max_s`` seconds, each cut at a pause."""
    limit, search, block = int(max_s * SAMPLE_RATE), int(search_s * SAMPLE_RATE), SAMPLE_RATE // 10
    pieces, start = [], 0
    while len(audio) - start > limit:
        window_start = start + limit - search
        n = search // block
        frames = audio[window_start : window_start + n * block].reshape(n, block)
        rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
        cut = window_start + int(np.argmin(rms)) * block + block // 2
        pieces.append(audio[start:cut])
        start = cut
    pieces.append(audio[start:])
    return pieces


def transcribe_in_pieces(audio: np.ndarray, recognize: Callable[[np.ndarray], str]) -> str:
    """Run ``recognize`` on each piece of ``audio`` and join the texts with spaces."""
    return " ".join(t for t in (recognize(p).strip() for p in split_at_pauses(audio)) if t)


class STTBackend(ABC):
    """A local speech-to-text engine.

    Implementations accept mono float32 audio at 16 kHz as an in-memory numpy
    array, so the whole layer is testable without a microphone or UI.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable backend/model description for logs."""

    @property
    def download_mb(self) -> int:
        """Roughly what a first run will fetch, for the progress window."""
        return 2450

    @abstractmethod
    def load(self) -> None:
        """Download (if needed) and load the model. May take minutes on first run."""

    @abstractmethod
    def transcribe(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str:
        """Transcribe mono float32 audio and return the text (stripped)."""
