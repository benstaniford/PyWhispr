"""Generate the recording sounds in src/pywhispr/assets/sounds.

Run with: uv run python scripts/make_assets.py

Every note is a sum of pure decaying tones: no samples, no reverb. The tails and
gains were tuned by ear and measurement (all the sounds equally loud, each stop
matched to its start), so change one and listen to the pair again.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SOUNDS = Path(__file__).parent.parent / "src" / "pywhispr" / "assets" / "sounds"
RATE = 44100
SECONDS = 0.5
FADE = 0.12
EAR_CENTS = 1.2  # pitch difference between the ears; more than this sounds like a room

PIANO = [
    (k * np.sqrt(1 + 0.0004 * k * k), level, 0.0525 / (1 + 0.55 * (k - 1)))
    for k, level in enumerate((1, 0.30, 0.11, 0.04, 0.018, 0.009, 0.005, 0.003, 0.002, 0.001), 1)
]
PLUCK = [
    (k, level, 0.0441 / (1 + 0.45 * (k - 1)))
    for k, level in enumerate(
        (1, 0.38, 0.14, 0.05, 0.02, 0.01, 0.006, 0.005, 0.003, 0.002, 0.001, 0.001), 1
    )
]
BUBBLE = [(1, 1, 0.0252), (2, 0.14, 0.0147), (3, 0.06, 0.0105), (4, 0.025, 0.00735), (6, 0.01, 0.0042)]

# partials (ratio, level, decay s), level of the octave below, attack s, pitch slide
VOICES = {
    "key": (PIANO, 0.48, 0.012, False),
    "pluck": (PLUCK, 0.48, 0.0105, False),
    "bubble": (BUBBLE, 0.42, 0.012, True),
    "scoop": (PIANO, 0.48, 0.012, True),
}

LOW = 392.0 * 2 ** (-7 / 12)
DEEP = 196.0

# voice, root Hz, second note (semitones up; None = one note, a fourth lower for
# stop), gap s, first note's level, tail length, octave-below share, start/stop gain
RECIPES = {
    "low-bubbles": ("bubble", LOW, 5, 0.048, 0.9, 1.49169921875, 0.8, 0.685017937, 0.635255674),
    "low-hop": ("key", LOW, 5, 0.040, 0.85, 1.33447265625, 0.8, 0.421655725, 0.426596578),
    "droplet": ("bubble", 246.9, 7, 0.056, 0.85, 1.5, 0.75, 0.650362251, 0.674220602),
    "pebble": ("bubble", 233.1, 3, 0.044, 0.9, 1.5, 0.75, 0.901796629, 0.794870450),
    "pop": ("bubble", 261.6, None, 0, 1, 2.1, 0.75, 0.765522393, 0.822295213),
    "bloop": ("scoop", 233.1, 5, 0.046, 0.85, 1.35, 0.75, 0.503609278, 0.470838334),
    "puddle": ("bubble", 174.6, 7, 0.060, 0.85, 1.5, 0.5, 0.934573555, 0.885401423),
    "deep-bubbles": ("bubble", DEEP, 5, 0.048, 0.9, 1.80322265625, 0.55, 0.836195676, 0.795964189),
    "deep-hop": ("key", DEEP, 5, 0.040, 0.85, 1.29052734375, 0.55, 0.567087855, 0.567047741),
    "deep-flick": ("pluck", DEEP, 7, 0.034, 0.8, 1.35009765625, 0.55, 0.490150817, 0.498664180),
    "deep-stride": ("pluck", DEEP, 7, 0.090, 0.8, 1.35, 0.55, 0.518740554, 0.562272098),
    "deep-stroll": ("pluck", DEEP, 7, 0.130, 0.8, 1.35, 0.55, 0.524344723, 0.533512227),
    "low-soft-key": ("key", LOW, None, 0, 1, 1.27685546875, 0.8, 0.600761988, 0.656061161),
    "deep-soft-key": ("key", DEEP, None, 0, 1, 1.27099609375, 0.55, 0.793681885, 0.890366927),
}


def note(voice: str, hz: float, rising: bool, tail: float, sub: float) -> np.ndarray:
    partials, sub_level, attack, slides = VOICES[voice]
    t = np.arange(int(RATE * (SECONDS - 0.01))) / RATE
    slide = (-0.2 if rising else 0.16) * np.exp(-t / 0.016) * slides
    ears = []
    for side in (-1, 1):
        phase = 2 * np.pi * np.cumsum(hz * 2 ** (side * EAR_CENTS / 2400) * (1 + slide)) / RATE
        ear = sum(
            level * np.sin(ratio * phase) * np.exp(-t / max(0.012, decay * tail))
            for ratio, level, decay in partials
        )
        ear = ear + sub_level * sub * np.sin(phase / 2) * np.exp(-t / (0.045 * tail))
        ears.append(ear * np.sin(np.pi / 2 * np.minimum(1, t / attack)) ** 2)
    return np.array(ears)


def cue(name: str, start: bool) -> np.ndarray:
    voice, root, step, gap, first, tail, sub, start_gain, stop_gain = RECIPES[name]
    if step is None:
        notes = [(0 if start else -5, 0.0, 1.0)]
    else:
        low, high = (0, step) if start else (step, 0)
        notes = [(low, 0.0, first), (high, gap, 1.0)]
    out = np.zeros((2, int(RATE * SECONDS)))
    for semitones, at, level in notes:
        played = level * note(voice, root * 2 ** (semitones / 12), start, tail, sub)
        offset = int(at * RATE)
        out[:, offset : offset + played.shape[1]] += played[:, : out.shape[1] - offset]
    fade = int(FADE * RATE)
    out[:, -fade:] *= np.cos(np.linspace(0, np.pi / 2, fade)) ** 2
    return out * (start_gain if start else stop_gain)


def original(start: bool) -> np.ndarray:
    """The first PyWhispr's two sine beeps: up for start, down for stop."""
    t = np.linspace(0, 0.09, int(RATE * 0.09), endpoint=False)
    envelope = np.minimum(1.0, np.minimum(t / 0.01, (0.09 - t) / 0.02))
    beeps = [np.sin(2 * np.pi * hz * t) * envelope for hz in (660.0, 880.0)]
    return np.concatenate(beeps if start else beeps[::-1])[None] * 0.25


def write_wav(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(len(samples))
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes((samples.T * 32767).astype("<i2").tobytes())


def main() -> None:
    SOUNDS.mkdir(parents=True, exist_ok=True)
    for which, start in (("start", True), ("stop", False)):
        write_wav(SOUNDS / f"original-{which}.wav", original(start))
        for name in RECIPES:
            write_wav(SOUNDS / f"{name}-{which}.wav", cue(name, start))


if __name__ == "__main__":
    main()
