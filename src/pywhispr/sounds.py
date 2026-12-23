"""The sounds played when recording starts and stops.

Each is a pair of files in assets/sounds, written by scripts/make_assets.py.
"""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, QUrl
from PySide6.QtMultimedia import QSoundEffect

from pywhispr.config import DEFAULT_SOUND

# Config value -> name on the settings page, in the order listed there.
SOUNDS = {
    "original": "Original PyWhispr",
    "low-bubbles": "Low bubbles",
    "low-hop": "Low hop",
    "droplet": "Droplet",
    "pebble": "Pebble",
    "pop": "Pop",
    "bloop": "Bloop",
    "puddle": "Puddle",
    "deep-bubbles": "Deep bubbles",
    "deep-hop": "Deep hop",
    "deep-flick": "Deep flick",
    "deep-stride": "Deep stride",
    "deep-stroll": "Deep stroll",
    "low-soft-key": "Low soft key",
    "deep-soft-key": "Deep soft key",
}

# Long enough for any cue to finish; after this its sink is dropped regardless.
SOUND_MAX_MS = 2000


def sound_path(sound: str, cue: str) -> Path:
    """The file for a sound's "start" or "stop" cue; an unknown sound is the default."""
    name = sound if sound in SOUNDS else DEFAULT_SOUND
    return Path(str(files("pywhispr") / "assets" / "sounds" / f"{name}-{cue}.wav"))


def play(parent: QObject, sound: str, cue: str, volume: float) -> None:
    # One effect per cue, destroyed after it: an effect's sink binds to the
    # device that was default when the effect was created, and a stalled sink
    # (headset powered off) hoards its samples until that device comes back,
    # then empties them all at once. A fresh one always has today's device,
    # and dropping it takes the sink and anything still queued in it with it.
    effect = QSoundEffect(parent)
    effect.setSource(QUrl.fromLocalFile(str(sound_path(sound, cue))))
    effect.setVolume(volume)
    effect.play()
    # Bound to the effect: the settings page may be closed, taking it along, first.
    QTimer.singleShot(SOUND_MAX_MS, effect, effect.deleteLater)
