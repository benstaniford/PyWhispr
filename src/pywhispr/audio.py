"""Microphone capture via sounddevice/PortAudio."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

import numpy as np

from pywhispr.stt.base import SAMPLE_RATE

log = logging.getLogger(__name__)

BLOCK_SIZE = 1600  # 100 ms at 16 kHz → level updates 10x/sec

# How long stopping the stream may take before it counts as wedged. A healthy
# stop is a few milliseconds; this only has to be shorter than a user's patience.
STOP_TIMEOUT_S = 2.0

WEDGED_MESSAGE = "The audio system stopped responding. Restart the app to record again."


def rms_level(block: np.ndarray) -> float:
    """Perceptual-ish level in [0, 1] from a float32 audio block.

    Normal speech RMS sits around 0.02–0.2, so scale logarithmically over
    roughly -50 dBFS..0 dBFS to get a useful meter range.
    """
    rms = float(np.sqrt(np.mean(np.square(block, dtype=np.float64))))
    if rms <= 0.0:
        return 0.0
    db = 20.0 * np.log10(rms)
    return float(np.clip((db + 50.0) / 50.0, 0.0, 1.0))


# PortAudio lists every physical microphone once per Windows host API, so the
# choice of one host API is what makes the list show each device once. It is
# DirectSound and not the more modern WASAPI because WASAPI is shared-mode here
# and will not resample: opening 16 kHz on it fails outright with "Invalid
# sample rate", and WDM-KS has no blocking API at all. MME records but truncates
# every name to 31 characters ("Microphone (Logitech PRO X Wire").
PREFERRED_HOST_API = "Windows DirectSound"

# Each Windows host API adds a pseudo-device standing for "whatever the system
# default is" — which the settings page already offers as its own first entry.
PSEUDO_DEVICES = frozenset({"Primary Sound Capture Driver", "Microsoft Sound Mapper - Input"})

# MME truncates names to MAXPNAMELEN-1, so a name persisted before this list was
# narrowed to one host API may be a prefix of the real one.
MME_NAME_LIMIT = 31


def refresh_devices() -> None:
    """Re-enumerate audio hardware so a mic added/removed since import is seen.

    PortAudio snapshots its device list at Pa_Initialize (on import) and never
    re-scans, so after an undock ``find_device`` and ``InputStream`` consult a
    stale table — the vanished mic still "appears" present and the system-default
    index points at the wrong device. Cycling terminate/initialize is
    sounddevice's documented way to refresh the list. Called at every recording
    start, which it is cheap enough for (~3 ms on Core Audio; the elapsed time is
    logged at debug so other host APIs can be checked). Best-effort: a failure here
    must not stop a recording from being attempted, and it is only safe to call
    with no stream open, which is why the record path calls it before opening one.
    """
    import sounddevice as sd

    started = time.perf_counter()
    try:
        sd._terminate()
        sd._initialize()
    except Exception:
        log.exception("Could not refresh the audio device list")
        return
    log.debug("Audio device list refreshed in %.1f ms", 1000 * (time.perf_counter() - started))


def all_input_devices() -> list[tuple[int, str]]:
    """(index, name) for every device that can record, every host API included.

    What a stored name is resolved against — never what is shown. Empty when
    PortAudio cannot be asked at all.
    """
    import sounddevice as sd

    try:
        devices = sd.query_devices()
    except Exception:
        log.exception("Could not list input devices")
        return []
    return [
        (index, str(device["name"]))
        for index, device in enumerate(devices)
        if device["max_input_channels"] > 0
    ]


def input_devices() -> list[tuple[int, str]]:
    """(index, name) for the devices to *show*: each physical microphone once.

    Falls back to the unfiltered list if the preferred host API is not here or
    has no inputs — a list with duplicates still lets someone pick a microphone,
    an empty one does not.
    """
    import sounddevice as sd

    devices = all_input_devices()
    try:
        host_apis = sd.query_hostapis()
        preferred = [
            (index, name)
            for index, name in devices
            if host_apis[sd.query_devices(index)["hostapi"]]["name"] == PREFERRED_HOST_API
            and name not in PSEUDO_DEVICES
        ]
    except Exception:
        log.exception("Could not group input devices by host API")
        return devices
    if not preferred:
        log.warning("No %s input devices; listing every host API", PREFERRED_HOST_API)
        return devices
    return preferred


def find_device(name: str) -> int | None:
    """The index of the input device called ``name``, or None if it is not here.

    Names are what gets persisted, not indices: an index is a position in
    PortAudio's list, so unplugging any other device renumbers it and the
    "chosen" microphone silently becomes a different one.

    A name saved under a host API this no longer lists still resolves: the shown
    devices are tried first, then every device, then — for a name MME truncated —
    the one device it is an unambiguous prefix of.
    """
    for candidates in (input_devices(), all_input_devices()):
        for index, device_name in candidates:
            if device_name == name:
                return index
        if len(name) >= MME_NAME_LIMIT:
            matches = [index for index, other in candidates if other.startswith(name)]
            if len(matches) == 1:
                return matches[0]
    return None


def display_name(name: str) -> str:
    """``name`` as it appears in the shown list, or unchanged if it is not there.

    A stored name may be an MME-truncated form of a device that is present, and
    marking that "not connected" while it records perfectly well is a lie.
    """
    index = find_device(name)
    if index is None:
        return name
    for shown_index, shown_name in input_devices():
        if shown_index == index:
            return shown_name
    return name


def trim_silence(audio: np.ndarray, max_gap_s: float, level: float) -> np.ndarray:
    """Shorten every quiet stretch longer than ``max_gap_s`` to ``max_gap_s``.

    Half of the kept gap stays on each side, so the model still hears a pause
    where it would put a full stop; only the long thinking stretches go, and with
    them the time spent transcribing nothing. Works in ``BLOCK_SIZE`` frames, a
    block quiet when its RMS is below ``level``. Either knob at 0 turns it off.
    """
    n = len(audio) // BLOCK_SIZE
    max_gap = int(max_gap_s * SAMPLE_RATE / BLOCK_SIZE)
    if max_gap <= 0 or level <= 0 or n <= max_gap:
        return audio
    frames = audio[: n * BLOCK_SIZE].reshape(n, BLOCK_SIZE)
    quiet = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1)) < level
    keep = np.ones(n, dtype=bool)
    head = max_gap // 2
    i = 0
    while i < n:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < n and quiet[j]:
            j += 1
        if j - i > max_gap:
            keep[i + head : j - (max_gap - head)] = False
        i = j
    return np.concatenate([frames[keep].ravel(), audio[n * BLOCK_SIZE :]])


class AudioRecorder:
    """Records mono float32 audio at 16 kHz until stopped.

    ``on_level`` (if given) is called from the PortAudio callback thread with a
    0..1 level roughly 10 times per second — keep it cheap and thread-safe
    (emitting a Qt signal is fine; Qt queues it to the GUI thread).
    """

    def __init__(
        self,
        device: int | None = None,
        on_level: Callable[[float], None] | None = None,
    ):
        self.device = device  # index, or None for the system default
        self._on_level = on_level
        self._stream = None
        self._blocks: list[np.ndarray] = []
        # While True the stream stays open but its blocks are dropped. Pausing
        # never stops the stream: a stop/start pair is exactly what can wedge
        # Core Audio (see stop()).
        self.paused = False
        # Set when a stream would not stop in time. Its close is still blocked
        # inside Core Audio, holding PortAudio's locks, so no further call into
        # PortAudio — opening a stream, refreshing the device list — is safe.
        self.wedged = False
        # Callback status flags (input overflow and the like) this recording.
        # Each one can mean samples were dropped, i.e. missing words.
        self.status_count = 0

    @property
    def recording(self) -> bool:
        return self._stream is not None

    def start(self) -> None:
        import sounddevice as sd

        if self.wedged:
            raise RuntimeError(WEDGED_MESSAGE)
        if self._stream is not None:
            raise RuntimeError("Already recording")
        self._blocks = []
        self.paused = False
        self.status_count = 0

        def callback(indata, frames, time_info, status):
            if status:
                self.status_count += 1
                log.warning("Audio input status: %s", status)
            if self.paused:
                return
            block = indata[:, 0].copy()
            self._blocks.append(block)
            if self._on_level is not None:
                self._on_level(rms_level(block))

        self._stream = sd.InputStream(
            device=self.device,
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=BLOCK_SIZE,
            callback=callback,
        )
        self._stream.start()
        log.debug("Recording started (device=%s)", self.device)

    def reset(self) -> None:
        """Throw away what has been captured and keep the stream open.

        Rebinding the list rather than clearing it: the PortAudio callback thread
        may be appending at this very moment, and a block that lands in the old
        list is exactly what the user asked to lose.
        """
        if self._stream is None:
            raise RuntimeError("Not recording")
        dropped = len(self._blocks)
        self._blocks = []
        log.debug("Recording reset: %d block(s) dropped", dropped)

    def stop(self, timeout: float = STOP_TIMEOUT_S) -> np.ndarray:
        """End the recording and return what was captured.

        The stream is stopped on a thread of its own, waited for up to
        ``timeout``. PortAudio's Core Audio backend can deadlock in
        ``Pa_StopStream``: ``AudioOutputUnitStop`` holds the AudioUnit's lock
        while waiting on the HAL's IO mutex, and the IO thread holds that mutex
        while PortAudio's is-running listener asks the AudioUnit for a property.
        Seen from a stop that followed a start closely (a double-pressed hotkey).
        Called on the GUI thread, that froze the whole app for good; now the
        captured audio is still returned and ``wedged`` says what happened.
        """
        if self._stream is None:
            raise RuntimeError("Not recording")
        stream, self._stream = self._stream, None
        closed = threading.Event()

        def close():
            try:
                stream.stop()
                stream.close()
            except Exception:
                # The device may have vanished mid-recording (undock). The blocks
                # already captured are still good; losing the stream must not lose
                # them, nor strand the caller mid state-transition.
                log.exception("Error closing the audio stream; keeping captured audio")
            finally:
                closed.set()

        # Daemon: a close stuck in Core Audio must not hold the process open at exit.
        threading.Thread(target=close, name="pywhispr-audio-close", daemon=True).start()
        if not closed.wait(timeout):
            self.wedged = True
            log.error("Audio stream did not stop within %.1fs; PortAudio is wedged", timeout)
        audio = (
            np.concatenate(self._blocks) if self._blocks else np.zeros(0, dtype=np.float32)
        )
        self._blocks = []
        log.debug("Recording stopped: %.1fs captured", len(audio) / SAMPLE_RATE)
        return audio
