"""User configuration: TOML file in the platform config directory."""

from __future__ import annotations

import dataclasses
import logging
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

import tomli_w
from platformdirs import user_config_dir

from pywhispr import flavor

log = logging.getLogger(__name__)

# The Lite build (flavor.IS_LITE) reports "PyWhisprLite" here, which gives it its
# own config directory so it and a full install do not share one config.toml.
APP_NAME = flavor.PRODUCT_NAME

DEFAULT_HOTKEY_MAC = "<cmd>+<shift>+<space>"
DEFAULT_HOTKEY_OTHER = "<ctrl>+<alt>+<space>"

# Same chord as dictation but with Backspace: "erase what I have said so far".
DEFAULT_RESET_HOTKEY_MAC = "<cmd>+<shift>+<backspace>"
DEFAULT_RESET_HOTKEY_OTHER = "<ctrl>+<alt>+<backspace>"
DEFAULT_PAUSE_HOTKEY_MAC = "<cmd>+<alt>+p"
DEFAULT_PAUSE_HOTKEY_OTHER = "<ctrl>+<alt>+p"

DEFAULT_SOUND = "original"


def default_hotkey() -> str:
    return DEFAULT_HOTKEY_MAC if sys.platform == "darwin" else DEFAULT_HOTKEY_OTHER


def default_reset_hotkey() -> str:
    return DEFAULT_RESET_HOTKEY_MAC if sys.platform == "darwin" else DEFAULT_RESET_HOTKEY_OTHER


def default_pause_hotkey() -> str:
    return DEFAULT_PAUSE_HOTKEY_MAC if sys.platform == "darwin" else DEFAULT_PAUSE_HOTKEY_OTHER


@dataclass
class Config:
    hotkey: str = dataclasses.field(default_factory=default_hotkey)
    # Pressed mid-recording: drop what has been said so far and keep recording,
    # for when the sentence came out wrong. "" turns it off.
    reset_hotkey: str = dataclasses.field(default_factory=default_reset_hotkey)
    # Pressed mid-recording: stop capturing until pressed again, so thinking time
    # is not transcribed. The dictation hotkey still stops as usual. "" turns it off.
    pause_hotkey: str = dataclasses.field(default_factory=default_pause_hotkey)
    # Pressed while idle: paste the last dictation again at the caret, for one that
    # went to a window without the focus. Unbound by default: every global hotkey
    # steals that chord from every other app, so it is opt-in from Settings.
    repaste_hotkey: str = ""
    # Pressed while idle: open Recent dictations with the newest one ready to have a
    # wrong word fixed. Unbound by default, for the same reason.
    fix_hotkey: str = ""
    # Which microphone. input_device_name is what the settings page writes and
    # what wins: PortAudio indices are positions in a list that renumbers when
    # any other device is unplugged. input_device (an index) is still honoured
    # for configs written before names existed, and when no name is set.
    input_device: int | None = None  # None = system default microphone
    input_device_name: str | None = None
    model_override: str | None = None  # HuggingFace repo id; None = platform default
    # ONNX (Windows/Linux) only. None (the default) chooses: "int8" when the model
    # ends up on the CPU, where it is ~2x faster, and full precision on the GPU,
    # where int8 is *slower*. Set it explicitly ("int8" / "") to override.
    model_quantization: str | None = None
    # How many CPU threads a transcription may use. Fewer is faster here than
    # onnxruntime's default of one per core — see stt/onnx_backend.py. None uses
    # PyWhispr's tuned default; 0 restores onnxruntime's.
    stt_threads: int | None = None
    # Offer the one-time CUDA download when there is an NVIDIA GPU going unused.
    # Set false (or answer "Never") to stop asking; the settings page still has it.
    offer_gpu_setup: bool = True
    # Where the gigabytes go. None keeps the platform defaults (the Hugging Face
    # cache and the app's data directory, both on the system drive); set either to
    # a path on another drive when C: has no room. See storage.py.
    model_cache_dir: str | None = None
    cuda_dir: str | None = None
    directml_dir: str | None = None
    # GPU acceleration itself, once its libraries are downloaded. False turns it off
    # without deleting the ~1.2 GB — the settings page's "Disable…", so
    # turning it back on costs no download. "pywhispr disable-gpu" is the one that
    # deletes. Outranks use_directml: off means off, whichever path is installed.
    use_gpu: bool = True
    # DirectML is the GPU path for cards CUDA 13 cannot use (pre-Turing NVIDIA, and
    # every AMD or Intel GPU). None means "use it if it has been downloaded"; False
    # turns it off without deleting it. See directml.py.
    use_directml: bool | None = None
    max_recording_seconds: int = 120
    # The microphone stays open this long after the hotkey stops a recording.
    # People release the key as the last word ends, and that word was cut off.
    stop_tail_ms: int = 500
    # Quiet stretches longer than trim_silence_seconds are cut down to that length
    # before transcription (half kept each side, so the model still hears the pause
    # it punctuates on). A block counts as quiet below silence_level RMS (0..1);
    # raise it for a noisy mic. 0 for either turns trimming off.
    trim_silence_seconds: float = 2.0
    silence_level: float = 0.01
    play_sounds: bool = True
    # Which one: a key of sounds.SOUNDS. "original" is the beep PyWhispr began with.
    recording_sound: str = DEFAULT_SOUND
    sound_volume: float = 0.4  # 0-1, on top of the system volume
    # Quieten everything else while recording and put it back when it stops.
    # duck_volume is a 0–1 fraction of the *current* level (the default 0 silences).
    # Windows turns each other application down individually; macOS has no per-app
    # output volume, so it dips the default output device — the whole machine, our
    # own cues included. Ignored elsewhere. See ducking.py.
    duck_other_audio: bool = True
    duck_volume: float = 0.0
    paste_delay_ms: int = 150
    clipboard_restore_delay_ms: int = 300
    # Continuation joining: make consecutive dictations read as one passage.
    # Only ever adds a space or lower-cases the new text — never edits what is
    # already in the document.
    join_continuations: bool = True
    lowercase_continuations: bool = True
    context_chars: int = 64
    context_memory_seconds: int = 90
    # Filler removal: "um"/"uh"-style hesitations. extra_filler_words adds terms
    # of your own; keep_filler_words spares a built-in.
    remove_fillers: bool = True
    extra_filler_words: list[str] = dataclasses.field(default_factory=list)
    keep_filler_words: list[str] = dataclasses.field(default_factory=list)
    # Spoken restart: say one of these and only what follows the last of them is
    # kept. Doubled by default because a repeated word is easy to say deliberately
    # and all but absent from natural speech, and only ever matched as a segment
    # of its own — so "I can scratch that surface" is safe. Add your own
    # ("scratch scratch", "reset reset", or a single invented marker); empty
    # turns it off. See scratch.py.
    voice_reset_phrases: list[str] = dataclasses.field(default_factory=lambda: ["clear clear"])
    # Custom vocabulary: correct the transcript's spelling of terms listed in
    # vocabulary.txt (Settings… → Text → Edit vocabulary…). vocabulary_fuzzy fixes a
    # near miss, by sound where the backend can (stt/boost.py) and by spelling
    # otherwise; turn it off to only ever match terms exactly.
    vocabulary_enabled: bool = True
    vocabulary_fuzzy: bool = True
    # Spoken numbers written as digits: "one one eight zero" -> 1180, "twenty
    # five" -> 25. Only a run of two or more numbers is converted, so a lone
    # number word is left as a word ("one of the reasons"). See numbers.py.
    numbers_to_digits: bool = True
    # Spoken letters joined into one token, and a code hyphenated: "E P M one one
    # eight zero" -> EPM-1180, "A B C" -> ABC. Capitals only, so "Windows 11" and
    # "at 5 pm" are left alone; a run of letters on its own needs three of them.
    # See acronyms.py.
    letters_to_acronyms: bool = True
    # Intent correction (Apple silicon Macs, macOS 26+, Apple Intelligence on): the
    # on-device Apple model edits the transcript after Parakeet has written it. Off
    # by default. The jobs widen what it may change, so each is its own switch;
    # anything that fails, or does not look like an edit, or takes longer than
    # intent_timeout_s, pastes the transcript as it was. See intent.py.
    intent_enabled: bool = False
    intent_self_corrections: bool = True
    intent_grammar: bool = True
    intent_formatting: bool = False
    intent_rephrase: bool = False
    intent_timeout_s: float = 3.0
    # Plugins: a phrase you say, and what happens when you say it (Settings… →
    # Advanced → Open folder…). plugins_enabled is the master switch;
    # plugin_actions_enabled leaves plugins able to rewrite text but stops them
    # doing anything else, which is the half that can reach outside PyWhispr.
    # Per-plugin: [plugins.<name>] enabled = false. See plugins/registry.py.
    plugins_enabled: bool = True
    plugin_actions_enabled: bool = True
    plugins: dict[str, dict] = dataclasses.field(default_factory=dict)
    # Network transcription API. Open to the LAN with no authentication:
    # set api_host to "127.0.0.1" to keep it on this machine only.
    api_enabled: bool = True
    api_host: str = "0.0.0.0"
    api_port: int = 9149
    api_max_audio_seconds: int = 300
    api_max_queue: int = 4
    # PyWhisprLite only: the transcription server this client sends audio to
    # (a full PyWhispr's api_host:api_port, or any compatible /v1/transcribe).
    # Empty prompts on startup — see ui/server_dialog.py. Ignored by the full app.
    server_url: str = ""


def config_path() -> Path:
    return Path(user_config_dir(APP_NAME)) / "config.toml"


def load_config(path: Path | None = None) -> Config:
    """Load config, creating a default file on first run.

    Unknown keys are ignored so old configs survive upgrades.
    """
    path = path or config_path()
    if not path.exists():
        cfg = Config()
        save_config(cfg, path)
        log.info("Created default config at %s", path)
        return cfg

    with open(path, "rb") as f:
        data = tomllib.load(f)

    known = {f.name for f in dataclasses.fields(Config)}
    unknown = set(data) - known
    if unknown:
        log.warning("Ignoring unknown config keys in %s: %s", path, ", ".join(sorted(unknown)))
    return Config(**{k: v for k, v in data.items() if k in known})


def save_config(cfg: Config, path: Path | None = None) -> None:
    path = path or config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # TOML has no null: drop None values; load_config restores them as defaults.
    data = {k: v for k, v in dataclasses.asdict(cfg).items() if v is not None}
    with open(path, "wb") as f:
        tomli_w.dump(data, f)
