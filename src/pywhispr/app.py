"""Application orchestrator: hotkey → record → transcribe → paste."""

from __future__ import annotations

import dataclasses
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from enum import Enum, auto

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

from pywhispr import flavor, gpu, intent, recordings, sounds
from pywhispr.acronyms import is_acronym_substitution, to_acronyms
from pywhispr.api import QUEUE_TIMEOUT_SECONDS, TranscriptionServer
from pywhispr.audio import (
    WEDGED_MESSAGE,
    AudioRecorder,
    find_device,
    refresh_devices,
    trim_silence,
)
from pywhispr.caret import ContextTracker
from pywhispr.config import Config, save_config
from pywhispr.ducking import create_ducker
from pywhispr.filler import filler_words, is_deletion_only, remove_fillers
from pywhispr.history import TranscriptHistory
from pywhispr.hotkey import create_hotkey_listener
from pywhispr.injector import TextInjector
from pywhispr.join import join_text
from pywhispr.logging_setup import log_environment, log_path
from pywhispr.numbers import is_digit_substitution, to_digits
from pywhispr.platform_setup import MACOS_PERMISSIONS_HELP, warn_if_missing_permissions
from pywhispr.plugins.actions import ActionRunner
from pywhispr.plugins.engine import PendingAction, apply_plugins
from pywhispr.plugins.registry import load_plugins
from pywhispr.scratch import compile_reset_phrases, is_suffix_of, strip_before_reset
from pywhispr.stt import create_backend
from pywhispr.stt.base import SAMPLE_RATE
from pywhispr.tray import TrayIcon
from pywhispr.ui.overlay import OPEN_MS, OverlayWindow
from pywhispr.vocab import (
    Rule,
    add_to_vocabulary,
    apply_vocabulary,
    lines_for_fix,
    load_vocabulary,
    terms_to_listen_for,
)

log = logging.getLogger(__name__)

# Holding a double-tap's second key at least this long makes it push-to-talk
# (stop on release); a quicker double-tap latches recording instead.
PUSH_TO_TALK_HOLD_SECONDS = 0.35

# After the history picker closes, how long the previously focused window is
# given to take the focus back before the paste keystroke goes out.
FOCUS_RESTORE_MS = 150
# The repaste hotkey fires while its modifiers are still down, and a synthetic
# Ctrl+V under a held Alt+Shift arrives as Ctrl+Alt+Shift+V. So the paste waits
# for the keys to come up, polling, and goes anyway after the cap.
RELEASE_POLL_MS = 20
RELEASE_WAIT_MS = 2000

# How long "Starting over…" replaces the waveform after the reset hotkey.
RESET_FEEDBACK_MS = 700

# Settings that cannot take effect in a running process: the API's socket is bound
# at startup and plugins are imported once and cannot be un-imported (see
# plugins/registry.py). Changing one of these earns a restart notice rather than a
# silent no-op.
RESTART_FIELDS = ("api_enabled", "api_host", "api_port", "plugins_enabled", "plugin_actions_enabled")


class State(Enum):
    LOADING = auto()
    IDLE = auto()
    OPENING = auto()  # hotkey pressed, microphone not live yet
    RECORDING = auto()
    TRANSCRIBING = auto()
    INSERTING = auto()


class PyWhisprApp(QObject):
    """Owns all components and the state machine. Lives on the Qt main thread.

    Cross-thread events (hotkey presses from pynput's thread, mic levels from
    the PortAudio callback thread, worker results) arrive as queued Qt signal
    emissions, so all state transitions happen on the main thread.
    """

    _hotkey_toggled = Signal()
    _hotkey_released = Signal(float)  # double-tap activating key released; held seconds
    _reset_requested = Signal()
    _pause_requested = Signal()
    _history_requested = Signal()
    _repaste_requested = Signal()
    _fix_requested = Signal()
    _mic_level = Signal(float)
    _mic_opened = Signal(str)  # what went wrong, or ""
    _mic_closed = Signal(object)  # the audio, or the exception
    _notice = Signal(str, str)  # a tray notification from the mic thread
    _model_ready = Signal()
    _model_failed = Signal(str)
    _transcribed = Signal(str)
    _tidying = Signal()  # the worker is handing the transcript to the intent model
    _transcribe_failed = Signal(str)
    _quit_requested = Signal()  # another process (an installer) asked us to exit

    def __init__(self, cfg: Config, guard=None):
        super().__init__()
        self.cfg = cfg
        self.state = State.LOADING
        # Ownership of "the one running instance", injected by run_app rather than
        # reached as module state, so tests that build an app directly claim no
        # named event and no socket. See pywhispr.instance.
        self._guard = guard
        self._quitting = False
        self._quit_requested.connect(self._on_quit_requested)

        self.backend = create_backend(cfg)
        log.debug("Backend selected: %s", self.backend.name)
        self.overlay = OverlayWindow()
        # No GPU entry on macOS: neither CUDA nor DirectML has a build for it and
        # Apple Silicon is on the Metal GPU through MLX already, so the entry could
        # only ever say no — and until the triggered(checked) fix in tray.py it said
        # yes instead and started a download that could only fail.
        self._gpu_possible = gpu.supported()
        self.tray = TrayIcon(
            on_quit=self._quit,
            on_toggle=self._hotkey_toggled.emit,
            on_show_history=self._history_requested.emit,
            on_settings=self._show_settings,
        )
        self._progress_window = None  # kept alive while anything is downloading
        self._load_model = None  # set by start(), possibly deferred behind GPU setup
        self._asked_about_gpu = False
        self._waiting_for_gpu_setup = False
        # Rebound wholesale (never mutated) when the editor saves, so the API's
        # request threads can read it without a lock.
        self._vocab: list[Rule] = load_vocabulary()
        # Loaded once and never rebound, so the API's request threads can read it
        # without a lock either. Plugins cannot be reloaded — see registry.py.
        self._plugins = load_plugins(cfg)
        # Only built where something could actually use it. A plugin's actions are
        # the half that reaches outside PyWhispr, so they have their own switch.
        self._actions = (
            ActionRunner()
            if cfg.plugin_actions_enabled and any(p.act is not None for p in self._plugins)
            else None
        )
        # Filled by the plugin pass, drained once the text has been inserted.
        self._pending_actions: tuple[PendingAction, ...] = ()
        # (start, end, html) spans over the text about to be pasted, for content
        # plain text cannot carry — see injector.insert and richclip.
        self._rich_spans: tuple[tuple[int, int, str], ...] = ()
        self._fillers = filler_words(cfg.extra_filler_words, cfg.keep_filler_words)
        self._reset_phrases = compile_reset_phrases(cfg.voice_reset_phrases)
        self.injector = TextInjector(cfg.paste_delay_ms, cfg.clipboard_restore_delay_ms)
        self._context = ContextTracker(
            max_chars=cfg.context_chars, memory_seconds=cfg.context_memory_seconds
        )
        self._last_inserted: str | None = None
        # The last few transcripts, so one that auto-pasted into the wrong window
        # can still be recovered. In memory only — see history.py.
        self._history = TranscriptHistory()
        # The dictation in progress, saved to disk for debugging. See recordings.py.
        self._recording = recordings.Recording()
        self.recorder = AudioRecorder(device=cfg.input_device, on_level=self._mic_level.emit)
        # The name of a chosen microphone we have already complained about, so an
        # unplugged one is reported once rather than at every dictation.
        self._missing_device: str | None = None
        self.ducker = create_ducker(cfg)
        self.listener = create_hotkey_listener(
            cfg.hotkey,
            on_toggle=self._hotkey_toggled.emit,
            on_release=self._hotkey_released.emit,
        )
        # Its own listener, and one that is never stopped around a dialog the way
        # the dictation one is: pressing it does nothing outside RECORDING, and
        # no dialog can be open while a recording is running.
        # The pause one is the same shape for the same reason.
        self.reset_listener = self._side_listener(cfg.reset_hotkey, self._reset_requested.emit)
        self.pause_listener = self._side_listener(cfg.pause_hotkey, self._pause_requested.emit)
        # Also never stopped around a dialog, though it does act while IDLE:
        # _on_repaste refuses while a modal is open instead.
        self.repaste_listener = self._side_listener(
            cfg.repaste_hotkey, self._repaste_requested.emit
        )
        self.fix_listener = self._side_listener(cfg.fix_hotkey, self._fix_requested.emit)
        # Paused mid-recording: the stream stays open and drops its blocks. Kept
        # here rather than read off the recorder — the app owns recording state.
        self._paused = False
        # True during the stop_tail_ms after a stop request; see _stop_recording.
        self._stopping = False
        # One thread for its whole life: PortAudio is re-initialised on it.
        self._mic_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pywhispr-mic")
        self._max_duration_left = 0  # ms left on the max-duration clock at pause
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pywhispr-stt")
        self._model_error: str | None = None

        # Network API. Requests run on their own threads but hand the actual
        # transcription to _worker, so the model is still only ever used by one
        # thread at a time and remote work queues behind local dictation.
        # Not in the Lite build: it has no local model to expose — it is itself a
        # client of some other machine's API — so hosting one would only forward.
        self.api = (
            TranscriptionServer(
                transcribe=self._api_transcribe,
                status=self._api_status,
                host=cfg.api_host,
                port=cfg.api_port,
                max_audio_seconds=cfg.api_max_audio_seconds,
                max_queue=cfg.api_max_queue,
            )
            if cfg.api_enabled and not flavor.IS_LITE
            else None
        )

        # Push-to-talk bookkeeping: did the last activation start a recording,
        # and when. Set on activate, consumed on the activating key's release.
        self._activation_started_recording = False

        self._max_duration_timer = QTimer(self)
        self._max_duration_timer.setSingleShot(True)
        self._max_duration_timer.setInterval(cfg.max_recording_seconds * 1000)
        self._max_duration_timer.timeout.connect(self._on_max_duration)

        self._hotkey_toggled.connect(self._on_activate)
        self._hotkey_released.connect(self._on_activation_key_released)
        self._reset_requested.connect(self._on_reset)
        self._pause_requested.connect(self._on_pause)
        self._history_requested.connect(self._show_history)
        self._repaste_requested.connect(self._on_repaste)
        self._fix_requested.connect(self._on_fix_hotkey)
        self._mic_level.connect(self.overlay.on_level)
        self._mic_opened.connect(self._on_mic_opened)
        self._mic_closed.connect(self._on_mic_closed)
        self._notice.connect(self._on_notice)
        self._model_ready.connect(self._on_model_ready)
        self._model_failed.connect(self._on_model_failed)
        self._transcribed.connect(self._on_transcribed)
        self._tidying.connect(self._on_tidying)
        self._transcribe_failed.connect(self._on_transcribe_failed)
        self.injector.finished.connect(self._on_insert_finished)

    # -- startup / shutdown ------------------------------------------------

    def start(self) -> None:
        # Without importing onnxruntime: the GPU question has not been asked yet,
        # and DirectML can only replace onnxruntime before its first import. The
        # backend logs the version and providers when it loads.
        log_environment(allow_onnxruntime_import=False)
        log.info(
            "Starting: hotkey=%s, device=%s, api=%s, max_recording=%ss",
            self.cfg.hotkey,
            self.cfg.input_device_name
            or (self.cfg.input_device if self.cfg.input_device is not None else "system default"),
            f"{self.cfg.api_host}:{self.cfg.api_port}" if self.cfg.api_enabled else "disabled",
            self.cfg.max_recording_seconds,
        )
        self.tray.show()
        self.tray.set_status("Loading model…")
        if self.api is not None and not self.api.start():
            self.tray.notify(
                f"{flavor.PRODUCT_NAME}: network API off",
                f"Port {self.cfg.api_port} is already in use. Dictation still works.",
            )
        if not warn_if_missing_permissions():
            self.tray.notify(f"{flavor.PRODUCT_NAME}: clipboard mode", MACOS_PERMISSIONS_HELP)
        try:
            self.listener.start()
            log.info("Hotkey listener started (%s)", type(self.listener).__name__)
        except Exception as exc:  # bad hotkey string, missing permission, ...
            # Not fatal: the tray menu can still open the settings or quit, and
            # an app that silently disappears teaches the user nothing.
            log.exception("Could not register hotkey %r", self.cfg.hotkey)
            self._report_error(
                "Hotkey not registered",
                f"Could not register {self.cfg.hotkey!r}: {exc}. "
                "Use the tray menu's Settings… to pick a different one.",
            )
        if self._guard is not None:
            # emit, not _quit: the watcher calls this from its own thread, and a
            # queued signal is how everything else here crosses onto the GUI one.
            self._guard.on_quit(self._quit_requested.emit)
        self._check_double_tap_permission(self.cfg.hotkey)
        for attr, chord in (
            ("reset_listener", self.cfg.reset_hotkey),
            ("pause_listener", self.cfg.pause_hotkey),
            ("repaste_listener", self.cfg.repaste_hotkey),
            ("fix_listener", self.cfg.fix_hotkey),
        ):
            if getattr(self, attr) is None:
                continue
            try:
                getattr(self, attr).start()
                log.info("%s listening on %s", attr, chord)
            except Exception as exc:
                # Not even worth a notification: dictation itself still works.
                log.warning("Could not register %s %r: %s", attr, chord, exc)
                setattr(self, attr, None)

        def load():
            started = time.monotonic()
            try:
                self.backend.load()
                log.info("Model ready in %.1fs", time.monotonic() - started)
                self._model_ready.emit()
            except Exception as exc:
                log.exception("Model load failed after %.1fs", time.monotonic() - started)
                self._model_failed.emit(f"{type(exc).__name__}: {exc}")

        self._load_model = load
        if flavor.IS_LITE:
            # No local model, so none of the download/storage/GPU first-run flows
            # apply — just make sure we know which server to talk to, then connect.
            if not self.cfg.server_url:
                self._prompt_for_server()
            self._begin_model_load()
            return
        self._offer_another_drive()
        if self._offer_gpu_before_downloading():
            return  # the model load waits for the CUDA setup to finish
        self._begin_model_load()

    def _begin_model_load(self) -> None:
        log.info("Loading %s (a first run downloads the model)...", self.backend.name)
        self._show_model_download()
        self._worker.submit(self._load_model)
        # Loads PortAudio now, which would otherwise add about 200 ms to opening the
        # microphone for the first dictation.
        self._mic_worker.submit(refresh_devices)
        if self.cfg.play_sounds:
            # Likewise Qt's audio, 140 ms that would freeze the first pill: silent.
            sounds.play(self, self.cfg.recording_sound, "start", 0.0)

    def _offer_another_drive(self) -> None:
        """Ask where the downloads should go, while asking still changes anything.

        Before the GPU question, because it decides where the CUDA libraries land
        too, and before any load, because afterwards the bytes are already on the
        wrong drive. Silent unless a location is already configured or the default
        one has room — see storage_dialog.should_ask.
        """
        if self.cfg.model_cache_dir or self.cfg.cuda_dir:
            return
        from pywhispr.download import model_cached

        if model_cached():
            return
        from pywhispr.ui.storage_dialog import ask_where_to_store, should_ask

        if not should_ask():
            return
        base = ask_where_to_store()
        if base is None:
            return

        from pywhispr.storage import apply_overrides, set_base_dir

        set_base_dir(self.cfg, base)
        save_config(self.cfg)
        # The environment alone is not enough here: asking the question imported
        # huggingface_hub.constants to find the default, so its HF_HUB_CACHE is
        # already fixed at the old path.
        apply_overrides(self.cfg)
        self._redirect_hf_cache()

    def _redirect_hf_cache(self) -> None:
        """Make the already-imported huggingface_hub honour the new directory.

        Patching the constant is enough because only ``constants`` has been imported
        so far: the modules that copy the value out of it come in later, with
        ``onnx_asr`` inside the model load. Failing is not fatal either way — the
        choice is saved, so a restart picks it up.
        """
        target = self.cfg.model_cache_dir
        if not target:
            return
        try:
            import huggingface_hub.constants as hf

            hf.HF_HUB_CACHE = target
        except Exception:
            log.debug("Could not redirect the live model cache path", exc_info=True)

    def _offer_gpu_before_downloading(self) -> bool:
        """Ask about the GPU first, while the choice still saves a download.

        Asked after loading — as it used to be — the answer arrives too late: the
        quantised weights the GPU has no use for are already on disk. True means the
        setup is running and will start the model load when it is done.
        """
        from pywhispr.download import model_cached

        if model_cached() or not self.cfg.offer_gpu_setup:
            return False
        kind = self._acceleration_on_offer()
        if kind is None:
            return False

        from pywhispr.ui.setup_window import ask_to_enable

        self._asked_about_gpu = True
        answer = ask_to_enable(first_run=True, kind=kind)
        if answer is None:
            self.cfg.offer_gpu_setup = False
            save_config(self.cfg)
            log.info("GPU acceleration declined for good")
        if not answer:
            return False

        if kind == "cuda":
            # Full precision from here on: the GPU is slower on the quantised
            # weights, so fetching them as well would be the waste this ordering
            # avoids. DirectML keeps whatever is configured — see setup_window.
            self.cfg.model_quantization = ""
            save_config(self.cfg)
            self.backend = create_backend(self.cfg)
        self._waiting_for_gpu_setup = True
        self._run_gpu_setup(first_run=True, kind=kind)
        return True

    def _acceleration_on_offer(self) -> str | None:
        """"cuda", "directml", or None — which GPU path is worth offering here.

        CUDA first because it is much faster where it runs at all; DirectML is the
        fallback for what CUDA 13 dropped (pre-Turing NVIDIA) and never covered
        (AMD, Intel).
        """
        from pywhispr import cuda, directml

        worth_it, why_not = cuda.can_offer()
        if worth_it:
            return "cuda"
        log.debug("Not offering CUDA: %s", why_not)

        worth_it, why_not_dml = directml.can_offer()
        if worth_it:
            return "directml"
        log.debug("Not offering DirectML either: %s", why_not_dml)
        return None

    def _run_gpu_setup(self, first_run: bool = False, kind: str = "cuda"):
        if not self.cfg.use_gpu:
            # Setting it up is asking for it. The check at the end of the setup runs
            # in a subprocess that reads the config, so leaving the switch off would
            # have it report the CPU and call the install a failure.
            gpu.turn_on(self.cfg)
        window = self._setup_window()
        window.setup_finished.connect(self._on_gpu_setup_finished)
        window.start_gpu_setup(first_run=first_run, kind=kind)
        return window

    def _setup_window(self):
        """The single window everything downloading reports into.

        One window with a line per activity, because either download can start while
        the other is running — the model at startup, GPU setup from the tray — and a
        window each meant two bars counting overlapping bytes.
        """
        from pywhispr.ui.foreground import show_in_front
        from pywhispr.ui.setup_window import SetupWindow

        if self._progress_window is None:
            self._progress_window = SetupWindow()
            self._progress_window.finished.connect(self._on_setup_window_closed)
        show_in_front(self._progress_window)
        return self._progress_window

    def _on_setup_window_closed(self, _result: int) -> None:
        self._progress_window = None

    def _on_gpu_setup_finished(self, worked: bool) -> None:
        """The libraries are in place (or are not), so the model can load now.

        Loading in this process rather than after a restart is deliberate:
        onnxruntime resolves providers when a session is built, and the libraries
        arrived before that happened.
        """
        if not self._waiting_for_gpu_setup:
            return  # tray-triggered setup: the model is already loaded
        self._waiting_for_gpu_setup = False
        if not worked:
            self.cfg.model_quantization = None
            save_config(self.cfg)
            self.backend = create_backend(self.cfg)
            log.info("GPU setup did not work out; loading the CPU model instead")
        else:
            self._activate_directml_if_just_installed()
        self._begin_model_load()

    def _activate_directml_if_just_installed(self) -> None:
        """Swap in the DirectML onnxruntime now, while that is still possible.

        Nothing has imported onnxruntime yet on this path — the startup report is
        asked not to — so the download that just finished can take effect in this
        process. Miss this moment and it only applies after a restart, which is
        what the first run used to do while promising nothing.
        """
        from pywhispr import directml

        if not directml.is_installed() or directml.is_active():
            return
        if directml.activate():
            self.backend = create_backend(self.cfg)  # a fresh backend picks the variant again

    def _show_model_download(self) -> None:
        """On a first run, show the download rather than a silent "Loading…"."""
        if flavor.IS_LITE:
            return  # nothing is downloaded: the model lives on the remote server
        from pywhispr.download import model_cached

        # Before the cached check, not after: download_mb depends on which variant
        # will be fetched, and load() does not decide until it runs on the worker
        # thread — so the size shown here would be the full-precision one whatever
        # we were about to download.
        choose = getattr(self.backend, "choose_quantization", None)
        if choose is not None:
            try:
                choose()
            except Exception:
                log.debug("Could not pick the model variant early", exc_info=True)

        # Against the size of *this* variant. A flat 400 MB meant that switching
        # from int8 to full precision — enabling a GPU does exactly that — saw
        # 785 MB in the cache, called it cached, and fetched 2.4 GB behind a
        # motionless "Loading model…". One such fetch died after 202 seconds with
        # nothing on screen to say so.
        expected_mb = getattr(self.backend, "download_mb", None)
        # A backend is duck-typed here, so the size is only trusted when it really
        # is one; anything else falls back to the old flat threshold rather than
        # throwing from the middle of startup.
        minimum_mb = int(expected_mb * 0.8) if isinstance(expected_mb, (int, float)) else 400
        if model_cached(minimum_mb=minimum_mb):
            return

        self._setup_window().track_model_download(self.backend.download_mb)

    def _finish_model_download(self, message: str | None = None) -> None:
        if self._progress_window is not None:
            self._progress_window.finish_model(message)

    @property
    def quitting(self) -> bool:
        """Shutting down, from whichever of the two directions. Read by run_app."""
        return self._quitting

    def _on_quit_requested(self) -> None:
        """Shut down because something outside asked us to — an installer, or a
        newer build that has just replaced this one.

        Ends in ``os._exit`` and that is deliberate. ``_quit`` has already done
        every piece of cleanup that matters (the mixer levels, the audio stream,
        the API socket, the listeners), but the transcription worker is a
        ``ThreadPoolExecutor`` whose threads are joined at interpreter exit, so a
        request arriving during a model load would leave the process alive for as
        long as that load takes — with an installer synchronously waiting on it.
        The tray's own Quit does not come through here and is unaffected.
        """
        QApplication.closeAllWindows()  # so the UI goes at once, not at exit
        self._quit()
        logging.shutdown()
        os._exit(0)

    def _quit(self) -> None:
        if self._quitting:
            return  # reachable from the tray and from a quit request at once
        self._quitting = True
        log.info("Quitting")
        if self._progress_window is not None:
            # Or a killed install leaves a pip or Hugging Face download running,
            # writing into the very directory an upgrade is replacing.
            self._progress_window.abandon()
        self.listener.stop()
        if self.reset_listener is not None:
            self.reset_listener.stop()
        if self.pause_listener is not None:
            self.pause_listener.stop()
        if self.repaste_listener is not None:
            self.repaste_listener.stop()
        if self.fix_listener is not None:
            self.fix_listener.stop()
        if self.api is not None:
            self.api.stop()  # before the worker, so no request is left orphaned
        try:
            if self.recorder.recording:
                self.recorder.stop()
        finally:
            # Unconditional, and shielded from a failing recorder stop: Windows
            # remembers per-app mixer levels, so quitting while ducked would
            # leave the user's other apps quiet for good.
            self.ducker.restore()
            self._release_clipboard()
        self._worker.shutdown(wait=False)
        self._mic_worker.shutdown(wait=False)
        if self._actions is not None:
            self._actions.stop()
        if self._guard is not None:
            self._guard.release()
        QApplication.quit()

    def _report_error(self, title: str, message: str) -> None:
        """Surface a non-recoverable-but-not-fatal error without exiting.

        Tray balloons are easy to miss (Windows routes them straight to the
        notification centre), so the message also lands in the tray tooltip,
        in the log, and on the overlay the next time the hotkey is pressed.
        """
        log.error("%s: %s", title, message)
        self.tray.set_status(message)
        self.tray.notify(title, f"{message}\n\nDetails: {log_path()}")

    # -- remote server (Lite build only) -------------------------------------

    def _prompt_for_server(self) -> None:
        """Ask for the server URL and apply it. Used at first run and from the tray."""
        from pywhispr.ui.server_dialog import ServerDialog

        url = ServerDialog.get_server_url(self.cfg.server_url)
        if url is None or url == self.cfg.server_url:
            return  # cancelled, or unchanged: nothing to rebuild
        self._apply_server_url(url)

    def _apply_server_url(self, url: str) -> None:
        """Save the new server, rebuild the backend and (re)connect to it."""
        self.cfg.server_url = url
        save_config(self.cfg)
        log.info("Server set; rebuilding the remote backend")
        self.backend = create_backend(self.cfg)
        self._set_state(State.LOADING)
        self.tray.set_status("Connecting to server…")
        # The load() is only a health check for the remote backend, but running it
        # off the worker keeps the pattern identical to the local backends and off
        # the UI thread.
        self._worker.submit(self._load_model)

    # -- network API hooks (called on API request threads) --------------------

    def _api_status(self) -> dict:
        """Snapshot for /v1/health.

        self.state is only ever written on the main thread, so an unsynchronised
        read here can at worst be one instant stale — harmless, since the
        backend itself rejects use before it is loaded.
        """
        if self._model_error is not None:
            status = "error"
        elif self.state == State.LOADING:
            status = "loading"
        else:
            status = "ready"
        return {"status": status, "backend": self.backend.name, "error": self._model_error}

    def _api_transcribe(self, audio) -> str:
        """Run a remote request on the single STT worker and wait for the text.

        No continuation joining: that belongs to the local dictation cycle,
        which has a caret to join onto. A remote caller has neither that nor
        any session. Filler removal, the vocabulary, spoken numbers and spoken
        letters do apply, because they are standing preferences about the text
        rather than session state.

        Plugins apply too, but only their rewrites — never their actions. This
        port is open to the LAN with no authentication (see ``config.api_host``),
        so anything that can reach it can choose the words that arrive here; a
        plugin's side effects must not be one keyword away from that. Nothing is
        stored on ``self`` either, since this runs on a request thread.
        """
        text = self._worker.submit(self._transcribe, audio).result(
            timeout=QUEUE_TIMEOUT_SECONDS + len(audio) / SAMPLE_RATE
        )
        corrected = self._acronyms(
            self._numbered(
                self._corrected(self._intended(self._cleaned(self._after_reset(text))))
            )
        )
        return self._via_plugins(corrected, collect_actions=False)

    # -- state transitions (main thread only) --------------------------------

    def _set_state(self, state: State) -> None:
        """Single funnel for state changes, so the log shows the machine move.

        A stuck state is the symptom of nearly every "nothing happened" bug, so
        every transition is recorded with where it came from.
        """
        if state is not self.state:
            log.debug("State %s → %s", self.state.name, state.name)
        self.state = state

    def _on_model_ready(self) -> None:
        self._finish_model_download()
        self._set_state(State.IDLE)
        self.tray.set_status(f"Ready — press {self.cfg.hotkey} to dictate")
        log.info("Ready. Press %s to start/stop dictation.", self.cfg.hotkey)
        QTimer.singleShot(0, self._maybe_offer_gpu)

    # -- GPU acceleration ----------------------------------------------------

    def _maybe_offer_gpu(self) -> None:
        """Offer the CUDA download once, if this machine would benefit.

        This is the path for an existing install, where the model is already
        downloaded and there is nothing left to save by asking first.
        """
        from pywhispr.stt.onnx_backend import session_providers

        if not self.cfg.offer_gpu_setup or self._asked_about_gpu:
            return
        if not self.cfg.use_gpu:
            return  # switched off on purpose; the tray entry is how it comes back
        providers = session_providers(getattr(self.backend, "_model", None))
        if any(p != "CPUExecutionProvider" for p in providers):
            return  # already accelerated
        if self._acceleration_on_offer() is None:
            return
        self._enable_gpu(asked_by_user=False)

    def _gpu_active(self) -> bool:
        """The tray entry's label: is acceleration installed *and* switched on?"""
        return gpu.active(self.cfg)

    def _enable_gpu(self, asked_by_user: bool = True) -> None:
        from pywhispr import cuda, directml
        from pywhispr.ui.foreground import show_in_front
        from pywhispr.ui.setup_window import ask_to_enable, say_restart_needed

        if self._progress_window is not None and self._progress_window.gpu_running:
            show_in_front(self._progress_window)  # already doing it
            return
        if gpu.installed() and not self.cfg.use_gpu:
            # Switched off from this same entry, libraries still on disk: flipping the
            # flag back is the whole job. Before _acceleration_on_offer(), which says
            # None for an installed path and would otherwise re-run the entire setup.
            gpu.turn_on(self.cfg)
            say_restart_needed("GPU acceleration is switched back on.")
            return
        kind = self._acceleration_on_offer()
        if kind is None:
            already = cuda.is_installed() or directml.is_installed()
            if asked_by_user and not already:
                self.tray.notify("GPU acceleration not available", cuda.can_offer()[1])
                return
            kind = "directml" if directml.is_installed() else "cuda"

        answer = ask_to_enable(kind=kind)
        if answer is None:
            self.cfg.offer_gpu_setup = False
            save_config(self.cfg)
            log.info("GPU acceleration declined for good")
            return
        if not answer:
            return
        # Reuses the window if the model is still downloading into it.
        self._run_gpu_setup(kind=kind)

    def _disable_gpu(self) -> None:
        """Settings page: stop using GPU acceleration, keeping the libraries on disk.

        Nothing is reloaded here. onnxruntime resolves a session's providers when it
        is built and cannot be talked out of them afterwards — the same reason
        ``cuda.verify()`` needs a subprocess — so the honest answer is the restart
        notice. ``pywhispr disable-gpu`` is still the one that reclaims the disk.
        """
        from pywhispr import cuda, directml
        from pywhispr.ui.foreground import show_in_front
        from pywhispr.ui.setup_window import ask_to_disable, say_restart_needed

        if self._progress_window is not None and self._progress_window.gpu_running:
            show_in_front(self._progress_window)  # it is being installed right now
            return
        size = (
            cuda.APPROXIMATE_DOWNLOAD_MB
            if cuda.is_installed()
            else directml.APPROXIMATE_DOWNLOAD_MB
        )
        if not ask_to_disable(download_mb=size):
            return
        gpu.turn_off(self.cfg)
        say_restart_needed("GPU acceleration is switched off; the libraries stay on disk.")

    def _on_model_failed(self, message: str) -> None:
        """Model load failed: stay alive and keep saying so.

        The app used to quit 8 seconds later, which looked identical to a
        crash — the tray icon just vanished and no window was ever shown. Now
        it stays in LOADING with an error recorded, so the tooltip, the
        overlay, /v1/health and the log all name the cause.
        """
        self._model_error = message
        self._finish_model_download(f"The model could not be loaded.\n\n{message}")
        self._report_error("Model failed to load", message)

    def _on_activate(self) -> None:
        """Hotkey pressed (chord, or the second tap of a double-tap)."""
        log.debug("Hotkey activated in state %s", self.state.name)
        self._activation_started_recording = self.state == State.IDLE
        self._on_toggle()

    def _on_activation_key_released(self, held_seconds: float) -> None:
        """Double-tap activating key released.

        If that activation started a recording and the key was *held* (rather
        than quickly double-tapped), stop on release — push-to-talk. A quick
        double-tap instead leaves recording latched until the next double-tap.
        Querying self.state keeps this correct if the max-duration guard or an
        error already ended the recording.
        """
        if (
            self._activation_started_recording
            and self.state in (State.OPENING, State.RECORDING)
            and held_seconds >= PUSH_TO_TALK_HOLD_SECONDS
        ):
            self._stop_recording()
        self._activation_started_recording = False

    def _on_toggle(self) -> None:
        if self.state == State.LOADING:
            # Failed loads stay in LOADING, so say which of the two it is.
            message = "Model failed — see log" if self._model_error else "Loading model…"
            self.overlay.show_status(message)
            QTimer.singleShot(1500, lambda: self.state == State.LOADING and self.overlay.hide_overlay())
            if self._model_error:
                log.warning("Hotkey pressed but the model never loaded: %s", self._model_error)
        elif self.state == State.IDLE:
            self._start_recording()
        elif self.state in (State.OPENING, State.RECORDING):
            self._stop_recording()
        else:
            log.debug("Hotkey ignored: still %s", self.state.name)

    def _on_notice(self, title: str, message: str) -> None:
        self.tray.notify(title, message)

    def _input_device(self) -> int | None:
        """Which microphone to open: the chosen one, or the system default.

        Resolved at every recording rather than once at startup, because devices
        come and go while the app runs — and by name, because PortAudio indices
        renumber when any *other* device is unplugged. A chosen device that is not
        here falls back to the default, but says so: the whole point of choosing
        one is that the default is the wrong microphone.
        """
        name = self.cfg.input_device_name
        if not name:
            return self.cfg.input_device  # legacy index, or None for the default
        index = find_device(name)
        if index is None:
            if self._missing_device != name:
                self._missing_device = name
                log.warning("Microphone %r is not connected; using the system default", name)
                self._notice.emit(
                    "Microphone unavailable",
                    f"{name} is not connected. Recording with the system default instead.",
                )
            return None
        if self._missing_device is not None:
            log.info("Microphone %r is back", name)
            self._missing_device = None
            # Said as loudly as the disappearance was: a switch back that nobody
            # mentions looks like the fallback never happened.
            self._notice.emit("Microphone reconnected", f"Recording with {name} again.")
        return index

    def _start_recording(self) -> None:
        if self.recorder.wedged:
            # A stream close is still stuck inside Core Audio holding PortAudio's
            # locks, so even the device refresh below would freeze the GUI thread.
            # Say why nothing happens rather than doing nothing.
            log.warning("Hotkey pressed but the audio system is wedged")
            self.overlay.show_status(f"Audio stuck — restart {flavor.PRODUCT_NAME}")
            QTimer.singleShot(2500, lambda: self.state == State.IDLE and self.overlay.hide_overlay())
            return
        # The pill answers the key press at once; opening the microphone takes
        # 170-430 ms on Windows, so it happens off the GUI thread.
        self._set_state(State.OPENING)
        self.overlay.show_recording()
        self._mic_worker.submit(self._open_microphone)

    def _open_microphone(self) -> None:
        """Re-scan, resolve and open the microphone. Mic thread only."""
        try:
            self._try_open_microphone()
        except Exception as exc:
            log.exception("Could not open microphone")
            self._mic_opened.emit(str(exc) or type(exc).__name__)
        else:
            self._mic_opened.emit("")

    def _try_open_microphone(self) -> None:
        # PortAudio's device table — the system default's index included — is a
        # snapshot taken when it initialised, so without a re-scan an undock keeps
        # resolving to the dock's microphone and a re-dock never finds the chosen
        # one again. Refreshing only after a failed open was not enough: on macOS a
        # stale entry opens happily and records nothing. Cheap (~3 ms on Core
        # Audio), and safe here because no stream is open in IDLE.
        refresh_devices()
        self.recorder.device = self._input_device()
        try:
            self.recorder.start()
        except Exception:
            # Belt-and-braces: the device went between the refresh and the open,
            # or the refresh itself failed. Re-scan, re-resolve — which now sees
            # the mic is absent, so it notifies and falls back to the system
            # default — and try once more before giving up.
            log.warning("Microphone open failed; refreshing devices and retrying")
            refresh_devices()
            self.recorder.device = self._input_device()
            self.recorder.start()

    def _on_mic_opened(self, error: str) -> None:
        if self._quitting:
            return
        stop_requested, self._stopping = self._stopping, False
        if error:
            self.overlay.hide_overlay()
            self._set_state(State.IDLE)
            self.tray.notify("Microphone error", error)
            return
        self._paused = False
        self._set_state(State.RECORDING)
        self._hold_clipboard()
        # Only now, with the microphone live: the cue is what says "speak". Ahead of
        # the dip, which has to enumerate every app's audio session first.
        self._play("start")
        # After the cue where the dip would cover it (macOS), and after the pill has
        # opened everywhere else: finding every app's session takes 25-100 ms, which
        # froze it half way. A singleShot bound to self rather than a timer of our
        # own: a member QTimer connected to a bound method puts the app in a
        # reference cycle, and an app that only the cyclic collector can free gets
        # freed while Qt is delivering events. Bound like this, Qt drops the pending
        # call when the app goes.
        QTimer.singleShot(self.ducker.cue_lead_ms or OPEN_MS, self, self._duck_now)
        self.tray.set_status("Recording…", active=True)
        self._max_duration_timer.start()
        if stop_requested:
            self._stop_recording()

    def _stop_recording(self) -> None:
        """Stop request: record ``stop_tail_ms`` more, then end the recording.

        The hotkey is released as the last word ends, so stopping at once clipped
        it. The state stays RECORDING through the tail, and ``_stopping`` makes a
        second press inside it a no-op rather than a second stop. Asked for while
        the microphone is still opening, it waits for _on_mic_opened.
        """
        if self._stopping:
            return
        self.overlay.show_busy()  # answers the key press; the tail is still recorded
        if self.state == State.OPENING:
            self._stopping = True
            return
        if not self.ducker.cue_lead_ms:
            self._play("stop")  # elsewhere the dip would swallow it: see _on_mic_closed
        self._max_duration_timer.stop()
        if self.cfg.stop_tail_ms > 0:
            self._stopping = True
            # Bound to self, like _duck_now: Qt drops the call if the app goes.
            QTimer.singleShot(self.cfg.stop_tail_ms, self, self._end_recording)
        else:
            self._end_recording()

    def _end_recording(self) -> None:
        if self.state != State.RECORDING or self._quitting:
            self._stopping = False
            return  # _quit already stopped the recorder
        # Closing the stream takes 70-160 ms on Windows, which froze the busy circle.
        # _stopping stays set meanwhile, so a key press is still not a second stop.
        self._stopping = True
        self._mic_worker.submit(self._close_microphone)

    def _close_microphone(self) -> None:
        """Mic thread only."""
        try:
            self._mic_closed.emit(self.recorder.stop())
        except Exception as exc:
            log.exception("Could not stop the recording")
            self._mic_closed.emit(exc)

    def _on_mic_closed(self, captured) -> None:
        self._stopping = False
        if self._quitting:
            return  # _quit has restored the volumes
        self._paused = False
        # First, and even when PortAudio failed to close the stream: the other apps
        # must get their volume back — Windows would remember the ducked levels
        # forever.
        self.ducker.restore()
        if isinstance(captured, Exception):
            self._finish_cycle()
            self._report_error("Recording failed", str(captured))
            return
        audio = trim_silence(captured, self.cfg.trim_silence_seconds, self.cfg.silence_level)
        if len(audio) != len(captured):
            log.info("Trimmed %.1fs of silence", (len(captured) - len(audio)) / SAMPLE_RATE)
        if self.recorder.wedged:
            # The audio captured so far is still good, so transcribe it as usual.
            self._report_error("Audio stopped responding", WEDGED_MESSAGE)
        if self.ducker.cue_lead_ms:
            self._play("stop")  # only audible once the system volume is back
        self._set_state(State.TRANSCRIBING)
        self.overlay.show_busy()
        self.tray.set_status("Transcribing…")
        log.info("Transcribing %.1fs of audio", len(audio) / SAMPLE_RATE)
        details = {
            # Never a PortAudio call: the recorder may be wedged.
            "microphone": (
                "system default" if self.recorder.device is None
                else self.cfg.input_device_name or f"device {self.recorder.device}"
            ),
            "input status warnings": self.recorder.status_count,
            "wedged": self.recorder.wedged,
            "model": self.backend.name,
        }

        def transcribe():
            # Saved on the worker so the disk write stays off the GUI thread, and
            # before transcribing so a failed transcription still keeps the audio.
            self._recording = recording = recordings.save(captured, audio, details)
            started = time.monotonic()
            try:
                text = recording.note("model", self._transcribe(audio))
                log.info("Transcription took %.1fs", time.monotonic() - started)
                if self.cfg.intent_enabled:
                    # Here, on the worker, because the model takes a few hundred
                    # milliseconds that the GUI thread must not spend. The voice
                    # reset and the fillers go first — the model must not see
                    # "clear clear" — and run again, as no-ops, in _on_transcribed.
                    text = recording.note(
                        "intent",
                        self._intended(self._cleaned(self._after_reset(text)), announce=True),
                    )
                self._transcribed.emit(text)
            except Exception as exc:
                log.exception("Transcription failed")
                recording.note("failed", type(exc).__name__)
                self._transcribe_failed.emit(f"{type(exc).__name__}: {exc}")

        self._worker.submit(transcribe)

    def _on_reset(self) -> None:
        """Reset hotkey: drop the audio so far and carry on recording.

        Ignored outside RECORDING — there is no half-said sentence to throw away
        in any other state, and a failing reset must not end the recording, since
        that would insert the very words the user asked to be rid of.
        """
        if self.state != State.RECORDING:
            log.debug("Reset ignored: %s", self.state.name)
            return
        try:
            self.recorder.reset()
        except Exception:
            log.exception("Could not reset the recording")
            return
        if self._paused:
            self._max_duration_left = self._max_duration_timer.interval()
        else:
            self._max_duration_timer.start()  # the clock starts again with the audio
        self._play("start")
        self.overlay.show_status("Starting over…")
        self.tray.set_status("Recording… (started over)", active=True)
        QTimer.singleShot(RESET_FEEDBACK_MS, self._back_to_recording_overlay)

    def _back_to_recording_overlay(self) -> None:
        if self.state != State.RECORDING or self._stopping:
            return
        if self._paused:
            self.overlay.show_paused()
        else:
            self.overlay.show_recording()

    def _on_pause(self) -> None:
        """Pause hotkey: stop capturing while the user thinks, or carry on.

        Only RECORDING has anything to pause. Stopping while paused is the
        dictation hotkey as usual, and transcribes what came before the pause.
        The max-duration clock is about audio, so it stands still too.
        """
        if self.state != State.RECORDING:
            log.debug("Pause ignored: %s", self.state.name)
            return
        self._paused = not self._paused
        self.recorder.paused = self._paused
        if self._paused:
            self._max_duration_left = self._max_duration_timer.remainingTime()
            self._max_duration_timer.stop()
            self.tray.set_status("Paused", active=True)
        else:
            self._max_duration_timer.start(max(self._max_duration_left, 1))
            self.tray.set_status("Recording…", active=True)
        log.debug("Recording %s", "paused" if self._paused else "resumed")
        self.overlay.show_paused(self._paused)

    def _hold_clipboard(self) -> None:
        """Without auto-paste, empty the clipboard so an early Cmd+V pastes nothing.

        The user cannot see when the transcript has landed, and a paste a moment
        too soon used to insert whatever was copied before. Never raises: a
        clipboard trick is not worth a recording.
        """
        try:
            self.injector.hold_clipboard()
        except Exception:
            log.exception("Could not clear the clipboard for the dictation")

    def _release_clipboard(self) -> None:
        """Give the held clipboard back. A no-op once a transcript replaced it."""
        try:
            self.injector.release_clipboard()
        except Exception:
            log.exception("Could not restore the clipboard")

    def _duck_now(self) -> None:
        # The guard is the whole safety net, not a belt on top of one: a
        # recording shorter than the wait (a push-to-talk tap) has already
        # restored by now, and _quit leaves the state alone, so an unguarded dip
        # here would never be put back.
        if self.state == State.RECORDING and not self._quitting:
            self.ducker.duck()

    def _on_max_duration(self) -> None:
        if self.state == State.RECORDING:
            log.info("Max recording duration reached, stopping")
            self._stop_recording()

    def _on_transcribed(self, text: str) -> None:
        # Before the empty check: a recording of nothing but "um" leaves nothing,
        # and so does one the user talked themselves out of.
        note = self._recording.note
        text = note("reset and fillers", self._cleaned(self._after_reset(text)))
        if not text.strip():
            log.info("Empty transcription, nothing to insert")
            self._finish_cycle()
            return
        log.info("Transcribed %d characters", len(text))
        self._set_state(State.INSERTING)
        self.overlay.hide_overlay()
        # Vocabulary, then numbers, then acronyms, then plugins: each can change
        # the opening word, and the join decides about whatever the last of them
        # leaves there. Numbers after the vocabulary because an entry of the
        # user's may spell a number word ("s three => S3"); acronyms after the
        # numbers because a code's digits have to be digits before they can be
        # hyphenated onto its letters; and all of them before the plugins so a
        # trigger sees the finished text.
        corrected = note("vocabulary", self._corrected(text))
        corrected = note("numbers", self._numbered(corrected))
        corrected = note("acronyms", self._acronyms(corrected))
        corrected = note("plugins", self._via_plugins(corrected))
        if not corrected.strip():
            # A dictation that was nothing but a command. There is no text to
            # paste and none worth remembering, but the action still runs.
            log.info("Plugins consumed the whole transcript; nothing to insert")
            self._run_pending_actions()
            self._finish_cycle()
            return
        # Remembered before the join, and whatever the insertion does next: the
        # join belongs to the caret this transcript was aimed at, and a paste
        # that went to the wrong window is exactly what the history is for.
        self._history.remember(corrected)
        self._last_inserted = note("join", self._joined(corrected))
        self.injector.insert(self._last_inserted, self._shifted_rich(corrected, self._last_inserted))

    def _after_reset(self, text: str) -> str:
        """Honour a spoken "scratch that", degrading to the raw transcript.

        First of the passes, so everything after it works on the words the user
        actually meant to keep. Wrapped like the others — the audio is gone — and
        the tripwire is this pass's own contract: a suffix of what came in.
        """
        if not text or self._reset_phrases is None:
            return text
        try:
            kept = strip_before_reset(text, self._reset_phrases)
        except Exception:
            log.exception("Voice reset failed; using the raw transcript")
            return text
        if not is_suffix_of(text, kept):
            log.error(
                "Voice reset produced %d characters that are not a tail of %d; "
                "using the raw transcript",
                len(kept),
                len(text),
            )
            return text
        return kept

    def _cleaned(self, text: str) -> str:
        """Take the hesitations out, degrading to the raw transcript on any doubt.

        Wrapped like _corrected and _joined: the audio is gone by now. The
        tripwire is remove_fillers' own contract, deletions only.
        """
        if not text or not self.cfg.remove_fillers or not self._fillers:
            return text
        try:
            cleaned = remove_fillers(text, self._fillers)
        except Exception:
            log.exception("Filler removal failed; using the raw transcript")
            return text
        if not is_deletion_only(text, cleaned):
            log.error(
                "Filler removal added text (%d characters from %d); using the raw transcript",
                len(cleaned),
                len(text),
            )
            return text
        return cleaned

    def _intended(self, text: str, *, announce: bool = False) -> str:
        """Let the on-device model tidy the transcript, degrading to it untouched.

        Runs off the GUI thread — the STT worker for a dictation, a request thread
        for the API — so it touches nothing on ``self`` but config and signals.
        After the voice reset and the fillers, before the vocabulary: the user's
        own spellings get the last word over the model's, and numbers, acronyms
        and plugins mop up whatever it left as words. ``announce`` puts "Tidying…"
        in the tray, for a local dictation only.

        Every failure — unavailable, refused, timed out, or a reply that does not
        look like an edit of what was said — returns ``text``: the audio is gone,
        and the transcript without the edit is still what the user said.
        """
        if not text.strip() or not self.cfg.intent_enabled:
            return text
        try:
            return self._try_intent(text, announce)
        except Exception:
            # Unreachable by design — everything below handles its own failures —
            # but on the worker an escape would report the dictation as failed and
            # throw the transcript away.
            log.exception("Intent correction pass failed; using the transcript as it was")
            return text

    def _try_intent(self, text: str, announce: bool) -> str:
        jobs = intent.Jobs.from_config(self.cfg)
        if not jobs.any():
            return text
        ok, reason = intent.available()
        if not ok:
            log.info("Intent correction skipped: %s", reason)
            return text
        if announce:
            self._tidying.emit()
        started = time.monotonic()
        try:
            edited = intent.correct(text, jobs, self.cfg.intent_timeout_s)
        except TimeoutError:
            log.warning(
                "Intent correction took longer than %.1fs; using the transcript as it was",
                self.cfg.intent_timeout_s,
            )
            return text
        except Exception as exc:
            # A guardrail refusal or a reply that would not decode is an ordinary
            # answer from the model, not a bug, so no traceback for those.
            log.info(
                "Intent correction failed (%s); using the transcript as it was",
                type(exc).__name__,
            )
            log.debug("Intent correction failure", exc_info=True)
            return text
        took = time.monotonic() - started
        if not intent.is_plausible_edit(text, edited, jobs):
            log.warning(
                "Intent correction gave %d characters from %d that do not look like an "
                "edit (jobs %s); using the transcript as it was",
                len(edited),
                len(text),
                jobs.describe(),
            )
            return text
        log.info(
            "Intent correction took %.2fs: %d characters to %d (jobs %s)",
            took,
            len(text),
            len(edited),
            jobs.describe(),
        )
        return edited

    def _on_tidying(self) -> None:
        if self.state == State.TRANSCRIBING:
            self.tray.set_status("Tidying…")

    def _transcribe(self, audio) -> str:
        """Run the model, listening for the vocabulary. Worker thread only."""
        wanted = self.cfg.vocabulary_enabled and self.cfg.vocabulary_fuzzy
        self.backend.terms = terms_to_listen_for(self._vocab) if wanted else ()
        return self.backend.transcribe(audio)

    def _corrected(self, text: str) -> str:
        """Apply the user's vocabulary to a finished transcript.

        Wrapped for the same reason _joined is: by now the audio is gone, so a
        bug in here has to degrade to the raw transcript rather than lose it.
        """
        if not text or not self.cfg.vocabulary_enabled or not self._vocab:
            return text
        # A backend that listened for the terms has already judged the near misses by
        # sound; judging them again by spelling would turn "clause" into "Claude".
        fuzzy = self.cfg.vocabulary_fuzzy and self.backend.heard_terms is not True
        try:
            corrected = apply_vocabulary(text, self._vocab, fuzzy=fuzzy)
        except Exception:
            log.exception("Vocabulary pass failed; using the raw transcript")
            return text
        # A tripwire, not a proof: corrections rewrite words, so unlike the join
        # we cannot check the text is untouched — only that none of it ran away.
        if not corrected.strip() or not 0.5 <= len(corrected) / len(text) <= 2:
            log.error(
                "Vocabulary produced %d characters from %d; using the raw transcript",
                len(corrected),
                len(text),
            )
            return text
        return corrected

    def _numbered(self, text: str) -> str:
        """Write spoken numbers as digits, degrading to the transcript untouched.

        Wrapped like _corrected: the audio is gone by now. The vocabulary's
        length ratio would be the wrong tripwire — "one one eight zero"
        legitimately becomes a quarter of its length — so the pass hands back
        the spans it claims to have replaced and is_digit_substitution proves
        the splice instead, the way the plugin engine does.

        Before the join, necessarily: a leading digit is not a word
        join.lowercase_first_word can re-case, and it still earns its space.
        """
        if not text or not self.cfg.numbers_to_digits:
            return text
        try:
            result = to_digits(text)
        except Exception:
            log.exception("Numbers pass failed; using the transcript as it was")
            return text
        if not is_digit_substitution(text, result):
            log.error(
                "Numbers pass produced %d characters from %d that do not follow "
                "from its %d span(s); using the transcript as it was",
                len(result.text),
                len(text),
                len(result.spans),
            )
            return text
        return result.text

    def _acronyms(self, text: str) -> str:
        """Join spoken letters and codes, degrading to the transcript untouched.

        After the numbers pass, necessarily: "P M nine one four nine" only
        becomes PM-9149 because the digits are already digits by the time this
        runs. Ahead of it this pass would see number words, find no digit group
        to hyphenate, and leave the code half-finished.

        Wrapped like _numbered, and with the same kind of tripwire rather than
        the vocabulary's length ratio — joining letters legitimately shortens
        the text, so only a span proof can tell a conversion from a mangling.
        """
        if not text or not self.cfg.letters_to_acronyms:
            return text
        try:
            result = to_acronyms(text)
        except Exception:
            log.exception("Acronym pass failed; using the transcript as it was")
            return text
        if not is_acronym_substitution(text, result):
            log.error(
                "Acronym pass produced %d characters from %d that do not follow "
                "from its %d span(s); using the transcript as it was",
                len(result.text),
                len(text),
                len(result.spans),
            )
            return text
        return result.text

    def _via_plugins(self, text: str, *, collect_actions: bool = True) -> str:
        """Let the plugins rewrite the transcript, degrading to it untouched.

        Wrapped like ``_corrected`` and ``_joined``, for the same reason: the audio
        is gone by now. There is no length tripwire here because it would be the
        wrong instrument — "thumbs up emoji" legitimately becomes one character.
        The invariant lives in the engine instead, and is stronger: it splices
        untouched slices of this text around spans it has validated, so text
        outside a claim cannot be disturbed however a plugin misbehaves. What is
        left to catch here is the engine itself failing.

        ``collect_actions=False`` for callers with no dictation cycle to run them
        in — the network API — which also keeps this off ``self`` for a request
        thread.
        """
        if not text or not self._plugins:
            return text
        try:
            result = apply_plugins(text, self._plugins)
        except Exception:
            log.exception("Plugin pass failed; using the transcript as it was")
            return text
        if collect_actions:
            # Both of these are GUI-thread state consumed by this dictation cycle,
            # so they are set together and only for a local dictation. A network
            # request runs this on its own thread and must not touch either.
            self._pending_actions = result.actions
            self._rich_spans = result.rich
        return result.text

    def _shifted_rich(
        self, before: str, after: str
    ) -> tuple[tuple[int, int, str], ...]:
        """Move the rich spans along by whatever the join prepended.

        ``join_text`` returns exactly ``("" | " ") + text`` with at most the first
        letter re-cased, and ``_joined`` has already verified that — so the shift is
        a length difference of 0 or 1 and nothing inside the text has moved
        relative to anything else. Any other difference means something unexpected
        happened, and the spans are dropped rather than guessed at: a plain-text
        paste is a fine outcome, markup landing over the wrong characters is not.
        """
        spans = self._rich_spans
        if not spans:
            return ()
        shift = len(after) - len(before)
        if shift not in (0, 1) or not after.endswith(before[1:]):
            log.debug("Dropping %d rich span(s): the text moved unexpectedly", len(spans))
            return ()
        return tuple((start + shift, end + shift, html) for start, end, html in spans)

    def _run_pending_actions(self) -> None:
        """Hand the queued plugin actions to their own thread, the text now placed.

        Never before the insertion: an action that types something, switches window
        or reads the clipboard needs the transcript already where it belongs.
        Drained as it goes, so a recall from the history picker — which comes back
        through the same ``_on_insert_finished`` — cannot fire them a second time.
        """
        pending, self._pending_actions = self._pending_actions, ()
        if not pending:
            return
        if self._actions is None:
            log.debug("Discarding %d plugin action(s): actions are off", len(pending))
            return
        self._actions.dispatch(pending)

    def _joined(self, text: str) -> str:
        """Adapt the transcript to what precedes the caret.

        Wrapped whole, because losing a transcript is unrecoverable — the audio
        is already gone. Any failure in here, including one inside join_text,
        falls back to the raw text rather than propagating: an exception
        escaping _on_transcribed would strand the app in INSERTING, where
        injector.finished never fires and every hotkey is ignored.
        """
        if not self.cfg.join_continuations:
            return text
        try:
            preceding = self._context.preceding_text()
            joined = join_text(
                preceding, text, lowercase_continuations=self.cfg.lowercase_continuations
            )
        except Exception:
            log.exception("Continuation join failed; inserting verbatim")
            return text
        # join_text promises "at most one extra leading character, everything
        # from text[1] onward untouched". Checking it here means a bug in there
        # can only ever degrade to today's behaviour.
        if not (joined.endswith(text[1:]) and 0 <= len(joined) - len(text) <= 1):
            log.error("Join produced unexpected output (%d chars); inserting verbatim", len(joined))
            return text
        return joined

    def _on_transcribe_failed(self, message: str) -> None:
        log.error("Transcription failed: %s", message)
        self.tray.notify("Transcription failed", message)
        self._context.invalidate()
        self._finish_cycle()

    def _on_insert_finished(self, auto_pasted: bool) -> None:
        log.debug("Insertion finished (auto_pasted=%s)", auto_pasted)
        if auto_pasted and self._last_inserted is not None:
            self._context.remember(self._last_inserted)
        else:
            # Clipboard-only mode: nothing entered the document, so there is no
            # caret to join onto next time — and whatever we remembered before
            # is no longer what the caret sits after either.
            self._context.invalidate()
        if not auto_pasted:
            paste_key = "Cmd+V" if sys.platform == "darwin" else "Ctrl+V"
            self.tray.notify(
                "Copied to clipboard", f"Press {paste_key} to paste your dictation."
            )
        # Whether or not it auto-pasted: the user has their text either way, and a
        # plugin's action is about what was said rather than where it landed.
        self._run_pending_actions()
        self._finish_cycle()

    def _finish_cycle(self) -> None:
        self._last_inserted = None
        self._rich_spans = ()
        self._pending_actions = ()  # a cycle that ended another way runs nothing
        # Empty transcript, a failed one, or one a plugin consumed whole: the
        # clipboard emptied at the start of the recording comes back.
        self._release_clipboard()
        self.overlay.hide_overlay()
        self._set_state(State.IDLE)
        # A wedged recorder keeps its message: "Ready" would be a lie.
        if not self.recorder.wedged:
            self.tray.set_status(f"Ready — press {self.cfg.hotkey} to dictate")

    # -- history recall ------------------------------------------------------

    def _on_fix_hotkey(self) -> None:
        """Open the picker on the newest dictation, ready to have a word fixed."""
        if QApplication.activeModalWidget() is not None:
            log.debug("Fix ignored: a dialog is open")
            return
        self._show_history(fixing=True)

    def _fix_word(self, old: str, new: str, heard: str, wanted: str, always: bool) -> str:
        """Correct a remembered dictation and learn the word. Returns what to tell the user.

        Never logs either word: they are the user's own names, like the vocabulary.
        """
        self._history.replace(old, new)
        lines = lines_for_fix(heard, wanted, always)
        if not lines:
            return f"Fixed here only: “{wanted}” is too common or too short to listen for."
        try:
            self._vocab = add_to_vocabulary(lines)
        except Exception as exc:
            log.exception("Could not save the vocabulary")
            return f"Fixed here, but your vocabulary could not be saved: {exc}"
        log.info("Vocabulary updated: %d term(s)", len(self._vocab))
        if not self.cfg.vocabulary_enabled:
            return f"Added “{wanted}”, but vocabulary is switched off in Settings."
        if wanted not in lines:
            return f"“{heard}” will always change to “{wanted}”."
        if len(lines) > 1:
            return f"Added “{wanted}”, and “{heard}” will always change to it."
        return f"Added “{wanted}” to your words."

    def _show_history(self, fixing: bool = False) -> None:
        """Offer the last few transcripts and paste the chosen one at the caret.

        The recovery for a dictation that auto-pasted into a window without the
        focus the user thought it had: the audio is gone, but the text is still
        here. The picker itself takes the focus away from the field the text is
        meant for, so the window that had it is remembered and given it back
        before the paste keystroke goes out.
        """
        if self.state != State.IDLE:
            log.debug("Recall ignored: still %s", self.state.name)
            return
        items = list(self._history)
        if not items:
            self.tray.notify("Nothing to recall", "No dictations in this session yet.")
            return

        from pywhispr.ui.foreground import remember_foreground, restore_foreground
        from pywhispr.ui.history_dialog import HistoryDialog

        target = remember_foreground()
        # The picker has the focus, so dictating into it helps nobody.
        self.listener.stop()
        try:
            chosen = HistoryDialog.choose(items, on_fix=self._fix_word, fixing=fixing)
        finally:
            self._resume_listeners()
        if chosen is None:
            return

        restore_foreground(target)
        # Whatever the caret sits after now is not something we put there.
        self._context.invalidate()
        self._set_state(State.INSERTING)
        self._last_inserted = chosen
        log.info("Re-inserting a remembered transcript (%d characters)", len(chosen))
        QTimer.singleShot(FOCUS_RESTORE_MS, lambda: self.injector.insert(chosen))

    def _on_repaste(self) -> None:
        """Paste the newest remembered transcript at the caret, no picker.

        The everyday case of recall: the dictation just went nowhere because the
        caret was not where the user thought, so they click into the right box and
        press this. The focus is already where it should be — nothing to restore.
        """
        if self.state != State.IDLE or QApplication.activeModalWidget() is not None:
            # A modal is the history picker or the settings page: pasting into
            # our own window helps nobody.
            log.debug("Repaste ignored: %s", self.state.name)
            return
        last = next(iter(self._history), None)
        if last is None:
            self.tray.notify("Nothing to paste", "No dictations in this session yet.")
            return
        self._context.invalidate()
        self._set_state(State.INSERTING)
        self._last_inserted = last
        log.info("Repasting the last transcript (%d characters)", len(last))
        self._paste_when_released(last, RELEASE_WAIT_MS // RELEASE_POLL_MS)

    def _paste_when_released(self, text: str, tries: int) -> None:
        held = QGuiApplication.queryKeyboardModifiers() != Qt.KeyboardModifier.NoModifier
        if held and tries > 0:
            QTimer.singleShot(
                RELEASE_POLL_MS, self, lambda: self._paste_when_released(text, tries - 1)
            )
            return
        self.injector.insert(text)

    def _resume_listeners(self) -> None:
        """Re-arm the hotkey after a dialog that had to silence it.

        Never raises: losing a dialog's result is annoying, losing the tray app
        is worse.
        """
        if self._quitting:
            # A quit request unwinds whatever dialog is open, and the `finally`
            # that put us here then runs on the way out. Re-registering a global
            # hotkey for a process that is exiting is at best pointless.
            return
        try:
            self.listener.start()
        except Exception:
            log.exception("Could not restart the hotkey listener")

    # -- settings ------------------------------------------------------------

    def _show_settings(self) -> None:
        """The tray's one door to every preference.

        The listener is silenced for the whole visit — including the hotkey capture
        and the vocabulary editor opened from inside it — so a chord pressed in a
        dialog cannot start a recording, and nothing nested has to juggle it.
        """
        if self.state not in (State.IDLE, State.LOADING):
            log.debug("Settings ignored: still %s", self.state.name)
            return
        from pywhispr.ui.settings_dialog import SettingsDialog

        # The window takes focus, so what we remembered inserting is no longer
        # behind the caret.
        self._context.invalidate()
        self.listener.stop()
        try:
            edited = SettingsDialog.edit(
                self.cfg,
                on_change_hotkey=self._capture_hotkey,
                on_change_reset_hotkey=self._capture_hotkey,
                on_edit_vocabulary=self._edit_vocabulary,
                on_open_plugins=self._open_plugins_folder,
                on_enable_gpu=self._enable_gpu if self._gpu_possible else None,
                on_disable_gpu=self._disable_gpu if self._gpu_possible else None,
                gpu_active=self._gpu_active if self._gpu_possible else None,
                on_open_config=self.tray.open_config,
                on_open_log=self.tray.open_log,
                on_open_recordings=self.tray.open_recordings,
            )
        finally:
            self._resume_listeners()
        if edited is not None and not self._quitting:
            self._apply_settings(edited)

    def _capture_hotkey(self, current: str) -> str | None:
        """Capture a chord for the settings page. Registering it is _apply_settings'
        job — this only asks."""
        from pywhispr.ui.hotkey_dialog import HotkeyCaptureDialog

        return HotkeyCaptureDialog.capture(current)

    def _apply_settings(self, new: Config) -> None:
        """Save the edited config and put as much of it into effect as can be.

        Everything derived at construction is rebuilt here, so the passes read the
        new preferences on the very next dictation. What genuinely cannot change in
        a running process — the network API's socket, whether plugins were imported
        — is named in a notification rather than pretended about.
        """
        from pywhispr.ui.settings_dialog import EDITED_FIELDS

        old = dataclasses.replace(self.cfg)
        # Field by field onto the live config, never a wholesale swap: the GPU
        # buttons on the settings page write to that same config while the window
        # is open, and replacing it would undo them. See EDITED_FIELDS.
        for field in EDITED_FIELDS:
            setattr(self.cfg, field, getattr(new, field))
        new = self.cfg
        save_config(new)
        if new.hotkey != old.hotkey:
            self._register_hotkey(new.hotkey, old.hotkey)
        if new.reset_hotkey != old.reset_hotkey:
            self._register_side_hotkey("reset_listener", new.reset_hotkey, self._reset_requested)
        if new.pause_hotkey != old.pause_hotkey:
            self._register_side_hotkey("pause_listener", new.pause_hotkey, self._pause_requested)
        if new.repaste_hotkey != old.repaste_hotkey:
            self._register_side_hotkey(
                "repaste_listener", new.repaste_hotkey, self._repaste_requested
            )
        if new.fix_hotkey != old.fix_hotkey:
            self._register_side_hotkey("fix_listener", new.fix_hotkey, self._fix_requested)
        self._fillers = filler_words(new.extra_filler_words, new.keep_filler_words)
        self._reset_phrases = compile_reset_phrases(new.voice_reset_phrases)
        # Restore first: a ducker thrown away while holding saved levels never
        # gives them back, which on macOS means a permanently quiet Mac.
        self.ducker.restore()
        self.ducker = create_ducker(new)
        self._max_duration_timer.setInterval(new.max_recording_seconds * 1000)
        if new.input_device_name != old.input_device_name:
            self._missing_device = None  # a new choice deserves its own complaint
            log.info("Microphone set to %s", new.input_device_name or "the system default")
        if flavor.IS_LITE and new.server_url != old.server_url:
            self._apply_server_url(new.server_url)
        changed = [f for f in RESTART_FIELDS if getattr(new, f) != getattr(old, f)]
        if changed:
            log.info("Settings needing a restart changed: %s", ", ".join(changed))
            self.tray.notify(
                "Restart needed",
                "Those settings take effect the next time " f"{flavor.PRODUCT_NAME} starts.",
            )
        if self.state != State.LOADING:
            self.tray.set_status(f"Ready — press {self.cfg.hotkey} to dictate")

    def _register_hotkey(self, new_chord: str, old_chord: str) -> None:
        """Re-register the dictation hotkey, going back to the old one if it fails.

        The listener is stopped by the caller (the settings visit), so this only
        ever builds and starts.
        """
        try:
            self.listener = create_hotkey_listener(
                new_chord, self._hotkey_toggled.emit, self._hotkey_released.emit
            )
            self.listener.start()
            log.info("Hotkey changed to %s", new_chord)
            self._check_double_tap_permission(new_chord)
        except Exception as exc:
            log.exception("Could not register new hotkey")
            self.cfg.hotkey = old_chord
            save_config(self.cfg)
            self.tray.notify("Hotkey not changed", f"Could not register {new_chord!r}: {exc}")
            self.listener = create_hotkey_listener(
                old_chord, self._hotkey_toggled.emit, self._hotkey_released.emit
            )
            self._resume_listeners()

    def _side_listener(self, chord: str, emit):
        """A start-over/pause/repaste listener, or None when unset or clashing with dictation."""
        if not chord or chord == self.cfg.hotkey:
            return None
        return create_hotkey_listener(chord, on_toggle=emit)

    def _register_side_hotkey(self, attr: str, chord: str, signal) -> None:
        """Rebuild the start-over or pause listener. A failure only costs that hotkey."""
        if getattr(self, attr) is not None:
            getattr(self, attr).stop()
            setattr(self, attr, None)
        try:
            listener = self._side_listener(chord, signal.emit)
            if listener is not None:
                listener.start()
                log.info("%s changed to %s", attr, chord)
            setattr(self, attr, listener)
        except Exception as exc:
            log.warning("Could not register %s %r: %s", attr, chord, exc)
            self.tray.notify("Hotkey not changed", str(exc))

    def _edit_vocabulary(self) -> None:
        """Edit the custom vocabulary and apply it without a restart.

        Opened from the settings page, which has already silenced the hotkey and
        invalidated the caret context for the whole visit.
        """
        from pywhispr.ui.vocab_dialog import VocabularyDialog
        from pywhispr.vocab import (
            TEMPLATE,
            load_vocabulary_text,
            parse_vocabulary,
            save_vocabulary_text,
        )

        try:
            edited = VocabularyDialog.edit(load_vocabulary_text() or TEMPLATE)
            if edited is not None:
                save_vocabulary_text(edited)
                self._vocab = parse_vocabulary(edited)
                log.info("Vocabulary updated: %d term(s)", len(self._vocab))
        except Exception as exc:
            # Losing the edit is annoying; losing the tray app is worse.
            log.exception("Could not save the vocabulary")
            self.tray.notify("Vocabulary not saved", str(exc))

    def _open_plugins_folder(self) -> None:
        """Settings page: show the plugins folder, creating it and its README if needed.

        No dialog and no reload. A plugin is a file, it is read at startup, and
        saying so plainly beats a manager window that cannot honestly offer to
        apply a change in this process — see registry.py.
        """
        from pywhispr.plugins.registry import ensure_plugins_dir

        try:
            directory = ensure_plugins_dir()
        except OSError as exc:
            log.exception("Could not create the plugins folder")
            self.tray.notify("Plugins folder unavailable", str(exc))
            return
        self.tray.open_path(directory)

    def _check_double_tap_permission(self, chord: str) -> None:
        """Double-tap hotkeys need Input Monitoring on macOS; guide the user."""
        from pywhispr.hotkey import DOUBLE_TAP_PREFIX
        from pywhispr.platform_setup import (
            MACOS_INPUT_MONITORING_HELP,
            check_macos_input_monitoring,
            request_macos_input_monitoring,
        )

        if not chord.startswith(DOUBLE_TAP_PREFIX):
            return
        if not check_macos_input_monitoring():
            request_macos_input_monitoring()
            log.warning(MACOS_INPUT_MONITORING_HELP)
            self.tray.notify("Input Monitoring needed", MACOS_INPUT_MONITORING_HELP)

    # -- sounds --------------------------------------------------------------

    def _play(self, cue: str) -> None:
        if not self.cfg.play_sounds:
            return
        sounds.play(self, self.cfg.recording_sound, cue, self.cfg.sound_volume)


def run_app() -> int:
    from PySide6.QtGui import QIcon

    from pywhispr import instance
    from pywhispr.logging_setup import install_qt_message_handler
    from pywhispr.startup import prepare
    from pywhispr.tray import app_pixmap

    # Here rather than only in cli.main: the frozen executable with no arguments
    # comes straight here, so this is the one place every path to the app passes
    # through. Idempotent, so arriving via cli.main is not a problem.
    config = prepare("run")

    # After prepare(), which has loaded the config and so settled the directory the
    # ownership files live in, and before anything expensive: a refused launch
    # should cost no QApplication, no tray icon and above all no model load.
    guard = instance.acquire()
    if guard is None:
        return 0

    install_qt_message_handler()  # before QApplication, to catch platform-plugin gripes
    app = QApplication(sys.argv)
    app.setApplicationName(flavor.PRODUCT_NAME)
    app.setWindowIcon(QIcon(app_pixmap()))
    app.setQuitOnLastWindowClosed(False)  # tray app: no windows most of the time

    whispr = PyWhisprApp(config, guard=guard)
    whispr.start()
    if whispr.quitting:
        # start() can sit in a modal dialog of its own (the storage offer, the GPU
        # offer, Lite's server prompt), so a quit request can be served and done
        # with before the main loop has begun. QApplication.exec() clears the
        # thread's quitNow flag on entry, so without this the app would come back
        # from the dead and the installer would have to kill it.
        return 0
    return app.exec()
