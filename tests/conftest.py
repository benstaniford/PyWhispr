import os

import pytest


@pytest.fixture(autouse=True)
def _never_the_real_config(tmp_path, monkeypatch):
    """Point the default config path into the test's own tmp_path.

    ``save_config(cfg)`` with no path writes the developer's real
    ``config.toml``, and plenty of app code reaches it that way — a settings
    change, a hotkey change, the GPU switches. One unpatched call in
    ``TestAudioDucking`` was quietly resetting the real settings to defaults on
    every ``pytest`` run, which looked exactly like "upgrading loses my
    settings", because the suite runs before every release. Tests that want a
    specific file still pass an explicit path; this only catches the default.
    """
    monkeypatch.setattr(
        "pywhispr.config.config_path", lambda: tmp_path / "pywhispr-config" / "config.toml"
    )


@pytest.fixture(autouse=True)
def _never_the_real_instance(tmp_path, monkeypatch):
    """Give each test its own quit signal.

    On Windows the signal is a named event, so patching ``_state_dir`` does not
    isolate it: ``test_instance.py`` told the developer's running app to quit, on
    every ``pytest`` run.
    """
    name = rf"Local\pywhispr-test-{os.getpid()}-{tmp_path.name}"
    monkeypatch.setattr("pywhispr.instance._event_name", lambda: name)


@pytest.fixture(autouse=True)
def _never_a_real_keystroke(monkeypatch):
    """Stub the one call that types into the developer's desktop.

    Several app tests end with a transcription still in flight, on purpose. Its
    queued signal is delivered after the test's ``patch.object(app.injector,
    "insert")`` has exited, so the real injector ran and pressed Ctrl+V/Cmd+V in
    whatever window had focus — random pastes into other apps during ``pytest``.
    Tests about the keystroke patch it on the instance, which still wins.
    """
    monkeypatch.setattr(
        "pywhispr.injector.TextInjector._send_paste_keystroke", lambda self: None
    )
