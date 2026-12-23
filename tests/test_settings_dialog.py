from unittest.mock import MagicMock, patch

import pytest

from pywhispr.config import Config
from pywhispr.sounds import SOUNDS, sound_path
from pywhispr.ui.settings_dialog import MISSING_SUFFIX, SYSTEM_DEFAULT, SettingsDialog

DEVICES = [(0, "Microphone Array"), (1, "Yeti Stereo Microphone")]


@pytest.fixture
def devices():
    """The shown list, the unfiltered list and the name canonicaliser together —
    patching only the first would send the other two at the real hardware."""
    with (
        patch("pywhispr.ui.settings_dialog.input_devices", return_value=DEVICES),
        patch("pywhispr.ui.settings_dialog.all_input_devices", return_value=DEVICES),
        patch("pywhispr.ui.settings_dialog.display_name", side_effect=lambda name: name),
    ):
        yield DEVICES


@pytest.fixture
def intent_available(monkeypatch):
    """Never ask the real Apple model: what the page shows must not depend on
    whether the developer's Mac has Apple Intelligence switched on."""
    state = {"answer": (True, ""), "supported": True}
    monkeypatch.setattr("pywhispr.intent.available", lambda: state["answer"])
    monkeypatch.setattr("pywhispr.intent.supported", lambda *a, **k: state["supported"])
    return state


@pytest.fixture
def build(qapp, devices, intent_available):
    dialogs = []

    def make(cfg=None, **actions):
        dialog = SettingsDialog(cfg or Config(), **actions)
        dialogs.append(dialog)  # kept alive for the duration of the test
        return dialog

    yield make


class TestMicrophoneList:
    def test_the_system_default_is_always_first(self, build):
        dialog = build()
        assert dialog._mic.itemText(0) == SYSTEM_DEFAULT
        assert dialog._mic.itemData(0) is None
        assert dialog._mic.currentIndex() == 0

    def test_every_input_device_is_listed(self, build):
        dialog = build()
        listed = [dialog._mic.itemText(i) for i in range(dialog._mic.count())]
        assert listed == [SYSTEM_DEFAULT, "Microphone Array", "Yeti Stereo Microphone"]

    def test_the_saved_choice_is_selected(self, build):
        dialog = build(Config(input_device_name="Yeti Stereo Microphone"))
        assert dialog._mic.currentData() == "Yeti Stereo Microphone"

    def test_a_legacy_index_selects_the_device_it_points_at(self, build):
        dialog = build(Config(input_device=1))
        assert dialog._mic.currentData() == "Yeti Stereo Microphone"

    def test_an_unplugged_choice_is_kept_and_marked(self, build):
        """Opening settings while the device is out must not silently reset it."""
        dialog = build(Config(input_device_name="Podcaster"))
        assert dialog._mic.currentData() == "Podcaster"
        assert dialog._mic.currentText() == "Podcaster" + MISSING_SUFFIX
        assert "not connected" in dialog._mic_note.text()

    def test_no_note_when_the_choice_is_present(self, build):
        assert build(Config(input_device_name="Microphone Array"))._mic_note.text() == ""

    def test_no_devices_at_all_says_so(self, qapp):
        with patch("pywhispr.ui.settings_dialog.input_devices", return_value=[]):
            dialog = SettingsDialog(Config())
        assert "No input devices" in dialog._mic_note.text()


class TestRecordingSound:
    @pytest.fixture
    def played(self):
        with patch("pywhispr.sounds.play") as play:
            yield lambda: [call.args[1:] for call in play.call_args_list]

    def test_the_original_is_listed_first_and_selected(self, build, played):
        dialog = build()
        assert dialog._sound.itemText(0) == "Original PyWhispr"
        assert dialog._sound.currentText() == "Original PyWhispr"
        assert played() == []  # opening the page is silent

    def test_choosing_one_plays_start_then_stop_and_saves_it(self, build, played, qtbot):
        dialog = build()
        dialog._sound.setCurrentIndex(dialog._sound.findData("pop"))
        dialog._sound.activated.emit(dialog._sound.currentIndex())
        assert played() == [("pop", "start", 0.4)]
        qtbot.waitUntil(lambda: len(played()) == 2)
        assert played()[1] == ("pop", "stop", 0.4)
        with patch.object(dialog, "accept"):
            dialog._save()
        assert dialog.config.recording_sound == "pop"

    def test_moving_the_volume_plays_at_the_new_level_and_saves_it(self, build, played, qtbot):
        dialog = build()
        for value in (50, 60, 75):  # one drag, one preview
            dialog._sound_volume.setValue(value)
        qtbot.waitUntil(lambda: len(played()) == 2)
        assert played() == [("original", "start", 0.75), ("original", "stop", 0.75)]
        with patch.object(dialog, "accept"):
            dialog._save()
        assert dialog.config.sound_volume == 0.75

    def test_an_unknown_saved_sound_falls_back_to_the_default(self, build, played):
        assert build(Config(recording_sound="gone"))._sound.currentData() == "original"
        assert sound_path("gone", "start") == sound_path("original", "start")

    def test_every_sound_has_both_files(self):
        for sound in SOUNDS:
            assert sound_path(sound, "start").is_file(), sound
            assert sound_path(sound, "stop").is_file(), sound


class TestSaving:
    def _saved(self, dialog) -> Config:
        with patch.object(dialog, "accept"):
            dialog._save()
        return dialog.config

    def test_the_microphone_is_saved_by_name(self, build):
        dialog = build()
        dialog._mic.setCurrentIndex(dialog._mic.findData("Yeti Stereo Microphone"))
        cfg = self._saved(dialog)
        assert cfg.input_device_name == "Yeti Stereo Microphone"

    def test_choosing_the_default_clears_a_legacy_index_too(self, build):
        """Otherwise the stale index would outlive the choice made here."""
        dialog = build(Config(input_device=1))
        dialog._mic.setCurrentIndex(0)
        cfg = self._saved(dialog)
        assert cfg.input_device_name is None
        assert cfg.input_device is None

    def test_the_toggles_round_trip(self, build):
        dialog = build(Config(remove_fillers=True, play_sounds=True))
        dialog._remove_fillers.setChecked(False)
        cfg = self._saved(dialog)
        assert cfg.remove_fillers is False
        assert cfg.play_sounds is True  # untouched

    def test_the_numbers_toggle_round_trips(self, build):
        dialog = build(Config(numbers_to_digits=True))
        assert dialog._numbers.isChecked()
        dialog._numbers.setChecked(False)
        assert self._saved(dialog).numbers_to_digits is False

    def test_the_letters_toggle_round_trips(self, build):
        dialog = build(Config(letters_to_acronyms=True))
        assert dialog._letters.isChecked()
        dialog._letters.setChecked(False)
        assert self._saved(dialog).letters_to_acronyms is False

    def test_the_intent_toggles_round_trip(self, build):
        dialog = build(Config(intent_enabled=False))
        assert not dialog._intent.isChecked()
        dialog._intent.setChecked(True)
        dialog._intent_jobs["intent_formatting"].setChecked(True)
        dialog._intent_jobs["intent_self_corrections"].setChecked(False)
        saved = self._saved(dialog)
        assert saved.intent_enabled is True
        assert saved.intent_formatting is True
        assert saved.intent_self_corrections is False
        assert saved.intent_grammar is True  # untouched

    def test_the_intent_jobs_follow_the_switch(self, build):
        dialog = build(Config(intent_enabled=False))
        assert not dialog._intent_jobs["intent_grammar"].isEnabled()
        dialog._intent.setChecked(True)
        assert all(box.isEnabled() for box in dialog._intent_jobs.values())

    def test_intent_is_disabled_with_the_reason_when_unavailable(
        self, build, intent_available
    ):
        intent_available["answer"] = (False, "Apple Intelligence is turned off")
        dialog = build(Config(intent_enabled=True))
        assert not dialog._intent.isEnabled()
        assert "turned off" in dialog._intent.toolTip()
        assert not any(box.isEnabled() for box in dialog._intent_jobs.values())
        # A saved choice survives a visit on a day the model is not there.
        assert self._saved(dialog).intent_enabled is True

    def test_intent_says_macos_only_elsewhere(self, build, intent_available):
        intent_available["supported"] = False
        dialog = build()
        assert not dialog._intent.isEnabled()
        assert dialog._intent.toolTip() == "macOS only"

    def test_reset_phrases_are_a_comma_separated_list(self, build):
        dialog = build()
        dialog._reset_phrases.setText("clear clear, scratch scratch ,")
        assert self._saved(dialog).voice_reset_phrases == ["clear clear", "scratch scratch"]

    def test_an_empty_phrase_list_turns_the_feature_off(self, build):
        dialog = build()
        dialog._reset_phrases.setText("  ")
        assert self._saved(dialog).voice_reset_phrases == []

    def test_an_empty_api_host_falls_back_to_the_default(self, build):
        dialog = build()
        dialog._api_host.setText("")
        assert self._saved(dialog).api_host == "0.0.0.0"

    def test_cancelling_leaves_the_original_config_alone(self, build):
        cfg = Config(remove_fillers=True)
        dialog = build(cfg)
        dialog._remove_fillers.setChecked(False)
        assert cfg.remove_fillers is True  # the dialog edits a copy


class TestActions:
    def test_the_hotkey_row_shows_and_records_a_new_chord(self, build):
        capture = MagicMock(return_value="<ctrl>+<alt>+j")
        dialog = build(on_change_hotkey=capture)
        dialog._change_hotkey()
        assert dialog.config.hotkey == "<ctrl>+<alt>+j"
        assert dialog._hotkey_label.text() == "<ctrl>+<alt>+j"

    def test_a_cancelled_capture_changes_nothing(self, build):
        dialog = build(on_change_hotkey=MagicMock(return_value=None))
        before = dialog.config.hotkey
        dialog._change_hotkey()
        assert dialog.config.hotkey == before

    def test_no_gpu_handler_means_no_gpu_row(self, build):
        assert not hasattr(build(), "_gpu_button")

    def test_the_gpu_button_reads_the_way_round_it_is(self, build):
        dialog = build(on_enable_gpu=MagicMock(), gpu_active=lambda: True)
        assert dialog._gpu_button.text() == "Disable…"

    def test_a_predicate_that_raises_reads_as_off(self, build):
        def boom():
            raise RuntimeError("no idea")

        dialog = build(on_enable_gpu=MagicMock(), gpu_active=boom)
        assert dialog._gpu_button.text() == "Enable…"

    def test_clicking_asks_again_rather_than_trusting_the_label(self, build):
        state = {"on": False}
        enable, disable = MagicMock(), MagicMock()
        dialog = build(
            on_enable_gpu=enable, on_disable_gpu=disable, gpu_active=lambda: state["on"]
        )
        state["on"] = True
        dialog._gpu_clicked()
        disable.assert_called_once_with()
        enable.assert_not_called()


class TestLiteBuild:
    def test_the_server_field_replaces_the_api_rows(self, qapp, devices, monkeypatch):
        monkeypatch.setattr("pywhispr.flavor.IS_LITE", True)
        dialog = SettingsDialog(Config(server_url="http://box:9149"))
        assert dialog._server_url.text() == "http://box:9149"
        assert not hasattr(dialog, "_api_port")
        dialog._server_url.setText(" http://other:9149 ")
        with patch.object(dialog, "accept"):
            dialog._save()
        assert dialog.config.server_url == "http://other:9149"


class TestDuckingRow:
    """The row means something different per platform, so it says so."""

    def test_macos_offers_it_and_says_it_is_the_system_volume(self, build, monkeypatch):
        monkeypatch.setattr("pywhispr.ui.settings_dialog.sys.platform", "darwin")
        dialog = build()
        assert dialog._duck.isEnabled()
        assert "system volume" in dialog._duck.text()

    def test_windows_offers_it_as_per_application(self, build, monkeypatch):
        monkeypatch.setattr("pywhispr.ui.settings_dialog.sys.platform", "win32")
        dialog = build()
        assert dialog._duck.isEnabled()
        assert "other applications" in dialog._duck.text()

    def test_elsewhere_it_is_disabled(self, build, monkeypatch):
        monkeypatch.setattr("pywhispr.ui.settings_dialog.sys.platform", "linux")
        dialog = build()
        assert not dialog._duck.isEnabled()
        assert dialog._duck.toolTip() == "Windows and macOS only"

    def test_the_slider_shows_the_configured_level(self, build):
        dialog = build(Config(duck_other_audio=True, duck_volume=0.3))
        assert dialog._duck_volume.value() == 30

    def test_moving_the_slider_round_trips(self, build):
        dialog = build(Config(duck_other_audio=True, duck_volume=0.0))
        dialog._duck_volume.setValue(40)
        with patch.object(dialog, "accept"):
            dialog._save()
        assert dialog.config.duck_volume == pytest.approx(0.4)

    def test_the_slider_follows_the_checkbox(self, build, monkeypatch):
        monkeypatch.setattr("pywhispr.ui.settings_dialog.sys.platform", "darwin")
        dialog = build(Config(duck_other_audio=True))
        assert dialog._duck_volume.isEnabled()
        dialog._duck.setChecked(False)
        assert not dialog._duck_volume.isEnabled()

    def test_the_slider_is_disabled_where_ducking_is_unsupported(self, build, monkeypatch):
        monkeypatch.setattr("pywhispr.ui.settings_dialog.sys.platform", "linux")
        dialog = build(Config(duck_other_audio=True))
        assert not dialog._duck_volume.isEnabled()
