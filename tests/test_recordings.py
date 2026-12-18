import numpy as np

from pywhispr import recordings
from pywhispr.stt.wav import read_wav_mono_16k


def test_keeps_only_the_newest_with_audio_and_every_changed_stage():
    tone = np.full(16000, 0.5, dtype=np.float32)
    for i in range(recordings.KEEP + 2):
        rec = recordings.save(tone, tone[:8000], {"microphone": f"mic {i}"})
        rec.note("model", "one two")
        rec.note("vocabulary", "one two")  # unchanged: omitted
        rec.note("numbers", "12")
    saved = sorted(recordings.recordings_dir().iterdir())
    assert len(saved) == recordings.KEEP
    newest = saved[-1]
    assert len(read_wav_mono_16k(newest / "captured.wav")) == 16000
    assert len(read_wav_mono_16k(newest / "heard.wav")) == 8000
    text = (newest / "transcript.txt").read_text(encoding="utf-8")
    assert f"microphone: mic {recordings.KEEP + 1}" in text
    assert "peak: -6.0 dBFS" in text
    assert "[model]\none two" in text and "[numbers]\n12" in text
    assert "[vocabulary]" not in text


def test_untrimmed_audio_writes_no_heard_wav_and_silence_is_reported():
    silence = np.zeros(16000, dtype=np.float32)
    rec = recordings.save(silence, silence)
    assert not (rec.path / "heard.wav").exists()
    assert "peak: silent" in (rec.path / "transcript.txt").read_text(encoding="utf-8")


def test_a_failed_save_records_nothing_and_raises_nothing(monkeypatch):
    monkeypatch.setattr(recordings, "recordings_dir", lambda: 1 / 0)
    rec = recordings.save(np.zeros(10, dtype=np.float32), np.zeros(10, dtype=np.float32))
    assert rec.path is None
    assert rec.note("model", "kept") == "kept"
