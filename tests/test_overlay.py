from unittest.mock import MagicMock, patch

import pytest
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QBitmap, QImage, QRegion
from PySide6.QtWidgets import QWidget

from pywhispr.ui.overlay import (
    BOTTOM_MARGIN,
    OPEN_MS,
    PILL_HEIGHT,
    PILL_WIDTH,
    OverlayWindow,
)

HWND_TOP = 0
HWND_TOPMOST = -1
SWP_NOACTIVATE = 0x0010


@pytest.fixture
def user32():
    """Fake user32 so the z-order calls can be asserted off Windows too."""
    fake = MagicMock()
    ctypes = MagicMock()
    ctypes.windll.user32 = fake
    with patch.dict("sys.modules", {"ctypes": ctypes}), patch(
        "pywhispr.ui.overlay.QGuiApplication.platformName", return_value="windows"
    ):
        yield fake


def insert_after_args(user32):
    return [call.args[1] for call in user32.SetWindowPos.call_args_list]


@pytest.fixture
def overlay(qtbot):
    w = OverlayWindow()
    qtbot.addWidget(w)
    return w


def test_overlay_never_takes_focus(overlay):
    flags = overlay.windowFlags()
    assert flags & Qt.WindowType.FramelessWindowHint
    assert flags & Qt.WindowType.WindowStaysOnTopHint
    assert flags & Qt.WindowType.WindowDoesNotAcceptFocus
    assert flags & Qt.WindowType.WindowTransparentForInput
    assert overlay.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    assert overlay.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)


def test_recording_then_status_then_hide(overlay, qtbot):
    overlay.show_recording()
    assert overlay.waveform.isVisibleTo(overlay)
    assert not overlay.status_label.isVisibleTo(overlay)

    overlay.on_level(0.5)  # must not raise

    overlay.show_status("Starting over…")
    assert overlay.status_label.isVisibleTo(overlay)
    assert not overlay.waveform.isVisibleTo(overlay)

    overlay.hide_overlay()
    overlay.hide_overlay()  # a cycle hides twice; the second must change nothing
    assert overlay.isVisible()  # closing, not gone
    qtbot.waitUntil(overlay.isHidden)


def painted_size(overlay):
    """Bounding box of what is actually drawn, content included."""
    image = QImage(overlay.size(), QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    overlay.render(image, renderFlags=QWidget.RenderFlag.DrawChildren)
    box = QRegion(QBitmap.fromImage(image.createAlphaMask())).boundingRect()
    return box.width(), box.height()


def test_opens_from_a_dot_through_a_circle_to_the_pill(overlay):
    overlay.show_recording()
    overlay._opening.pause()
    sizes = []
    for ms in range(0, OPEN_MS + 1, 20):
        overlay._opening.setCurrentTime(ms)
        sizes.append(painted_size(overlay))
    assert sizes[0] == (0, 0)
    assert sizes[-1] == (PILL_WIDTH, PILL_HEIGHT)
    assert sizes == sorted(sizes)  # only ever grows
    assert any(w > 20 and w - h <= 2 for w, h in sizes)  # round before it is wide


def test_a_new_recording_while_closing_opens_again_from_there(overlay, qtbot):
    overlay.show_recording()
    qtbot.waitUntil(lambda: overlay._opening.currentValue() == 1.0)
    overlay.hide_overlay()
    qtbot.waitUntil(lambda: overlay._opening.currentValue() < 0.8)
    overlay.show_recording()
    assert overlay._opening.currentValue() > 0.0  # turned round, not restarted
    qtbot.waitUntil(lambda: overlay._opening.currentValue() == 1.0)
    assert overlay.isVisible()


def test_show_claims_the_top_of_the_topmost_band(overlay, user32):
    """Topmost alone loses the tie against another topmost window (a docked
    Deckmaster), and HWND_TOPMOST is a no-op once we are already topmost — so
    the ordering claim has to be HWND_TOP. HWND_TOPMOST is still sent first, to
    re-establish the ex-style after a hide/show."""
    overlay.show_recording()
    assert insert_after_args(user32) == [HWND_TOPMOST, HWND_TOP]

    # Something else claims the top mid-recording; the timer takes it back.
    assert overlay._topmost_timer.isActive()
    user32.reset_mock()
    overlay._keep_on_top()
    assert HWND_TOP in insert_after_args(user32)

    # ...and a hide/show cycle claims it again.
    overlay.hide_overlay()
    assert not overlay._topmost_timer.isActive()
    user32.reset_mock()
    overlay.show_recording()
    assert insert_after_args(user32) == [HWND_TOPMOST, HWND_TOP]


def test_raising_never_activates(overlay, user32):
    overlay.show_recording()
    for call in user32.SetWindowPos.call_args_list:
        assert call.args[6] & SWP_NOACTIVATE
    user32.SetForegroundWindow.assert_not_called()
    assert not overlay.isActiveWindow()


class FakeScreen:
    def __init__(self, area):
        self._area = area

    def availableGeometry(self):
        return self._area


def test_pill_lands_on_the_focused_windows_monitor(overlay):
    """Ahmed dictates into a window on the left-hand monitor; the pill has to
    follow it there instead of sitting on the primary screen."""
    area = QRect(-1920, 0, 1920, 1080)
    with patch(
        "pywhispr.ui.overlay.screen_for_foreground_window",
        return_value=FakeScreen(area),
    ):
        overlay.show_recording()
    pos = overlay.pos()
    assert pos.x() == area.x() + (area.width() - PILL_WIDTH) // 2
    assert pos.y() == area.y() + area.height() - PILL_HEIGHT - BOTTOM_MARGIN


def test_no_resolvable_screen_leaves_the_overlay_where_it_is(overlay):
    overlay.move(100, 100)
    with patch("pywhispr.ui.overlay.screen_for_foreground_window", return_value=None):
        overlay.show_recording()  # must not raise
    assert overlay.isVisible()


def test_z_order_failure_does_not_break_the_overlay(overlay, user32):
    user32.SetWindowPos.side_effect = OSError("boom")
    overlay.show_recording()  # must not raise
    assert overlay.isVisible()


def test_busy_closes_to_a_circle_and_a_new_recording_widens_it(overlay, qtbot):
    overlay.show_recording()
    qtbot.waitUntil(lambda: overlay._opening.currentValue() == 1.0)
    overlay.show_busy()
    assert overlay.waveform._timer.isActive()  # the three bars keep bouncing
    qtbot.waitUntil(lambda: painted_size(overlay) == (PILL_HEIGHT, PILL_HEIGHT))
    overlay.show_busy()  # asked again when the tail ends: no second shrink
    assert painted_size(overlay) == (PILL_HEIGHT, PILL_HEIGHT)
    overlay.show_recording()
    qtbot.waitUntil(lambda: painted_size(overlay) == (PILL_WIDTH, PILL_HEIGHT))


def test_after_closing_as_a_circle_the_next_one_opens_as_a_pill(overlay, qtbot):
    overlay.show_recording()
    overlay.show_busy()
    qtbot.waitUntil(lambda: overlay._shrinking.currentValue() == 1.0)
    overlay.hide_overlay()
    qtbot.waitUntil(overlay.isHidden)
    assert overlay._shrinking.currentValue() == 0.0
    overlay.show_status("Starting over…")
    qtbot.waitUntil(lambda: painted_size(overlay) == (PILL_WIDTH, PILL_HEIGHT))
