"""Frameless always-on-top overlay shown while recording/transcribing.

Run ``python -m pywhispr.ui.overlay`` for a standalone demo with fake levels.
"""

from __future__ import annotations

import logging

from PySide6.QtCore import QEasingCurve, QRectF, Qt, QTimer, QVariantAnimation, Slot
from PySide6.QtGui import QColor, QGuiApplication, QPainter
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QWidget,
)

from pywhispr.ui.foreground import screen_for_foreground_window
from pywhispr.ui.waveform import WaveformWidget

log = logging.getLogger(__name__)

PILL_WIDTH = 280
PILL_HEIGHT = 64
BOTTOM_MARGIN = 48
BACKGROUND = QColor(20, 20, 24, 235)

OPEN_MS = 280  # a dot grows into a circle, which widens into the pill; closing reverses it
# Each stage's share of OPEN_MS. They overlap, so the circle is already widening as
# it finishes growing and the shape never stops between the two.
GROW = (0.0, 0.5, QEasingCurve(QEasingCurve.Type.OutCubic))
# Sines where the width moves: 216 px in this time is only a dozen or so frames, and a
# steeper curve crosses most of them in two or three visible jumps.
WIDEN = (0.15, 1.0, QEasingCurve(QEasingCurve.Type.InOutSine))
FADE_IN = (0.8, 1.0, QEasingCurve(QEasingCurve.Type.InOutSine))  # the bars or the text

SHRINK_MS = 320  # the pill closing to a circle while the words are worked out

# Other always-on-top windows keep re-claiming the top of the topmost band (a
# docked Deckmaster does it whenever it is activated), so one claim at show()
# time is not enough - we re-claim for as long as we are visible.
TOPMOST_RE_ASSERT_MS = 500


def _eased(progress: float, stage: tuple[float, float, QEasingCurve]) -> float:
    """How far through ``stage`` we are, 0..1, at ``progress`` of the whole animation."""
    start, end, curve = stage
    return curve.valueForProgress(max(0.0, min(1.0, (progress - start) / (end - start))))


class OverlayWindow(QWidget):
    """Small pill at the bottom-center of the screen. Never takes focus —
    stealing focus would make the final paste land in the overlay instead of
    the user's app."""

    def __init__(self):
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setWindowFlag(Qt.WindowType.WindowTransparentForInput, True)
        self.setFixedSize(PILL_WIDTH, PILL_HEIGHT)

        content = QWidget(self)
        content.setFixedSize(self.size())
        self._content_opacity = QGraphicsOpacityEffect(content)
        self._content_opacity.setOpacity(0.0)
        content.setGraphicsEffect(self._content_opacity)

        layout = QHBoxLayout(content)
        layout.setContentsMargins(24, 14, 24, 14)

        self.waveform = WaveformWidget(content)
        layout.addWidget(self.waveform)

        self.status_label = QLabel(content)
        self.status_label.setStyleSheet("color: white; font-size: 14px;")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.status_label)
        self.status_label.hide()

        self._topmost_timer = QTimer(self)
        self._topmost_timer.setInterval(TOPMOST_RE_ASSERT_MS)
        self._topmost_timer.timeout.connect(self._keep_on_top)

        # Linear 0..1; the stages above do the easing. The window itself never
        # changes size, only what is painted in it.
        self._opening = QVariantAnimation(self)
        self._opening.setStartValue(0.0)
        self._opening.setEndValue(1.0)
        self._opening.setDuration(OPEN_MS)
        self._opening.valueChanged.connect(self._on_opening)
        self._opening.finished.connect(self._on_opening_finished)

        # 0 = the full pill, 1 = the circle shown while busy.
        self._shrinking = QVariantAnimation(self)
        self._shrinking.setStartValue(0.0)
        self._shrinking.setEndValue(1.0)
        self._shrinking.setDuration(SHRINK_MS)
        self._shrinking.setEasingCurve(QEasingCurve.Type.InOutSine)
        self._shrinking.valueChanged.connect(self._on_shrinking)

    def _set_shrunk(self, shrunk: bool) -> None:
        if self._shrinking.currentValue() != float(shrunk):
            directions = QVariantAnimation.Direction
            self._shrinking.setDirection(directions.Forward if shrunk else directions.Backward)
            self._shrinking.start()  # just turns round if it is already running

    def _on_shrinking(self, amount: float) -> None:
        self.waveform.set_gathered(amount)
        self.update()

    def _animate(self, direction: QVariantAnimation.Direction) -> None:
        """Open or close, turning round from wherever we are if already moving."""
        if self.isHidden() or self._opening.direction() != direction:
            self._opening.setDirection(direction)
            self._opening.start()  # does nothing if it is already running

    def _on_opening(self, progress: float) -> None:
        self._content_opacity.setOpacity(_eased(progress, FADE_IN))
        self.update()

    def _on_opening_finished(self) -> None:
        if self._opening.direction() == QVariantAnimation.Direction.Backward:
            self.waveform.stop()
            self.hide()
            self._shrinking.stop()
            self._shrinking.setCurrentTime(0)  # the next one opens as a full pill

    def _keep_on_top(self) -> None:
        """Put the pill at the very top of the z-order, without taking focus.

        ``WindowStaysOnTopHint`` only gets us into the topmost *band*; inside it
        the order is whoever claimed it last, so a docked Deckmaster (also
        topmost) sits above us. ``HWND_TOPMOST`` does not help - for a window
        that is already topmost it is a no-op for ordering - so the claim has to
        be ``HWND_TOP``. ``SWP_NOACTIVATE`` is what keeps this passive: the
        overlay must never pull focus off whatever the user is typing into.
        """
        # Off Windows (incl. the offscreen platform) there is no usable HWND
        # behind winId(), and handing that to SetWindowPos crashes.
        if QGuiApplication.platformName() != "windows":
            return
        try:
            import ctypes

            HWND_TOP = 0
            HWND_TOPMOST = -1
            SWP_NOSIZE = 0x0001
            SWP_NOMOVE = 0x0002
            SWP_NOACTIVATE = 0x0010
            flags = SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE
            hwnd = int(self.winId())
            user32 = ctypes.windll.user32
            # First re-establish WS_EX_TOPMOST (a hide/show cycle or a foreign
            # SetWindowPos can drop it), then order within the band.
            user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, flags)
            user32.SetWindowPos(hwnd, HWND_TOP, 0, 0, 0, 0, flags)
        except Exception:
            log.debug("Could not raise the overlay to the top", exc_info=True)

    def _show_on_top(self) -> None:
        self._animate(QVariantAnimation.Direction.Forward)
        self.show()
        self._keep_on_top()
        self._topmost_timer.start()

    def _move_to_bottom_center(self) -> None:
        """Bottom-centre of the screen the user is typing on, not the primary one.

        Resolved at show() time, so moving to another monitor between dictations
        takes the pill with you.
        """
        screen = screen_for_foreground_window()
        if screen is None:
            return
        geo = screen.availableGeometry()
        x = geo.x() + (geo.width() - self.width()) // 2
        y = geo.y() + geo.height() - self.height() - BOTTOM_MARGIN
        self.move(x, y)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(BACKGROUND)
        progress = self._opening.currentValue()
        height = self.height() * _eased(progress, GROW)
        width = height + (self.width() - self.height()) * _eased(progress, WIDEN) * (
            1.0 - self._shrinking.currentValue()
        )
        pill = QRectF(0, 0, width, height)
        pill.moveCenter(QRectF(self.rect()).center())
        painter.drawRoundedRect(pill, height / 2, height / 2)

    def show_recording(self) -> None:
        self.status_label.hide()
        self.waveform.show()
        self.waveform.start()
        self._set_shrunk(False)
        self._move_to_bottom_center()
        self._show_on_top()

    def show_paused(self, paused: bool = True) -> None:
        """Fold the waveform's own bars into a pause sign (False unfolds them)."""
        self.status_label.hide()
        self.waveform.show()
        self.waveform.set_paused(paused)
        self._set_shrunk(False)
        self._move_to_bottom_center()
        self._show_on_top()

    def show_busy(self) -> None:
        """Close to a circle of three bouncing bars while the words are worked out."""
        self.status_label.hide()
        self.waveform.show()
        self.waveform.set_busy()
        self._set_shrunk(True)
        self._move_to_bottom_center()
        self._show_on_top()

    def show_status(self, text: str) -> None:
        """Swap the waveform for a short status message (e.g. 'Starting over…')."""
        self.waveform.stop()
        self.waveform.hide()
        self.status_label.setText(text)
        self.status_label.show()
        self._set_shrunk(False)
        self._move_to_bottom_center()
        self._show_on_top()

    def hide_overlay(self) -> None:
        if self.isHidden():
            return
        self._topmost_timer.stop()
        self._animate(QVariantAnimation.Direction.Backward)

    @Slot(float)
    def on_level(self, level: float) -> None:
        self.waveform.push_level(level)


def _demo() -> None:
    """Standalone visual check: animates fake levels, then the busy circle."""
    import math
    import sys

    app = QApplication(sys.argv)
    overlay = OverlayWindow()
    overlay.show_recording()

    tick = 0

    def fake_level():
        nonlocal tick
        tick += 1
        overlay.on_level(abs(math.sin(tick / 3.0)) * 0.8 + 0.1)
        if tick == 40:
            overlay.show_busy()
        if tick == 60:
            overlay.hide_overlay()
        if tick == 70:
            app.quit()

    timer = QTimer()
    timer.timeout.connect(fake_level)
    timer.start(100)
    sys.exit(app.exec())


if __name__ == "__main__":
    _demo()
