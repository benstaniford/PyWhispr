from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QDialog, QLabel, QPushButton, QToolButton

from pywhispr.ui.history_dialog import COPIED_FEEDBACK_MS, MAX_VISIBLE_ROWS, HistoryDialog


def row_label(dialog: HistoryDialog, index: int) -> str:
    widget = dialog._list.itemWidget(dialog._list.item(index))
    return widget.findChild(QLabel).text()


def copy_button(dialog: HistoryDialog, index: int) -> QToolButton:
    widget = dialog._list.itemWidget(dialog._list.item(index))
    return widget.findChild(QToolButton)


def test_lists_previews_newest_first(qtbot):
    dialog = HistoryDialog(["newest one", "older   one\nwith a break"])
    qtbot.addWidget(dialog)
    assert dialog._list.count() == 2
    assert row_label(dialog, 0) == "newest one"
    assert row_label(dialog, 1) == "older one with a break"


def test_chosen_is_the_whole_transcript_not_the_preview(qtbot):
    long_text = "a sentence that is very much longer than one list row can show " * 3
    dialog = HistoryDialog([long_text])
    qtbot.addWidget(dialog)
    assert row_label(dialog, 0) != long_text  # clipped for display
    assert dialog.chosen() == long_text  # but the full text is what gets pasted


def test_the_newest_is_preselected(qtbot):
    dialog = HistoryDialog(["newest", "older"])
    qtbot.addWidget(dialog)
    assert dialog.chosen() == "newest"


def test_each_row_has_its_own_copy_button(qtbot):
    dialog = HistoryDialog(["newest", "older"])
    qtbot.addWidget(dialog)
    assert copy_button(dialog, 0) is not None
    assert copy_button(dialog, 1) is not None


def test_row_copy_button_copies_that_whole_transcript(qtbot):
    long_text = "a sentence that is very much longer than one list row can show " * 3
    dialog = HistoryDialog(["newest", long_text])
    qtbot.addWidget(dialog)

    copy_button(dialog, 1).click()

    # The full text, not the clipped preview, and not the selected row.
    assert QGuiApplication.clipboard().text() == long_text
    assert dialog.chosen() == "newest"


def test_copying_shows_a_tick_then_goes_back_to_the_copy_glyph(qtbot):
    dialog = HistoryDialog(["newest"])
    qtbot.addWidget(dialog)
    button = copy_button(dialog, 0)
    before = button.text()

    button.click()

    assert button.text() == "✓"
    assert button.toolTip() == "Copied"
    qtbot.waitUntil(lambda: button.text() == before, timeout=COPIED_FEEDBACK_MS + 500)
    assert button.toolTip() != "Copied"


def test_there_is_no_paste_button(qtbot):
    dialog = HistoryDialog(["newest"])
    qtbot.addWidget(dialog)

    assert not dialog.findChildren(QPushButton)


def test_copying_does_not_close_the_dialog(qtbot):
    dialog = HistoryDialog(["newest"])
    qtbot.addWidget(dialog)
    dialog.show()

    copy_button(dialog, 0).click()

    assert dialog.isVisible()


def test_copy_button_stays_visible_at_minimum_width(qtbot):
    """A long preview must give way to the button, not push it off the row."""
    dialog = HistoryDialog(["a transcript far too long to fit on one row " * 3])
    qtbot.addWidget(dialog)
    dialog.resize(dialog.minimumWidth(), dialog.height())
    dialog.show()
    qtbot.waitExposed(dialog)

    button = copy_button(dialog, 0)
    assert button.width() > 0
    assert button.geometry().right() <= dialog._list.viewport().width()


def test_short_history_makes_a_short_dialog(qtbot):
    one = HistoryDialog(["only one"])
    qtbot.addWidget(one)
    several = HistoryDialog([f"line {i}" for i in range(MAX_VISIBLE_ROWS)])
    qtbot.addWidget(several)

    # Sized to the content, so one entry does not sit above a column of nothing.
    assert one._list.height() < several._list.height()


def test_more_than_the_visible_rows_scrolls_instead_of_growing(qtbot):
    full = HistoryDialog([f"line {i}" for i in range(MAX_VISIBLE_ROWS)])
    qtbot.addWidget(full)
    overflowing = HistoryDialog([f"line {i}" for i in range(MAX_VISIBLE_ROWS + 4)])
    qtbot.addWidget(overflowing)

    assert overflowing._list.count() == MAX_VISIBLE_ROWS + 4
    assert overflowing._list.height() == full._list.height()

    overflowing.show()  # the scroll range is only real once it is laid out
    qtbot.waitExposed(overflowing)
    assert overflowing._list.verticalScrollBar().maximum() > 0


def test_closing_before_the_copy_feedback_expires_is_survivable(qtbot):
    """The feedback timer must not outlive the button it resets."""
    dialog = HistoryDialog(["newest"])
    copy_button(dialog, 0).click()

    dialog.deleteLater()
    qtbot.wait(COPIED_FEEDBACK_MS + 200)  # would segfault on a deleted widget


def test_the_only_close_control_is_the_window_frame(qtbot):
    dialog = HistoryDialog(["newest", "older"])
    qtbot.addWidget(dialog)

    assert not [b for b in dialog.findChildren(QToolButton) if b.toolTip() == "Close"]


def test_escape_rejects(qtbot):
    dialog = HistoryDialog(["newest"])
    qtbot.addWidget(dialog)
    dialog.show()

    qtbot.keyClick(dialog, Qt.Key.Key_Escape)

    assert dialog.result() == QDialog.DialogCode.Rejected


class TestFixingAWord:
    TEXT = "👍 Open the dot quad folder, please."

    def _dialog(self, qtbot, items=None, fixing=True):
        self.fixes = []

        def on_fix(*fix):
            self.fixes.append(fix)
            return "Added."

        dialog = HistoryDialog(items or [self.TEXT, "older"], on_fix=on_fix, fixing=fixing)
        qtbot.addWidget(dialog)
        dialog.show()
        qtbot.waitExposed(dialog)
        return dialog

    def _panel(self, dialog, index=0):
        return dialog._list.itemWidget(dialog._list.item(index))

    def _point(self, sentence, word):
        """Where a word is on screen, asked of Qt so the click is a real one."""
        cursor = sentence.document().find(word)
        middle = cursor.selectionStart() + 1
        cursor.setPosition(middle)
        return sentence.cursorRect(cursor).center()

    def _click(self, qtbot, panel, word):
        qtbot.mouseClick(
            panel.sentence.viewport(), Qt.MouseButton.LeftButton, pos=self._point(panel.sentence, word)
        )

    def test_click_type_return(self, qtbot):
        dialog = self._dialog(qtbot)
        panel = self._panel(dialog)
        self._click(qtbot, panel, "quad")
        assert panel._heard.text() == "quad →"
        qtbot.keyClicks(panel.field, "Claude")
        qtbot.keyClick(panel.field, Qt.Key.Key_Return)

        fixed = "👍 Open the dot Claude folder, please."
        assert self.fixes == [(self.TEXT, fixed, "quad", "Claude", False)]
        assert dialog.chosen() == fixed  # what a paste or a copy now gives
        assert row_label(dialog, 0) == fixed
        assert dialog._result.text() == "Added."
        # Return means "paste and close" to the list behind the field.
        assert dialog.isVisible()

    def test_return_with_nothing_to_add_does_not_paste(self, qtbot):
        dialog = self._dialog(qtbot)
        panel = self._panel(dialog)
        self._click(qtbot, panel, "quad")
        qtbot.keyClick(panel.field, Qt.Key.Key_Return)
        assert dialog.isVisible()
        assert self.fixes == []

    def test_dragging_picks_several_whole_words(self, qtbot):
        dialog = self._dialog(qtbot)
        panel = self._panel(dialog)
        view = panel.sentence.viewport()
        qtbot.mousePress(view, Qt.MouseButton.LeftButton, pos=self._point(panel.sentence, "dot"))
        qtbot.mouseMove(view, self._point(panel.sentence, "quad"))
        qtbot.mouseRelease(view, Qt.MouseButton.LeftButton, pos=self._point(panel.sentence, "quad"))
        assert panel._heard.text() == "dot quad →"

    def test_arrow_keys_pick_too(self, qtbot):
        dialog = self._dialog(qtbot)
        panel = self._panel(dialog)
        for _ in range(3):
            qtbot.keyClick(panel.sentence, Qt.Key.Key_Left)
        assert panel._heard.text() == "quad →"
        qtbot.keyClick(panel.sentence, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
        assert panel._heard.text() == "quad folder →"

    def test_always_change_is_off_until_ticked(self, qtbot):
        dialog = self._dialog(qtbot)
        panel = self._panel(dialog)
        assert not panel.always.isEnabled()
        self._click(qtbot, panel, "quad")
        panel.field.setText("Quad")
        assert not panel.always.isEnabled()  # the plain word already does that
        panel.field.setText("Claude")
        assert panel.always.text() == "Always change “quad” to “Claude”"
        panel.always.click()
        panel.add.click()
        assert self.fixes[0][-1] is True

    def test_the_pencil_opens_one_row_at_a_time(self, qtbot):
        dialog = self._dialog(qtbot, fixing=False)
        for index in (0, 1):
            self._panel(dialog, index).findChild(QToolButton).click()
        assert self._panel(dialog, 1).sentence.toPlainText() == "older"
        assert row_label(dialog, 0) == self.TEXT

    def test_a_very_long_dictation_does_not_fill_the_screen(self, qtbot):
        dialog = self._dialog(qtbot, items=["a great many words " * 300])
        assert dialog.height() < 400
