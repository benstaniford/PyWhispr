"""Picker for the last few transcripts, to paste one where it should have gone.

A list of one-line previews rather than the full text: this is chosen by
someone who dictated the words seconds ago and only needs to tell them apart.
The whole transcript is on the row's tooltip for the case where they can't.

Each row carries its own copy button, so a transcript can be taken to the
clipboard without pasting it anywhere; copying leaves the picker open, pasting
closes it. Double-click and Return are what paste.

The pencil opens a row up so a misheard word can be put right: click the word,
type what it should have been. The app decides what that teaches the vocabulary.
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import (
    QFont,
    QFontDatabase,
    QFontMetrics,
    QGuiApplication,
    QIcon,
    QPalette,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from pywhispr.history import preview
from pywhispr.ui.foreground import centre_on_active_screen
from pywhispr.vocab import can_always_change, word_spans

# Shown on the copy button after a copy, so the click has an answer. Long enough
# to read, short enough that the button is itself again before the next one.
COPIED_FEEDBACK_MS = 1200

# How many rows are shown before the list scrolls. The dialog is sized to its
# contents, so fewer transcripts than this means a shorter dialog, not empty
# space, and more means a scrollbar rather than a window down to the taskbar.
MAX_VISIBLE_ROWS = 6

# A long dictation scrolls inside its opened-up row rather than filling the screen.
MAX_SENTENCE_HEIGHT = 160
# The heard words are repeated in two labels; a long selection must not widen them.
HEARD_CHARS = 24


def _icon(theme_name: str, fallback: str) -> tuple[QIcon | None, str]:
    """A themed icon where the platform has one, else a text glyph."""
    icon = QIcon.fromTheme(theme_name)
    return (None, fallback) if icon.isNull() else (icon, "")


def _pencil(font: QFont) -> tuple[str, QFont]:
    """Qt themes no pencil on Windows, but its icon font has the one that matches copy."""
    font = QFont(font)
    font.setPixelSize(15)
    for family in ("Segoe Fluent Icons", "Segoe MDL2 Assets"):
        if family in QFontDatabase.families():
            font.setFamily(family)
            return "\ue70f", font
    return "✎", font


def _stylesheet(palette: QPalette) -> str:
    """Row hover, flat copy button, thin scrollbar. The rest is the platform's."""

    text = palette.color(QPalette.ColorRole.Text)

    def tint(alpha: int) -> str:
        return f"rgba({text.red()},{text.green()},{text.blue()},{alpha})"

    return f"""
    QWidget#historyRow {{ background: transparent; border-radius: 6px; }}
    QWidget#historyRow:hover {{ background: {tint(18)}; }}

    QToolButton {{
        border: none;
        background: transparent;
        border-radius: 6px;
        color: {tint(160)};
    }}
    QToolButton:hover {{ background: {tint(18)}; color: {text.name()}; }}
    QToolButton:pressed {{ background: {tint(34)}; }}

    QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0px; }}
    QScrollBar::handle:vertical {{ background: {tint(55)}; border-radius: 5px; min-height: 28px; }}
    QScrollBar::handle:vertical:hover {{ background: {tint(95)}; }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
    """


class _ElidingLabel(QLabel):
    """A preview that gives way to the copy button instead of pushing it off.

    A QLabel's minimum width is its full text, so in a row layout the button
    next to it is the thing that gets clipped when the dialog is at its minimum
    width. This one is free to shrink and elides what no longer fits — the whole
    transcript is on the tooltip anyway.
    """

    def __init__(self, text: str, parent=None):
        super().__init__(parent)
        self._full = text
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(0)
        self.setText(text)

    def text(self) -> str:
        # What the row *is*, not what currently fits: callers (and tests) mean
        # the preview, and the elision is a painting detail of the width.
        return self._full

    def sizeHint(self) -> QSize:
        # Zero width: a QLabel asks for its whole text even when its size policy
        # is Ignored, which laid the rows out wider than the viewport and put the
        # copy button off the right-hand edge of the dialog.
        return QSize(0, super().sizeHint().height())

    def minimumSizeHint(self) -> QSize:
        return QSize(0, super().minimumSizeHint().height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        metrics = QFontMetrics(self.font())
        super().setText(metrics.elidedText(self._full, Qt.TextElideMode.ElideRight, self.width()))


def _utf16(text: str, index: int) -> int:
    """A str index as Qt counts it. An emoji is one character here and two there."""
    return len(text[:index].encode("utf-16-le")) // 2


class _WordPicker(QTextEdit):
    """A transcript to pick a word out of: click one, or drag across several.

    The arrow keys move the pick too, and Shift extends it.
    """

    def __init__(self, text: str, on_pick, parent=None):
        super().__init__(parent)
        self._text = text
        self._words = word_spans(text)
        self._places = [(_utf16(text, a), _utf16(text, b)) for a, b in self._words]
        self._on_pick = on_pick
        self.picked: tuple[int, int] | None = None  # span in the text
        self._first = self._last = len(self._words)  # so Left starts at the last word
        self.setReadOnly(True)
        self.setPlainText(text)
        self.setFrameShape(QTextEdit.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.document().setDocumentMargin(0)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        self.viewport().setCursor(Qt.CursorShape.PointingHandCursor)

    def fit(self, width: int) -> None:
        self.document().setTextWidth(width)
        self.setFixedHeight(min(MAX_SENTENCE_HEIGHT, round(self.document().size().height()) + 2))

    def pick(self, first: int, last: int) -> None:
        """Pick words by number, whole ones only."""
        if not self._words:
            return
        self._first = max(0, min(first, len(self._words) - 1))
        self._last = max(self._first, min(last, len(self._words) - 1))
        self.picked = (self._words[self._first][0], self._words[self._last][1])
        cursor = self.textCursor()
        cursor.setPosition(self._places[self._first][0])
        cursor.setPosition(self._places[self._last][1], QTextCursor.MoveMode.KeepAnchor)
        self.setTextCursor(cursor)
        self._on_pick()

    def mouseReleaseEvent(self, event) -> None:
        super().mouseReleaseEvent(event)
        cursor = self.textCursor()
        start, end = cursor.selectionStart(), cursor.selectionEnd()
        # Touching counts for a click (start == end); a drag has to overlap.
        hit = [
            i
            for i, (a, b) in enumerate(self._places)
            if (a <= start <= b if start == end else a < end and b > start)
        ]
        if hit:
            self.pick(hit[0], hit[-1])
            self.nextInFocusChain().setFocus()  # straight to typing the right word

    def mouseDoubleClickEvent(self, event) -> None:
        event.accept()  # the first click has already picked the word

    def keyPressEvent(self, event) -> None:
        step = {Qt.Key.Key_Left: -1, Qt.Key.Key_Right: 1}.get(event.key())
        if step is None:
            super().keyPressEvent(event)
        elif event.modifiers() & Qt.KeyboardModifier.ShiftModifier and self.picked:
            self.pick(self._first, self._last + step)
        elif self.picked is None and step > 0:
            self.pick(0, 0)
        else:
            self.pick(self._first + step, self._first + step)


class _FixPanel(QWidget):
    """A row opened up: the whole transcript, and what the picked word should be."""

    def __init__(self, text: str, palette: QPalette, on_done, parent=None):
        super().__init__(parent)
        self._text = text
        self._on_done = on_done
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 10, 10)
        layout.setSpacing(8)

        self.sentence = _WordPicker(text, self._refresh)
        highlight = palette.color(QPalette.ColorRole.Highlight).name()
        on_highlight = palette.color(QPalette.ColorRole.HighlightedText).name()
        self.sentence.setStyleSheet(
            "QTextEdit { background: transparent; font-size: 14px;"
            f" selection-background-color: {highlight}; selection-color: {on_highlight}; }}"
        )
        layout.addWidget(self.sentence)

        row = QHBoxLayout()
        self._heard = QLabel()
        self._heard.setTextFormat(Qt.TextFormat.PlainText)
        self.field = QLineEdit()
        self.field.setPlaceholderText("Type the right word")
        self.add = QPushButton("Add word")
        self.add.setAutoDefault(False)
        row.addWidget(self._heard)
        row.addWidget(self.field, 1)
        row.addWidget(self.add)
        layout.addLayout(row)

        self.always = QCheckBox()
        layout.addWidget(self.always)
        self.setTabOrder(self.sentence, self.field)
        self.setTabOrder(self.field, self.always)
        self.setTabOrder(self.always, self.add)

        self.field.textChanged.connect(self._refresh)
        self.field.returnPressed.connect(self._finish)
        self.add.clicked.connect(self._finish)
        self._refresh()

    def _values(self) -> tuple[str, str]:
        start, end = self.sentence.picked or (0, 0)
        return self._text[start:end], " ".join(self.field.text().split())

    def _refresh(self) -> None:
        heard, wanted = self._values()
        short = preview(heard, HEARD_CHARS)
        self._heard.setText(f"{short} →" if heard else "")
        self.field.setEnabled(bool(heard))
        self.add.setEnabled(bool(heard and wanted) and heard != wanted)
        label = f"Always change “{short or '…'}” to “{preview(wanted, HEARD_CHARS) or '…'}”"
        self.always.setText(label.replace("&", "&&"))  # or it underlines the next letter
        self.always.setEnabled(bool(heard and wanted) and can_always_change(heard, wanted))

    def _finish(self) -> None:
        if not self.add.isEnabled():
            return
        heard, wanted = self._values()
        start, end = self.sentence.picked
        always = self.always.isEnabled() and self.always.isChecked()
        self._on_done(self._text[:start] + wanted + self._text[end:], heard, wanted, always)

    # Anything left unhandled in here reaches the list behind, where Return and a
    # double-click both mean "paste this one and close".
    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            event.accept()
        else:
            super().keyPressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        event.accept()


class HistoryDialog(QDialog):
    """Modal list of recent transcripts, newest first.

    ``on_fix(old, new, heard, wanted, always)`` is told about each corrected word and
    returns the line to show for it; without it there is no pencil.
    """

    def __init__(self, items: list[str], parent=None, *, on_fix=None, fixing: bool = False):
        super().__init__(parent)
        self._on_fix = on_fix
        self._fixing: QListWidgetItem | None = None  # the row that is opened up
        self.setWindowTitle("Recent dictations")
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.setMinimumWidth(480)
        self.setStyleSheet(_stylesheet(self.palette()))

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        self._hint = QLabel()
        self._hint.setStyleSheet("color: gray;")
        layout.addWidget(self._hint)

        self._list = QListWidget()
        for text in items:
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, text)
            item.setToolTip(text)
            self._list.addItem(item)
            row = self._make_row(text)
            item.setSizeHint(QSize(0, row.sizeHint().height()))  # width is the view's
            self._list.setItemWidget(item, row)
        # Before the first selection, so row 0 is recoloured too.
        self._list.currentItemChanged.connect(self._recolour_for_selection)
        self._list.setCurrentRow(0)
        self._list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # Double-click, or Return with the list focused, is the whole interaction.
        self._list.itemActivated.connect(lambda _item: self.accept())
        layout.addWidget(self._list)
        self._result = QLabel()
        self._result.setTextFormat(Qt.TextFormat.PlainText)
        self._result.setWordWrap(True)
        self._result.hide()
        layout.addWidget(self._result)
        self._fit()
        self.adjustSize()  # down from Qt's default window to the minimum width

        self._list.setFocus()
        if fixing and on_fix is not None and items:
            self._open(self._list.item(0))

    def showEvent(self, event) -> None:
        super().showEvent(event)
        # A row keeps the width it was given before the dialog reached its final
        # one; without this the copy buttons start off the right-hand edge.
        self._list.doItemsLayout()
        self._fit()  # the opened-up row wraps to that width

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._fixing is not None and event.size().width() != event.oldSize().width():
            self._fit()

    # -- fixing a word -------------------------------------------------------

    def _item_of(self, row: QWidget) -> QListWidgetItem | None:
        return next(
            (
                item
                for item in map(self._list.item, range(self._list.count()))
                if self._list.itemWidget(item) is row
            ),
            None,
        )

    def _open(self, item: QListWidgetItem | None) -> None:
        """Open a row up for fixing. One at a time."""
        if item is None:
            return
        self._close_fix()
        self._result.hide()
        self._fixing = item
        text = item.data(Qt.ItemDataRole.UserRole)
        panel = _FixPanel(text, self.palette(), self._fixed)
        self._list.setCurrentItem(item)
        self._swap(item, panel)
        self._fit()
        self._list.scrollToItem(item)
        panel.sentence.setFocus()

    def _swap(self, item: QListWidgetItem, widget: QWidget) -> None:
        # Qt deletes the old one later, and until then it shows through the new one.
        self._list.itemWidget(item).hide()
        self._list.setItemWidget(item, widget)

    def _close_fix(self) -> None:
        """Turn the opened-up row, if there is one, back into an ordinary one."""
        item, self._fixing = self._fixing, None
        if item is None:
            return
        row = self._make_row(item.data(Qt.ItemDataRole.UserRole))
        item.setSizeHint(QSize(0, row.sizeHint().height()))
        self._swap(item, row)
        if item is self._list.currentItem():
            self._recolour_for_selection(item, None)

    def _fixed(self, new: str, heard: str, wanted: str, always: bool) -> None:
        item = self._fixing
        old = item.data(Qt.ItemDataRole.UserRole)
        message = self._on_fix(old, new, heard, wanted, always)
        item.setData(Qt.ItemDataRole.UserRole, new)
        item.setToolTip(new)
        self._close_fix()
        self._result.setText(message)
        self._result.show()
        self._fit()
        # Not the list: a Return held a moment too long would paste.
        self.setFocus()

    def _fit(self) -> None:
        """Size the opened-up row, the list and the dialog to what is in them."""
        if self._fixing is not None:
            self._hint.setText("Click the wrong word, then type the right one.")
            panel = self._list.itemWidget(self._fixing)
            margins = panel.layout().contentsMargins()
            panel.sentence.fit(self._list.viewport().width() - margins.left() - margins.right())
            panel.layout().activate()
            self._fixing.setSizeHint(QSize(0, panel.sizeHint().height()))
        elif self._on_fix is not None:
            self._hint.setText("Double-click one to paste it, or use the pencil to fix a word.")
        else:
            self._hint.setText("Double-click one to paste it where the caret is now, or copy it.")
        self._fit_list_to_contents()
        # The list is now exactly as tall as it needs to be; take the dialog
        # with it rather than leaving the default window height.
        self.layout().activate()
        self.resize(self.width(), self.sizeHint().height())

    def _make_row(self, text: str) -> QWidget:
        """One list row: the preview, and a copy button for that transcript."""
        row = QWidget()
        # The stylesheet hovers the row, not the item: the mouse is over this.
        row.setObjectName("historyRow")
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(10, 8, 6, 8)
        row_layout.setSpacing(8)
        label = _ElidingLabel(preview(text))
        label.setToolTip(text)
        row_layout.addWidget(label, 1)

        if self._on_fix is not None:
            pencil = QToolButton()
            glyph, font = _pencil(pencil.font())
            pencil.setText(glyph)
            pencil.setFont(font)
            pencil.setToolTip("Fix a word")
            pencil.setAccessibleName("Fix a word")
            pencil.setCursor(Qt.CursorShape.PointingHandCursor)
            pencil.setFixedSize(28, 28)
            pencil.clicked.connect(lambda: self._open(self._item_of(row)))
            row_layout.addWidget(pencil, 0)

        icon, fallback = _icon("edit-copy", "⧉")
        button = QToolButton()
        if icon is not None:
            button.setIcon(icon)
        else:
            button.setText(fallback)
        button.setToolTip("Copy to clipboard")
        button.setAutoRaise(True)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setFixedSize(28, 28)
        # Never squeezed out by a long preview, at any dialog width.
        button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        button.clicked.connect(lambda: self._copy(text, button))
        row_layout.addWidget(button, 0)
        return row

    def _recolour_for_selection(self, current, previous) -> None:
        """Selection is painted behind the row widgets, so their text has to follow
        it by hand — otherwise the selected row is black on solid blue."""
        highlighted = self.palette().color(QPalette.ColorRole.HighlightedText).name()
        for item, colour in ((previous, ""), (current, f"color: {highlighted};")):
            row = None if item is None else self._list.itemWidget(item)
            if row is None or isinstance(row, _FixPanel):
                continue
            for child in row.findChildren(QWidget):
                child.setStyleSheet(colour)

    def _fit_list_to_contents(self) -> None:
        """Height of the rows there are, capped at MAX_VISIBLE_ROWS.

        Without this the list keeps its default height whatever it holds: a
        column of empty space under two transcripts, and a window taller than
        the screen once the history is full.
        """
        rows = self._list.count()
        if not rows:
            return
        # The items' own hints: the list's sizeHintForRow is stale just after a row
        # has been swapped for a taller one.
        heights = sorted(self._list.item(i).sizeHint().height() for i in range(rows))
        tallest = heights[-MAX_VISIBLE_ROWS:]
        frame = 2 * self._list.frameWidth()
        self._list.setFixedHeight(sum(tallest) + frame)

    def _copy(self, text: str, button: QToolButton) -> None:
        QGuiApplication.clipboard().setText(text)
        # The sheet too: on the selected row it carries _recolour_for_selection's.
        icon, fallback, tooltip = button.icon(), button.text(), button.toolTip()
        sheet = button.styleSheet()
        button.setIcon(QIcon())
        button.setText("✓")
        button.setToolTip("Copied")
        accent = self.palette().color(QPalette.ColorRole.Highlight)
        button.setStyleSheet(f"color: {accent.name()}; font-weight: 700; font-size: 15px;")

        def restore() -> None:
            button.setStyleSheet(sheet)
            button.setIcon(icon)
            button.setText(fallback)
            button.setToolTip(tooltip)

        # Bound to the button: copy, then close the picker before the feedback
        # expires, and a timer that outlived its widget would reach into a
        # deleted C++ object and take the app down.
        QTimer.singleShot(COPIED_FEEDBACK_MS, button, restore)

    def chosen(self) -> str | None:
        item = self._list.currentItem()
        return None if item is None else item.data(Qt.ItemDataRole.UserRole)

    @staticmethod
    def choose(items: list[str], parent=None, *, on_fix=None, fixing: bool = False) -> str | None:
        """Show the picker; return the chosen transcript, or None if cancelled."""
        dialog = HistoryDialog(items, parent, on_fix=on_fix, fixing=fixing)
        centre_on_active_screen(dialog)
        dialog.raise_()
        dialog.activateWindow()
        if dialog.exec() == QDialog.DialogCode.Accepted:
            return dialog.chosen()
        return None
