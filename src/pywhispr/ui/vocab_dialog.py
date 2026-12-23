"""The custom vocabulary: a list to add to and remove from, and its text editor.

The list is for the everyday case and hides the file format. The text box behind
"Edit as text…" is for pasting many words at once, and for the comments. Both work on
the same raw text, so what one does not show it still keeps.
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from pywhispr.vocab import add_entry, count_entries, entries, remove_entry


class VocabularyDialog(QDialog):
    """Modal list of the words. What it changes takes effect when it is closed."""

    def __init__(self, text: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Vocabulary")
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.setMinimumSize(460, 380)
        self._text = text

        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        row = QHBoxLayout()
        self._field = QLineEdit()
        self._field.setPlaceholderText("Add a word, spelled the way you want it")
        self._field.returnPressed.connect(self._add)
        add = QPushButton("Add word")
        add.setAutoDefault(False)  # Return in the field already adds
        add.clicked.connect(self._add)
        row.addWidget(self._field, 1)
        row.addWidget(add)
        layout.addLayout(row)

        self._list = QListWidget()
        self._list.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        self._list.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Tab goes to the buttons in it
        layout.addWidget(self._list)

        row = QHBoxLayout()
        self._status = QLabel()
        self._status.setTextFormat(Qt.TextFormat.PlainText)
        self._status.setStyleSheet("color: gray;")
        as_text = QPushButton("Edit as text…")
        as_text.setAutoDefault(False)
        as_text.clicked.connect(self._edit_as_text)
        row.addWidget(self._status, 1)
        row.addWidget(as_text)
        layout.addLayout(row)
        self._fill()

    def _fill(self, note: str = "") -> None:
        found = entries(self._text)
        self._list.clear()
        for heard, wanted in found:
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(10, 2, 4, 2)
            word = QLabel(wanted)
            word.setTextFormat(Qt.TextFormat.PlainText)
            row_layout.addWidget(word)
            if heard != wanted:
                when = QLabel(f"when it hears “{heard}”")
                when.setTextFormat(Qt.TextFormat.PlainText)
                when.setStyleSheet("color: gray;")
                row_layout.addWidget(when)
            row_layout.addStretch(1)
            remove = QToolButton()
            remove.setText("✕")
            remove.setAutoRaise(True)
            remove.setToolTip("Remove")
            remove.setAccessibleName(f"Remove {wanted}")
            remove.setFixedSize(28, 28)
            remove.clicked.connect(lambda _=False, h=heard, w=wanted: self._remove(h, w))
            row_layout.addWidget(remove)
            item = QListWidgetItem()
            item.setSizeHint(QSize(0, row.sizeHint().height()))
            self._list.addItem(item)
            self._list.setItemWidget(item, row)
        count = f"{len(found)} word{'' if len(found) == 1 else 's'}"
        self._status.setText(f"{count} · {note}" if note else count)

    def _add(self) -> None:
        word = " ".join(self._field.text().split())
        if not word:
            return
        text = add_entry(self._text, word)
        if not entries(word):
            self._status.setText("Too short to recognise. Try how it sounds: c sharp => C#")
            return
        self._text = text
        self._field.clear()
        self._fill()
        self._list.scrollToBottom()

    def _remove(self, heard: str, wanted: str) -> None:
        self._text = remove_entry(self._text, heard)
        self._fill(f"removed “{wanted}”")  # said, because a slip has no undo

    def _edit_as_text(self) -> None:
        edited = VocabularyTextDialog.edit(self._text, self)
        if edited is not None:
            self._text = edited
            self._fill()

    @staticmethod
    def edit(text: str, parent=None) -> str | None:
        """Show the list; return the new text, or None if nothing was changed."""
        dialog = VocabularyDialog(text, parent)
        dialog.raise_()
        dialog.activateWindow()
        dialog.exec()
        return None if dialog._text == text else dialog._text


class VocabularyTextDialog(QDialog):
    """Modal editor over the raw vocabulary text."""

    def __init__(self, text: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Vocabulary")
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.setMinimumSize(460, 380)

        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                "One word or phrase per line, spelled the way you want it written.\n"
                "Use  heard => wanted  to fix a mishearing the model makes every time."
            )
        )

        self._editor = QPlainTextEdit()
        self._editor.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self._editor.setPlainText(text)
        self._editor.setTabChangesFocus(True)
        self._editor.textChanged.connect(self._update_status)
        layout.addWidget(self._editor)

        self._status = QLabel()
        self._status.setStyleSheet("color: gray;")
        layout.addWidget(self._status)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._update_status()

    def _update_status(self) -> None:
        terms, ignored = count_entries(self._editor.toPlainText())
        status = f"{terms} term{'' if terms == 1 else 's'}"
        if ignored:
            status += f" · {ignored} line{'' if ignored == 1 else 's'} ignored (nothing to match on)"
        self._status.setText(status)

    def text(self) -> str:
        return self._editor.toPlainText()

    @staticmethod
    def edit(text: str, parent=None) -> str | None:
        """Show the dialog; return the edited text, or None if cancelled."""
        dialog = VocabularyTextDialog(text, parent)
        dialog.raise_()
        dialog.activateWindow()
        if dialog.exec() == QDialog.DialogCode.Accepted:
            return dialog.text()
        return None
