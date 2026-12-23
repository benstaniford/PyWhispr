from unittest.mock import patch

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QToolButton

from pywhispr.ui.vocab_dialog import VocabularyDialog, VocabularyTextDialog


def test_round_trips_the_text_it_was_given(qtbot):
    dialog = VocabularyTextDialog("BeyondTrust\n# a note\n")
    qtbot.addWidget(dialog)
    assert dialog.text() == "BeyondTrust\n# a note\n"


def test_status_counts_terms_live(qtbot):
    dialog = VocabularyTextDialog("")
    qtbot.addWidget(dialog)
    assert dialog._status.text() == "0 terms"

    dialog._editor.setPlainText("BeyondTrust")
    assert dialog._status.text() == "1 term"

    dialog._editor.setPlainText("BeyondTrust\nKubernetes\n# comment\n")
    assert dialog._status.text() == "2 terms"


def test_status_flags_lines_that_cannot_match(qtbot):
    dialog = VocabularyTextDialog("BeyondTrust\n...\n")
    qtbot.addWidget(dialog)
    assert dialog._status.text().startswith("1 term · 1 line ignored")


class TestTheList:
    TEXT = "# names\nPriya\nc sharp => C#\n"

    def _dialog(self, qtbot, text=TEXT):
        dialog = VocabularyDialog(text)
        qtbot.addWidget(dialog)
        return dialog

    def _rows(self, dialog):
        widgets = [dialog._list.itemWidget(dialog._list.item(i)) for i in range(dialog._list.count())]
        return [[label.text() for label in w.findChildren(QLabel)] for w in widgets]

    def test_shows_words_not_the_file_format(self, qtbot):
        dialog = self._dialog(qtbot)
        assert self._rows(dialog) == [["Priya"], ["C#", "when it hears “c sharp”"]]
        assert dialog._status.text() == "2 words"

    def test_return_adds_a_word_and_keeps_the_comments(self, qtbot):
        dialog = self._dialog(qtbot)
        dialog.show()
        qtbot.keyClicks(dialog._field, "Claude")
        qtbot.keyClick(dialog._field, Qt.Key.Key_Return)
        assert dialog._text == self.TEXT + "Claude\n"
        assert dialog._field.text() == ""
        assert dialog.isVisible()

    def test_a_word_too_short_to_match_is_kept_in_the_field(self, qtbot):
        dialog = self._dialog(qtbot)
        dialog._field.setText("C#")
        dialog._add()
        assert dialog._text == self.TEXT
        assert dialog._field.text() == "C#"

    def test_the_cross_removes_only_that_word(self, qtbot):
        dialog = self._dialog(qtbot)
        dialog._list.itemWidget(dialog._list.item(0)).findChild(QToolButton).click()
        assert dialog._text == "# names\nc sharp => C#\n"
        assert self._rows(dialog) == [["C#", "when it hears “c sharp”"]]

    def test_edit_as_text_comes_back_into_the_list(self, qtbot):
        dialog = self._dialog(qtbot)
        with patch.object(VocabularyTextDialog, "edit", return_value="Kubernetes\n"):
            dialog._edit_as_text()
        assert self._rows(dialog) == [["Kubernetes"]]

    def test_closing_without_a_change_saves_nothing(self, qtbot):
        with patch.object(VocabularyDialog, "exec"):
            assert VocabularyDialog.edit(self.TEXT) is None
        with patch.object(VocabularyDialog, "exec", lambda self: self._remove("Priya", "Priya")):
            assert VocabularyDialog.edit(self.TEXT) == "# names\nc sharp => C#\n"
