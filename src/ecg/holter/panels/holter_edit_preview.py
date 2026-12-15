"""EDIT PREVIEW tab -- the tab left of PREVIEW (2026-12-15, the user:
"preview button k left me Edit preview ka button dena, new file bna k,
usme kya dena h vo btata hu").

What it holds is still to come from the user; until then the tab shows only
its name and a line saying so. The panel knows the open recording
(set_session_dir), as the PREVIEW tab's HolterInsightPanel does.
"""
from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QLabel, QVBoxLayout, QWidget

from ..theme import COL_BLACK, COL_TEXT, COL_GREEN_MID


class HolterEditPreviewPanel(QWidget):
    """The EDIT PREVIEW tab's page (see the module note)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._session_dir = ''
        self.setStyleSheet(f"background:{COL_BLACK};")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(8)
        title = QLabel("EDIT PREVIEW")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet(f"color:{COL_GREEN_MID}; font-size:16px; font-weight:bold; background:transparent;")
        note = QLabel("This page is not set up yet.")
        note.setAlignment(Qt.AlignCenter)
        note.setStyleSheet(f"color:{COL_TEXT}; font-size:12px; background:transparent;")
        layout.addStretch(1)
        layout.addWidget(title)
        layout.addWidget(note)
        layout.addStretch(1)

    def set_session_dir(self, session_dir: str) -> None:
        """The open recording's folder."""
        self._session_dir = session_dir or ''
