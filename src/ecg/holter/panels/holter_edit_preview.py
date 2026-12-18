"""EDIT PREVIEW tab -- the tab left of PREVIEW (2026-12-15, the user:
"preview button k left me Edit preview ka button dena, new file bna k,
usme kya dena h vo btata hu"; then, with a standard Holter's Print Options
panel: "ab edit preview me ese hi similar options chaiye mujhe, mere report
options k according ... taaki user konsa page generate krna h vo choose kr
sake, ya direct export an all").

Left: "Number of pages to print", the Print Options -- a tick box for each
section of the report (report_generator.REPORT_SECTIONS, in report order,
with its number of pages) and one on the header for all of them -- and
Export JPG / Export PDF / Print All for the whole report, Export Cur JPG /
Export Cur PDF / Print Cur Page for the current page; under them the
doctor's Conclusion (2026-12-16), printed at the foot of the report's first
page, the COMPREHENSIVE ECG SUMMARY page -- blank until typed here, kept
with the recording (report_generator.save_report_conclusion,
report_conclusion.json) by Save Conclusion or when the box loses the focus /
the tab is left / another recording is opened. Right: the report's pages;
the current page is the one clicked, or the one at the middle of the view
after scrolling.

In Print Options only a section's box ticks / unticks it; a click on its
name shows that section's first page on the right and makes it the current
page (2026-12-17, the user: "boxes par click krega select desleect krne k
liye toh vo select dselect ho, gar koi text name par ckick krega list me
toh vahi page par edit preview me report me land kro"). A name clicked
while the report is being built again lands once the new pages are shown.

The ticks are kept with the recording (report_generator.save_report_sections,
report_sections.json) and both the PREVIEW and Generate Report / PRINT build
only the ticked sections. The pages shown here are the PREVIEW tab's PDF
(HolterInsightPanel): preview_needed asks the owner for it -- built again
after a tick changes (force) -- and set_pdf / preview_building /
preview_failed bring it here. A section's pages: the PDF's section bookmarks;
an unticked section shows the count it had when it was last built.
"""
from __future__ import annotations

import os
import shutil

from PyQt5.QtCore import QEvent, QRect, QStandardPaths, QTimer, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPalette, QPixmap
from PyQt5.QtWidgets import (QApplication, QCheckBox, QDialog, QFileDialog, QFrame, QGridLayout,
                             QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea,
                             QStyle, QStyleOptionButton, QVBoxLayout, QWidget)

from ..theme import COL_BLACK
from ..holter_helpers import (UI_ACCENT, UI_BORDER, UI_MUTED, UI_PANEL, UI_PANEL_ALT, UI_SUCCESS, UI_TEXT,
                              UI_WARNING, _card_style, _card_title_style, _style_btn)
from .holter_preview import _PdfRenderThread


def _pymupdf():
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf
    return pymupdf


def _section_pages(doc, sections) -> tuple:
    """(the section key of each page, {key: number of pages}) of a report
    PDF, from its section bookmarks (report_generator._report_sections_story;
    `sections` its REPORT_SECTIONS). A page before the first bookmark: ''."""
    by_name = {name: key for key, name, _ in sections}
    marks = sorted((page, by_name[title]) for level, title, page in doc.get_toc()
                   if level == 1 and title in by_name)
    n = doc.page_count
    keys = [''] * n
    counts = {}
    for j, (page, key) in enumerate(marks):
        end = marks[j + 1][0] - 1 if j + 1 < len(marks) else n
        for i in range(page - 1, end):
            keys[i] = key
        counts[key] = counts.get(key, 0) + max(0, end - (page - 1))
    return keys, counts


def _pages_text(n: int) -> str:
    return f"{n} page{'s' if n != 1 else ''}"


# The app's tick box (as the HRV tab's): accent fill when ticked; the header's
# box half filled when only some sections are ticked
_CHECK_STYLE = (
    f"QCheckBox{{color:{UI_TEXT};font-size:12px;spacing:8px;background:transparent;border:none;}}"
    f"QCheckBox::indicator{{width:14px;height:14px;border:1px solid {UI_MUTED};border-radius:3px;"
    f"background:{UI_PANEL_ALT};}}"
    f"QCheckBox::indicator:checked{{background:{UI_ACCENT};border-color:#6EB4FF;}}"
    f"QCheckBox::indicator:indeterminate{{border-color:#6EB4FF;background:qlineargradient("
    f"x1:0,y1:0,x2:1,y2:1,stop:0 {UI_ACCENT},stop:0.5 {UI_ACCENT},stop:0.51 {UI_PANEL_ALT},"
    f"stop:1 {UI_PANEL_ALT});}}")
# the header's box, on the accent band: white fill when ticked (the accent
# fill did not show on it)
_ALL_CHECK_STYLE = (
    "QCheckBox{background:transparent;border:none;}"
    "QCheckBox::indicator{width:14px;height:14px;border:1px solid #FFFFFF;border-radius:3px;"
    "background:transparent;}"
    "QCheckBox::indicator:checked{background:#FFFFFF;}"
    "QCheckBox::indicator:indeterminate{background:qlineargradient(x1:0,y1:0,x2:1,y2:1,"
    "stop:0 #FFFFFF,stop:0.5 #FFFFFF,stop:0.51 transparent,stop:1 transparent);}")
_PAGE_STYLE = "background:#FFFFFF;color:#8A94A6;border:1px solid #0E1520;"
_CURRENT_PAGE_STYLE = f"background:#FFFFFF;color:#8A94A6;border:3px solid {UI_ACCENT};"


class _PageLabel(QLabel):
    """One page of the report; a click makes it the current page."""

    def __init__(self, index: int, on_click):
        super().__init__()
        self._index = index
        self._on_click = on_click
        self.setAlignment(Qt.AlignCenter)
        self.setCursor(Qt.PointingHandCursor)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._on_click(self._index)
        super().mousePressEvent(event)


class _SectionCheckBox(QCheckBox):
    """One Print Options row: a click on the box ticks / unticks it, a left
    click on the name emits name_clicked (the panel shows the section's
    first page) and leaves the tick as it is. The keyboard's Space still
    ticks / unticks."""

    name_clicked = pyqtSignal()
    _BOX_MARGIN = 4                     # px around the 14 px box that still tick it

    def _box_rect(self) -> QRect:
        opt = QStyleOptionButton()
        self.initStyleOption(opt)
        r = self.style().subElementRect(QStyle.SE_CheckBoxIndicator, opt, self)
        m = self._BOX_MARGIN
        return r.adjusted(-m, -m, m, m)

    def hitButton(self, pos) -> bool:
        return self._box_rect().contains(pos)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and not self.hitButton(event.pos()):
            event.accept()
            self.name_clicked.emit()
            return
        super().mousePressEvent(event)


class HolterEditPreviewPanel(QWidget):
    """The EDIT PREVIEW tab's page (see the module note)."""

    preview_needed = pyqtSignal(bool)   # owner: PREVIEW's refresh(force), then set_pdf / preview_building

    _DESK_BG = "#1B2433"
    _FIT_MAX = 1.5
    _JPG_DPI = 200
    _PRINT_DPI = 300
    _export_dir = ''                    # the folder last exported to, this run of the app

    def __init__(self, parent=None):
        super().__init__(parent)
        from ..report_generator import REPORT_SECTIONS
        self._sections = REPORT_SECTIONS
        self._session_dir = ''
        self._pdf_path = ''
        self._pdf_stamp = None
        self._building = False          # the shown PDF is not the ticks' (a build is coming)
        self._failed = ''
        self._page_sizes = []           # (w, h) in PDF points
        self._page_keys = []            # section key of each page
        self._in_pdf = {}               # {key: pages} of the shown PDF
        self._pages_of = {}             # {key: pages} last seen, kept for unticked sections
        self._current = 0
        self._labels = []
        self._zoom = 1.0
        self._token = 0
        self._threads = []
        self._needs_render = False
        self._goto_key = ''             # a section whose name was clicked while the report was being built
        self.setStyleSheet(f"background:{COL_BLACK};")

        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        # -- left: the options ---------------------------------------------
        side = QFrame()
        side.setObjectName("epSide")
        side.setStyleSheet(_card_style("QFrame#epSide"))
        side.setFixedWidth(340)
        # its contents scroll when the window is too low for them -- with
        # the Conclusion box (2026-12-16) they need ~760 px, 620 before --
        # so this column does not set how low the window can be; with room
        # it looks as before (no scroll bar, transparent on the card)
        side_l = QVBoxLayout(side)
        side_l.setContentsMargins(0, 0, 0, 0)
        side_scroll = QScrollArea()
        side_scroll.setObjectName("epSideScroll")
        side_scroll.setWidgetResizable(True)
        side_scroll.setFrameShape(QFrame.NoFrame)
        side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        side_scroll.viewport().setObjectName("epSideView")
        side_inner = QWidget()
        side_inner.setObjectName("epSideInner")
        side_scroll.setStyleSheet("QScrollArea#epSideScroll, QWidget#epSideView, QWidget#epSideInner"
                                  "{background:transparent;border:none;}")
        sv = QVBoxLayout(side_inner)
        sv.setContentsMargins(14, 14, 14, 14)
        sv.setSpacing(10)
        title = QLabel("Report Pages")
        title.setStyleSheet(_card_title_style())
        sv.addWidget(title)
        self._count = QLabel("")
        self._count.setStyleSheet(f"color:{UI_TEXT};font-size:13px;font-weight:700;background:transparent;"
                                  f"border:none;padding:2px 2px;")
        sv.addWidget(self._count)

        box = QFrame()
        box.setObjectName("epOptions")
        box.setStyleSheet(f"QFrame#epOptions{{background:{UI_PANEL_ALT};border:1px solid {UI_BORDER};"
                          f"border-radius:6px;}}")
        bv = QVBoxLayout(box)
        bv.setContentsMargins(0, 0, 0, 6)
        bv.setSpacing(0)
        head = QFrame()
        head.setObjectName("epHead")
        head.setStyleSheet(f"QFrame#epHead{{background:{UI_ACCENT};border:none;border-top-left-radius:6px;"
                           f"border-top-right-radius:6px;}}")
        hh = QHBoxLayout(head)
        hh.setContentsMargins(10, 6, 10, 6)
        head_label = QLabel("Print Options")
        head_label.setStyleSheet("color:#FFFFFF;font-size:12px;font-weight:700;background:transparent;border:none;")
        hh.addWidget(head_label)
        hh.addStretch(1)
        self._all = QCheckBox()
        self._all.setTristate(True)
        self._all.setToolTip("Tick or untick every page")
        self._all.setStyleSheet(_ALL_CHECK_STYLE)
        self._all.clicked.connect(self._on_all_clicked)
        hh.addWidget(self._all)
        bv.addWidget(head)
        self._boxes = {}
        self._count_labels = {}
        for key, name, what in self._sections:
            row = QHBoxLayout()
            row.setContentsMargins(10, 5, 10, 5)
            # the box ticks / unticks, the name shows the section's first page
            cb = _SectionCheckBox(name)
            cb.setToolTip(f"{what}\nBox: tick / untick. Name: go to its first page.")
            cb.setStyleSheet(_CHECK_STYLE)
            cb.setCursor(Qt.PointingHandCursor)
            cb.setChecked(True)
            cb.toggled.connect(self._on_tick)
            cb.name_clicked.connect(lambda k=key: self._go_to_section(k))
            n = QLabel("")
            n.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            n.setStyleSheet(f"color:{UI_MUTED};font-size:11px;background:transparent;border:none;")
            row.addWidget(cb, 1)
            row.addWidget(n)
            bv.addLayout(row)
            self._boxes[key] = cb
            self._count_labels[key] = n
        sv.addWidget(box)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)

        def _btn(text, tip, slot, r, c):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.setCursor(Qt.PointingHandCursor)
            b.setStyleSheet(_style_btn())
            b.setMinimumHeight(30)
            b.clicked.connect(slot)
            grid.addWidget(b, r, c)
            return b

        self._actions = [
            _btn("Export JPG", "Save every page of the report as a JPG image, in a folder you choose",
                 lambda: self._export_jpg(False), 0, 0),
            _btn("Export Cur JPG", "Save the current page as a JPG image",
                 lambda: self._export_jpg(True), 0, 1),
            _btn("Export PDF", "Save the report (the ticked pages) as a PDF file",
                 lambda: self._export_pdf(False), 1, 0),
            _btn("Export Cur PDF", "Save the current page as a PDF file",
                 lambda: self._export_pdf(True), 1, 1),
            _btn("Print All", "Print every page of the report",
                 lambda: self._print(False), 2, 0),
            _btn("Print Cur Page", "Print the current page",
                 lambda: self._print(True), 2, 1),
        ]
        sv.addLayout(grid)
        self._status = QLabel("")
        self._status.setWordWrap(True)
        self._status.setStyleSheet(f"color:{UI_MUTED};font-size:11px;background:transparent;border:none;")
        sv.addWidget(self._status)

        # The doctor's Conclusion (2026-12-16), printed in the Conclusion box
        # at the foot of the report's first page, the COMPREHENSIVE ECG
        # SUMMARY page (the user: "niche conclusion aaye jo doctor likh sake
        # ... auto maticaaly vo khaali hoga, lekin doctor edit preview me
        # jaakar vaha conclusion type kr skta hai"): blank until typed here.
        # Kept with the recording (report_generator.save_report_conclusion,
        # report_conclusion.json) by Save Conclusion, and -- not to lose it
        # -- when the box loses the focus, the tab is left or another
        # recording is opened; the report is built again with it then.
        concl = QFrame()
        concl.setObjectName("epConclusion")
        concl.setStyleSheet(f"QFrame#epConclusion{{background:{UI_PANEL_ALT};border:1px solid {UI_BORDER};"
                            f"border-radius:6px;}}")
        cv = QVBoxLayout(concl)
        cv.setContentsMargins(8, 6, 8, 8)
        cv.setSpacing(4)
        ch = QHBoxLayout()
        cap = QLabel("Conclusion")
        cap.setToolTip("Printed at the foot of the Comprehensive ECG Summary page; blank there when empty")
        cap.setStyleSheet(f"color:{UI_MUTED};font-size:11px;font-weight:bold;background:transparent;border:none;")
        ch.addWidget(cap)
        ch.addStretch(1)
        self._conclusion_state = QLabel("")
        ch.addWidget(self._conclusion_state)
        cv.addLayout(ch)
        self._conclusion = QPlainTextEdit()
        self._conclusion.setPlaceholderText("Type the conclusion for the Comprehensive ECG Summary page")
        self._conclusion.setStyleSheet(f"QPlainTextEdit{{background:{UI_PANEL};color:{UI_TEXT};"
                                       f"border:1px solid {UI_BORDER};border-radius:6px;font-size:12px;"
                                       f"padding:4px;}}"
                                       f"QPlainTextEdit:focus{{border:1px solid {UI_ACCENT};}}")
        pal = self._conclusion.palette()
        pal.setColor(QPalette.PlaceholderText, QColor(UI_MUTED))
        self._conclusion.setPalette(pal)
        self._conclusion.setMinimumHeight(60)
        self._conclusion.textChanged.connect(self._show_conclusion_state)
        self._conclusion.installEventFilter(self)      # the focus leaving it keeps it
        cv.addWidget(self._conclusion, 1)
        self._conclusion_btn = QPushButton("Save Conclusion")
        self._conclusion_btn.setToolTip("Keep the conclusion with the recording and show it on the report's "
                                        "Comprehensive ECG Summary page")
        self._conclusion_btn.setCursor(Qt.PointingHandCursor)
        self._conclusion_btn.setStyleSheet(_style_btn())
        self._conclusion_btn.setMinimumHeight(30)
        self._conclusion_btn.clicked.connect(lambda: self._keep_conclusion())
        cv.addWidget(self._conclusion_btn)
        self._conclusion_saved = ''      # the text kept with the recording (or loaded from it)
        sv.addWidget(concl, 1)
        side_scroll.setWidget(side_inner)
        side_l.addWidget(side_scroll)
        root.addWidget(side)

        # -- right: the pages ----------------------------------------------
        view = QFrame()
        view.setObjectName("epView")
        view.setStyleSheet(_card_style("QFrame#epView"))
        vv = QVBoxLayout(view)
        vv.setContentsMargins(10, 10, 10, 10)
        vv.setSpacing(8)
        self._where = QLabel("")
        self._where.setStyleSheet(f"color:{UI_TEXT};font-size:13px;font-weight:bold;background:transparent;"
                                  f"padding:4px 8px;border:none;border-left:3px solid {UI_ACCENT};")
        vv.addWidget(self._where)
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.NoFrame)
        self._scroll.setStyleSheet(f"QScrollArea{{background:{self._DESK_BG};border:1px solid {UI_BORDER};"
                                   f"border-radius:8px;}}")
        self._desk = QWidget()
        self._desk.setStyleSheet(f"background:{self._DESK_BG};")
        self._pages_layout = QVBoxLayout(self._desk)
        self._pages_layout.setContentsMargins(24, 24, 24, 24)
        self._pages_layout.setSpacing(6)
        self._pages_layout.setAlignment(Qt.AlignHCenter | Qt.AlignTop)
        self._scroll.setWidget(self._desk)
        self._scroll.verticalScrollBar().valueChanged.connect(self._on_scrolled)
        vv.addWidget(self._scroll, 1)
        root.addWidget(view, 1)

        # a tick is kept (and the report built again) once the clicking stops
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(400)
        self._save_timer.timeout.connect(self._save_ticks)
        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(200)
        self._resize_timer.timeout.connect(self._on_resized)

        self._sync_all_box()
        self._load_conclusion()
        self._show_message("Open a recording to choose its report pages.")
        self._update_state()

    # -- public API (holter_ui) ----------------------------------------------
    def set_session_dir(self, session_dir: str) -> None:
        """The open recording's folder: its ticks and Conclusion are read;
        its pages come from the PREVIEW tab (preview_needed). Cheap when
        unchanged."""
        session_dir = session_dir or ''
        if session_dir == self._session_dir:
            return
        if self._save_timer.isActive():
            # ticks still waiting to be kept: the recording they were for
            self._save_timer.stop()
            from ..report_generator import save_report_sections
            try:
                save_report_sections(self._session_dir, self._ticked())
            except OSError as e:
                print(f"[EditPreview] Could not keep the page choice: {e}")
        # a Conclusion typed and not kept yet: the recording it was for
        self._keep_conclusion(rebuild=False)
        self._session_dir = session_dir
        self._pdf_path = ''
        self._pdf_stamp = None
        self._page_sizes = []
        self._page_keys = []
        self._in_pdf = {}
        self._pages_of = {}
        self._current = 0
        self._goto_key = ''
        self._failed = ''
        self._building = bool(session_dir)
        self._load_ticks()
        self._load_conclusion()
        self._show_message("Preparing the report…" if session_dir
                           else "Open a recording to choose its report pages.")
        self._update_state()
        if session_dir and self.isVisible():
            self.preview_needed.emit(False)

    def preview_building(self) -> None:
        """The PREVIEW tab started building the report."""
        self._building = True
        self._failed = ''
        self._update_state()

    def preview_failed(self, message: str) -> None:
        """The PREVIEW tab's build failed (no section ticked, ...)."""
        self._building = False
        self._failed = message or 'unknown error'
        self._goto_key = ''
        self._pdf_path = ''
        self._pdf_stamp = None
        self._page_sizes = []
        self._page_keys = []
        self._in_pdf = {}
        self._show_message("No page is ticked: tick the pages to print on the left." if not self._ticked()
                           else f"Could not build the report:\n{self._failed}")
        self._update_state()

    def set_pdf(self, path: str) -> None:
        """The PREVIEW tab shows `path` (its latest build, or the report
        Generate Report / PRINT just saved): show its pages here. A PDF of
        another recording (a build that ended after the recording changed)
        is not taken."""
        if not path or not os.path.isfile(path) or not self._session_dir:
            return
        stem = os.path.basename(os.path.normpath(self._session_dir))
        in_folder = os.path.normcase(os.path.dirname(os.path.abspath(path))) == \
            os.path.normcase(os.path.abspath(self._session_dir))
        if not in_folder and not os.path.basename(path).startswith(stem + '_'):
            return
        self._building = False
        self._failed = ''
        stamp = (os.path.getsize(path), os.path.getmtime(path))
        if path == self._pdf_path and stamp == self._pdf_stamp:
            self._update_state()
            if self._goto_key and self._labels:
                self._land(self._goto_key)
            return
        try:
            doc = _pymupdf().open(path)
            try:
                sizes = [(p.rect.width, p.rect.height) for p in doc]
                keys, counts = _section_pages(doc, self._sections)
            finally:
                doc.close()
        except Exception as e:
            self.preview_failed(f"the report could not be opened: {e}")
            return
        self._pdf_path = path
        self._pdf_stamp = stamp
        self._page_sizes = sizes
        self._page_keys = keys
        self._in_pdf = counts
        self._pages_of.update(counts)
        # ticked but not in it: nothing to show for this recording (no
        # strips, QT not measured, ...) -- 0 pages, for the estimate while
        # the next build runs
        for k in self._ticked():
            if k not in counts:
                self._pages_of[k] = 0
        self._current = min(self._current, max(0, len(sizes) - 1))
        self._update_state()
        self._needs_render = True
        if self.isVisible():
            self._render()

    # -- the ticks -------------------------------------------------------------
    def _ticked(self) -> set:
        return {k for k, cb in self._boxes.items() if cb.isChecked()}

    def _load_ticks(self):
        from ..report_generator import load_report_sections
        on = load_report_sections(self._session_dir) if self._session_dir else {k for k in self._boxes}
        for k, cb in self._boxes.items():
            cb.blockSignals(True)
            cb.setChecked(k in on)
            cb.blockSignals(False)
        self._sync_all_box()

    def _sync_all_box(self):
        n = len(self._ticked())
        state = Qt.Checked if n == len(self._boxes) else (Qt.Unchecked if n == 0 else Qt.PartiallyChecked)
        self._all.blockSignals(True)
        self._all.setCheckState(state)
        self._all.blockSignals(False)

    def _on_all_clicked(self, *_):
        """The header's box: every section ticked when one is not, else none."""
        on = len(self._ticked()) != len(self._boxes)
        for cb in self._boxes.values():
            cb.blockSignals(True)
            cb.setChecked(on)
            cb.blockSignals(False)
        self._on_tick()

    def _on_tick(self, *_):
        self._sync_all_box()
        if not self._session_dir:
            return
        self._building = True        # the PDF shown is not these ticks' any more
        self._failed = ''
        self._update_state()
        self._save_timer.start()

    def _save_ticks(self):
        from ..report_generator import save_report_sections
        try:
            save_report_sections(self._session_dir, self._ticked())
        except OSError as e:
            self._building = False
            self._update_state()
            self._set_status(f"Could not keep the choice with the recording: {e}", UI_WARNING)
            return
        self.preview_needed.emit(True)

    # -- the Conclusion --------------------------------------------------------
    def _load_conclusion(self):
        """The open recording's Conclusion into the box (empty without one);
        no typing without a recording."""
        from ..report_generator import load_report_conclusion
        text = load_report_conclusion(self._session_dir) if self._session_dir else ''
        self._conclusion.blockSignals(True)
        self._conclusion.setPlainText(text)
        self._conclusion.blockSignals(False)
        self._conclusion_saved = text.rstrip()
        self._conclusion.setEnabled(bool(self._session_dir))
        self._show_conclusion_state()

    def _show_conclusion_state(self, *_):
        """Beside "Conclusion": "Not saved" while the box's text is not the
        one kept with the recording (Save Conclusion only then), else
        "Saved", or "Empty: blank in the report"."""
        dirty = bool(self._session_dir) and self._conclusion.toPlainText().rstrip() != self._conclusion_saved
        if not self._session_dir:
            text, colour = "", UI_MUTED
        elif dirty:
            text, colour = "Not saved", UI_WARNING
        elif self._conclusion_saved:
            text, colour = "Saved", UI_SUCCESS
        else:
            text, colour = "Empty: blank in the report", UI_MUTED
        self._conclusion_state.setText(text)
        self._conclusion_state.setStyleSheet(f"color:{colour};font-size:11px;background:transparent;border:none;")
        self._conclusion_btn.setEnabled(dirty)

    def _keep_conclusion(self, rebuild: bool = True) -> bool:
        """Keep the box's text with the recording when it is not the kept
        one (save_report_conclusion; trailing spaces / blank lines dropped)
        and, with `rebuild`, build the report again with it. False when
        nothing was kept."""
        if not self._session_dir:
            return False
        text = self._conclusion.toPlainText().rstrip()
        if text == self._conclusion_saved:
            return False
        from ..report_generator import save_report_conclusion
        try:
            save_report_conclusion(self._session_dir, text)
        except OSError as e:
            print(f"[EditPreview] Could not keep the conclusion: {e}")
            self._set_status(f"Could not keep the conclusion with the recording: {e}", UI_WARNING)
            return False
        self._conclusion_saved = text
        self._show_conclusion_state()
        if rebuild:
            self._building = True        # the PDF shown has the Conclusion before this one
            self._failed = ''
            self._update_state()
            self.preview_needed.emit(True)
        return True

    def eventFilter(self, obj, event):
        # the Conclusion box losing the focus to another control: its text
        # kept and the report built again with it -- not for its own right
        # click menu or another window taking the focus
        if (obj is self._conclusion and event.type() == QEvent.FocusOut
                and event.reason() not in (Qt.PopupFocusReason, Qt.ActiveWindowFocusReason)):
            self._keep_conclusion()
        return super().eventFilter(obj, event)

    # -- what the panel says ---------------------------------------------------
    def _update_state(self):
        """The page counts, the current page line, the buttons and the status."""
        ticked = self._ticked()
        n = len(self._page_sizes)
        if self._building and self._session_dir:
            known = [self._pages_of.get(k) for k in ticked]
            guess = f"{sum(known)} " if ticked and all(v is not None for v in known) else ""
            self._count.setText(f"Number of pages to print: {guess}(updating…)")
        elif self._failed or not self._pdf_path:
            self._count.setText("Number of pages to print: 0" if self._session_dir else "Number of pages to print: --")
        else:
            self._count.setText(f"Number of pages to print: {n}")
        for key, lbl in self._count_labels.items():
            if key in ticked:
                if key in self._in_pdf and not self._building:
                    lbl.setText(_pages_text(self._in_pdf[key]))
                    lbl.setToolTip("")
                elif self._building and self._session_dir:
                    lbl.setText("…")
                    lbl.setToolTip("Updating")
                elif self._pdf_path:
                    lbl.setText("none")
                    lbl.setToolTip("This recording has nothing for this section, so the report has no page for it")
                else:
                    lbl.setText("")
                    lbl.setToolTip("")
            else:
                last = self._pages_of.get(key)
                lbl.setText(f"({_pages_text(last)})" if last else "")
                lbl.setToolTip("Not printed; when it was last in the report" if last else "Not printed")
        ready = bool(self._pdf_path) and not self._building and not self._failed and n > 0
        for b in self._actions:
            b.setEnabled(ready)
        if self._session_dir and not ticked:
            self._count.setText("Number of pages to print: 0")
            self._set_status("Tick at least one page to print.", UI_WARNING)
        elif self._building and self._session_dir:
            self._set_status("Updating the report with the ticked pages…")
        elif self._failed:
            self._set_status(self._failed, UI_WARNING)
        elif ready:
            self._set_status("The PREVIEW tab and Generate Report / PRINT give these pages too.")
        else:
            self._set_status("")
        self._update_where()

    def _update_where(self):
        n = len(self._page_sizes)
        if not self._pdf_path or not n:
            self._where.setText("Report pages")
            return
        names = {k: name for k, name, _ in self._sections}
        sec = names.get(self._page_keys[self._current] if self._current < len(self._page_keys) else '', '')
        self._where.setText(f"Current page: {self._current + 1} of {n}" + (f"   •   {sec}" if sec else "")
                            + "   (click a page to make it the current page)")

    def _set_status(self, text: str, colour: str = UI_MUTED):
        self._status.setStyleSheet(f"color:{colour};font-size:11px;background:transparent;border:none;")
        self._status.setText(text)

    # -- the pages -------------------------------------------------------------
    def _clear_pages(self):
        self._token += 1
        for t in self._threads:
            t.cancel()
        while self._pages_layout.count():
            item = self._pages_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self._labels = []

    def _show_message(self, text: str):
        self._clear_pages()
        msg = QLabel(text)
        msg.setAlignment(Qt.AlignCenter)
        msg.setWordWrap(True)
        msg.setStyleSheet(f"color:{UI_MUTED};font-size:13px;background:transparent;border:none;"
                          f"padding-top:80px;")
        self._pages_layout.addWidget(msg)

    def _fit_zoom(self) -> float:
        avail = self._scroll.viewport().width() - 48 - 20
        widest = max(w for w, _ in self._page_sizes)
        return max(0.3, min(self._FIT_MAX, avail / float(widest)))

    def _render(self):
        """Lay the pages out at the view's width and render them."""
        if not self._pdf_path or not self._page_sizes:
            return
        self._needs_render = False
        self._zoom = self._fit_zoom()
        self._clear_pages()
        token = self._token
        dpr = float(self.devicePixelRatioF()) if hasattr(self, 'devicePixelRatioF') else 1.0
        names = {k: name for k, name, _ in self._sections}
        n = len(self._page_sizes)
        for i, (w, h) in enumerate(self._page_sizes):
            page = _PageLabel(i, self._set_current)
            page.setFixedSize(int(round(w * self._zoom)), int(round(h * self._zoom)))
            page.setText("Loading page…")
            page.setStyleSheet(_CURRENT_PAGE_STYLE if i == self._current else _PAGE_STYLE)
            sec = names.get(self._page_keys[i] if i < len(self._page_keys) else '', '')
            cap = QLabel(f"Page {i + 1} of {n}" + (f"   •   {sec}" if sec else ""))
            cap.setAlignment(Qt.AlignCenter)
            cap.setStyleSheet(f"color:{UI_MUTED};font-size:11px;background:transparent;border:none;"
                              f"padding:6px 0 18px 0;")
            self._pages_layout.addWidget(page, 0, Qt.AlignHCenter)
            self._pages_layout.addWidget(cap, 0, Qt.AlignHCenter)
            self._labels.append(page)
        th = _PdfRenderThread(token, self._pdf_path, self._zoom * dpr, self)
        th.page_ready.connect(lambda tok, i, img, d=dpr: self._on_page(tok, i, img, d))
        th.failed.connect(lambda tok, err: tok == self._token and self._show_message(
            f"Could not show the report:\n{err}"))
        th.finished.connect(lambda t=th: self._threads.remove(t) if t in self._threads else None)
        self._threads.append(th)
        th.start()
        if self._goto_key:
            self._land(self._goto_key)

    def _on_page(self, token, index, img, dpr):
        if token != self._token or index >= len(self._labels):
            return
        pm = QPixmap.fromImage(img)
        pm.setDevicePixelRatio(dpr)
        lbl = self._labels[index]
        lbl.setText("")
        lbl.setPixmap(pm)

    def _go_to_section(self, key: str):
        """A section's name clicked in Print Options: its first page shown
        (_land). Unticked: not in the report, a line says so. While the
        report is being built again: kept, it lands once the new pages are
        laid out (_render / set_pdf)."""
        if not self._session_dir:
            return
        name = {k: n for k, n, _ in self._sections}.get(key, key)
        if key not in self._ticked():
            self._goto_key = ''
            self._set_status(f"{name} is not ticked, so the report has no page for it: tick its box to add it.",
                             UI_WARNING)
            return
        if self._building:
            self._goto_key = key
            self._set_status(f"{name}: shown once the report is updated…")
            return
        if not self._labels:
            self._goto_key = ''
            self._set_status("The report is not shown yet.", UI_WARNING)
            return
        self._land(key)

    _LAND_WAIT_MS = 25
    _LAND_TRIES = 40                    # ~1 s for new pages to be laid out

    def _land(self, key: str, tries: int = 0) -> bool:
        """Scroll the view so the section's first page is at its top (the
        last pages: as far as the view goes) and make it the current page.
        Right after _render the new pages are shown and placed over the
        next turns of the event loop (their place 0, the scroll range that
        of the old view): it looks again every _LAND_WAIT_MS until they are,
        the section kept in _goto_key meanwhile (another name clicked or
        another recording / a failed build drops it). False, with a line
        saying why, when the report has no page for it."""
        name = {k: n for k, n, _ in self._sections}.get(key, key)
        idx = next((i for i, k in enumerate(self._page_keys) if k == key), None)
        if idx is None or idx >= len(self._labels):
            self._goto_key = ''
            if key not in self._ticked():
                self._set_status(f"{name} is not ticked, so the report has no page for it: tick its box to add it.",
                                 UI_WARNING)
            else:
                self._set_status(f"The report has no page for {name}: this recording has nothing for it.",
                                 UI_WARNING)
            return False
        lbl = self._labels[idx]
        bar = self._scroll.verticalScrollBar()
        target = max(0, lbl.y() - 12)
        laid_out = (lbl.isVisible() and (idx == 0 or lbl.y() > 0)
                    and self._desk.height() >= lbl.geometry().bottom()
                    and bar.maximum() >= min(target, self._desk.height() - self._scroll.viewport().height()))
        if not laid_out and tries < self._LAND_TRIES:
            self._goto_key = key
            QTimer.singleShot(self._LAND_WAIT_MS,
                              lambda: self._goto_key == key and self._land(key, tries + 1))
            return True
        self._goto_key = ''
        bar.setValue(target)
        self._set_current(idx)          # after the scroll's own pick of the page at the middle
        return True

    def _set_current(self, index: int):
        if index == self._current or not (0 <= index < len(self._page_sizes)):
            return
        old, self._current = self._current, index
        for i in (old, index):
            if i < len(self._labels):
                self._labels[i].setStyleSheet(_CURRENT_PAGE_STYLE if i == index else _PAGE_STYLE)
        self._update_where()

    def _on_scrolled(self, value: int):
        """The page at the middle of the view becomes the current page."""
        if not self._labels:
            return
        mid = value + self._scroll.viewport().height() / 2.0
        idx = 0
        for i, lbl in enumerate(self._labels):
            if lbl.geometry().top() <= mid:
                idx = i
        self._set_current(idx)

    def _on_resized(self):
        if self._pdf_path and self._page_sizes and self.isVisible():
            if abs(self._fit_zoom() - self._zoom) > 0.01:
                self._render()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._resize_timer.start()

    def showEvent(self, event):
        super().showEvent(event)
        if self._session_dir:
            QTimer.singleShot(0, lambda: self.preview_needed.emit(False))
        if self._needs_render:
            QTimer.singleShot(0, self._render)

    def hideEvent(self, event):
        # the tab left, the window minimised or closed: a Conclusion typed and
        # not kept yet is kept -- no build here (the app may be closing); the
        # PREVIEW tab and this one build the report with it when shown (the
        # recording's files changed)
        self._keep_conclusion(rebuild=False)
        super().hideEvent(event)

    # -- export / print --------------------------------------------------------
    def _stem(self) -> str:
        return os.path.basename(os.path.normpath(self._session_dir)) or 'recording'

    def _start_dir(self) -> str:
        """The folder exported to last (this run of the app), else Documents."""
        d = HolterEditPreviewPanel._export_dir
        if d and os.path.isdir(d):
            return d
        docs = QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation)
        return docs if docs and os.path.isdir(docs) else os.path.expanduser('~')

    def _ready(self) -> bool:
        return (bool(self._pdf_path) and os.path.isfile(self._pdf_path) and not self._building
                and not self._failed and bool(self._page_sizes))

    def _ask_save(self, title: str, name: str, filt: str, ext: tuple) -> str:
        path, _ = QFileDialog.getSaveFileName(self, title, os.path.join(self._start_dir(), name), filt)
        if not path:
            return ''
        if not path.lower().endswith(ext):
            path += ext[0]
        HolterEditPreviewPanel._export_dir = os.path.dirname(path)
        return path

    def _message(self, title: str, text: str, icon=QMessageBox.Warning, buttons=QMessageBox.Ok,
                 default=QMessageBox.NoButton) -> int:
        from .holter_hrv import themed_message_box
        return themed_message_box(self, icon, title, text, buttons, default)

    def _export_pdf(self, current_only: bool):
        if not self._ready():
            return
        i = self._current
        if current_only:
            path = self._ask_save("Export Current Page as PDF", f"{self._stem()}_report_page_{i + 1}.pdf",
                                  "PDF files (*.pdf)", ('.pdf',))
        else:
            path = self._ask_save("Export Report as PDF", f"{self._stem()}_report.pdf",
                                  "PDF files (*.pdf)", ('.pdf',))
        if not path:
            return
        try:
            if current_only:
                pm = _pymupdf()
                src = pm.open(self._pdf_path)
                out = pm.open()
                try:
                    out.insert_pdf(src, from_page=i, to_page=i)
                    out.save(path)
                finally:
                    out.close()
                    src.close()
            elif os.path.normcase(os.path.abspath(path)) != os.path.normcase(os.path.abspath(self._pdf_path)):
                shutil.copyfile(self._pdf_path, path)
        except Exception as e:
            self._message("Export PDF", f"Could not save the PDF:\n{e}")
            return
        pages = 1 if current_only else len(self._page_sizes)
        self._set_status(f"Saved {_pages_text(pages)}: {path}", UI_SUCCESS)

    def _export_jpg(self, current_only: bool):
        if not self._ready():
            return
        if current_only:
            i = self._current
            path = self._ask_save("Export Current Page as JPG", f"{self._stem()}_report_page_{i + 1}.jpg",
                                  "JPG images (*.jpg *.jpeg)", ('.jpg', '.jpeg'))
            if not path:
                return
            targets = [(i, path)]
            where = path
        else:
            folder = QFileDialog.getExistingDirectory(self, "Export Report as JPG: choose a folder",
                                                      self._start_dir())
            if not folder:
                return
            HolterEditPreviewPanel._export_dir = folder
            n = len(self._page_sizes)
            width = len(str(n))
            targets = [(i, os.path.join(folder, f"{self._stem()}_report_page_{i + 1:0{width}d}.jpg"))
                       for i in range(n)]
            there = [p for _, p in targets if os.path.exists(p)]
            if there and self._message(
                    "Export JPG", f"{len(there)} of these pages are already in that folder "
                    f"({os.path.basename(there[0])}{', ...' if len(there) > 1 else ''}).\nReplace them?",
                    QMessageBox.Question, QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
            where = folder
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            doc = _pymupdf().open(self._pdf_path)
            try:
                for i, p in targets:
                    doc[i].get_pixmap(dpi=self._JPG_DPI, alpha=False).save(p, output='jpeg', jpg_quality=92)
            finally:
                doc.close()
        except Exception as e:
            QApplication.restoreOverrideCursor()
            self._message("Export JPG", f"Could not save the JPG:\n{e}")
            return
        QApplication.restoreOverrideCursor()
        self._set_status(f"Saved {_pages_text(len(targets))} as JPG ({self._JPG_DPI} dpi): {where}", UI_SUCCESS)

    def _print(self, current_only: bool):
        if not self._ready():
            return
        from PyQt5.QtPrintSupport import QAbstractPrintDialog, QPrintDialog, QPrinter
        pages = [self._current] if current_only else list(range(len(self._page_sizes)))
        printer = QPrinter(QPrinter.HighResolution)
        printer.setDocName(f"{self._stem()} report")
        printer.setPageSize(QPrinter.A4)
        dlg = QPrintDialog(printer, self)
        dlg.setWindowTitle("Print Current Page" if current_only else "Print Report")
        if not current_only and len(pages) > 1:
            dlg.setMinMax(1, len(pages))
            dlg.setOption(QAbstractPrintDialog.PrintPageRange, True)
        else:
            dlg.setOption(QAbstractPrintDialog.PrintPageRange, False)
        if dlg.exec_() != QDialog.Accepted:
            return
        if not current_only and printer.printRange() == QPrinter.PageRange:
            lo, hi = printer.fromPage(), printer.toPage()
            if 1 <= lo <= hi:
                pages = pages[lo - 1:hi]
        try:
            done = self._paint_pages(printer, pages)
        except Exception as e:
            self._message("Print", f"Could not print:\n{e}")
            return
        self._set_status(f"Sent {_pages_text(done)} to {printer.printerName() or 'the printer'}.", UI_SUCCESS)

    def _paint_pages(self, printer, pages: list) -> int:
        """Draw `pages` (indexes) of the shown PDF on `printer`, one a sheet,
        each fitted to the sheet's printable area and centred, rendered at
        the printer's resolution (up to _PRINT_DPI). Each sheet turned as its
        page: a landscape page (a horizontal ECG strip,
        report_strips.strip_flowables) on a landscape sheet (2026-12-18, E82;
        was fitted, small, on an upright one). Returns the pages drawn."""
        from PyQt5.QtGui import QPageLayout

        def turn(i: int):
            # before the painter starts / before each new page (Qt applies
            # a page layout from the next page on)
            w, h = self._page_sizes[i]
            printer.setPageOrientation(QPageLayout.Landscape if w > h else QPageLayout.Portrait)

        dpi = max(72, min(int(printer.resolution()), self._PRINT_DPI))
        painter = QPainter()
        if pages:
            turn(pages[0])
        if not painter.begin(printer):
            raise RuntimeError("the printer could not be started")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        doc = None
        try:
            doc = _pymupdf().open(self._pdf_path)
            for n, i in enumerate(pages):
                if n:
                    turn(i)
                    if not printer.newPage():
                        raise RuntimeError("the printer did not take the next page")
                area = printer.pageRect()   # device pixels; the painter's 0, 0 is its top left
                pix = doc[i].get_pixmap(dpi=dpi, alpha=False)
                img = QImage(pix.samples, pix.width, pix.height, pix.stride, QImage.Format_RGB888)
                size = img.size().scaled(area.width(), area.height(), Qt.KeepAspectRatio)
                x = (area.width() - size.width()) // 2
                y = (area.height() - size.height()) // 2
                painter.drawImage(QRect(x, y, size.width(), size.height()), img)
        finally:
            painter.end()
            if doc is not None:
                doc.close()
            QApplication.restoreOverrideCursor()
        return len(pages)
