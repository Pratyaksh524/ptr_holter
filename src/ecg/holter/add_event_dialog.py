"""
ecg/holter/add_event_dialog.py
===============================
Add Event Dialog for Holter ECG Analysis

Allows users to add custom events with:
- Strip start time selection
- Print length (seconds): whole printed rows of the Print orientation --
  Vertical 7, 14, ... 70 s, Horizontal 10, 20, ... 100 s; turning the
  orientation keeps the number of rows (7 <-> 10, 70 <-> 100)
  (report_strips.ROW_SEC / print_lengths; 2026-12-18, E82; was 3, 5, 7,
  10, 15, 30 s)
- Strip label (event type): EVENT_LABELS (53 names, no "Custom" / "ECG" /
  "User Event" since 2026-12-28), an open list of LABEL_VISIBLE_ROWS rows
  with a vertical scroll bar; printed as the strip's label on its report
  page. A new strip starts at DEFAULT_LABEL "PVC", the first name in the
  list (2026-12-28; was "Ventricular fusion", still in the list)
- Strip note
- Print orientation: Vertical = upright A4 pages, rows of 7 s; Horizontal
  = landscape A4 pages, rows of 10 s -- the strip's report page, "Export
  as pdf" and "Instant print" (report_strips.strip_flowables; 2026-12-18,
  E82; was saved only)
- Preview channel: the lead of the 1-minute context line under the strip on
  its report page ("Auto": the first print channel lead;
  report_strips.strip_flowables)
- Strip Display Type (Default / Cascade / Grid) -- saved, not used yet
- Print channel selection (12-lead: I, II, III, aVR, aVL, aVF, V1-V6;
  1-CH = II, 3-CH = II, V1, V5, Custom = any of them, each with its gain;
  the 1-CH / 3-CH choices read only their leads: "II", "II, V1, V5")
- Lead exchange: "Limb electrodes" (None / RA ⇄ LA / LA ⇄ LL /
  RA ⇄ LL, report_strips.LIMB_SWAPS) and "Chest lead exchange" (two of
  V1-V6), undone on the strip's report page (report_strips._lead_exchange)

"Add Event" in Full Disclosure saves the strip for the report, and Edit
strip reopens this popup filled in (load_strip): see report_strips.py.
"Instant print" / "Export as pdf" save the strip as "Add Event" does, then
print it / write it to a PDF file -- its page as on the report
(report_strips.ReportStripController.output_from_dialog; 2026-12-17, E80;
did nothing before). No HR box (2026-12-17, E81, the user: "HR vala option
hta do"): it was never filled in and never printed -- the strip's report
page prints the average HR of its own beats.
"Set as default" keeps the length, leads, gains, ... (report_strips).
<< / >> move the strip start time 1 s earlier / later; while the popup is
open Full Disclosure draws the strip as a dashed box that follows the start
time and Print Len. (strip_changed; report_strips.ReportStripController.
set_preview).
"""

from datetime import datetime
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QLineEdit, QComboBox, QRadioButton, QCheckBox, QGroupBox,
    QDateTimeEdit, QSpinBox, QButtonGroup, QFrame, QStyledItemDelegate
)
from PyQt5.QtCore import Qt, QDateTime, pyqtSignal
from PyQt5.QtGui import QFont

# Report strips (report_strips.py): default leads II + V1 + V5 and the
# "Set as default" settings.
try:
    from .report_strips import (DEFAULT_STRIP_LEADS, DEFAULT_STRIP_SEC, LIMB_SWAPS, ROW_SEC, limb_swap_of,
                                load_dialog_defaults, print_lengths, save_dialog_defaults)
except ImportError:
    from ecg.holter.report_strips import (DEFAULT_STRIP_LEADS, DEFAULT_STRIP_SEC, LIMB_SWAPS, ROW_SEC,
                                          limb_swap_of, load_dialog_defaults, print_lengths,
                                          save_dialog_defaults)

try:
    from .theme import COL_BLACK, COL_GREEN, COL_GREEN_DRK, COL_TEXT, UI_BORDER, UI_TEXT, UI_PANEL_ALT
except ImportError:
    COL_BLACK = "#0a0f18"
    COL_GREEN = "#28E37B"
    COL_GREEN_DRK = "#1a6b3f"
    COL_TEXT = "#f3f7fb"
    UI_BORDER = "#2a5a6d"
    UI_TEXT = "#f3f7fb"
    UI_PANEL_ALT = "#0d1521"


class AddEventDialog(QDialog):
    """
    Dialog for adding custom events to Holter recording.
    Matches the reference design with 12-lead ECG support.
    """
    
    event_added = pyqtSignal(dict)  # Emits event data when added
    # The popup's data (_collect_event_data) whenever the strip start time
    # or Print Len. changes -- Full Disclosure's dashed box follows it
    strip_changed = pyqtSignal(dict)
    
    # 12-lead names
    LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    CHEST_LEADS = ["V1", "V2", "V3", "V4", "V5", "V6"]     # the chest lead exchange's lists
    
    # Event/Strip label options: the strip's label on its report page and
    # Full Disclosure tag (report_strips). 2026-12-28 (the user, with another
    # Holter system's list): "Custom" taken out, and that list's names this
    # one did not have added after the first nine, in its order --
    # "Rythm" written "Rhythm", "Bundle Branch Blocked" "Bundle Branch
    # Block". That list's "ECG" left out too (the user: "ECG vala option
    # hta do"), and its "User Event" (the user: "User Event vale option ko
    # hta do"). "PVC" first, the default (DEFAULT_LABEL; the user: "PVC vale
    # option ko sabse uper laake default me dikh do"). A strip saved with a
    # label not here (e.g. "Custom", "User Event") keeps it when edited
    # (load_strip).
    EVENT_LABELS = [
        "PVC",
        "Ventricular fusion",
        "Atrial Fibrillation",
        "Atrial Flutter",
        "Supraventricular Tachycardia",
        "Ventricular Tachycardia",
        "Bradycardia",
        "Pause",
        "PAC",
        "Ventricular R on T",
        "Atrial Isolated",
        "Atrial Bigeminy",
        "Atrial Trigeminy",
        "Atrial Quadrigeminy",
        "Atrial Couplet",
        "Atrial Tachycardia/Run",
        "Ventricular Isolated",
        "Ventricular Interpolated",
        "Ventricular Bigeminy",
        "Ventricular Trigeminy",
        "Ventricular Quadrigeminy",
        "Ventricular Couplet",
        "Sinus Tachycardia",
        "Sinus Bradycardia",
        "ST Depression",
        "ST Elevation",
        "Atrial Fibrillation/Flutter",
        "Junctional Isolated",
        "Junctional Bigeminy",
        "Junctional Trigeminy",
        "Junctional Quadrigeminy",
        "Junctional Couplet",
        "Junctional Tachycardia",
        "Blocked PAC",
        "Sinus Max. HR",
        "Sinus Min. HR",
        "2nd deg. type I AV block",
        "2nd deg. type II AV block",
        "3rd deg. AV block",
        "Atrial Escape Couplet",
        "Atrial Escape Rhythm",
        "Ventricular Escape",
        "Ventricular Escape Couplet",
        "Ventricular Escape Rhythm",
        "Junctional Escape",
        "Junctional Escape Couplet",
        "Junctional Escape Rhythm",
        "PAC With Aberrancy",
        "Aberrant Conduction",
        "Bundle Branch Block",
        "AF with Aberrancy",
        "Persistent supraventricular tachycardia",
        "Persistent ventricular tachycardia",
    ]
    # rows the open Strip label list shows at once; the rest by its vertical
    # scroll bar (2026-12-28, the user: "dropdown me bhi vertical scroll
    # aana chaiye")
    LABEL_VISIBLE_ROWS = 15
    # the Strip label a new strip starts with: "PVC", the first name in
    # EVENT_LABELS (2026-12-28, the user: "PVC vale option ko sabse uper
    # laake default me dikh do"; before that "User Event", now out of the
    # list, and first "Ventricular fusion", which stays in the list). A
    # strip whose label is not changed prints "PVC" on its report page. An
    # edited strip shows its own saved label (load_strip).
    DEFAULT_LABEL = "PVC"
    
    # Hidden event labels (not shown in dropdown)
    HIDDEN_LABELS = [
        "Long QT Syndrome",
        "Wide QRS (non-specific)",
        "Frequent PVCs",
        "Multifocal PVCs"
    ]
    
    def __init__(self, parent=None, start_time: datetime = None, current_sec: float = 0.0):
        super().__init__(parent)
        self.setWindowTitle("Edit strip")
        self.setModal(True)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        
        self._start_time = start_time or datetime.now()
        self._current_sec = current_sec
        
        self._build_ui()
        self._apply_styles()
        # the doctor's "Set as default" (length, leads, gains, ...)
        self._apply_settings(load_dialog_defaults())
        # 640 wide and as tall as its contents (2026-12-17, E76, the user:
        # "haa thik kro"): the fixed 640 x 600 it had since 2026-07-08
        # squeezed the Print channel box to 74 of its 232 px -- its 12 lead
        # boxes and gains never showed, 1-CH / 3-CH / Custom were cut; the
        # contents need 772 px
        self.setFixedSize(640, self.layout().sizeHint().height())

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)
        
        # ========== Row 1: Strip start time, Print Len ==========
        # (an HR box was here until 2026-12-17, E81 -- see the module docstring)
        row1 = QHBoxLayout()
        row1.setSpacing(12)
        
        # Strip start time
        time_group = QVBoxLayout()
        time_lbl = QLabel("Strip start time")
        time_lbl.setStyleSheet("color:#E5E7EB;font-size:12px;font-weight:700;background:transparent;")
        self.time_edit = QDateTimeEdit()
        self.time_edit.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        self.time_edit.setDateTime(QDateTime.fromSecsSinceEpoch(int(self._start_time.timestamp() + self._current_sec)))
        self.time_edit.setCalendarPopup(True)
        time_group.addWidget(time_lbl)
        time_group.addWidget(self.time_edit)
        row1.addLayout(time_group, 2)
        
        # Print Len (Sec.)
        len_group = QVBoxLayout()
        len_lbl = QLabel("Print Len.(Sec.)")
        len_lbl.setStyleSheet("color:#E5E7EB;font-size:12px;font-weight:700;background:transparent;")
        self.len_combo = QComboBox()
        # whole printed rows of the Print orientation below: Vertical 7-70 s
        # (filled again by _fill_lengths when it turns; 2026-12-18, E82)
        self.len_combo.addItems([str(s) for s in print_lengths('vertical')])
        self.len_combo.setCurrentText(str(DEFAULT_STRIP_SEC))
        len_group.addWidget(len_lbl)
        len_group.addWidget(self.len_combo)
        row1.addLayout(len_group, 1)
        
        layout.addLayout(row1)
        
        # ========== Row 2: << >> buttons ==========
        nav_row = QHBoxLayout()
        nav_row.setSpacing(8)
        self.btn_prev = QPushButton("<<")
        self.btn_next = QPushButton(">>")
        self.btn_prev.setFixedWidth(80)
        self.btn_next.setFixedWidth(80)
        self.btn_prev.setToolTip("Strip start 1 s earlier")
        self.btn_next.setToolTip("Strip start 1 s later")
        nav_row.addWidget(self.btn_prev)
        nav_row.addWidget(self.btn_next)
        nav_row.addStretch()
        layout.addLayout(nav_row)
        
        # ========== Row 3: Strip label ==========
        label_group = QVBoxLayout()
        label_lbl = QLabel("Strip label")
        label_lbl.setStyleSheet("color:#E5E7EB;font-size:12px;font-weight:700;background:transparent;")
        self.label_combo = QComboBox()
        self.label_combo.addItems(self.EVENT_LABELS)
        self.label_combo.setCurrentText(self.DEFAULT_LABEL)
        # a list of LABEL_VISIBLE_ROWS rows with a vertical scroll bar, not
        # the whole list at once
        self.label_combo.setMaxVisibleItems(self.LABEL_VISIBLE_ROWS)
        self.label_combo.view().setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        label_group.addWidget(label_lbl)
        label_group.addWidget(self.label_combo)
        layout.addLayout(label_group)
        
        # ========== Strip note ==========
        note_lbl = QLabel("Strip note")
        note_lbl.setStyleSheet("color:#E5E7EB;font-size:12px;font-weight:700;background:transparent;")
        layout.addWidget(note_lbl)
        # the note printed with the strip (report_strips: 'note')
        self.note_edit = QLineEdit()
        self.note_edit.setPlaceholderText("Optional note for this strip")
        layout.addWidget(self.note_edit)

        # ========== Row 4: Print orientation, Preview channel, Strip Display Type ==========
        row4 = QHBoxLayout()
        row4.setSpacing(16)
        
        # Print orientation
        orient_group = QGroupBox("Print orientation")
        orient_layout = QHBoxLayout(orient_group)
        self.radio_vertical = QRadioButton("Vertical")
        self.radio_horizontal = QRadioButton("Horizontal")
        self.radio_vertical.setChecked(True)
        # how the strip is printed (report_strips.strip_flowables; E82)
        self.radio_vertical.setToolTip("Upright A4 page, rows of 7 s.\nPrint Len.: 7 to 70 s.")
        self.radio_horizontal.setToolTip("Landscape A4 page, rows of 10 s.\nPrint Len.: 10 to 100 s.")
        orient_layout.addWidget(self.radio_vertical)
        orient_layout.addWidget(self.radio_horizontal)
        row4.addWidget(orient_group)
        
        # Preview channel
        preview_group = QVBoxLayout()
        preview_lbl = QLabel("Preview channel")
        preview_lbl.setStyleSheet("color:#E5E7EB;font-size:12px;font-weight:700;background:transparent;")
        self.preview_combo = QComboBox()
        self.preview_combo.addItem("Auto")
        self.preview_combo.addItems(self.LEADS)
        self.preview_combo.setCurrentText("Auto")
        # the lead of the strip's 1-minute context line on its report page
        # (2026-12-17, E79; was saved only): report_strips.strip_flowables
        self.preview_combo.setToolTip("The lead of the 1-minute context line under the strip in the report.\n"
                                      "Auto: the first Print channel lead.")
        preview_group.addWidget(preview_lbl)
        preview_group.addWidget(self.preview_combo)
        row4.addLayout(preview_group)
        
        # Strip Display Type
        display_group = QVBoxLayout()
        display_lbl = QLabel("Strip Display Type")
        display_lbl.setStyleSheet("color:#E5E7EB;font-size:12px;font-weight:700;background:transparent;")
        self.display_combo = QComboBox()
        self.display_combo.addItems(["Default", "Cascade", "Grid"])
        display_group.addWidget(display_lbl)
        display_group.addWidget(self.display_combo)
        row4.addLayout(display_group)
        
        layout.addLayout(row4)
        
        # ========== Print channel selection ==========
        channel_group = QGroupBox("Print channel")
        channel_layout = QVBoxLayout(channel_group)
        
        # Radio buttons: 1-CH, 3-CH, Custom -- 1-CH / 3-CH named by their
        # leads only (2026-12-17, the user: "12 leads k according ... like II,
        # V1", then "1-CH, 3-CH vala text hi hta do ... bss lead name vala
        # text hi chaiye"): 1-CH = II, 3-CH = DEFAULT_STRIP_LEADS
        # (_on_channel_mode_changed), Custom = the leads ticked below. The
        # saved channel_mode stays '1-CH' / '3-CH' / 'Custom'
        # (_collect_event_data / _apply_settings).
        radio_row = QHBoxLayout()
        self.radio_1ch = QRadioButton("II")
        self.radio_3ch = QRadioButton(', '.join(DEFAULT_STRIP_LEADS))
        self.radio_custom = QRadioButton("Custom (any of 12 leads)")
        self.radio_3ch.setChecked(True)
        radio_row.addWidget(self.radio_1ch)
        radio_row.addWidget(self.radio_3ch)
        radio_row.addWidget(self.radio_custom)
        radio_row.addStretch()
        channel_layout.addLayout(radio_row)
        
        # Channel checkboxes with gain dropdowns (12 leads)
        self.channel_checks = {}
        self.channel_gains = {}
        
        channels_grid = QHBoxLayout()
        channels_grid.setSpacing(12)
        
        for i, lead in enumerate(self.LEADS):
            ch_box = QHBoxLayout()
            ch_box.setSpacing(6)
            
            check = QCheckBox(lead)
            check.setChecked(lead in DEFAULT_STRIP_LEADS)  # Default: II, V1, V5 (report_strips)
            
            gain_combo = QComboBox()
            gain_combo.addItems(["5mm/mV", "10mm/mV", "20mm/mV", "40mm/mV"])
            gain_combo.setCurrentText("10mm/mV")
            gain_combo.setFixedWidth(90)
            
            ch_box.addWidget(check)
            ch_box.addWidget(gain_combo)
            
            self.channel_checks[lead] = check
            self.channel_gains[lead] = gain_combo
            
            if i % 4 == 0:
                col = QVBoxLayout()
                col.setSpacing(8)
                channels_grid.addLayout(col)
            col.addLayout(ch_box)
        
        channel_layout.addLayout(channels_grid)
        layout.addWidget(channel_group)
        
        # ========== Lead exchange ==========
        # Electrodes put on wrong, undone on this strip's report page
        # (report_strips._lead_exchange; 2026-12-17, E78, the user's "haa" to
        # the suggestion). "Limb electrodes": the three limb electrode swaps
        # that can be undone exactly (report_strips.LIMB_SWAPS; was one
        # "limb lead reversal" box, RA / LA only). "Chest lead exchange": two
        # of V1-V6, the second list without the first's lead (was all 12
        # leads, "I" and "I" -- the limb leads come from three electrodes,
        # not swapped one by one). The mark between them is not a button
        # (V1 ⇄ V2 is V2 ⇄ V1; the old swap button changed nothing).
        exchange_group = QGroupBox("Lead exchange")
        exchange_layout = QHBoxLayout(exchange_group)
        exchange_layout.setSpacing(16)
        
        # Limb electrodes
        limb_layout = QHBoxLayout()
        limb_layout.setSpacing(8)
        limb_lbl = QLabel("Limb electrodes")
        self.limb_combo = QComboBox()
        for code, text in LIMB_SWAPS:
            self.limb_combo.addItem(text, code)
        self.limb_combo.setToolTip("Two limb electrodes swapped in the recording: put right on this strip's "
                                   "report page")
        limb_layout.addWidget(limb_lbl)
        limb_layout.addWidget(self.limb_combo)
        exchange_layout.addLayout(limb_layout)
        
        # Chest lead exchange
        chest_layout = QHBoxLayout()
        chest_check = QCheckBox("Chest lead exchange")
        chest_check.setToolTip("Two chest electrodes swapped in the recording: their leads swapped back on "
                               "this strip's report page")
        self.chest_from_combo = QComboBox()
        self.chest_from_combo.addItems(self.CHEST_LEADS)
        self.chest_from_combo.setCurrentText("V1")
        
        swap_mark = QLabel("⇄")
        swap_mark.setStyleSheet("font-size:14px;")
        
        self.chest_to_combo = QComboBox()
        self._fill_chest_to("V2")
        
        chest_layout.addWidget(chest_check)
        chest_layout.addWidget(self.chest_from_combo)
        chest_layout.addWidget(swap_mark)
        chest_layout.addWidget(self.chest_to_combo)
        chest_layout.addStretch()
        self.chest_check = chest_check
        
        exchange_layout.addLayout(chest_layout)
        exchange_layout.addStretch()
        layout.addWidget(exchange_group)
        
        # ========== Bottom buttons ==========
        btn_row = QHBoxLayout()
        btn_row.setSpacing(12)
        
        self.btn_add = QPushButton("Add Event")
        self.btn_cancel = QPushButton("Cancel")
        self.btn_instant = QPushButton("Instant print")
        self.btn_export = QPushButton("Export as pdf")
        self.btn_instant.setToolTip("Add the strip to the report, then print its page.")
        self.btn_export.setToolTip("Add the strip to the report, then save its page as a PDF file.")
        self.btn_default = QPushButton("Set as default")
        
        btn_row.addWidget(self.btn_add)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_instant)
        btn_row.addWidget(self.btn_export)
        btn_row.addWidget(self.btn_default)
        
        layout.addLayout(btn_row)
        
        # Connect signals
        self.btn_add.clicked.connect(self._on_add_event)
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_instant.clicked.connect(self._on_instant_print)
        self.btn_export.clicked.connect(self._on_export_pdf)
        self.btn_default.clicked.connect(self._on_set_default)

        # << / >>: the strip start time 1 s earlier / later (2026-12-17, the
        # user: ">> par click kre toh 1-1 sec vo dashed strip move hoga FD
        # screen par"; were connected to nothing). A new start time or Print
        # Len. -- these buttons, typed, picked -- goes out as strip_changed.
        self.btn_prev.clicked.connect(lambda _=False: self._step_start(-1))
        self.btn_next.clicked.connect(lambda _=False: self._step_start(+1))
        self.time_edit.dateTimeChanged.connect(self._emit_strip_changed)
        self.len_combo.currentTextChanged.connect(self._emit_strip_changed)
        # Print orientation: the Print Len. list of its rows (E82); one
        # toggled signal per change (the two radios are exclusive)
        self.radio_horizontal.toggled.connect(self._on_orientation_changed)
        
        self.radio_1ch.toggled.connect(self._on_channel_mode_changed)
        self.radio_3ch.toggled.connect(self._on_channel_mode_changed)
        self.radio_custom.toggled.connect(self._on_channel_mode_changed)
        
        # a lead is not swapped with itself: the second list follows the first
        self.chest_from_combo.currentTextChanged.connect(lambda _t: self._fill_chest_to())
    
    def _apply_styles(self):
        """Apply consistent styling to the dialog (same navy palette as the main window)."""
        bg, panel, panel_alt, border = "#0B1220", "#0F1A2E", "#13213A", "#243552"
        text, muted, accent, accent_hover = "#E6EDF7", "#9AAECB", "#2F80ED", "#4B96FA"
        field = "#0B1322"
        other_month = "#5F708A"         # the calendar's days of the month before / after
        self.setStyleSheet(f"""
            QDialog {{
                background: {bg};
                color: {text};
            }}
            QLabel {{
                color: {text};
                font-size: 12px;
                background: transparent;
            }}
            QLineEdit, QComboBox, QDateTimeEdit, QSpinBox {{
                background: {field};
                color: {text};
                border: 1px solid {border};
                border-radius: 6px;
                padding: 6px 8px;
                font-size: 13px;
                font-weight: 700;
                selection-background-color: #1E3A5F;
            }}
            QLineEdit:hover, QComboBox:hover, QDateTimeEdit:hover, QSpinBox:hover {{
                border-color: #3A5378;
            }}
            QLineEdit:focus, QComboBox:focus, QDateTimeEdit:focus, QSpinBox:focus, QComboBox:on {{
                border-color: {accent};
                background: {panel};
            }}
            QComboBox QAbstractItemView {{
                background: {panel};
                color: {text};
                selection-background-color: {accent};
                selection-color: #FFFFFF;
                border: 1px solid {border};
                outline: 0;
                padding: 4px;
            }}
            QComboBox QAbstractItemView::item {{
                padding: 6px 8px;
                min-height: 20px;
                color: {text};
                font-weight: 700;
            }}
            QPushButton {{
                background: {panel_alt};
                color: {text};
                border: 1px solid {border};
                border-radius: 6px;
                padding: 8px 16px;
                font-size: 12px;
                font-weight: 700;
                min-height: 26px;
            }}
            QPushButton:hover {{
                background: #1A2C49;
                border-color: {accent};
            }}
            QPushButton:pressed {{
                background: {panel};
                border-color: {accent_hover};
            }}
            QPushButton#primaryBtn {{
                background: {accent};
                border-color: #5EA4FF;
                color: #FFFFFF;
            }}
            QPushButton#primaryBtn:hover {{
                background: {accent_hover};
            }}
            QGroupBox {{
                color: {text};
                border: 1px solid {border};
                border-radius: 8px;
                margin-top: 16px;
                padding-top: 20px;
                font-weight: 700;
                font-size: 12px;
                background: {panel};
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                subcontrol-position: top left;
                left: 8px;
                padding: 0 6px;
                color: {text};
                font-weight: 700;
            }}
            QRadioButton, QCheckBox {{
                color: {text};
                spacing: 8px;
                font-size: 12px;
                background: transparent;
            }}
            QRadioButton:disabled, QCheckBox:disabled {{
                color: {muted};
            }}
            QRadioButton::indicator {{
                width: 14px;
                height: 14px;
                border: 2px solid #3A5378;
                border-radius: 9px;
                background: {field};
            }}
            QRadioButton::indicator:hover, QCheckBox::indicator:hover {{
                border-color: {accent};
            }}
            QRadioButton::indicator:checked {{
                background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5,
                    stop:0 {accent_hover}, stop:0.45 {accent_hover}, stop:0.55 {field}, stop:1 {field});
                border-color: {accent};
            }}
            QCheckBox::indicator {{
                width: 14px;
                height: 14px;
                border: 2px solid #3A5378;
                border-radius: 4px;
                background: {field};
            }}
            QCheckBox::indicator:checked {{
                background: {accent};
                border-color: {accent};
            }}
            QToolButton {{
                background: {panel_alt};
                color: {text};
                border: 1px solid {border};
                border-radius: 4px;
                padding: 4px 8px;
            }}
            QToolButton:hover {{
                background: #1A2C49;
                border-color: {accent};
            }}
            /* The "Strip start time" calendar's day table: light numbers on
               navy (2026-12-17, the user: "calender ka text numbers vala
               dikh nhi rhaa"). Opened from Full Disclosure, the main
               window's "QFrame{{background:#0B1220}}" (holter_ui right_frame,
               no text colour) reached this table -- a QFrame too -- and
               left Qt's black numbers on navy. This popup's own rule is
               taken before it. The days of the month before / after are
               drawn in the disabled text colour (:disabled), Sat / Sun in
               Qt's red, the weekday row on alternate-background-color. */
            QCalendarWidget QAbstractItemView {{
                background: {panel};
                alternate-background-color: {panel_alt};
                color: {text};
                selection-background-color: {accent};
                selection-color: #FFFFFF;
                outline: 0;
            }}
            QCalendarWidget QAbstractItemView:disabled {{
                color: {other_month};
            }}
        """)
        # Add Event is the main action of this dialog
        self.btn_add.setObjectName("primaryBtn")
        self.btn_add.setDefault(True)
        for btn in (self.btn_add, self.btn_cancel, self.btn_instant, self.btn_export,
                    self.btn_default, self.btn_prev, self.btn_next):
            btn.setCursor(Qt.PointingHandCursor)
        # The open list of every dropdown (Print Len., Strip label, Preview
        # channel, Strip Display Type, the gains, the chest leads): on Windows
        # the combo's own row painter uses the platform's dark text whatever
        # the stylesheet above says -- unreadable on this navy (2026-12-08,
        # the user's picture of the Strip label list). A styled row painter
        # and the list's own stylesheet: light rows, the hovered / chosen one
        # navy, as the TEMPLATE tab's lists (holter_template._ask_item). No
        # list padding and the same row padding, no row margin / border: the
        # chosen row was drawn inset, and in the narrow gain list it then
        # read "20...mV".
        for combo in self.findChildren(QComboBox):
            combo.setItemDelegate(QStyledItemDelegate(combo))
            combo.view().setStyleSheet(
                f"QAbstractItemView {{ background:{panel}; color:{text}; border:1px solid {border}; outline:0;"
                f" padding:0px; }}"
                f"QAbstractItemView::item {{ color:{text}; padding:6px 8px; margin:0px; border:0px; }}"
                f"QAbstractItemView::item:hover, QAbstractItemView::item:selected "
                f"{{ background:#1E3A5F; color:#FFFFFF; padding:6px 8px; margin:0px; border:0px; }}"
                # a list longer than its rows (the Strip label list): its
                # vertical scroll bar in the navy palette, a light handle
                f"QScrollBar:vertical {{ background:{bg}; width:12px; margin:0px; border:0px; }}"
                f"QScrollBar::handle:vertical {{ background:#3A5378; min-height:28px; border-radius:5px; }}"
                f"QScrollBar::handle:vertical:hover {{ background:{accent}; }}"
                f"QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height:0px; border:0px; }}"
                f"QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background:none; }}")
            # an open list at least as wide as its longest row + the scroll
            # bar: the narrow chest lead boxes read "..." for aVR / aVL / aVF.
            # Measured once the stylesheet (bold rows, padding) is on them.
            view = combo.view()
            combo.ensurePolished()
            view.ensurePolished()
            view.setMinimumWidth(view.sizeHintForColumn(0) + view.verticalScrollBar().sizeHint().width() + 4)
        # the 12 gain lists as wide as their text needs with this stylesheet
        # (bold 13 px, padding, the arrow: ~102 px) -- at the fixed 90 px
        # "10mm/mV" read "10mm/m" (2026-12-17, E76)
        for combo in self.channel_gains.values():
            combo.setFixedWidth(max(90, combo.sizeHint().width()))
    
    def _on_channel_mode_changed(self):
        """Update channel selections based on mode."""
        if self.radio_1ch.isChecked():
            # Enable only lead II
            for lead, check in self.channel_checks.items():
                check.setChecked(lead == "II")
                check.setEnabled(False)
        elif self.radio_3ch.isChecked():
            # Leads II, V1, V5 (report_strips.DEFAULT_STRIP_LEADS; was I, II, III)
            for lead, check in self.channel_checks.items():
                check.setChecked(lead in DEFAULT_STRIP_LEADS)
                check.setEnabled(False)
        else:  # Custom
            # Enable all checkboxes for manual selection
            for check in self.channel_checks.values():
                check.setEnabled(True)
    
    def _step_start(self, seconds: int):
        """<< / >>: the strip start time `seconds` later (negative: earlier)."""
        self.time_edit.setDateTime(self.time_edit.dateTime().addSecs(int(seconds)))

    def _emit_strip_changed(self, *_):
        self.strip_changed.emit(self._collect_event_data())

    def _orientation(self) -> str:
        return 'horizontal' if self.radio_horizontal.isChecked() else 'vertical'

    def _fill_lengths(self, orientation: str, length: int):
        """The Print Len. list of `orientation` (report_strips.print_lengths:
        whole rows), `length` chosen -- added in its place when it is not one
        of them (a strip saved before 2026-12-18, E82, e.g. 3, 5, 10, 15 or
        30 s on Vertical; an auto strip, e.g. 8 s). No strip_changed for the
        refill."""
        lengths = print_lengths(orientation)
        if int(length) not in lengths:
            lengths = sorted(lengths + [int(length)])
        self.len_combo.blockSignals(True)
        self.len_combo.clear()
        self.len_combo.addItems([str(s) for s in lengths])
        self.len_combo.setCurrentText(str(int(length)))
        self.len_combo.blockSignals(False)

    def _on_orientation_changed(self, *_):
        """Vertical <-> Horizontal clicked: the Print Len. list of the new
        orientation, as many rows as before (7 s <-> 10 s, 14 <-> 20, ...
        70 <-> 100; a length of no whole rows: the nearest, 1 to
        PRINT_ROWS rows), then strip_changed (Full Disclosure's dashed box
        takes the new length)."""
        new = self._orientation()
        old = 'vertical' if new == 'horizontal' else 'horizontal'
        try:
            length = int(self.len_combo.currentText())
        except ValueError:
            length = ROW_SEC[old]
        rows = max(1, min(len(print_lengths(new)), int(round(length / float(ROW_SEC[old])))))
        self._fill_lengths(new, rows * ROW_SEC[new])
        self._emit_strip_changed()

    def strip_data(self) -> dict:
        """The popup's data as "Add Event" would send it (the strip it shows)."""
        return self._collect_event_data()

    def _fill_chest_to(self, keep: str = None):
        """The chest lead exchange's second list: V1-V6 without the first
        list's lead. `keep` (else the one chosen now) stays chosen when it
        is in it, else the first list's neighbour (V1 -> V2, V6 -> V5)."""
        frm = self.chest_from_combo.currentText()
        want = keep or self.chest_to_combo.currentText()
        items = [l for l in self.CHEST_LEADS if l != frm]
        if want not in items:
            i = self.CHEST_LEADS.index(frm) if frm in self.CHEST_LEADS else 0
            want = self.CHEST_LEADS[i + 1] if i + 1 < len(self.CHEST_LEADS) else self.CHEST_LEADS[i - 1]
        self.chest_to_combo.blockSignals(True)
        self.chest_to_combo.clear()
        self.chest_to_combo.addItems(items)
        self.chest_to_combo.setCurrentText(want)
        self.chest_to_combo.blockSignals(False)
    
    def _on_add_event(self):
        """Collect event data and emit signal."""
        event_data = self._collect_event_data()
        self.event_added.emit(event_data)
        self.accept()
    
    def _on_instant_print(self):
        """Add the strip and print its page: Full Disclosure saves it as
        "Add Event" does, then prints it (report_strips.ReportStripController.
        output_from_dialog / an edited strip's _on_edited)."""
        event_data = self._collect_event_data()
        event_data['action'] = 'instant_print'
        self.event_added.emit(event_data)
        self.accept()
    
    def _on_export_pdf(self):
        """Add the strip and save its page as a PDF file (as
        _on_instant_print, the page written to a file the doctor picks)."""
        event_data = self._collect_event_data()
        event_data['action'] = 'export_pdf'
        self.event_added.emit(event_data)
        self.accept()
    
    def _on_set_default(self):
        """Save current settings as default: Print Len., orientation, preview
        channel, display type, channel mode, leads and gains
        (report_strips.save_dialog_defaults; was a message only, nothing saved)."""
        from PyQt5.QtWidgets import QMessageBox
        from .panels.holter_hrv import themed_message_box     # readable OK
        if save_dialog_defaults(self._collect_event_data()):
            themed_message_box(self, QMessageBox.Information, "Settings Saved", "Current settings have been saved as default.")
        else:
            themed_message_box(self, QMessageBox.Warning, "Settings Not Saved", "The default settings could not be saved.")

    def _apply_settings(self, d: dict):
        """Fill the popup from saved values (the "Set as default" ones, or a
        strip's own when it is edited): Print Len., orientation, preview
        channel, display type, channel mode, leads and gains. The
        orientation first, then its Print Len. list with the length
        (_fill_lengths; E82) -- the length as saved, not turned."""
        if not d:
            return
        if d.get('orientation') in ('horizontal', 'vertical'):
            self.radio_horizontal.blockSignals(True)       # not _on_orientation_changed
            (self.radio_horizontal if d['orientation'] == 'horizontal' else self.radio_vertical).setChecked(True)
            self.radio_horizontal.blockSignals(False)
        try:
            length = int(d.get('print_length_sec') or 0)
        except (TypeError, ValueError):
            length = 0
        if length <= 0:
            try:
                length = int(self.len_combo.currentText())
            except ValueError:
                length = DEFAULT_STRIP_SEC
        self._fill_lengths(self._orientation(), length)
        if d.get('preview_channel') and self.preview_combo.findText(d['preview_channel']) >= 0:
            self.preview_combo.setCurrentText(d['preview_channel'])
        if d.get('display_type') and self.display_combo.findText(d['display_type']) >= 0:
            self.display_combo.setCurrentText(d['display_type'])
        mode = d.get('channel_mode')
        radio = {'1-CH': self.radio_1ch, '3-CH': self.radio_3ch, 'Custom': self.radio_custom}.get(mode)
        if radio is not None:
            radio.setChecked(True)
            self._on_channel_mode_changed()
        leads = d.get('selected_channels') or d.get('leads')
        if mode == 'Custom' and leads:
            for lead, check in self.channel_checks.items():
                check.setChecked(lead in leads)
        for lead, gain in (d.get('channel_gains') or d.get('gains') or {}).items():
            combo = self.channel_gains.get(lead)
            if combo is not None and combo.findText(str(gain)) >= 0:
                combo.setCurrentText(str(gain))

    def load_strip(self, strip: dict):
        """Edit an added strip (report_strips.ReportStripController.edit):
        every field from the strip, and the "Add Event" button reads "Save"."""
        if strip.get('start_epoch'):
            self.time_edit.setDateTime(QDateTime.fromSecsSinceEpoch(int(strip['start_epoch'])))
        self._apply_settings(strip)
        label = strip.get('label', '')
        if self.label_combo.findText(label) < 0 and label:
            self.label_combo.addItem(label)
        if label:
            self.label_combo.setCurrentText(label)
        self.note_edit.setText(strip.get('note', '') or '')
        # Lead exchange (E78): a strip saved before with "limb lead
        # reversal" ticked reads RA ⇄ LA (limb_swap_of); a chest exchange of
        # two leads not both in V1-V6 (possible before E78) is not shown
        self.limb_combo.setCurrentIndex(max(0, self.limb_combo.findData(limb_swap_of(strip) or '')))
        frm, to = strip.get('chest_from'), strip.get('chest_to')
        chest = (bool(strip.get('chest_exchange')) and frm in self.CHEST_LEADS and to in self.CHEST_LEADS
                 and frm != to)
        self.chest_check.setChecked(chest)
        if chest:
            self.chest_from_combo.setCurrentText(frm)
            self._fill_chest_to(to)
        self.btn_add.setText("Save")
    
    def _collect_event_data(self) -> dict:
        """Collect all form data into a dictionary."""
        # Get selected channels
        selected_channels = [lead for lead, check in self.channel_checks.items() if check.isChecked()]
        channel_gains = {lead: self.channel_gains[lead].currentText() for lead in selected_channels}
        
        return {
            'timestamp': self.time_edit.dateTime().toSecsSinceEpoch(),
            'print_length_sec': int(self.len_combo.currentText()),
            'label': self.label_combo.currentText(),
            'note': self.note_edit.text().strip(),
            'orientation': self._orientation(),
            'preview_channel': self.preview_combo.currentText(),
            'display_type': self.display_combo.currentText(),
            'channel_mode': '1-CH' if self.radio_1ch.isChecked() else ('3-CH' if self.radio_3ch.isChecked() else 'Custom'),
            'selected_channels': selected_channels,
            'channel_gains': channel_gains,
            'limb_swap': self.limb_combo.currentData() or None,
            'limb_reversal': self.limb_combo.currentData() == 'RA-LA',   # the field before E78
            'chest_exchange': self.chest_check.isChecked(),
            'chest_from': self.chest_from_combo.currentText() if self.chest_check.isChecked() else None,
            'chest_to': self.chest_to_combo.currentText() if self.chest_check.isChecked() else None,
            'action': 'add_event'
        }


# Test/Demo
if __name__ == "__main__":
    import sys
    from PyQt5.QtWidgets import QApplication
    
    app = QApplication(sys.argv)
    dialog = AddEventDialog(start_time=datetime.now(), current_sec=120.0)
    dialog.event_added.connect(lambda data: print(f"Event added: {data}"))
    dialog.exec_()
    sys.exit(app.exit_code if hasattr(app, 'exit_code') else 0)
