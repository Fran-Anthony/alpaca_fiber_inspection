"""Hoja de estilos QSS sobria e institucional para la interfaz."""

MAIN_STYLESHEET = """
    * {
        font-family: 'Segoe UI', 'Ubuntu', 'Arial', sans-serif;
        color: #1F2328;
    }
    QMainWindow, #contentArea, QDialog {
        background-color: #F2F3F5;
    }
    QSplitter::handle {
        background-color: #F2F3F5;
    }
    QSplitter::handle:hover {
        background-color: #D8DCE3;
    }
    #titleBar {
        background-color: #FFFFFF;
        border-bottom: 1px solid #E1E4E8;
    }
    #logoBox {
        background: transparent;
        color: #6E7781;
        font-size: 11px;
    }
    #videoLabel {
        background-color: #151515;
        border: 1px solid #D0D5DD;
        border-radius: 3px;
        color: #D0D5DD;
        font-size: 14px;
        padding: 12px;
    }
    #sidebarScroll {
        background-color: #FFFFFF;
        border: 1px solid #DCE0E5;
        border-radius: 3px;
    }
    #sidebar {
        background-color: #FFFFFF;
        border: none;
    }
    #toggleSidebarBtn {
        background-color: #8E2424;
        border: 1px solid #7A1E1E;
        border-radius: 4px;
        color: #FFFFFF;
        font-size: 14px;
        font-weight: 700;
        padding: 0px;
    }
    #toggleSidebarBtn:hover {
        background-color: #A32A2A;
        border-color: #8E2424;
    }
    #toggleSidebarBtn:pressed {
        background-color: #6E1A1A;
    }
    #fullscreenBtn {
        background-color: #F8F9FA;
        border: 1px solid #D0D5DD;
        border-radius: 4px;
        color: #1F2328;
        font-size: 14px;
        font-weight: 600;
        padding: 0px;
    }
    #fullscreenBtn:hover {
        background-color: #EEF1F4;
        border-color: #B6BEC8;
    }
    #touchStepBtn {
        background-color: #F8F9FA;
        border: 1px solid #D0D5DD;
        border-radius: 4px;
        color: #1F2328;
        font-size: 14px;
        font-weight: 700;
        padding: 0px;
    }
    #touchStepBtn:hover {
        background-color: #EEF1F4;
    }
    #touchStepBtn:pressed {
        background-color: #E2E6EC;
    }
    #collapseBtn {
        background-color: #F8F9FA;
        border: 1px solid #DCE0E5;
        border-radius: 3px;
        text-align: left;
        padding: 5px 8px;
        font-size: 11px;
        font-weight: 600;
        color: #1F2328;
    }
    #collapseBtn:hover {
        background-color: #F0F2F5;
    }
    #collapseBtn:checked {
        background-color: #F3F4F6;
        border-color: #C8CED6;
    }
    #collapsibleContent, #classCountsBox, #cardadoModeBox {
        background-color: #FAFBFD;
        border: 1px solid #E1E4E8;
        border-radius: 3px;
    }
    #tileLabel {
        font-size: 11px;
        font-weight: 600;
        color: #424A53;
        background: transparent;
    }
    #tileNum {
        font-family: 'Consolas', 'DejaVu Sans Mono', 'Courier New', monospace;
        font-size: 18px;
        font-weight: 700;
        color: #1F2328;
        background: transparent;
    }
    #miniBtn {
        padding: 2px 7px;
        font-size: 10px;
    }
    #sectionLabel {
        font-size: 12px;
        font-weight: 700;
        color: #1F2328;
        background: transparent;
    }
    #mutedLabel {
        font-size: 11px;
        color: #57606A;
        background: transparent;
    }
    #monoValue {
        font-family: 'Consolas', 'DejaVu Sans Mono', 'Courier New', monospace;
        font-size: 11px;
        font-weight: 600;
        color: #1F2328;
        background: transparent;
    }
    #monoMuted {
        font-family: 'Consolas', 'DejaVu Sans Mono', 'Courier New', monospace;
        font-size: 10px;
        color: #656D76;
        background: transparent;
    }
    #stageBtn {
        background-color: #F8F9FA;
        border: 1px solid #D0D5DD;
        border-radius: 3px;
        padding: 6px 4px;
        font-size: 11px;
        font-weight: 600;
        color: #24292F;
    }
    #stageBtn:hover {
        background-color: #EEF1F4;
    }
    #stageBtn:checked {
        background-color: #1F2328;
        color: #FFFFFF;
        border: 1px solid #1F2328;
        font-weight: 700;
    }
    #detectButton, #primaryBtn {
        background-color: #1F2328;
        color: #FFFFFF;
        font-size: 13px;
        font-weight: 700;
        padding: 10px 12px;
        border: 1px solid #1F2328;
        border-radius: 3px;
    }
    #detectButton:hover, #primaryBtn:hover {
        background-color: #32383F;
    }
    #detectButton:pressed, #primaryBtn:pressed {
        background-color: #14171A;
    }
    #detectButton[running="true"] {
        background-color: #FDF3F3;
        color: #8E2424;
        border: 1px solid #C94A4A;
    }
    #detectButton[running="true"]:hover {
        background-color: #FAE6E6;
    }
    #finalizeSessionBtn {
        background-color: #8E2424;
        color: #FFFFFF;
        font-size: 12px;
        font-weight: 700;
        padding: 8px 10px;
        border: 1px solid #7A1E1E;
        border-radius: 3px;
    }
    #finalizeSessionBtn:hover {
        background-color: #A32A2A;
    }
    #statusLabel {
        font-size: 12px;
        font-weight: 700;
        padding: 8px 10px;
        border-radius: 3px;
    }
    #statusLabel[status="clean"] {
        background-color: #EDF7EE;
        color: #1E5E24;
        border: 1px solid #B7DEC0;
        border-left: 4px solid #2E7D32;
    }
    #statusLabel[status="warning"] {
        background-color: #FEF8E8;
        color: #7A4F01;
        border: 1px solid #EBD396;
        border-left: 4px solid #D9822B;
    }
    #statusLabel[status="danger"] {
        background-color: #FDF2F2;
        color: #8E2424;
        border: 1px solid #E6B8B8;
        border-left: 4px solid #C62828;
    }
    #statusLabel[status="neutral"] {
        background-color: #F4F5F7;
        color: #57606A;
        border: 1px solid #D0D5DD;
        border-left: 4px solid #8C959F;
    }
    #homogeneityPanel, #hiladoPanel, #stageAnalysisPanel {
        background-color: #FFFFFF;
        border: 1px solid #E1E4E8;
        border-radius: 3px;
    }
    QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit {
        background-color: #FFFFFF;
        border: 1px solid #D0D5DD;
        border-radius: 3px;
        padding: 4px 5px;
        font-size: 11px;
        color: #1F2328;
    }
    QComboBox:hover, QDoubleSpinBox:hover, QSpinBox:hover, QLineEdit:hover {
        border-color: #AEB7C2;
    }
    QComboBox QAbstractItemView {
        background-color: #FFFFFF;
        color: #1F2328;
        selection-background-color: #E9ECEF;
        selection-color: #1F2328;
    }
    QCheckBox {
        font-size: 11px;
        color: #1F2328;
        spacing: 6px;
    }
    QPushButton {
        background-color: #FFFFFF;
        border: 1px solid #D0D5DD;
        border-radius: 3px;
        padding: 6px 8px;
        font-size: 11px;
        font-weight: 500;
        color: #1F2328;
    }
    QPushButton:hover {
        background-color: #F3F4F6;
        border-color: #B6BEC8;
    }
    QPushButton:pressed {
        background-color: #E6E9ED;
    }
    QPushButton:disabled {
        color: #9AA2AC;
        background-color: #F6F8FA;
        border-color: #E1E4E8;
    }
    #motorActionBtn {
        border-left: 3px solid #2E7D32;
    }
    #motorStopBtn {
        border-left: 3px solid #C62828;
    }
    QSlider::groove:horizontal {
        height: 7px;
        background: #E1E4E8;
        border-radius: 3px;
    }
    QSlider::sub-page:horizontal {
        background: #57606A;
        border-radius: 3px;
    }
    QSlider::handle:horizontal {
        background: #1F2328;
        border: 1px solid #1F2328;
        width: 22px;
        height: 22px;
        margin: -8px 0;
        border-radius: 11px;
    }
    QTextEdit {
        background-color: #F8F9FA;
        border: 1px solid #D8DCE3;
        border-radius: 3px;
        padding: 5px;
        font-family: 'Consolas', 'DejaVu Sans Mono', 'Courier New', monospace;
        font-size: 10px;
        color: #24292F;
    }
    QGroupBox {
        border: 1px solid #D8DCE3;
        border-radius: 3px;
        margin-top: 8px;
        padding-top: 8px;
        color: #1F2328;
        font-weight: 600;
    }
    QGroupBox::title {
        subcontrol-origin: margin;
        left: 8px;
        padding: 0 4px;
    }
    QTabWidget::pane {
        border: 1px solid #D8DCE3;
        background-color: #FFFFFF;
    }
    QTabBar::tab {
        background-color: #F2F3F5;
        color: #57606A;
        padding: 6px 12px;
        border: 1px solid #D8DCE3;
    }
    QTabBar::tab:selected {
        background-color: #FFFFFF;
        color: #1F2328;
        font-weight: 600;
    }
    QScrollBar:vertical {
        background: #F4F5F7;
        width: 10px;
        margin: 0px;
    }
    QScrollBar::handle:vertical {
        background: #C4C9D1;
        min-height: 24px;
        border-radius: 4px;
    }
    QScrollBar::handle:vertical:hover {
        background: #A6AEBA;
    }
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
        height: 0px;
    }
"""
