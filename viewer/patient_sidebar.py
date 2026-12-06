# -*- coding: utf-8 -*-
"""左侧「病例列表」抽屉：SQLite 病例库 + 双击加载影像。"""
import os

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
    QFormLayout, QFrame, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QMessageBox, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from . import patient_db

_SIDE_QSS = """
QFrame#PatientSidebar {
    background-color: #1E1E1E;
    border-right: 1px solid #3A3A3A;
}
QLabel#SideTitle {
    color: #E6E8EB; font-size: 13px; font-weight: 600;
    background: transparent;
}
QLabel#SideHint { color: #7E858C; font-size: 11px; background: transparent; }
QPushButton#SideFold {
    background-color: #2D2D2D; color: #C9CDD2;
    border: 1px solid #3F4246; border-radius: 3px;
    font-size: 13px; padding: 0px;
}
QPushButton#SideFold:hover { background-color: #3A3D41; color: #FFFFFF; }
QPushButton#SideAdd {
    background-color: #2563EB; border: 1px solid #2563EB; border-radius: 3px;
    color: #FFFFFF; font-size: 12px; padding: 4px 8px;
}
QPushButton#SideAdd:hover { background-color: #3B7DF0; }
QPushButton#SideDel {
    background-color: #3A3D41; border: 1px solid #4A4E53; border-radius: 3px;
    color: #C9CDD2; font-size: 12px; padding: 4px 8px;
}
QPushButton#SideDel:hover { background-color: #4A4E53; }
QTableWidget {
    background-color: #171717;
    alternate-background-color: #1C1C1C;
    color: #D5D8DC;
    border: 1px solid #333333;
    gridline-color: #2A2A2A;
    font-size: 12px;
    selection-background-color: #0078D7;
    selection-color: #FFFFFF;
    outline: none;
}
QTableWidget::item { padding: 3px 4px; }
QHeaderView::section {
    background-color: #2D2D2D; color: #9AA0A6;
    border: none; border-right: 1px solid #3A3A3A;
    padding: 5px 4px; font-size: 11px;
}
QTableWidget QTableCornerButton::section { background: #2D2D2D; border: none; }
QScrollBar:vertical { background: #1E1E1E; width: 8px; margin: 0; }
QScrollBar::handle:vertical { background: #45484D; border-radius: 4px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""


def _shorten_path(path: str, limit: int = 30) -> str:
    """超长路径取首尾，中间用 ... 省略，避免提示框被撑得过大。"""
    text = str(path or "")
    if len(text) <= limit:
        return text
    head = max(8, limit // 2 - 3)
    tail = max(10, limit - head - 3)
    return text[:head] + "..." + text[-tail:]


class AddPatientDialog(QDialog):
    """添加病例：患者信息 + 影像路径 + 模态。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("添加病例")
        self.setMinimumWidth(430)
        self.setStyleSheet(parent.styleSheet() if parent else "")

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight)
        form.setSpacing(8)

        self.name_edit = QLineEdit()
        self.name_edit.setMaxLength(20)
        self.name_edit.setPlaceholderText("请输入患者真实姓名")

        self.pid_edit = QLineEdit()
        self.pid_edit.setPlaceholderText("请输入患者唯一编号")

        self.age_spin = QSpinBox()
        self.age_spin.setRange(0, 130)
        self.gender_combo = QComboBox()
        self.gender_combo.addItems(["女", "男", "未知"])

        path_row = QHBoxLayout()
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("影像文件（.nii/.nii.gz）或 DICOM 文件夹")
        btn_file = QPushButton("文件…")
        btn_dir = QPushButton("文件夹…")
        btn_file.clicked.connect(self._pick_file)
        btn_dir.clicked.connect(self._pick_dir)
        path_row.addWidget(self.path_edit, 1)
        path_row.addWidget(btn_file)
        path_row.addWidget(btn_dir)

        self.type_combo = QComboBox()
        self.type_combo.addItems(["NIfTI", "DICOM"])

        form.addRow("姓名", self.name_edit)
        form.addRow("患者编号", self.pid_edit)
        form.addRow("年龄", self.age_spin)
        form.addRow("性别", self.gender_combo)
        form.addRow("影像路径", path_row)
        form.addRow("影像类型", self.type_combo)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("添加")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(buttons)

    def _pick_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择影像文件", "",
            "影像文件 (*.nii *.nii.gz);;所有文件 (*)")
        if path:
            self.path_edit.setText(path)
            self.type_combo.setCurrentText("NIfTI")

    def _pick_dir(self):
        path = QFileDialog.getExistingDirectory(self, "选择 DICOM 文件夹")
        if path:
            self.path_edit.setText(path)
            self.type_combo.setCurrentText("DICOM")

    def _on_accept(self):
        # 1. 必填项校验（姓名 / 编号 / 路径）
        name = self.name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "提示", "请填写患者姓名")
            return
        pid = self.pid_edit.text().strip()
        if not pid:
            QMessageBox.warning(self, "提示", "请填写患者编号")
            return
        path = self.path_edit.text().strip()
        if not path:
            QMessageBox.warning(self, "提示", "请选择有效的影像文件或文件夹！")
            return

        # 2. 路径存在性 + 类型匹配校验
        img_type = self.type_combo.currentText()
        if not os.path.exists(path):
            QMessageBox.warning(self, "提示", "请选择有效的影像文件或文件夹！")
            return
        if img_type == "NIfTI":
            if os.path.isdir(path):
                QMessageBox.warning(self, "提示",
                                    "已选择 NIfTI 类型，但当前路径是文件夹，"
                                    "请重新选择 .nii / .nii.gz 文件！")
                return
            low = path.lower()
            if not (low.endswith(".nii") or low.endswith(".nii.gz")):
                QMessageBox.warning(self, "提示",
                                    "NIfTI 类型仅支持 .nii 或 .nii.gz 后缀文件！")
                return
        else:  # DICOM
            if not os.path.isdir(path):
                QMessageBox.warning(self, "提示",
                                    "已选择 DICOM 类型，但当前路径是文件，"
                                    "请重新选择 DICOM 文件夹！")
                return

        # 3. 患者编号唯一性校验（核心）
        if patient_db.patient_id_exists(pid):
            QMessageBox.warning(self, "提示",
                                "该患者编号已存在，请勿重复添加！")
            return

        self.accept()

    def values(self) -> dict:
        return {
            "patient_name": self.name_edit.text().strip(),
            "patient_id": self.pid_edit.text().strip(),
            "age": self.age_spin.value(),
            "gender": self.gender_combo.currentText(),
            "image_path": self.path_edit.text().strip(),
            "image_type": self.type_combo.currentText(),
        }


class PatientSidebar(QFrame):
    """可折叠的病例抽屉：顶部添加按钮，下方表格，双击加载。"""

    patient_activated = Signal(str, str, object)   # (image_path, image_type, patient_id)
    collapse_requested = Signal()             # 点击标题栏「«」收起

    COLUMNS = ("姓名", "编号", "性别", "年龄", "模态")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("PatientSidebar")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(_SIDE_QSS)
        self.setFixedWidth(268)

        patient_db.init_db()

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        title_row = QHBoxLayout()
        title_row.setSpacing(4)
        title = QLabel("病例列表")
        title.setObjectName("SideTitle")
        self.btn_collapse = QPushButton("«")
        self.btn_collapse.setObjectName("SideFold")
        self.btn_collapse.setToolTip("收起病例列表")
        self.btn_collapse.setCursor(Qt.PointingHandCursor)
        self.btn_collapse.setFixedSize(22, 22)
        self.btn_collapse.clicked.connect(self.collapse_requested.emit)
        title_row.addWidget(title)
        title_row.addStretch()
        title_row.addWidget(self.btn_collapse)
        lay.addLayout(title_row)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.btn_add = QPushButton("＋ 添加病例")
        self.btn_add.setObjectName("SideAdd")
        self.btn_add.setCursor(Qt.PointingHandCursor)
        self.btn_add.clicked.connect(self._on_add)
        self.btn_del = QPushButton("删除")
        self.btn_del.setObjectName("SideDel")
        self.btn_del.setCursor(Qt.PointingHandCursor)
        self.btn_del.setFixedWidth(52)
        self.btn_del.clicked.connect(self._on_delete)
        btn_row.addWidget(self.btn_add, 1)
        btn_row.addWidget(self.btn_del)

        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setWordWrap(False)
        self.table.doubleClicked.connect(self._on_double_click)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        for i in range(1, len(self.COLUMNS)):
            header.setSectionResizeMode(i, QHeaderView.ResizeToContents)

        hint = QLabel("双击病例即可加载到 2D / 3D 视图")
        hint.setObjectName("SideHint")

        lay.addLayout(btn_row)
        lay.addWidget(hint)
        lay.addWidget(self.table, 1)

        self.refresh()

    # ---------- 数据 ----------
    def refresh(self):
        rows = patient_db.get_all_patients()
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            values = (row["patient_name"], row["patient_id"] or "-",
                      row["gender"] or "-", str(row["age"] or "-"),
                      row["image_type"] or "-")
            # 长路径首尾省略，避免提示框被单行撑得过宽
            tip = _shorten_path(row["image_path"])
            for c, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setToolTip(tip)
                if c == 0:
                    item.setData(Qt.UserRole, row["id"])
                self.table.setItem(r, c, item)

    def _on_add(self):
        dlg = AddPatientDialog(self)
        if dlg.exec() != QDialog.Accepted:
            return
        data = dlg.values()
        patient_db.add_patient(**data)
        self.refresh()

    def _on_delete(self):
        row = self.table.currentRow()
        if row < 0:
            QMessageBox.information(self, "提示", "请先选中要删除的病例")
            return
        item = self.table.item(row, 0)
        row_id = item.data(Qt.UserRole) if item else None
        if row_id is None:
            return
        name = item.text()
        if QMessageBox.question(
                self, "删除病例", f"确定删除「{name}」吗？\n"
                "仅删除病历记录，不会删除磁盘上的影像文件。"
        ) != QMessageBox.Yes:
            return
        patient_db.delete_patient(row_id)
        self.refresh()

    def _on_double_click(self, index):
        row = index.row()
        item = self.table.item(row, 0)
        if item is None:
            return
        row_id = item.data(Qt.UserRole)
        rec = patient_db.get_patient(row_id)
        if rec is None:
            return
        path = rec["image_path"]
        if not (path or "").strip():
            QMessageBox.warning(
                self, "未设置影像路径",
                "该病例还没有填写影像路径。\n请先编辑病例，补充 NIfTI 文件或 DICOM 文件夹。")
            return
        if not os.path.exists(path):
            QMessageBox.warning(
                self, "影像不存在",
                f"路径已失效：\n{path}\n\n请检查文件是否被移动或删除。")
            return
        self.patient_activated.emit(path, rec["image_type"] or
                                    patient_db.detect_image_type(path), row_id)
