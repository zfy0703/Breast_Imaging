# -*- coding: utf-8 -*-
"""MPR 三视图 + 切片滑块 + 模式工具栏 + 3D 重建面板。"""

import math
import os
import re
import gc
import time
from collections import OrderedDict

import numpy as np

from PySide6.QtCore import Qt, QEvent, QPointF, QRectF, QSize, QTimer, Signal
from PySide6.QtGui import (
    QColor, QFont, QIcon, QKeySequence, QPainter, QPainterPath, QPen, QPixmap,
    QPolygonF, QShortcut,
)

from PySide6.QtWidgets import (
    QAbstractSpinBox, QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFrame,
    QGridLayout, QHBoxLayout, QLabel, QMenu, QMessageBox, QPushButton,
    QScrollArea, QSizePolicy, QSlider, QSpinBox, QStyle, QStyleOptionSpinBox,
    QToolButton, QVBoxLayout, QWidget, QWidgetAction,
)

from . import io
from .controller import InteractionMode, ViewerController
from .loader import MaskLoadThread, MultiPhaseLoadThread, VolumeLoadThread
from .patient_sidebar import PatientSidebar
from .slice_view import SliceView
from .tic_window import TicWindow

try:
    from .volume_render import VolumeRenderWidget
    _HAS_3D = True
except Exception:  # pyvista 缺失或渲染管线异常时优雅降级
    _HAS_3D = False


# 顶栏参数滑块的暗色皮肤：直接 setStyleSheet 到滑块控件上，
# 控件级样式优先级最高，可压过 main.py 的全局浅色 QSlider 主题。
_WHITE_CHECK_ICON = os.path.join(
    os.path.dirname(__file__), "check_white.png").replace("\\", "/")

_PARAM_SLIDER_QSS = """
QSlider { background: transparent; }
QSlider::groove:horizontal {
    border: none; height: 4px; background: #3F434A; border-radius: 2px;
}
QSlider::sub-page:horizontal { background: #2563EB; border-radius: 2px; }
QSlider::handle:horizontal {
    background: #D7DADE; border: 1px solid #2563EB;
    width: 10px; height: 10px; margin: -4px 0; border-radius: 6px;
}
QSlider::handle:horizontal:hover { background: #FFFFFF; }
"""

class _DarkSpinBox(QSpinBox):
    """在 QSS 暗黑化之后，自绘浅灰三角，覆盖原生黑色微调箭头。"""

    def paintEvent(self, event):
        super().paintEvent(event)
        option = QStyleOptionSpinBox()
        self.initStyleOption(option)

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(Qt.NoPen)
        if not self.isEnabled():
            color = QColor("#6E7379")
        elif option.state & QStyle.State_MouseOver:
            color = QColor("#FFFFFF")
        else:
            color = QColor("#D7DADE")
        painter.setBrush(color)

        controls = ((QStyle.SC_SpinBoxUp, True), (QStyle.SC_SpinBoxDown, False))
        for sub_control, is_up in controls:
            rect = self.style().subControlRect(
                QStyle.CC_SpinBox, option, sub_control, self)
            if rect.isEmpty():
                continue
            cx = rect.x() + rect.width() / 2.0
            cy = rect.y() + rect.height() / 2.0
            if is_up:
                points = [(cx - 4, cy + 2.5), (cx + 4, cy + 2.5), (cx, cy - 3.5)]
            else:
                points = [(cx - 4, cy - 2.5), (cx + 4, cy - 2.5), (cx, cy + 3.5)]
            painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in points]))
        painter.end()


# 顶部工具栏深色皮肤：仅作用于 TopToolbar 内部，不影响 2D/3D 视图
_TOOLBAR_QSS = """
QWidget#TopToolbar { background-color: #2D2D2D; }
QWidget#TopToolbar QLabel { color: #BFC4CA; background: transparent; font-size: 11px; }
QWidget#TopToolbar QLabel#ToolPrefix { color: #7A8087; font-size: 10px; }
QWidget#TopToolbar QLabel#SliceLabel {
    color: #C9CDD2; font-family: "Consolas"; font-size: 11px;
}
QWidget#TopToolbar QLabel#WindowValue {
    color: #E8EAED; font-family: "Consolas"; font-size: 11px;
}
QWidget#TopToolbar QLabel#TumorVolume {
    color: #7A8087; font-weight: 600; font-size: 11px;
}
QWidget#TopToolbar QLabel#LesionStatus {
    color: #7A8087; font-size: 11px; background: transparent;
}
QWidget#TopToolbar QLabel#BusyStatus {
    color: #E0B355; font-weight: 600; font-size: 11px;
}
QWidget#TopToolbar QLabel#SegStatus { color: #C9A55C; font-size: 11px; }
QFrame#ToolSep { background-color: #555555; border: none; }
QScrollArea#ToolScroll { background: transparent; border: none; }
QWidget#ToolViewport, QWidget#ToolBody { background-color: #2D2D2D; }
/* 组容器本身必须透明，否则会继承全局浅色主题的 QWidget 背景 */
QWidget#TopToolbar QWidget#ToolGroup { background: transparent; }
QMenu#ToolboxMenu {
    background-color: #2D2D2D;
    border: 1px solid #4A4A4A;
    padding: 0px;
}

/* 顶栏图标按钮：无边框，悬停淡灰，选中亮蓝 */
QWidget#TopToolbar QToolButton#IconBtn {
    background: transparent;
    border: none;
    border-radius: 4px;
    padding: 0px;
}
QWidget#TopToolbar QToolButton#IconBtn:hover { background-color: #444444; }
QWidget#TopToolbar QToolButton#IconBtn:pressed { background-color: #3A3A3A; }
QWidget#TopToolbar QToolButton#IconBtn:checked { background-color: #2563EB; }
QWidget#TopToolbar QToolButton#IconBtn:disabled { background: transparent; }
QWidget#TopToolbar QToolButton#IconBtn::menu-indicator {
    image: none; width: 0px;
}

/* 顶栏半自动参数标签 */
QWidget#TopToolbar QLabel#ParamLabel {
    color: #B9C0C7;
    font-size: 11px;
}
QWidget#TopToolbar QLabel#ParamValue {
    color: #CCCCCC;
    font-size: 11px;
    qproperty-alignment: AlignCenter;
}

/* 数据加载按钮：图标 + 文字，扁平但可点击性明确 */
QWidget#TopToolbar QToolButton#TextBtn {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    color: #D8DBDF;
    font-size: 11px;
    padding: 0 9px;
}
QWidget#TopToolbar QToolButton#TextBtn:hover {
    background-color: #444444;
    border-color: #555555;
}
QWidget#TopToolbar QToolButton#TextBtn:pressed { background-color: #3A3A3A; }

/* 顶栏与工具箱下拉框：统一深色本体、列表和选中态 */
QWidget#TopToolbar QComboBox,
QFrame#ToolPanel QComboBox {
    background-color: #2D2D2D;
    border: 1px solid #555555;
    border-radius: 3px;
    color: #FFFFFF;
    padding: 2px 8px;
    font-size: 11px;
}
QWidget#TopToolbar QComboBox:hover,
QFrame#ToolPanel QComboBox:hover { border: 1px solid #0078D7; }
QWidget#TopToolbar QComboBox:focus,
QFrame#ToolPanel QComboBox:focus { border: 1px solid #0078D7; }
QWidget#TopToolbar QComboBox QAbstractItemView,
QFrame#ToolPanel QComboBox QAbstractItemView {
    background-color: #2D2D2D;
    border: 1px solid #555555;
    color: #FFFFFF;
    selection-background-color: #0078D7;
    selection-color: #FFFFFF;
    outline: none;
}
QWidget#TopToolbar QComboBox QAbstractItemView::item,
QFrame#ToolPanel QComboBox QAbstractItemView::item {
    min-height: 24px;
    padding-left: 8px;
}
QWidget#TopToolbar QComboBox QAbstractItemView::item:hover,
QFrame#ToolPanel QComboBox QAbstractItemView::item:hover {
    background-color: #444444;
}
/* 弹出列表的外层容器：弹窗是独立顶层窗口且为私有类，
   QSS 类型选择器命不中，容器本体在代码里直接上深色；
   这里只负责列表/滚动条等子控件 */
QFrame#DarkComboPopup QWidget { background-color: #2D2D2D; }
QFrame#DarkComboPopup QScrollBar:vertical {
    background: #2D2D2D;
    width: 8px;
    margin: 0;
    border: none;
}
QFrame#DarkComboPopup QScrollBar::handle:vertical {
    background: #4A4E53;
    min-height: 20px;
    border-radius: 3px;
}
QFrame#DarkComboPopup QScrollBar::add-line:vertical,
QFrame#DarkComboPopup QScrollBar::sub-line:vertical {
    height: 0;
    background: none;
}
QFrame#DarkComboPopup QScrollBar::add-page:vertical,
QFrame#DarkComboPopup QScrollBar::sub-page:vertical {
    background: #2D2D2D;
}

/* 工具箱下拉面板：与顶栏同色系，控件带细边框便于点击 */
QFrame#ToolPanel { background-color: #2D2D2D; }
QFrame#ToolPanel QLabel {
    color: #BFC4CA; background: transparent; font-size: 11px;
}
QFrame#ToolPanel QLabel#ToolPrefix { color: #7A8087; font-size: 10px; }
QFrame#ToolPanel QToolButton,
QFrame#ToolPanel QPushButton {
    background-color: #3A3A3A;
    border: 1px solid #4A4A4A;
    border-radius: 3px;
    color: #D8DBDF;
    font-size: 11px;
    padding: 0 6px;
}
QFrame#ToolPanel QToolButton:hover,
QFrame#ToolPanel QPushButton:hover {
    background-color: #444444; border-color: #5A5A5A;
}
QFrame#ToolPanel QToolButton:pressed,
QFrame#ToolPanel QPushButton:pressed { background-color: #333333; }
QFrame#ToolPanel QSpinBox {
    background-color: #3A3A3A;
    border: 1px solid #4A4A4A;
    border-radius: 3px;
    color: #E4E6E9;
    padding: 0 6px;
    font-size: 11px;
}
QFrame#ToolPanel QSpinBox:hover { border-color: #5A5A5A; }
QFrame#ToolPanel QSpinBox::up-button,
QFrame#ToolPanel QSpinBox::down-button { width: 0px; border: none; }

QFrame#ToolPanel QSlider { background: transparent; }
QFrame#ToolPanel QSlider::groove:horizontal {
    height: 4px; background: #45484D; border-radius: 2px;
}
QFrame#ToolPanel QSlider::sub-page:horizontal {
    background: #2563EB; border-radius: 2px;
}
QFrame#ToolPanel QSlider::handle:horizontal {
    width: 12px; margin: -4px 0; background: #D7DADE;
    border: none; border-radius: 6px;
}
QFrame#ToolPanel QSlider::handle:horizontal:hover { background: #FFFFFF; }
QFrame#ToolPanel QSlider::handle:horizontal:disabled { background: #6B7076; }

QFrame#ToolPanel QCheckBox {
    color: #C9CDD2; background: transparent; font-size: 11px; spacing: 5px;
}
QFrame#ToolPanel QCheckBox::indicator {
    width: 13px; height: 13px; border: 1px solid #5C6167;
    border-radius: 2px; background: #3A3A3A;
}
QFrame#ToolPanel QCheckBox::indicator:checked {
    background: #2563EB; border-color: #2563EB;
}

QScrollBar:horizontal {
    background: #2D2D2D;
    height: 8px;
    margin: 0;
    border: none;
}
QScrollBar::handle:horizontal {
    background: #45484D;
    min-width: 32px;
    border-radius: 3px;
}
QScrollBar::handle:horizontal:hover { background: #5C6167; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: none; }
"""


# ---------- 顶栏图标：内置 24x24 矢量线稿，不依赖外部图标资源 ----------
_ICON_IDLE = "#D6D9DD"
_ICON_ACTIVE = "#FFFFFF"
_ICON_DISABLED = "#6E7379"


def _glyph_pixmap(name: str, size: int, color: str) -> QPixmap:
    """按 24x24 设计稿把单色线稿绘制到 size×size 画布上。"""
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    p.scale(size / 24.0, size / 24.0)

    col = QColor(color)
    pen = QPen(col)
    pen.setWidthF(1.7)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)

    def poly(points):
        return QPolygonF([QPointF(x, y) for x, y in points])

    if name == "folder":                       # 打开影像文件
        p.drawPolygon(poly([
            (3.6, 19.2), (3.6, 6.2), (9.0, 6.2), (11.2, 8.8),
            (20.4, 8.8), (20.4, 19.2),
        ]))
    elif name == "layers":                     # DICOM 序列（多层切片）
        p.drawPolygon(poly([
            (12.0, 3.2), (20.6, 7.8), (12.0, 12.4), (3.4, 7.8),
        ]))
        p.drawPolyline(poly([(3.4, 12.0), (12.0, 16.6), (20.6, 12.0)]))
        p.drawPolyline(poly([(3.4, 16.2), (12.0, 20.8), (20.6, 16.2)]))
    elif name == "tag":                        # GT 标签
        path = QPainterPath(QPointF(12.4, 3.6))
        for pt in ((20.4, 3.6), (20.4, 11.6), (10.8, 21.2), (2.8, 13.2)):
            path.lineTo(QPointF(*pt))
        path.closeSubpath()
        p.drawPath(path)
        p.drawEllipse(QPointF(16.6, 7.4), 1.3, 1.3)
    elif name == "cursor":                     # 窗宽窗位：标准鼠标指针
        p.setPen(Qt.NoPen)
        p.setBrush(col)
        p.drawPolygon(poly([
            (6.2, 3.0), (18.6, 12.0), (12.7, 13.5),
            (15.7, 20.4), (13.0, 21.6), (10.0, 14.7), (6.2, 18.2),
        ]))
    elif name == "hand":                       # 平移：小手
        for x, top in ((8.6, 8.2), (11.4, 5.6), (14.2, 6.8), (17.0, 9.6)):
            p.drawLine(QPointF(x, 13.8), QPointF(x, top))
        palm = QPainterPath(QPointF(6.6, 12.0))
        palm.lineTo(6.6, 15.4)
        palm.cubicTo(6.6, 19.4, 9.4, 21.4, 12.8, 21.2)
        palm.cubicTo(16.2, 21.0, 18.2, 18.4, 18.2, 15.0)
        palm.lineTo(18.2, 10.8)
        p.drawPath(palm)
        thumb = QPainterPath(QPointF(6.6, 15.0))
        thumb.cubicTo(4.2, 14.4, 3.4, 12.2, 4.8, 10.6)
        p.drawPath(thumb)
    elif name == "pen":                        # 勾画：铅笔
        path = QPainterPath(QPointF(16.4, 3.0))
        path.lineTo(QPointF(21.0, 7.6))
        path.lineTo(QPointF(8.8, 19.8))
        path.lineTo(QPointF(3.0, 21.0))
        path.lineTo(QPointF(4.2, 15.2))
        path.closeSubpath()
        p.drawPath(path)
        p.drawLine(QPointF(14.0, 5.4), QPointF(18.6, 10.0))
    elif name == "eraser":                     # 橡皮
        p.drawPolygon(poly([
            (9.2, 5.6), (19.4, 15.8), (15.6, 19.6), (5.4, 9.4),
        ]))
        p.drawLine(QPointF(11.8, 8.2), QPointF(7.6, 12.4))
        p.drawLine(QPointF(6.6, 20.6), QPointF(20.6, 20.6))
    elif name == "scissors":                   # 清除测量：剪刀
        # 两片刀刃向上汇聚到中心枢轴
        p.drawLine(QPointF(5.0, 4.0), QPointF(12.0, 12.0))
        p.drawLine(QPointF(19.0, 4.0), QPointF(12.0, 12.0))
        # 剪刀尖外侧小横
        p.drawLine(QPointF(5.0, 4.0), QPointF(8.5, 5.5))
        p.drawLine(QPointF(19.0, 4.0), QPointF(15.5, 5.5))
        # 下方两个指环
        p.drawEllipse(QPointF(7.5, 17.5), 3.0, 3.0)
        p.drawEllipse(QPointF(16.5, 17.5), 3.0, 3.0)
    elif name == "gear":                       # 工具箱：齿轮
        pts = []
        for i in range(8):
            a = i * 45.0
            for ang in (a - 13, a, a + 13):
                t = math.radians(ang)
                pts.append((12 + 8.9 * math.cos(t), 12 + 8.9 * math.sin(t)))
            for ang in (a + 15, a + 23, a + 32):
                t = math.radians(ang)
                pts.append((12 + 6.3 * math.cos(t), 12 + 6.3 * math.sin(t)))
        p.drawPolygon(poly(pts))
        p.drawEllipse(QPointF(12, 12), 2.7, 2.7)
    elif name == "save":                       # 保存勾画：软盘
        p.drawPolyline(poly([
            (5.0, 4.0), (17.0, 4.0), (20.0, 7.0), (20.0, 20.0), (5.0, 20.0),
            (5.0, 4.0),
        ]))
        p.drawRect(QRectF(8.4, 4.2, 6.4, 4.4))     # 上部滑盖
        p.drawRect(QRectF(8.2, 13.0, 8.6, 6.8))    # 下部标签
    elif name == "refresh":                    # 重置：环形箭头
        p.drawArc(QRectF(4.8, 4.8, 14.4, 14.4), 60 * 16, 300 * 16)
        p.setPen(Qt.NoPen)
        p.setBrush(col)
        p.drawPolygon(poly([(16.8, 2.8), (20.6, 6.2), (15.2, 7.6)]))
    elif name in ("undo", "redo"):             # 撤销 / 重做：回转弯箭头
        mirror = name == "redo"

        def mx(v):
            return 24.0 - v if mirror else v

        p.drawLine(QPointF(mx(5.0), 9.2), QPointF(mx(9.0), 5.6))
        p.drawLine(QPointF(mx(5.0), 9.2), QPointF(mx(9.0), 12.8))
        p.drawLine(QPointF(mx(5.0), 9.2), QPointF(mx(13.0), 9.2))
        path = QPainterPath(QPointF(mx(13.0), 9.2))
        path.cubicTo(QPointF(mx(19.4), 9.4), QPointF(mx(19.8), 17.6),
                     QPointF(mx(13.4), 18.8))
        p.drawPath(path)
    elif name == "ruler":                    # 测量：直尺
        p.drawRoundedRect(QRectF(3.0, 7.0, 18.0, 10.0), 1.5, 1.5)
        for x in (6.5, 9.0, 11.5, 14.0, 16.5):      # 长刻度
            p.drawLine(QPointF(x, 7.0), QPointF(x, 10.5))
        for x in (7.75, 10.25, 12.75, 15.25):        # 短刻度
            p.drawLine(QPointF(x, 7.0), QPointF(x, 9.0))
    elif name == "probe":                    # 像素探针：吸管 + 十字
        # 十字准星（中心虚线 + 四个方向短箭头）
        pen = QPen(QColor(color))
        pen.setWidthF(1.3)
        pen.setCosmetic(True)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawLine(QPointF(12.0, 2.0), QPointF(12.0, 22.0))
        p.drawLine(QPointF(2.0, 12.0), QPointF(22.0, 12.0))
        # 中心圆点：探针取值点
        p.setBrush(QColor(color))
        p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(12.0, 12.0), 1.8, 1.8)
        # 吸管小三角形（右下角指向中心）
        p.setBrush(Qt.NoBrush)
        pen.setWidthF(1.5)
        p.setPen(pen)
        p.drawPolygon(QPolygonF([QPointF(18.5, 18.5),
                                 QPointF(21.5, 20.5),
                                 QPointF(19.5, 22.5)]))
    elif name == "angle":                    # 角度测量：两边 + 弧
        p.drawLine(QPointF(4.0, 20.0), QPointF(20.0, 20.0))
        p.drawLine(QPointF(4.0, 20.0), QPointF(15.0, 5.0))
        p.drawArc(QRectF(4.0, 12.0, 12.0, 12.0), 0, 53 * 16)
    elif name == "roi":                        # 乳腺 ROI：虚线矩形 + 中心点
        dash = QPen(col)
        dash.setWidthF(1.6)
        dash.setCosmetic(True)
        dash.setStyle(Qt.DashLine)
        p.setPen(dash)
        p.setBrush(Qt.NoBrush)
        p.drawRect(QRectF(3.4, 6.2, 17.2, 11.6))
        p.setBrush(col)
        p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(12.0, 12.0), 1.8, 1.8)
        p.setBrush(Qt.NoBrush)
    elif name == "tic":                        # TIC 曲线：折线 + 数据点
        pts = [(3.2, 17.6), (7.6, 12.0), (12.0, 14.6), (16.4, 7.4), (20.8, 4.8)]
        p.drawPolyline(poly(pts))
        p.setPen(Qt.NoPen)
        p.setBrush(col)
        for x, y in pts:
            p.drawEllipse(QPointF(x, y), 1.7, 1.7)
        p.setBrush(Qt.NoBrush)
    elif name == "stack":                    # 多期序列：三层叠放的切片
        for dy in (0.0, 4.0, 8.0):
            p.drawPolygon(poly([(4.0, 7.0 + dy), (12.0, 3.0 + dy),
                                (20.0, 7.0 + dy), (12.0, 11.0 + dy)]))
    elif name == "dropdown":                 # 下拉箭头（小 V 形）
        p.drawPolyline(poly([(6.5, 9.0), (12.0, 14.5), (17.5, 9.0)]))
    p.end()
    return pm


def _flat_icon(name: str, px: int = 24) -> QIcon:
    """生成带常态 / 选中 / 禁用三种状态的多尺寸图标。"""
    icon = QIcon()
    for scale in (1, 2):
        size = px * scale
        icon.addPixmap(_glyph_pixmap(name, size, _ICON_IDLE),
                       QIcon.Normal, QIcon.Off)
        icon.addPixmap(_glyph_pixmap(name, size, _ICON_ACTIVE),
                       QIcon.Normal, QIcon.On)
        icon.addPixmap(_glyph_pixmap(name, size, _ICON_DISABLED),
                       QIcon.Disabled, QIcon.Off)
    return icon


class _ViewCell(QFrame):
    """包裹单个视图的容器：负责捕获双击并上报，用于 2x2 <-> 全屏切换。

    内部只做几何包裹和事件过滤，绝不销毁/重建被包裹的视图对象（SliceView
    或 QtInteractor），从而不影响十字准星联动与 3D 平移旋转。
    """
    double_clicked = Signal()
    pressed = Signal()          # 按下即请求激活（绝不吃掉事件）

    # 分隔线 + 激活高亮：1px 暗灰常态，2px 亮蓝激活
    _CELL_QSS = """
    QFrame#ViewerCell {
        background-color: #000000;
        border: 1px solid #444444;
        margin: 0px;
        padding: 0px;
    }
    QFrame#ViewerCell[active="true"] {
        border: 2px solid #0078D7;
    }
    """

    def __init__(self, inner: QWidget, parent=None):
        super().__init__(parent)
        self._inner = inner
        self.mask = None                 # 格子级加载遮罩（仅 2D 使用）
        self.setObjectName("ViewerCell")
        self.setStyleSheet(self._CELL_QSS)
        # 固定给内部视图预留 2px，激活边框加粗时不改变图像几何尺寸。
        inner.setParent(self)
        inner.setGeometry(self.rect().adjusted(2, 2, -2, -2))
        # 3D 视图的实际鼠标事件落在 QtInteractor（inner 的子控件）上，
        # 只在 inner 上装过滤器会被 QtInteractor 吞掉。因此在 inner 及其
        # 所有后代上递归安装过滤器，保证双击一定能被捕获。
        self._install_filter_recursive(inner)
        # 不再设置“双击放大 / 恢复”悬浮提示；双击切换视图的功能本身保留

    def _install_filter_recursive(self, root: QWidget) -> None:
        """在 root 及其所有后代 QWidget 上安装事件过滤器。"""
        root.installEventFilter(self)
        root.setMouseTracking(True)
        for child in root.findChildren(QWidget):
            child.installEventFilter(self)
            child.setMouseTracking(True)

    @property
    def inner(self) -> QWidget:
        return self._inner

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._inner.setGeometry(self.rect().adjusted(2, 2, -2, -2))
        if self.mask is not None:
            self.mask.setGeometry(self.rect().adjusted(2, 2, -2, -2))

    def set_active(self, on: bool) -> None:
        """切换激活高亮：只改动态属性并重刷样式，不动内部控件。"""
        if self.property("active") == on:
            return
        self.setProperty("active", on)
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.MouseButtonPress:
            # 只发激活请求，随后照常 return False：事件继续传给 SliceView /
            # QtInteractor，调窗、平移、勾画、3D 旋转完全不受影响。
            self.pressed.emit()
        elif event.type() == QEvent.MouseButtonDblClick:
            self.double_clicked.emit()
            # 不 return True：让 QtInteractor/SliceView 继续处理双击，
            # 避免影响 3D 旋转或 2D 十字线交互。
        elif event.type() == QEvent.Wheel and not self.property("active"):
            # 未激活视图不响应滚轮（包含 3D 缩放）；点击事件绝不在此拦截。
            event.ignore()
            return True
        return super().eventFilter(obj, event)


class _LoadingMask(QWidget):
    """单个 2D 格子的加载遮罩：深灰底 + 旋转弧 + 提示文字。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._angle = 0
        self._text = "正在加载影像..."
        self._timer = QTimer(self)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self._tick)
        self.setAttribute(Qt.WA_StyledBackground, True)

    def set_text(self, text: str):
        self._text = text
        self.update()

    def showEvent(self, e):
        self._timer.start()
        super().showEvent(e)

    def hideEvent(self, e):
        self._timer.stop()
        super().hideEvent(e)

    def _tick(self):
        self._angle = (self._angle + 30) % 360
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor(0, 0, 0, 245))   # 纯黑，与影像背景一致

        cx, cy = self.width() / 2.0, self.height() / 2.0
        r = 14.0
        ring = QRectF(cx - r, cy - r - 16, 2 * r, 2 * r)
        pen = QPen(QColor(80, 80, 80))
        pen.setWidth(3)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(ring)

        pen = QPen(QColor(59, 130, 246))
        pen.setWidth(3)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        p.drawArc(ring, int(-self._angle * 16), int(90 * 16))

        font = QFont("Microsoft YaHei")
        font.setPixelSize(12)
        p.setFont(font)
        p.setPen(QColor(200, 200, 200))
        p.drawText(QRectF(0, cy + 8, self.width(), 22),
                   Qt.AlignCenter, self._text)
        p.end()


class MPRWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.ctrl = ViewerController(self)
        self._load_thread = None          # 当前病例异步加载线程
        self.multi_phase_data = []        # 多期序列数组列表 [P0, P1, …]，供 TIC 提取
        self._multi_phase_loading = False  # 本次加载是否为多期序列
        self._current_patient_id = None   # 当前已加载的病例 ID（防重复加载）
        self._pending_patient_id = None   # 正在加载的病例 ID
        # 最近 2 个病例的 Volume 内存缓存：切回时跳过磁盘读取，实现秒切
        self._case_cache = OrderedDict()
        self._case_cache_max = 2
        self._mask_thread = None          # 历史勾画后台补读线程
        self._pending_load_key = None     # 本次加载的缓存 key（path, image_type）
        self._t_load_start = None         # 本次切换计时起点
        # 3D 加载兜底：万一渲染管线异常导致 render_ready 没发出，也不能一直黑屏
        self._load3d_guard = QTimer(self)
        self._load3d_guard.setSingleShot(True)
        self._load3d_guard.setInterval(8000)
        self._load3d_guard.timeout.connect(self._hide_loading_3d)

        # 三个视图
        self.axial = SliceView(ViewerController.AXIAL, self.ctrl, "轴位 Axial")
        self.sagittal = SliceView(ViewerController.SAGITTAL, self.ctrl, "矢状位 Sagittal")
        self.coronal = SliceView(ViewerController.CORONAL, self.ctrl, "冠状位 Coronal")

        # ---------- 影像网格：2x2，1px 暗灰分隔线 + 激活亮蓝描边 ----------
        self.grid = QGridLayout()
        self.grid.setSpacing(2)          # 让 1px 边框不互相重叠，露出分隔线
        self.grid.setContentsMargins(0, 0, 0, 0)

        # 双击放大相关状态
        self._cells = {}                 # cell -> (row, col)
        self._fullscreen_cell = None
        self._active_cell = None

        def make_cell(inner, row, col, ignore_policy=False):
            cell = _ViewCell(inner)
            cell.setAttribute(Qt.WA_StyledBackground, True)
            cell.setMinimumSize(120, 120)
            if ignore_policy:
                # 3D 的 QtInteractor sizeHint 很大，用 Ignored 让网格均分
                cell.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
            cell.double_clicked.connect(
                lambda c=cell: self._toggle_fullscreen(c))
            cell.pressed.connect(
                lambda c=cell: self._set_active_cell(c))
            self._cells[cell] = (row, col)
            self.grid.addWidget(cell, row, col)
            return cell

        make_cell(self.axial, 0, 0)        # 左上：轴位
        make_cell(self.coronal, 0, 1)      # 右上：冠状位（对齐联影布局）
        make_cell(self.sagittal, 1, 0)     # 左下：矢状位（对齐联影布局）

        # 3D 视图内部真实控件（不重建，只在布局间移动）
        if _HAS_3D:
            try:
                inner_3d = VolumeRenderWidget(self.ctrl)
                self.render3d = inner_3d
            except Exception as e:
                inner_3d = QLabel(f"3D 面板构造失败\n{type(e).__name__}: {e}")
                inner_3d.setAlignment(Qt.AlignCenter)
                inner_3d.setStyleSheet("color:#9CA3AF; background:#000000;")
        else:
            inner_3d = QLabel("3D 视图不可用\n（pyvista / pyvistaqt 未安装）")
            inner_3d.setAlignment(Qt.AlignCenter)
            inner_3d.setStyleSheet("color:#9CA3AF; background:#000000;")
        self._3d_box = make_cell(inner_3d, 1, 1, ignore_policy=True)  # 右下：3D

        # 强制 2x2 绝对均分
        self.grid.setRowStretch(0, 1)
        self.grid.setRowStretch(1, 1)
        self.grid.setColumnStretch(0, 1)
        self.grid.setColumnStretch(1, 1)

        # 默认激活轴位视图（蓝框提示当前操作对象）
        self._set_active_cell(next(c for c in self._cells if c.inner is self.axial))

        # ---------- 顶部工具栏：联影式单行图标排 ----------
        def separator():
            line = QFrame()
            line.setObjectName("ToolSep")
            line.setFixedSize(1, 24)
            return line

        def prefix(text):
            lab = QLabel(text)
            lab.setObjectName("ToolPrefix")
            return lab

        def icon_button(name, tip, slot=None, checkable=False, px=24, size=32):
            """统一规格的图标按钮：24x24 图标 + 32x32 点击区。"""
            b = QToolButton()
            b.setObjectName("IconBtn")
            b.setIcon(_flat_icon(name, px))
            b.setIconSize(QSize(px, px))
            b.setToolTip(tip)
            b.setCheckable(checkable)
            b.setAutoRaise(True)
            b.setFixedSize(size, size)
            b.setCursor(Qt.PointingHandCursor)
            # 不抢焦点：避免空格键被按钮吃掉，保证 Space 平移快捷键可用
            b.setFocusPolicy(Qt.NoFocus)
            if slot is not None:
                b.clicked.connect(slot)
            return b

        def text_button(name, text, tip, slot):
            """图标 + 短文字：让“导入数据”的入口一眼可辨。"""
            b = QToolButton()
            b.setObjectName("TextBtn")
            b.setIcon(_flat_icon(name, 20))
            b.setIconSize(QSize(20, 20))
            b.setText(text)
            b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            b.setToolTip(tip)
            b.setAutoRaise(True)
            b.setFixedHeight(32)
            b.setCursor(Qt.PointingHandCursor)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(slot)
            return b

        def tool_group(*widgets, spacing=1):
            """把若干控件打包成一组，组内间距可控。"""
            box = QWidget()
            box.setObjectName("ToolGroup")
            lay = QHBoxLayout(box)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(spacing)
            for w in widgets:
                lay.addWidget(w)
            return box

        bar_body = QWidget()
        bar_body.setObjectName("ToolBody")
        bar_body.setAttribute(Qt.WA_StyledBackground, True)
        bar = QHBoxLayout(bar_body)
        bar.setContentsMargins(12, 0, 12, 0)
        bar.setSpacing(10)

        # 1) 数据加载：图标 + 文字，用途一目了然
        self.btn_nifti = text_button("folder", "NIfTI", "打开 NIfTI / NRRD 影像",
                                     self.open_volume)
        self.btn_dicom = text_button("layers", "DICOM", "打开 DICOM 序列目录",
                                     self.open_dicom)
        self.btn_gt = text_button("tag", "GT", "载入 GT 标签", self.load_gt)
        self.btn_multi = text_button(
            "stack", "多期", "加载多期序列：按住 Ctrl 多选 NIfTI（如 P0…P5），\n"
                            "默认显示 P0，TIC 分析使用全部期相", self.open_multi_phase)
        bar.addWidget(tool_group(self.btn_nifti, self.btn_dicom, self.btn_multi,
                                 self.btn_gt, spacing=2))
        bar.addWidget(separator())

        # 病灶状态 / 体积与工具箱：统一靠左，紧跟数据加载区
        self.lesion_status = QLabel("未加载病灶")
        self.lesion_status.setObjectName("LesionStatus")
        self.lesion_status.setToolTip("GT 病灶加载状态")
        self.tumor_volume_label = QLabel("-- cm³")
        self.tumor_volume_label.setObjectName("TumorVolume")
        self.tumor_volume_label.setToolTip("GT 病灶体积")
        self.ctrl.tumor_volume_changed.connect(self._on_tumor_volume)
        self.btn_toolbox = icon_button(
            "gear", "更多工具：切片滑块、笔刷、皮肤透明度、应用 3D、保存等")
        bar.addWidget(tool_group(self.lesion_status, self.tumor_volume_label,
                                 spacing=8))
        bar.addWidget(separator())

        # 2) 影像信息：未载入时整组隐藏，不显示空框和占位符
        self.series_combo = QComboBox()
        self.series_combo.setEnabled(False)
        self.series_combo.setFixedSize(150, 28)
        self.series_combo.currentIndexChanged.connect(self._on_series_changed)
        self.ctrl.volumes_changed.connect(self._sync_series_combo)
        self.slice_label = QLabel("--/--")
        self.slice_label.setObjectName("SliceLabel")
        self.slice_label.setToolTip("当前轴位切片：在影像上滚动鼠标滚轮切层")
        self.wl_value = QLabel("--")
        self.ww_value = QLabel("--")
        for lab in (self.wl_value, self.ww_value):
            lab.setObjectName("WindowValue")
            lab.setToolTip("在影像上按住鼠标右键拖动即可调整窗宽窗位")
        self.ctrl.window_changed.connect(self._sync_window_spins)

        # 重置统一由工具栏的“全部复位”完成，这里只显示数值
        self._meta_box = tool_group(
            self.series_combo, self.slice_label,
            prefix("WL"), self.wl_value, prefix("WW"), self.ww_value,
            spacing=6)
        self._meta_sep = separator()
        bar.addWidget(self._meta_box)
        bar.addWidget(self._meta_sep)

        self.slider = QSlider(Qt.Horizontal)     # 收进工具箱，主栏不占位
        self.slider.setEnabled(False)
        self.slider.setMinimumWidth(150)
        self.slider.valueChanged.connect(
            lambda v: self.ctrl.set_index(ViewerController.AXIAL, v))
        self.ctrl.slice_changed.connect(self._sync_slider)

        # 3) 交互工具：互斥图标组，选中亮蓝
        self._mode_btns = {}
        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        mode_box = QWidget()
        mode_box.setObjectName("ToolGroup")
        mode_lay = QHBoxLayout(mode_box)
        mode_lay.setContentsMargins(0, 0, 0, 0)
        mode_lay.setSpacing(1)
        for name, tip, mode in (
                ("cursor", "窗宽窗位 [W]：左键拖动调窗", InteractionMode.WINDOW),
                ("hand", "平移 [Space]：左键拖动图像", InteractionMode.PAN)):
            b = icon_button(name, tip, checkable=True)
            b.clicked.connect(lambda _=False, m=mode: self._set_mode(m))
            self._mode_group.addButton(b)
            self._mode_btns[mode] = b
            mode_lay.addWidget(b)

        # 勾画：主按钮（互斥，进入勾画模式）+ 下拉箭头（选 圆形笔刷/手绘/半自动）
        self.btn_paint = icon_button(
            "pen", "勾画病灶 [B]：圆形笔刷（左键拖动涂抹）\n"
                   "手绘轮廓：左键逐点勾勒边界，右键闭合自动填充，Esc 取消\n"
                   "灰度勾画/聚类勾画：悬停预览黄色轮廓，左键确认填充，右键/Esc 取消\n"
                   "点击右侧箭头切换勾画方式",
            checkable=True)
        self.btn_paint.clicked.connect(
            lambda: self._set_mode(InteractionMode.PAINT))
        self._mode_group.addButton(self.btn_paint)
        self._mode_btns[InteractionMode.PAINT] = self.btn_paint

        self._paint_menu = QMenu(self)
        self._act_shape_circle = self._paint_menu.addAction("圆形笔刷  Brush")
        self._act_shape_draw = self._paint_menu.addAction("手绘轮廓  Draw")
        # 自动勾勒（Trace）已从 UI 移除：实时计算慢、软组织边缘效果差；
        # 底层 trace 代码保留在 controller/slice_view，不再提供入口。
        self._act_shape_grow = self._paint_menu.addAction("灰度勾画（区域生长）")
        self._act_shape_kmeans = self._paint_menu.addAction("聚类勾画（K-Means）")
        for act, shape in (
                (self._act_shape_circle, "circle"),
                (self._act_shape_draw, "draw"),
                (self._act_shape_grow, "grow"),
                (self._act_shape_kmeans, "kmeans")):
            act.setCheckable(True)
            act.triggered.connect(
                lambda _=False, s=shape: self._set_brush_sub_mode(s))
        self._act_shape_circle.setChecked(True)   # 默认圆形笔刷，与 ctrl 默认一致

        btn_paint_arrow = icon_button("dropdown", "选择勾画方式", px=14)
        btn_paint_arrow.setFixedWidth(20)
        btn_paint_arrow.setMenu(self._paint_menu)
        btn_paint_arrow.setPopupMode(QToolButton.InstantPopup)

        paint_box = QWidget()
        paint_box.setObjectName("ToolGroup")
        play = QHBoxLayout(paint_box)
        play.setContentsMargins(0, 0, 0, 0)
        play.setSpacing(0)
        play.addWidget(self.btn_paint)
        play.addWidget(btn_paint_arrow)
        mode_lay.addWidget(paint_box)

        # 灰度容差滑动条：只在“灰度勾画”激活时出现在顶部工具栏，
        # 生长被限制在点击点周围约 128x128，容差越大越容易蔓延，需随手可调。
        self._grow_bar = QWidget()
        self._grow_bar.setObjectName("ToolGroup")
        glay = QHBoxLayout(self._grow_bar)
        glay.setContentsMargins(6, 0, 6, 0)
        glay.setSpacing(6)                  # 控件间留白，3D 跨层文字与层数框不贴在一起
        gt_label = QLabel("灰度容差")
        gt_label.setObjectName("ParamLabel")
        self.grow_tol_slider = QSlider(Qt.Horizontal)
        self.grow_tol_slider.setRange(5, 100)
        self.grow_tol_slider.setValue(int(self.ctrl.grow_tolerance))
        self.grow_tol_slider.setFixedWidth(100)   # 短滑块，不占顶栏剩余空间
        self.grow_tol_slider.setStyleSheet(_PARAM_SLIDER_QSS)
        self.grow_tol_slider.setToolTip(
            "区域生长灰度容差（默认 40）：与点击点灰度差在该范围内的相邻像素才会被纳入\n"
            "调大更容易把整个病灶连起来，调小可防止蔓延到脂肪；生长范围限 128x128")
        self.grow_tol_value = QLabel(str(int(self.ctrl.grow_tolerance)))
        self.grow_tol_value.setObjectName("ParamValue")
        self.grow_tol_value.setFixedWidth(26)     # 固定宽度，数字变化不顶歪后面 UI
        self.grow_tol_slider.valueChanged.connect(self._on_grow_slider)
        glay.addWidget(gt_label, 0, Qt.AlignVCenter)
        glay.addWidget(self.grow_tol_slider, 0, Qt.AlignVCenter)
        glay.addWidget(self.grow_tol_value, 0, Qt.AlignVCenter)

        # 3D 跨层生长：勾选后点击病灶会沿层法向上下扩散（后台线程计算）
        self.grow_3d_cb = QCheckBox("3D 跨层生长")
        self.grow_3d_cb.setStyleSheet("""
            QCheckBox {
                color: #CCCCCC;
                background: transparent;
                font-family: "Microsoft YaHei";
                font-size: 12px;
                spacing: 6px;
            }
            QCheckBox::indicator {
                width: 14px;
                height: 14px;
                border: 1px solid #666666;
                background-color: #2D2D2D;
                border-radius: 3px;
            }
            QCheckBox::indicator:hover { border: 1px solid #0078D7; }
            QCheckBox::indicator:checked {
                background-color: #0078D7;
                border: 1px solid #0078D7;
                image: url(CHECK_ICON_PATH);
            }
        """.replace("CHECK_ICON_PATH", _WHITE_CHECK_ICON))
        self.grow_3d_cb.setToolTip(
            "勾选后点击病灶：沿 Z 轴向上下相邻切片继续区域生长\n"
            "层数受右侧数值与 12mm 物理厚度（按层间距换算）双重限制\n"
            "后台线程计算不卡界面，多层结果作为一步操作可 Ctrl+Z 撤回")
        self.grow_3d_cb.toggled.connect(self.ctrl.set_grow_3d)
        self.grow_3d_layers = _DarkSpinBox()
        self.grow_3d_layers.setRange(1, 5)
        self.grow_3d_layers.setValue(int(self.ctrl.grow_3d_layers))
        # 右侧 padding 与按钮各占 16px，56px 总宽才能保留完整数字区域。
        self.grow_3d_layers.setFixedSize(56, 24)
        self.grow_3d_layers.setAlignment(Qt.AlignCenter)
        self.grow_3d_layers.setButtonSymbols(QAbstractSpinBox.UpDownArrows)
        # 局部覆盖全局浅色主题；右侧 16px 预留给上下按钮。
        self.grow_3d_layers.setStyleSheet(
            "QSpinBox{"
            "background-color:#2D2D2D;color:#FFFFFF;border:1px solid #444444;"
            "border-radius:4px;padding:1px 4px;padding-right:16px;"
            "font-family:'Microsoft YaHei';font-size:12px;"
            "selection-color:#FFFFFF;selection-background-color:#0078D7;}"
            "QSpinBox:hover{border:1px solid #0078D7;}"
            "QSpinBox:focus{background-color:#2D2D2D;color:#FFFFFF;"
            "border:1px solid #0078D7;}"
            "QSpinBox::up-button,QSpinBox::down-button{"
            "background-color:#3A3A3A;border:none;width:16px;subcontrol-origin:border;}"
            "QSpinBox::up-button{subcontrol-position:top right;"
            "border-top-right-radius:3px;border-bottom:1px solid #2D2D2D;}"
            "QSpinBox::down-button{subcontrol-position:bottom right;"
            "border-bottom-right-radius:3px;}"
            "QSpinBox::up-button:hover,QSpinBox::down-button:hover{"
            "background-color:#555555;}"
            "QSpinBox::up-arrow,QSpinBox::down-arrow{width:8px;height:8px;}")
        self.grow_3d_layers.setToolTip("跨层层数（向上/向下各自的最大层数，1~5）")
        self.grow_3d_layers.valueChanged.connect(self.ctrl.set_grow_3d_layers)
        glay.addWidget(self.grow_3d_cb, 0, Qt.AlignVCenter)
        glay.addWidget(self.grow_3d_layers, 0, Qt.AlignVCenter)
        self._grow_bar.setVisible(False)     # 默认圆形笔刷，不占顶栏
        mode_lay.addWidget(self._grow_bar)

        # 聚类数 K 顶栏滑块：只在“聚类勾画”激活时出现，
        # 与灰度容差滑块并列，医生不用进齿轮就能调参
        self._kmeans_bar = QWidget()
        self._kmeans_bar.setObjectName("ToolGroup")
        klay = QHBoxLayout(self._kmeans_bar)
        klay.setContentsMargins(6, 0, 6, 0)
        klay.setSpacing(4)
        kk_label = QLabel("聚类数 K")
        kk_label.setObjectName("ParamLabel")
        self.kmeans_top_slider = QSlider(Qt.Horizontal)
        self.kmeans_top_slider.setRange(2, 6)
        self.kmeans_top_slider.setValue(int(self.ctrl.kmeans_k))
        self.kmeans_top_slider.setFixedWidth(90)
        self.kmeans_top_slider.setStyleSheet(_PARAM_SLIDER_QSS)
        self.kmeans_top_slider.setToolTip(
            "K-Means 聚类数（2~6）：越大越容易把背景/脂肪/病灶分开；\n"
            "ROI 128x128 + 种子连通域 + 灰度过滤，防止误吞其它器官")
        self.kmeans_top_value = QLabel(str(int(self.ctrl.kmeans_k)))
        self.kmeans_top_value.setObjectName("ParamValue")
        self.kmeans_top_value.setFixedWidth(20)
        self.kmeans_top_slider.valueChanged.connect(self._on_kmeans_top)
        klay.addWidget(kk_label, 0, Qt.AlignVCenter)
        klay.addWidget(self.kmeans_top_slider, 0, Qt.AlignVCenter)
        klay.addWidget(self.kmeans_top_value, 0, Qt.AlignVCenter)
        self._kmeans_bar.setVisible(False)
        mode_lay.addWidget(self._kmeans_bar)

        # 橡皮：复合工具 —— 主按钮执行当前子模式（默认清除画笔），右侧小三角下拉切换
        # 与画笔 / 测量保持一致：主按钮 + 独立小箭头按钮，整体包在 ToolGroup 里
        self.btn_erase = icon_button(
            "eraser",
            "清除画笔 [E]：按笔刷半径擦除 Mask\n点击右侧箭头切换：清除画笔 / 清除测量",
            checkable=True)
        self.btn_erase.clicked.connect(self._on_erase_clicked)
        self._mode_group.addButton(self.btn_erase)
        self._mode_btns[InteractionMode.ERASE] = self.btn_erase

        self._erase_menu = QMenu(self)
        self._act_erase_mask = self._erase_menu.addAction("清除画笔  Erase Mask")
        self._act_erase_measure = self._erase_menu.addAction("清除测量  Erase Measurement")
        self._act_erase_mask.setCheckable(True)
        self._act_erase_measure.setCheckable(True)
        self._act_erase_mask.setChecked(True)
        self._act_erase_mask.triggered.connect(lambda: self._set_erase_sub_mode("mask"))
        self._act_erase_measure.triggered.connect(lambda: self._set_erase_sub_mode("measure"))

        btn_erase_arrow = icon_button("dropdown", "选择清除方式", px=14)
        btn_erase_arrow.setFixedWidth(20)
        btn_erase_arrow.setMenu(self._erase_menu)
        btn_erase_arrow.setPopupMode(QToolButton.InstantPopup)

        erase_box = QWidget()
        erase_box.setObjectName("ToolGroup")
        elay = QHBoxLayout(erase_box)
        elay.setContentsMargins(0, 0, 0, 0)
        elay.setSpacing(0)
        elay.addWidget(self.btn_erase)
        elay.addWidget(btn_erase_arrow)
        mode_lay.addWidget(erase_box)
        # 测量：主按钮（互斥，进入测量模式）+ 下拉箭头（选 Probe / Line / Angle）
        self.btn_measure = icon_button(
            "probe", "像素探针 [M]：鼠标悬浮读取 HU 值与切片坐标\n"
                     "点击右侧箭头切换：像素探针 / 直线测距 / 角度测量",
            checkable=True)
        self.btn_measure.clicked.connect(self._on_measure_clicked)
        self._mode_group.addButton(self.btn_measure)
        self._mode_btns[InteractionMode.MEASURE] = self.btn_measure

        self._measure_menu = QMenu(self)
        self._act_measure_probe = self._measure_menu.addAction("像素探针  Probe")
        self._act_measure_line = self._measure_menu.addAction("直线测距  Line")
        self._act_measure_angle = self._measure_menu.addAction("角度测量  Angle")
        self._act_measure_probe.setCheckable(True)
        self._act_measure_line.setCheckable(True)
        self._act_measure_angle.setCheckable(True)
        self._act_measure_probe.setChecked(True)
        self._act_measure_probe.triggered.connect(
            lambda: self._set_measure_sub_mode("probe"))
        self._act_measure_line.triggered.connect(
            lambda: self._set_measure_sub_mode("line"))
        self._act_measure_angle.triggered.connect(
            lambda: self._set_measure_sub_mode("angle"))

        btn_measure_arrow = icon_button("dropdown", "选择测量方式", px=14)
        btn_measure_arrow.setFixedWidth(20)
        btn_measure_arrow.setMenu(self._measure_menu)
        btn_measure_arrow.setPopupMode(QToolButton.InstantPopup)

        measure_box = QWidget()
        measure_box.setObjectName("ToolGroup")
        mlay = QHBoxLayout(measure_box)
        mlay.setContentsMargins(0, 0, 0, 0)
        mlay.setSpacing(0)
        mlay.addWidget(self.btn_measure)
        mlay.addWidget(btn_measure_arrow)
        mode_lay.addWidget(measure_box)

        # ROI：主按钮（互斥，进入 ROI 模式）+ 下拉箭头（矩形 / 圆形）
        self.btn_roi = icon_button(
            "roi", "ROI 选择（矩形）：按住左键拖拽画矩形 ROI，供 TIC 分析\n"
                   "点击右侧箭头切换：矩形 ROI / 圆形 ROI",
            checkable=True)
        self.btn_roi.clicked.connect(self._on_roi_clicked)
        self._mode_group.addButton(self.btn_roi)
        self._mode_btns[InteractionMode.ROI] = self.btn_roi

        self._roi_menu = QMenu(self)
        self._act_roi_rect = self._roi_menu.addAction("矩形 ROI")
        self._act_roi_circle = self._roi_menu.addAction("圆形 ROI")
        self._act_roi_rect.setCheckable(True)
        self._act_roi_circle.setCheckable(True)
        self._act_roi_rect.setChecked(True)
        self._act_roi_rect.triggered.connect(lambda: self._set_roi_shape("rect"))
        self._act_roi_circle.triggered.connect(lambda: self._set_roi_shape("circle"))

        btn_roi_arrow = icon_button("dropdown", "选择 ROI 形状", px=14)
        btn_roi_arrow.setFixedWidth(20)
        btn_roi_arrow.setMenu(self._roi_menu)
        btn_roi_arrow.setPopupMode(QToolButton.InstantPopup)

        roi_box = QWidget()
        roi_box.setObjectName("ToolGroup")
        rlay = QHBoxLayout(roi_box)
        rlay.setContentsMargins(0, 0, 0, 0)
        rlay.setSpacing(0)
        rlay.addWidget(self.btn_roi)
        rlay.addWidget(btn_roi_arrow)
        mode_lay.addWidget(roi_box)

        self._mode_btns[InteractionMode.WINDOW].setChecked(True)
        bar.addWidget(mode_box)
        bar.addWidget(separator())

        # 4) 撤销 / 重做 / 全部复位
        self.btn_undo = icon_button("undo", "撤销 [Ctrl+Z]", self.ctrl.undo)
        self.btn_redo = icon_button("redo", "重做 [Ctrl+Y]", self.ctrl.redo)
        self.btn_reset_all = icon_button(
            "refresh", "全部复位：窗宽窗位 / 切片 / 视图回到初始状态"
                       "\n（不影响已勾画的 Mask）", self._reset_all)
        self.btn_save = icon_button(
            "save", "保存勾画：合并 Base + Edit 写入 masks/ 病例目录，\n"
                    "切回该病例时自动载入", self.save_mask)
        bar.addWidget(tool_group(self.btn_undo, self.btn_redo,
                                 self.btn_reset_all, self.btn_save, spacing=4))
        # TIC 分析：独立入口，点击后按已绘 ROI 出图并自动分型
        self.btn_tic = icon_button(
            "tic", "TIC 分析：按已绘制的 ROI 生成时间-信号强度曲线，并自动分型\n"
                   "（I 流入型 / II 平台型 / III 流出型）", self._show_tic)
        bar.addWidget(tool_group(self.btn_tic, spacing=4))
        bar.addWidget(separator())
        # 工具箱独自成组，紧邻分隔线
        bar.addWidget(self.btn_toolbox)
        bar.addWidget(separator())

        # 5) 状态提示与病灶体积：全部并入图标行，不再占用独立高度
        self.busy_label = QLabel("⏳ 正在更新 3D…")
        self.busy_label.setObjectName("BusyStatus")
        self.busy_label.setFixedHeight(28)
        self.busy_label.setVisible(False)
        self.ctrl.busy_changed.connect(self.busy_label.setVisible)
        self.ctrl.grow3d_busy.connect(self._on_grow3d_busy)
        self.seg_status = QLabel("")
        self.seg_status.setObjectName("SegStatus")
        self.seg_status.setFixedHeight(28)
        self.seg_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        bar.addWidget(self.busy_label)
        bar.addWidget(self.seg_status, 1)

        # 7) 工具箱：笔刷 / 皮肤透明度 / 应用 3D / 保存等低频操作全部收纳
        self.lesion_slider = QSlider(Qt.Horizontal)
        self.lesion_slider.setRange(5, 100)
        self.lesion_slider.setValue(int(round(self.ctrl.skin_opacity * 100)))
        self.lesion_slider.setFixedWidth(90)
        self.lesion_slider.setToolTip(
            "皮肤透明度：调低可更清楚地看到内部的红色肿瘤")
        self.lesion_value = QLabel(f"{self.lesion_slider.value()}%")
        self.lesion_value.setFixedWidth(32)
        self.lesion_slider.valueChanged.connect(self._on_skin_slider)
        self.brush_spin = QSpinBox()
        self.brush_spin.setRange(1, 40)
        self.brush_spin.setValue(self.ctrl.brush_radius)
        self.brush_spin.setFixedSize(48, 26)
        self.brush_spin.setToolTip("笔刷 / 橡皮半径（共用同一数值，像素）")
        self.brush_spin.valueChanged.connect(
            lambda v: setattr(self.ctrl, "brush_radius", v))
        self.xray_cb = QCheckBox("透视")
        self.xray_cb.setToolTip(
            "勾选后乳腺外壳几乎透明（约 3%），可 360° 无死角观察肿瘤的空间形态")
        self.xray_cb.toggled.connect(self._on_xray_toggled)
        # 半自动勾画参数（灰度容差 / 聚类数 K）均已移到顶栏滑块，工具箱不再保留
        self.show_mask_2d_cb = QCheckBox("2D")
        self.show_mask_2d_cb.setToolTip("在 2D 视图显示病灶叠加（不影响 3D）")
        self.show_mask_2d_cb.setChecked(self.ctrl.show_mask_2d)
        self.show_mask_2d_cb.toggled.connect(self.ctrl.set_show_mask_2d)

        btn_apply = QPushButton("应用 3D")
        btn_apply.setToolTip("应用 2D 勾画并更新 3D（拖动时不会自动重建）")
        btn_apply.setFixedSize(66, 26)
        btn_apply.clicked.connect(self._apply_3d_with_hint)
        btn_clear = QPushButton("清除")
        btn_clear.setToolTip(
            "测量模式：可选择清除全部测量或只清除选中的一条\n"
            "勾画模式：只清除画笔/橡皮修改，GT 病灶始终保留")
        btn_clear.setFixedSize(48, 26)
        btn_clear.clicked.connect(lambda: self._on_clear_clicked(btn_clear))

        panel = QFrame()
        # 工具箱面板使用独立 objectName，命中 _TOOLBAR_QSS 里的 #ToolPanel 规则
        panel.setObjectName("ToolPanel")
        panel.setAttribute(Qt.WA_StyledBackground, True)
        panel_lay = QVBoxLayout(panel)
        panel_lay.setContentsMargins(10, 8, 10, 8)
        panel_lay.setSpacing(7)

        def panel_row(*widgets):
            row = QHBoxLayout()
            row.setSpacing(6)
            for w in widgets:
                row.addWidget(w)
            row.addStretch(1)
            panel_lay.addLayout(row)

        panel_row(prefix("切片"), self.slider)
        panel_row(prefix("笔刷/橡皮"), self.brush_spin)

        panel_row(prefix("皮肤"), self.lesion_slider, self.lesion_value,
                  self.xray_cb, self.show_mask_2d_cb)
        panel_row(btn_apply, btn_clear)

        self.toolbox_menu = QMenu(self)
        self.toolbox_menu.setObjectName("ToolboxMenu")
        panel_action = QWidgetAction(self.toolbox_menu)
        panel_action.setDefaultWidget(panel)
        self.toolbox_menu.addAction(panel_action)
        self.btn_toolbox.setMenu(self.toolbox_menu)
        self.btn_toolbox.setPopupMode(QToolButton.InstantPopup)

        self.ctrl.history_changed.connect(self._sync_history_buttons)
        self._sync_history_buttons()

        # 全局快捷键：W 窗宽 / Space 平移 / B 画笔 / E 橡皮 / M 测量 / Ctrl+Z 撤销 / Ctrl+Y 重做
        self._shortcuts = []
        for keys, handler in (
                ("W", lambda: self._set_mode(InteractionMode.WINDOW)),
                ("Space", lambda: self._set_mode(InteractionMode.PAN)),
                ("B", lambda: self._set_mode(InteractionMode.PAINT)),
                ("E", lambda: self._set_mode(InteractionMode.ERASE)),
                ("M", self._on_measure_clicked),
                ("Ctrl+Z", self.ctrl.undo),
                ("Ctrl+Y", self.ctrl.redo)):
            sc = QShortcut(QKeySequence(keys), self)
            sc.activated.connect(handler)
            self._shortcuts.append(sc)

        # 横向滚动兜底：窗口过窄时出现滚动条，而不是把控件挤变形
        self._tool_scroll = QScrollArea()
        self._tool_scroll.setObjectName("ToolScroll")
        self._tool_scroll.setWidget(bar_body)
        self._tool_scroll.setWidgetResizable(True)
        self._tool_scroll.setFrameShape(QFrame.NoFrame)
        self._tool_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._tool_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._tool_scroll.viewport().setObjectName("ToolViewport")

        # 状态条：忙碌提示 / 勾画提示（病灶状态已并入右侧体积区）
        for view in (self.axial, self.sagittal, self.coronal):
            view.status.connect(self._on_view_status)

        # 顶部工具栏：单行 40px，影像区紧随其后
        toolbar = QWidget()
        toolbar.setObjectName("TopToolbar")
        toolbar.setAttribute(Qt.WA_StyledBackground, True)
        toolbar.setFixedHeight(40)
        tb_lay = QVBoxLayout(toolbar)
        tb_lay.setContentsMargins(0, 0, 0, 0)
        tb_lay.setSpacing(0)
        tb_lay.addWidget(self._tool_scroll)

        # 影像区：纯黑、无边框、无缝拼接
        grid_host = QWidget()
        grid_host.setObjectName("ViewerGrid")
        grid_host.setAttribute(Qt.WA_StyledBackground, True)
        grid_host.setLayout(self.grid)
        self._grid_host = grid_host

        # 加载遮罩：四个格子统一覆盖。3D 格在加载期间隐藏 QtInteractor，
        # 让 Qt 遮罩正常显示（原生窗口无法被 QWidget 覆盖）。
        self._loading_masks = {}
        self._mask_3d = None
        for cell in self._cells:
            m = _LoadingMask(cell)
            m.setGeometry(cell.rect().adjusted(2, 2, -2, -2))
            m.hide()
            cell.mask = m
            self._loading_masks[cell] = m
            if not isinstance(cell.inner, SliceView):
                self._mask_3d = m
        self.ctrl.volume_changed.connect(self._show_loading_3d)
        if getattr(self, "render3d", None) is not None:
            self.render3d.render_ready.connect(self._hide_loading_3d)

        main_col = QWidget()
        col = QVBoxLayout(main_col)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        col.addWidget(toolbar)
        col.addWidget(grid_host, 1)

        # 左侧病例抽屉：折叠条 + 病例列表
        self.sidebar = PatientSidebar(self)
        self.sidebar.patient_activated.connect(self._on_patient_activated)
        self.sidebar.collapse_requested.connect(self._toggle_sidebar)
        self.btn_side_toggle = QToolButton()
        self.btn_side_toggle.setText("‹")
        self.btn_side_toggle.setToolTip("折叠 / 展开病例列表")
        self.btn_side_toggle.setFixedWidth(20)
        self.btn_side_toggle.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        self.btn_side_toggle.setCursor(Qt.PointingHandCursor)
        self.btn_side_toggle.setStyleSheet(
            "QToolButton { background:#1E1E1E; color:#C9CDD2; border:none;"
            " border-right:1px solid #3A3A3A; font-size:15px; padding:0px; }"
            "QToolButton:hover { background:#2563EB; color:#FFFFFF; }")
        self.btn_side_toggle.clicked.connect(self._toggle_sidebar)

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self.btn_side_toggle)
        root.addWidget(self.sidebar)
        root.addWidget(main_col, 1)

        # 深色下拉弹窗是独立顶层窗口的私有容器类，QSS 类型选择器无法命中本体，
        # 这里直接给弹窗上深色，避免四周出现浅色包边。
        for combo in (self.series_combo,):
            popup = combo.view().window()
            popup.setObjectName("DarkComboPopup")
            popup.setStyleSheet(
                "background-color: #2D2D2D; border: 1px solid #555555;")

        self.setStyleSheet(_TOOLBAR_QSS)
        self._sync_meta_visibility()

    # ---------- 病例抽屉 ----------

    def _toggle_sidebar(self):
        show = not self.sidebar.isVisible()
        self.sidebar.setVisible(show)
        self.btn_side_toggle.setText("‹" if show else "›")

    def _on_patient_activated(self, path: str, image_type: str, patient_id=None):
        """双击病例：已在阅片的同一病例直接忽略，保护当前窗宽窗位与 Mask。"""
        if patient_id is not None and patient_id == self._current_patient_id:
            print("[加载] 该病例已在阅片中（内存已就绪，无需读盘）", flush=True)
            self._flash_status("该病例已在阅片中（内存已就绪）")
            return
        self._start_async_load(path, image_type, patient_id)

    def _flash_status(self, text: str, msec: int = 2000):
        """轻量状态提示：优先用主窗口状态栏，没有就静默忽略。"""
        try:
            win = self.window()
            bar = win.statusBar() if hasattr(win, "statusBar") else None
            if bar is not None:
                bar.showMessage(text, msec)
        except Exception:
            pass

    # ---------- 病例异步加载 ----------

    def _start_async_load(self, path: str, image_type: str, patient_id=None):
        if not path:
            return
        if self._load_thread is not None and self._load_thread.isRunning():
            return                      # 正在加载，忽略重复双击
        self._multi_phase_loading = False
        # 切换病例前先确认未保存的勾画，避免误丢
        if not self._confirm_unsaved_before_switch():
            return
        self._pending_patient_id = patient_id
        key = (path, (image_type or "").strip())
        cached = self._case_cache.get(key)
        if cached is not None:
            self._case_cache.move_to_end(key)   # LRU：命中即刷新最近使用顺序
            print("[加载] LRU 缓存命中：%s（跳过读盘）" % (key,), flush=True)
            self._flash_status("缓存命中，正在恢复…")
        self._pending_load_key = key
        self._t_load_start = time.perf_counter()

        # 1) 先上遮罩并强制立即绘制：点击瞬间就要有反馈，不能被后面的回收工作拖住
        self._show_loading(True)
        for mask in self._loading_masks.values():
            mask.repaint()
        # 2) 再回收上一个病例（可能涉及 GPU 清理），此时遮罩已经在屏幕上
        self._release_previous_case()

        t = VolumeLoadThread(path, image_type, preloaded=cached, parent=self)
        t.meta_ready.connect(self._on_load_meta)
        t.loaded.connect(self._on_load_done)
        t.failed.connect(self._on_load_failed)
        t.finished.connect(self._on_load_finished)
        self._load_thread = t
        t.start()
        # 3) 垃圾回收延后到事件循环空闲时，避免阻塞“遮罩已出现”之后的首次绘制
        QTimer.singleShot(0, gc.collect)

    def _on_load_meta(self, meta: dict):
        """像素还没读完，先用文件头里的患者信息填充加载遮罩文字。"""
        if self._load_thread is None:
            return
        parts = [meta.get("0010|0020", ""), meta.get("0008|0020", "")]
        text = " · ".join(p for p in parts if p)
        if text:
            text = "正在读取：" + text
        else:
            text = "正在读取影像…"
        render = getattr(self, "render3d", None)
        for cell, m in self._loading_masks.items():
            if cell.inner is not render:
                m.set_text(text)

    def _on_load_done(self, payload):
        """加载线程返回：先让 2D 秒出，再补 Mask、再交给 3D 后台构建。"""
        try:
            vols = list(payload["volumes"])
            cached = bool(payload.get("cached"))
            # 先登记病例 ID：3D 模式按病例记忆，volume_changed 触发时需要它
            self._current_patient_id = self._pending_patient_id
            self.ctrl.current_patient_id = self._pending_patient_id
            # 2D 数据准备（纯内存赋值 + 索引，毫秒级）——必须在撤遮罩前完成
            t0 = time.perf_counter()
            # 多期序列：先命名 P0…Pn 并缓存完整数组列表（TIC 提取用），再交给视图显示 P0
            if self._multi_phase_loading:
                for i, v in enumerate(vols):
                    name = v.name or ""
                    if not name.startswith("P%d" % i):   # 文件名已含 P0/P1… 时不重复加前缀
                        v.name = ("P%d %s" % (i, name)) if name else ("P%d" % i)
                self.multi_phase_data = [v.data for v in vols]
                print("[多期] 已缓存 %d 期序列：%s"
                      % (len(vols), [v.name for v in vols]), flush=True)
                self._multi_phase_loading = False
            self.ctrl.set_volumes(vols)
            t_2d = time.perf_counter() - t0
            self._sync_window_spins()
            self.ctrl.has_unsaved_changes = False   # 刚载入，视为无改动
        except Exception as e:
            self._hide_loading()
            QMessageBox.critical(self, "加载失败", "%s: %s" % (type(e).__name__, e))
            return

        # 2D 已就绪：立刻撤掉三个 2D 遮罩；3D 格子继续转圈直到渲染完成
        self._hide_loading_2d()
        if getattr(self, "render3d", None) is None:
            self._hide_loading_3d()     # 没有 3D 面板（缺依赖/构造失败）直接撤罩

        # 写入 LRU 缓存（Volume 对象整体复用，切回时不再读盘）
        if self._pending_load_key is not None:
            self._case_cache[self._pending_load_key] = vols
            self._case_cache.move_to_end(self._pending_load_key)
            while len(self._case_cache) > self._case_cache_max:
                self._case_cache.popitem(last=False)

        # 历史勾画改为后台补读，不再阻塞 2D 首帧
        self._start_mask_load(self._current_patient_id)

        total = (time.perf_counter() - self._t_load_start
                 if self._t_load_start is not None else 0.0)
        print("[加载] 读取文件耗时：%.2fs%s -> 计算窗宽窗位耗时：%.2fs"
              " -> 2D切片生成耗时：%.3fs -> 总计（2D就绪）：%.2fs"
              % (payload["read_s"], "（缓存命中，跳过读盘）" if cached else "",
                 payload["window_s"], t_2d, total), flush=True)

    def _start_mask_load(self, patient_id):
        """2D 出图后，在后台补读历史勾画，读完再挂到匹配序列。"""
        if not patient_id:
            return
        t = MaskLoadThread(patient_id, self)
        t.loaded.connect(lambda mask: self._on_mask_loaded(patient_id, mask))
        t.failed.connect(lambda msg: print("[Mask] 读取失败：%s" % msg, flush=True))
        t.finished.connect(t.deleteLater)
        self._mask_thread = t
        t.start()

    def _on_mask_loaded(self, patient_id, payload):
        """历史勾画/测量已在后台读完：挂载并刷新，且不标记未保存。"""
        self._mask_thread = None
        if patient_id != self._current_patient_id:
            return                      # 已切到别的病例，丢弃过期结果
        if not isinstance(payload, dict):
            payload = {"mask": payload, "measurements": None}
        # 载入历史数据不应被标记为“未保存”，先记下用户是否有新编辑
        had_edits = self.ctrl.has_unsaved_changes

        mask = payload.get("mask")
        if mask is not None:
            target = next((v for v in self.ctrl.volumes
                           if v.data.shape == mask.shape), None)
            if target is not None:
                target.edit_mask = mask
                self.ctrl.mask_edited.emit()        # 2D 叠加层刷新
                self.ctrl.mask_changed.emit()       # 3D 病灶叠加
                print("[Mask] 已载入历史勾画（后台补加载）", flush=True)
            else:
                print("[Mask] 尺寸与影像不一致，已忽略", flush=True)

        meas = payload.get("measurements")
        if meas:
            self.ctrl.set_measurements(meas)        # 只刷新 2D，不标记未保存
            total = sum(len(v) for v in meas.values()
                        if isinstance(v, list))
            print("[测量] 已载入历史测量 %d 条（后台补加载）" % total,
                  flush=True)
        elif mask is None:
            print("[Mask] 未找到历史勾画：%s" % patient_id, flush=True)
            self._flash_status("未找到历史勾画")

        self.ctrl.has_unsaved_changes = had_edits

    def _on_load_failed(self, message: str):
        self._hide_loading()
        self._current_patient_id = None          # 失败后允许重试
        QMessageBox.critical(self, "加载失败",
                             "该病例的影像无效或为空：\n%s" % message)

    def _on_load_finished(self):
        self._multi_phase_loading = False   # 成功/失败都复位，避免污染下一次加载
        if self._load_thread is not None:
            self._load_thread.deleteLater()
            self._load_thread = None

    # ---------- Mask 持久化：按病例 ID 存到 masks/{ID}_mask.nii.gz ----------

    def _ensure_mask_loaded_sync(self):
        """保存前的兜底：历史 Mask / 测量还在后台读时，同步补齐一次。"""
        path = io.mask_file_for(self._current_patient_id)
        if path and os.path.isfile(path):
            try:
                mask = io.read_mask_nifti(path)
            except Exception as e:
                print("[Mask] 保存前同步读取失败：%s" % e, flush=True)
            else:
                target = next((v for v in self.ctrl.volumes
                               if v.data.shape == mask.shape), None)
                if target is not None and target.edit_mask is None:
                    target.edit_mask = mask
        # 测量同理：内存里还没有就先从磁盘补，避免保存时把旧测量覆盖成空
        if not self.ctrl.has_any_measurements():
            meas_path = io.measurements_file_for(self._current_patient_id)
            if meas_path and os.path.isfile(meas_path):
                data = io.load_measurements(meas_path)
                if data:
                    self.ctrl.set_measurements(data)

    def _save_current_mask(self) -> bool:
        """把当前病例的合并 Mask 写回磁盘；成功返回 True。

        全零 Mask 也照常保存：医生擦除全部病灶本身就是有效结论。
        """
        v = self.ctrl.volume
        path = io.mask_file_for(self._current_patient_id)
        if v is None:
            self.ctrl.has_unsaved_changes = False
            return True
        if not path:
            QMessageBox.warning(
                self, "无法自动保存",
                "当前病例没有数据库 ID，无法写入 masks/ 目录。\n"
                "请选择“不保存直接切换”或点击“取消”。")
            return False
        # 历史勾画可能还在后台读取：先确保它已挂上，避免把旧勾画当成“空”覆盖掉
        if v.edit_mask is None and self._current_patient_id:
            self._ensure_mask_loaded_sync()
        mask = v.mask
        if mask is None:
            mask = np.zeros(v.data.shape, dtype=np.uint8)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            io.save_mask_nifti(mask, v, path)
        except Exception as e:
            QMessageBox.critical(
                self, "保存失败",
                f"{type(e).__name__}: {e}\n\n勾画仍未保存，请检查磁盘空间或权限后重试。")
            return False
        # 测量与勾画同属病例数据：点“保存”时一起落盘，平时只在内存里
        meas_path = io.measurements_file_for(self._current_patient_id)
        if meas_path and (self.ctrl.has_any_measurements()
                          or os.path.isfile(meas_path)):
            try:
                io.save_measurements(meas_path, self.ctrl.export_measurements())
            except Exception as e:
                QMessageBox.critical(
                    self, "测量保存失败",
                    f"{type(e).__name__}: {e}\n\n测量仍未保存，请检查磁盘空间或权限后重试。")
                return False
            total = sum(len(v) for v in
                        self.ctrl.export_measurements().values())
            print(f"[测量] 已保存：{meas_path}（{total} 条）", flush=True)
        self.ctrl.has_unsaved_changes = False
        print(f"[Mask] 已保存：{path}（体素 {int(mask.sum())}）", flush=True)
        return True

    def _ask_unsaved_action(self) -> str:
        """询问未保存勾画的处理方式：save / discard / cancel。"""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle("勾画/测量尚未保存")
        box.setText("当前病例的勾画或测量还没有保存。\n切换后将丢失本次修改，是否先保存？")
        btn_save = box.addButton("保存并切换", QMessageBox.AcceptRole)
        box.addButton("不保存直接切换", QMessageBox.DestructiveRole)
        btn_cancel = box.addButton("取消", QMessageBox.RejectRole)
        box.setDefaultButton(btn_save)
        box.exec()
        clicked = box.clickedButton()
        if clicked is btn_save:
            return "save"
        if clicked is btn_cancel or clicked is None:
            return "cancel"
        return "discard"

    def _confirm_unsaved_before_switch(self) -> bool:
        """切换病例前的拦截：返回 False 表示用户取消，应中止切换。"""
        if not getattr(self.ctrl, "has_unsaved_changes", False):
            return True
        if self.ctrl.volume is None:
            self.ctrl.has_unsaved_changes = False
            return True
        action = self._ask_unsaved_action()
        if action == "save":
            return self._save_current_mask()   # 保存失败则不切换
        if action == "discard":
            self.ctrl.has_unsaved_changes = False
            return True
        return False

    def _release_previous_case(self):
        """切换病例前显式回收：3D 场景、2D 缓存、旧 Volume。

        gc.collect() 移到加载线程启动后再做（见 _start_async_load），
        避免在主线程阻塞遮罩的首次绘制。
        """
        render = getattr(self, "render3d", None)
        if render is not None:
            render.clear_case()
        for view in (self.axial, self.sagittal, self.coronal):
            view.release_cache()
        self.ctrl.clear_volumes()
        self.multi_phase_data = []        # 多期缓存随病例一起清空
        self._sync_meta_visibility()      # 清空后隐藏序列 / WL / WW 信息组

    def _show_loading(self, show: bool):
        """四个格子统一进入加载态：纯黑底 + 转圈 + 文字。"""
        if not show:
            self._hide_loading()
            return
        render = getattr(self, "render3d", None)
        # 先隐藏原生 3D 窗口：否则它是独立原生窗口，Qt 遮罩盖不住
        if render is not None:
            render.hide()
        for cell, m in self._loading_masks.items():
            if cell.inner is not render:
                m.set_text("正在加载影像...")
            else:
                m.set_text("正在渲染 3D...")
            m.setGeometry(cell.rect().adjusted(2, 2, -2, -2))
            m.raise_()
            m.show()
        self._show_loading_3d()
        # 清空旧场景放到遮罩显示之后，避免 GPU 清理拖慢“点击即有反馈”
        if render is not None:
            render.begin_loading()

    def _show_loading_3d(self):
        """3D 格进入加载态：先隐藏原生窗口，让 Qt 遮罩可见。"""
        render = getattr(self, "render3d", None)
        if render is not None:
            render.hide()
        if self._mask_3d is not None:
            self._mask_3d.set_text("正在渲染 3D...")
            self._mask_3d.raise_()
            self._mask_3d.show()
            self._load3d_guard.start()

    def _hide_loading_2d(self):
        """2D 数据就绪：只撤掉三个 2D 格子的遮罩，3D 继续转圈。"""
        for cell, m in self._loading_masks.items():
            if cell is not getattr(self, "_3d_box", None):
                m.hide()

    def _hide_loading_3d(self):
        """3D 渲染完成：撤掉遮罩并恢复 3D 视图。"""
        self._load3d_guard.stop()
        if self._mask_3d is not None:
            self._mask_3d.hide()
        render = getattr(self, "render3d", None)
        if render is not None:
            render.show()
            try:
                render.plotter.render()
            except Exception:
                pass

    def _hide_loading(self):
        for m in self._loading_masks.values():
            m.hide()
        render = getattr(self, "render3d", None)
        if render is not None:
            render.show()

    # ---------- 同步 ----------

    def _set_active_cell(self, cell):
        """激活某个视图：本格亮蓝 2px，其余三格恢复暗灰 1px。

        同时把激活标记同步到 SliceView，滚轮等连续操作只作用于激活视图。
        """
        if cell is None or cell not in self._cells:
            return
        self._active_cell = cell
        for c in self._cells:
            on = (c is cell)
            c.set_active(on)
            inner = c.inner
            if isinstance(inner, SliceView):
                inner.view_active = on

    def _toggle_fullscreen(self, cell):
        """双击切换：2x2 均分 <-> 单个视图全屏。

        只在同一个 QGridLayout 里做 removeWidget / addWidget 并调整显隐，
        绝不销毁或重建内部视图对象，十字准星与 3D 交互状态全部保留。
        """
        if self._fullscreen_cell is None:
            # 进入全屏：隐藏其余三个视图
            for c in self._cells:
                if c is not cell:
                    c.hide()
            self.grid.removeWidget(cell)
            self.grid.addWidget(cell, 0, 0, 2, 2)
            cell.show()
            cell.raise_()
            self._fullscreen_cell = cell
        elif self._fullscreen_cell is cell:
            # 恢复到 2x2
            row, col = self._cells[cell]
            self.grid.removeWidget(cell)
            self.grid.addWidget(cell, row, col)
            for c in self._cells:
                c.show()
            self._fullscreen_cell = None
        else:
            return

        self.grid.activate()
        cell.updateGeometry()
        cell.update()
        # 3D 视图在尺寸突变后主动 render 一次，避免画面停留在旧尺寸
        inner = cell.inner
        if inner is not None:
            plotter = getattr(inner, "plotter", None)
            if plotter is not None:
                try:
                    plotter.render()
                except Exception:
                    pass
            inner.update()

    def _set_mode(self, mode):
        self.ctrl.set_mode(mode)
        for m, b in self._mode_btns.items():
            b.setChecked(m == mode)
        if mode in (InteractionMode.PAINT, InteractionMode.ERASE):
            # 清除测量子模式不写 Mask，无需预热 edit_mask（避免无谓分配）
            if not (mode == InteractionMode.ERASE
                    and self.ctrl.erase_sub_mode == "measure"):
                # 进入勾画模式即预热，消除第一笔的分配/缓存卡顿
                for view in (self.axial, self.sagittal, self.coronal):
                    view.prewarm_paint()

    def _on_measure_clicked(self):
        """点测量工具主按钮：从其它模式进入时默认用像素探针。

        已经在测量模式里（例如刚从下拉菜单选了直线/角度）时保持当前子模式，
        避免误点一下就被重置回探针。
        """
        if self.ctrl.mode != InteractionMode.MEASURE:
            self._set_measure_sub_mode("probe")
        else:
            self._set_mode(InteractionMode.MEASURE)

    def _on_roi_clicked(self):
        """点 ROI 主按钮：进入 ROI 绘制模式（沿用当前矩形/圆形子形状）。"""
        self._set_mode(InteractionMode.ROI)

    def _set_roi_shape(self, shape):
        """切换 ROI 形状（rect / circle），同步菜单勾选、提示与模式。"""
        if shape not in ("rect", "circle"):
            return
        self.ctrl.set_roi_shape(shape)
        self._act_roi_rect.setChecked(shape == "rect")
        self._act_roi_circle.setChecked(shape == "circle")
        if shape == "rect":
            self.btn_roi.setToolTip(
                "ROI 选择（矩形）：按住左键拖拽画矩形 ROI，供 TIC 分析\n"
                "点击右侧箭头切换：矩形 ROI / 圆形 ROI")
        else:
            self.btn_roi.setToolTip(
                "ROI 选择（圆形）：按住左键拖拽画圆形 ROI，供 TIC 分析\n"
                "点击右侧箭头切换：矩形 ROI / 圆形 ROI")
        self._set_mode(InteractionMode.ROI)

    def _show_tic(self):
        """打开 TIC 分析窗口：用已绘 ROI 的各序列均值画多曲线并自动分型。"""
        rois = [r for r in self.ctrl.rois()
                if any(v is not None for v in (r.get("series_values") or []))]
        if not rois:
            QMessageBox.information(
                self, "TIC 分析",
                "还没有可用的 ROI。\n请先用工具栏【ROI 选择】在影像上拖拽画框。")
            return
        # 打开前按当前已加载序列重新提取一次，确保曲线数据最新
        for r in rois:
            r["series_values"] = self.ctrl.roi_series_means(
                r.get("view", ViewerController.AXIAL), r,
                ref_index=r.get("slice"))
        TicWindow(rois, self).exec()

    def _set_measure_sub_mode(self, sub):
        """选择测量子模式（probe / line / angle），同步图标与菜单勾选，并进入测量模式。

        三种子模式互斥：probe 悬浮读 HU/XYZ，line 按住左键拖拽测距，angle 三点测角。
        """
        if sub not in ("probe", "line", "angle"):
            return
        self.ctrl.set_measure_sub_mode(sub)
        self._act_measure_probe.setChecked(sub == "probe")
        self._act_measure_line.setChecked(sub == "line")
        self._act_measure_angle.setChecked(sub == "angle")
        icon_map = {"probe": "probe", "line": "ruler", "angle": "angle"}
        self.btn_measure.setIcon(_flat_icon(icon_map[sub], 24))
        tip_map = {
            "probe": ("像素探针 [M]：鼠标悬浮读取 HU 值与切片坐标\n"
                      "点击右侧箭头切换：像素探针 / 直线测距 / 角度测量"),
            "line": ("直线测距 [M]：按住左键拖拽，松开固定，按 PixelSpacing 显示物理距离\n"
                     "点击右侧箭头切换：像素探针 / 直线测距 / 角度测量"),
            "angle": ("角度测量：依次点击三个点（第二点为顶点），显示夹角\n"
                      "点击右侧箭头切换：像素探针 / 直线测距 / 角度测量"),
        }
        self.btn_measure.setToolTip(tip_map[sub])
        self._set_mode(InteractionMode.MEASURE)
        # 切出探针时立刻清掉三个视图里的青色数值，避免残影
        if sub != "probe":
            for view in (self.axial, self.sagittal, self.coronal):
                view._clear_probe()

    def _on_erase_clicked(self):
        """点橡皮主按钮：进入橡皮模式，沿用当前子模式（默认清除画笔）。"""
        self._set_mode(InteractionMode.ERASE)

    def _set_erase_sub_mode(self, sub):
        """选择橡皮子模式（mask / measure），同步图标、菜单勾选与光标，并进入橡皮模式。

        - mask：按笔刷半径擦除 Edit_Mask（原橡皮行为）；
        - measure：悬停高亮测量线，左键点击即删除（入统一撤销栈，绝不碰 Mask）。
        """
        if sub not in ("mask", "measure"):
            return
        self.ctrl.set_erase_sub_mode(sub)
        self._act_erase_mask.setChecked(sub == "mask")
        self._act_erase_measure.setChecked(sub == "measure")
        icon_map = {"mask": "eraser", "measure": "scissors"}
        self.btn_erase.setIcon(_flat_icon(icon_map[sub], 24))
        tip_map = {
            "mask": ("清除画笔 [E]：按笔刷半径擦除 Mask\n"
                     "点击右侧箭头切换：清除画笔 / 清除测量"),
            "measure": ("清除测量：鼠标移到测量线附近高亮，左键点击即删除（Ctrl+Z 可恢复）\n"
                        "该模式不会擦除任何画笔 Mask；点击右侧箭头切换：清除画笔 / 清除测量"),
        }
        self.btn_erase.setToolTip(tip_map[sub])
        self._set_mode(InteractionMode.ERASE)

    def _set_brush_sub_mode(self, shape):
        """选择勾画子模式（circle/draw/grow/kmeans），同步菜单与参数行。"""
        if shape not in ("circle", "draw", "grow", "kmeans"):
            return
        self.ctrl.set_brush_shape(shape)
        self._act_shape_circle.setChecked(shape == "circle")
        self._act_shape_draw.setChecked(shape == "draw")
        self._act_shape_grow.setChecked(shape == "grow")
        self._act_shape_kmeans.setChecked(shape == "kmeans")
        # 半自动参数只在对应工具激活时出现，平时不占顶栏空间
        self._grow_bar.setVisible(shape == "grow")   # 顶栏容差滑块同步显隐
        self._kmeans_bar.setVisible(shape == "kmeans")   # 顶栏聚类数同步显隐
        label = {"circle": "圆形笔刷", "draw": "手绘轮廓",
                 "grow": "灰度勾画", "kmeans": "聚类勾画"}[shape]
        detail = ("手绘轮廓：左键逐点勾勒边界，右键闭合自动填充，Esc 取消\n"
                  "灰度勾画/聚类勾画：悬停预览轮廓并显示灰度，\n"
                  "区域生长与聚类勾画统一亮黄色 Mask，边缘平滑、可整笔撤回；\n"
                  "左键确认填充，右键/Esc 取消，Ctrl+Z 可整笔撤回\n"
                  "灰度容差、聚类数 K 均可在顶栏滑块实时调节")
        self.btn_paint.setToolTip(
            f"勾画病灶 [B]：{label}\n{detail}\n"
            f"点击右侧箭头切换勾画方式")
        # 切换工具后丢弃旧预览，避免用上一把工具的结果误确认
        self._clear_semi_previews()
        self._set_mode(InteractionMode.PAINT)
        # Mask 配色随工具切换（半自动统一亮黄 / 手动默认红）
        for view in (self.axial, self.sagittal, self.coronal):
            view._recolor_mask_overlay()

    def _clear_semi_previews(self):
        """清空三个视图的半自动预览/手绘残留（参数或工具变化时调用）。"""
        for view in (self.axial, self.sagittal, self.coronal):
            view._cancel_polygon()

    def _on_grow3d_busy(self, on: bool):
        """3D 跨层生长 Loading：计算期间点亮提示，结束后强制三视图重取切面。"""
        if on:
            self.busy_label.setText("⏳ 3D 跨层生长中…")
            self.busy_label.setVisible(True)
        else:
            self.busy_label.setVisible(False)
            self.busy_label.setText("⏳ 正在更新 3D…")
            # 跨层写 Mask 后，三个 SliceView 立即重新提取最新全局数组，
            # 再显式 update()；不能只依赖当前点击视图自己的局部刷新。
            for view in (self.axial, self.sagittal, self.coronal):
                view._invalidate_cache()
                view._ensure_slice_cache()
                view.update()
            # mask_changed 已广播；这里再显式驱动一次 3D 网格更新，
            # 防止原生 VTK 子控件只收到数组变化却没有重新 contour/render。
            renderer = getattr(self, "render3d", None)
            volume = self.ctrl.volume
            if renderer is not None and volume is not None:
                renderer.update_mask_mesh(volume.mask)

    def _on_grow_slider(self, value):
        """顶栏容差滑块：更新控制器与数值标签，并实时重算生长预览。"""
        self.grow_tol_value.setText(str(value))
        self.ctrl.set_grow_tolerance(value)
        self._clear_semi_previews()

    def _on_kmeans_top(self, value):
        """顶栏聚类数滑块：更新控制器与数值标签，并实时重算聚类预览。"""
        self.kmeans_top_value.setText(str(value))
        self.ctrl.set_kmeans_k(value)
        self._clear_semi_previews()

    def _reset_views(self):
        """三个 2D 视图平移/缩放复位，不改动切片、窗宽窗位与 Mask。"""
        for view in (self.axial, self.sagittal, self.coronal):
            view.reset_view()

    def _reset_all(self):
        """全部复位：窗宽窗位 + 三个视图的切片位置 + 视图平移缩放。"""
        self.ctrl.reset_window()
        self.ctrl.reset_slices()
        self._reset_views()

    def _sync_meta_visibility(self):
        """未载入影像时隐藏序列 / 切片 / WL / WW 整组，避免空框与占位符。"""
        loaded = self.ctrl.volume is not None
        self._meta_box.setVisible(loaded)
        self._meta_sep.setVisible(loaded)

    def _sync_slider(self):
        if self.ctrl.volume is None:
            self._sync_meta_visibility()
            return
        z = self.ctrl.volume.shape_zyx[0]
        index = self.ctrl.index(ViewerController.AXIAL)
        self.slider.blockSignals(True)
        self.slider.setRange(0, z - 1)
        self.slider.setValue(index)
        self.slider.blockSignals(False)
        self.slider.setEnabled(True)
        self.slice_label.setText(f"{index + 1}/{z}")
        self._sync_meta_visibility()

    def _sync_window_spins(self):
        """保留原槽名，仅将实时数值同步到只读标签。"""
        self.wl_value.setText(f"{self.ctrl.wl:.0f}")
        self.ww_value.setText(f"{self.ctrl.ww:.0f}")
        self._sync_meta_visibility()

    def _on_skin_slider(self, value: int):
        """滑块 → 皮肤透明度（0~1），3D 面板即时重算传递函数。"""
        self.lesion_value.setText(f"{value}%")
        self.ctrl.set_skin_opacity(value / 100.0)

    def _on_xray_toggled(self, on: bool):
        """透视病灶：外壳压到极低透明度，同时锁住透明度滑块避免误调。"""
        self.lesion_slider.setEnabled(not on)
        self.lesion_value.setText("3%" if on else
                                  f"{self.lesion_slider.value()}%")
        self.ctrl.set_xray_lesion(on)

    def _on_tumor_volume(self, cm3: float):
        """显示肿瘤体积：无病灶时暗灰 -- cm³，有病灶时绿色数值。"""
        if cm3 > 0:
            self.tumor_volume_label.setText(f"{cm3:.2f} cm³")
            self.tumor_volume_label.setStyleSheet(
                "background: transparent; color: #4ADE80;"
                " font-size: 11px; font-weight: 600;")
            self.lesion_status.setText("病灶已加载")
            self.lesion_status.setStyleSheet(
                "background: transparent; color: #7A8087; font-size: 11px;")
        else:
            self.tumor_volume_label.setText("-- cm³")
            self.tumor_volume_label.setStyleSheet(
                "background: transparent; color: #7A8087; font-size: 11px;")
            self.lesion_status.setText("未加载病灶")
            self.lesion_status.setStyleSheet(
                "background: transparent; color: #7A8087; font-size: 11px;")

    def _apply_3d_with_hint(self):
        """手动更新 3D：先亮出提示，再延迟 50ms 执行重活。"""
        self.ctrl.begin_3d_update()
        QTimer.singleShot(50, self.ctrl.apply_mask_to_3d)

    def _sync_history_buttons(self):
        self.btn_undo.setEnabled(self.ctrl.can_undo)
        self.btn_redo.setEnabled(self.ctrl.can_redo)

    def _on_view_status(self, text: str):
        """显示勾画提示，5 秒后自动淡出清空。"""
        self.seg_status.setText(text)
        QTimer.singleShot(5000, lambda: self.seg_status.setText(""))

    def _on_clear_clicked(self, btn=None):
        """清除按钮：测量模式清空全部测量；其它模式清除 Mask 勾画。"""
        if self.ctrl.mode == InteractionMode.MEASURE:
            self.ctrl.clear_all_measurements()
            for view in (self.axial, self.sagittal, self.coronal):
                view._cancel_measurement()
            return
        self._confirm_clear_mask()

    def _confirm_clear_mask(self):
        """清除勾画：只清用户画笔/橡皮（Edit_Mask），GT（Base_Mask）永久保留。"""
        v = self.ctrl.volume
        if v is None or v.edit_mask is None or not v.edit_mask.any():
            return
        ret = QMessageBox.question(
            self, "确认清除勾画",
            "只清除你的画笔/橡皮修改，不会删除 GT 病灶。\n"
            "清除后将恢复到刚载入 GT 时的状态，确定继续？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if ret == QMessageBox.Yes:
            self.ctrl.clear_mask()

    # ---------- 序列下拉框 ----------
    def _sync_series_combo(self):
        self.series_combo.blockSignals(True)
        self.series_combo.clear()
        for i, v in enumerate(self.ctrl.volumes):
            self.series_combo.addItem(
                f"{i + 1}. {v.name}  [{v.data.shape}]")
        if 0 <= self.ctrl.current_volume_index < len(self.ctrl.volumes):
            self.series_combo.setCurrentIndex(self.ctrl.current_volume_index)
        self.series_combo.blockSignals(False)
        self.series_combo.setEnabled(len(self.ctrl.volumes) > 1)
        self._sync_meta_visibility()

    def _on_series_changed(self, idx: int):
        if idx < 0:
            return
        self.ctrl.switch_to(idx)

    # ---------- 文件 ----------
    def open_volume(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "打开 NIfTI / NRRD", "",
            "医学影像 (*.nii *.nii.gz *.nrrd *.mha);;所有文件 (*)")
        if not path:
            return
        self._start_async_load(path, "NIfTI")

    def open_dicom(self):
        folder = QFileDialog.getExistingDirectory(self, "选择 DICOM 序列目录")
        if not folder:
            return
        self._start_async_load(folder, "DICOM")

    def open_multi_phase(self):
        """多期序列加载：Ctrl 多选 NIfTI（如 P0…P5），按文件名自然排序。"""
        paths, _ = QFileDialog.getOpenFileNames(
            self, "选择多期序列（按住 Ctrl 多选 P0…Pn）", "",
            "影像文件 (*.nii *.nii.gz *.nrrd *.mha);;所有文件 (*)")
        if not paths:
            return
        paths = sorted(paths, key=self._natural_key)
        self._start_multi_phase_load(paths)

    @staticmethod
    def _natural_key(path: str):
        """按文件名中的数字自然排序，避免 P10 排在 P1 前面。"""
        base = os.path.basename(path).lower()
        return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", base)]

    def _start_multi_phase_load(self, paths):
        """后台读取多期序列，读完走统一的 _on_load_done 流程（2D/3D 显示 P0）。"""
        if not paths:
            return
        if self._load_thread is not None and self._load_thread.isRunning():
            return
        if not self._confirm_unsaved_before_switch():
            return
        self._pending_patient_id = None
        self._pending_load_key = None      # 多期不参与病例 LRU 缓存
        self._t_load_start = time.perf_counter()
        self._multi_phase_loading = True
        self._show_loading(True)
        for mask in self._loading_masks.values():
            mask.set_text("正在读取多期序列…")
            mask.repaint()
        self._release_previous_case()
        t = MultiPhaseLoadThread(paths, parent=self)
        t.progress.connect(
            lambda i, n: self._flash_status("多期序列加载中 %d/%d" % (i, n)))
        t.loaded.connect(self._on_load_done)
        t.failed.connect(self._on_load_failed)
        t.finished.connect(self._on_load_finished)
        self._load_thread = t
        t.start()
        QTimer.singleShot(0, gc.collect)

    def load_gt(self):
        if self.ctrl.volume is None:
            QMessageBox.information(self, "提示", "请先打开影像")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "载入 GT 标签", "",
            "标签 (*.nii *.nii.gz *.nrrd);;所有文件 (*)")
        if not path:
            return
        try:
            gt = io.load(path)
        except Exception as e:
            QMessageBox.critical(self, "读取失败", f"{type(e).__name__}: {e}")
            return
        if gt.data.shape != self.ctrl.volume.data.shape:
            QMessageBox.warning(self, "尺寸不符",
                                f"标签 {gt.data.shape} 与影像 "
                                f"{self.ctrl.volume.data.shape} 不一致")
            return
        # 手动载入 GT：设置 base_mask 并清空 edit_mask，随后 3D 重建红球并算体积
        self.ctrl.set_mask(gt.data)

    def save_mask(self):
        """保存勾画：写入该病例的标准 Mask 路径，切换回来时自动载入。

        不做任何“空内容”拦截：全零 Mask（擦除全部病灶）同样合法落盘。
        """
        v = self.ctrl.volume
        if v is None:
            QMessageBox.information(self, "提示", "请先打开影像")
            return
        path = io.mask_file_for(self._current_patient_id)
        if not path:
            QMessageBox.warning(
                self, "无法保存",
                "当前病例没有数据库 ID，无法定位 Mask 保存路径。\n"
                "请从左侧病例列表双击载入后再保存。")
            return
        if self._save_current_mask():
            QMessageBox.information(self, "完成", f"已保存到病例目录：\n{path}")
