"""全局深灰圆角悬浮提示：接管原生 QToolTip。

Windows 下原生 QToolTip 的边框与内边距不受 QSS 完全控制，长文本还会把提示框
撑成一块大白板。这里用应用级事件过滤器把 QEvent.ToolTip 全部改为自绘控件，
统一为深灰底、白字、4px 圆角的风格，跟随鼠标并自动夹在屏幕内。
"""
import textwrap

from PySide6.QtCore import QEvent, QObject, QPoint, Qt, QTimer
from PySide6.QtGui import QColor, QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QGraphicsDropShadowEffect, QLabel, QWidget,
)

_MAX_CHARS = 40          # 超过该长度自动折行，避免提示框横向过长


class TooltipPopup(QLabel):
    """深灰圆角提示气泡，由 _TooltipFilter 驱动显示。"""

    def __init__(self):
        super().__init__(None, Qt.ToolTip | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setStyleSheet(
            "QLabel { background-color: #333333; color: #FFFFFF;"
            " border-radius: 4px; padding: 4px 8px;"
            " font-family: 'Microsoft YaHei'; font-size: 12px; }")
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(14)
        shadow.setOffset(0, 2)
        shadow.setColor(QColor(0, 0, 0, 110))
        self.setGraphicsEffect(shadow)
        self._auto_hide = QTimer(self)
        self._auto_hide.setSingleShot(True)
        self._auto_hide.setInterval(10000)     # 兜底：10 秒后自动消失
        self._auto_hide.timeout.connect(self.hide)
        self.hide()

    def show_text(self, text: str, global_pos: QPoint):
        text = str(text)
        if len(text) > _MAX_CHARS:             # 长文本折行，保持窄而高
            text = textwrap.fill(text, _MAX_CHARS)
        self.setText(text)
        self.adjustSize()
        pos = global_pos + QPoint(14, 18)
        screen = QGuiApplication.screenAt(global_pos) or QGuiApplication.primaryScreen()
        if screen is not None:
            area = screen.availableGeometry()
            if pos.x() + self.width() > area.right():
                pos.setX(max(area.left(), area.right() - self.width() - 4))
            if pos.y() + self.height() > area.bottom():
                pos.setY(global_pos.y() - self.height() - 8)
        self.move(pos)
        self.show()
        self.raise_()
        self._auto_hide.start()


class _TooltipFilter(QObject):
    """应用级事件过滤器：所有控件的 ToolTip 都走自绘气泡。"""

    def __init__(self, popup: TooltipPopup):
        super().__init__(popup)
        self.popup = popup

    @staticmethod
    def _text_for(widget: QWidget, pos) -> str:
        view = widget.parentWidget()
        if isinstance(view, QAbstractItemView):
            index = view.indexAt(pos)
            if not index.isValid():
                return ""
            return str(view.model().data(index, Qt.ToolTipRole) or "")
        return str(widget.toolTip() or "")

    def eventFilter(self, obj, ev):
        etype = ev.type()
        if etype == QEvent.ToolTip:
            if not isinstance(obj, QWidget) or obj is self.popup:
                return False
            text = self._text_for(obj, ev.pos())
            if text:
                self.popup.show_text(text, ev.globalPos())
                return True                    # 吞掉事件，原生提示框不再出现
            self.popup.hide()
        elif etype in (QEvent.Leave, QEvent.MouseButtonPress, QEvent.MouseMove,
                       QEvent.Wheel, QEvent.WindowDeactivate, QEvent.Hide):
            self.popup.hide()
        return False


_FILTER = None      # 保持引用，避免被回收


def install_global_tooltip(app=None) -> TooltipPopup:
    """在 QApplication 上安装全局提示过滤器（重复调用只安装一次）。"""
    global _FILTER
    app = app or QApplication.instance()
    if app is None:
        return None
    if _FILTER is None:
        _FILTER = _TooltipFilter(TooltipPopup())
        app.installEventFilter(_FILTER)
    return _FILTER.popup
