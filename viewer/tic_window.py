# -*- coding: utf-8 -*-
"""乳腺 TIC（时间-信号强度曲线）分析窗口。

环境的 matplotlib Qt 后端与当前 PySide6 不兼容、且未安装 pyqtgraph，
这里用 QPainter 直接绘制折线，零额外依赖并与全局暗黑主题保持一致。
"""
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QDialog, QLabel, QVBoxLayout, QWidget

# 多 ROI 曲线配色（首色与 2D ROI 蓝一致）
_SERIES_COLORS = [
    QColor(70, 170, 255), QColor(255, 165, 60), QColor(120, 220, 130),
    QColor(200, 130, 255), QColor(255, 220, 90), QColor(255, 120, 180),
    QColor(120, 230, 225), QColor(210, 210, 210),
]


def classify_tic(values) -> tuple:
    """按乳腺 MRI 临床标准分型（峰值 + 延迟期变化率）。

    1. Peak = 全部期相最大值，peak_i = 其期相序号；
    2. 延迟期变化率 change = (P5 - Peak) / Peak × 100%；
    3. 判定（严格执行）：
       - I 型（流入型）：全程持续上升，且末期仍在明显上涨——末段涨幅占
         全程 ≥5%，用于排除「P0→P1 陡升后 P1→P5 走平」的平台曲线；
       - III 型（流出型）：峰值出现在早期（P0–P2），且 change < -10%；
       - II 型（平台型）：其余情况，峰值后 (P5-Peak)/Peak 在 ±10% 内，
         即无论怎么波动都停留在峰值附近（典型：陡升后平台）。
    返回 (分型文字, 颜色)。
    """
    vals = [float(v) for v in values if v is not None]
    if len(vals) < 3:
        return "数据不足", QColor(150, 150, 150)

    peak = max(vals)
    peak_i = vals.index(peak)                     # 峰值期相序号
    denom = max(abs(peak), 1e-6)
    change_pct = (vals[-1] - peak) / denom * 100.0   # 延迟期 P5 相对峰值变化率
    # 早期强化率 (P1-P0)/P0：仅作形态参考，不单独决定分型
    early_pct = (vals[1] - vals[0]) / max(abs(vals[0]), 1e-6) * 100.0

    rising = all(vals[i + 1] > vals[i] for i in range(len(vals) - 1))
    total_gain = vals[-1] - vals[0]
    last_step = vals[-1] - vals[-2]
    # 末期仍在明显上涨：末段涨幅占全程 ≥5%（全程未涨时视为未停滞）
    still_rising = (total_gain <= 0) or (last_step / total_gain >= 0.05)

    # I 型：早期确有强化、持续上升且末期未停滞（排除早期陡升后走平）
    if early_pct > 10.0 and rising and still_rising and change_pct > -10.0:
        return "I型（流入型）- 提示良性可能", QColor(90, 220, 120)
    # III 型：早期（P0–P2）达峰，延迟期较峰值下降超过 10%
    if peak_i <= 2 and change_pct < -10.0:
        return "III型（流出型）- 提示恶性可能", QColor(255, 80, 80)
    # II 型：平台型（峰值后 ±10% 内微幅波动）
    return "II型（平台型）- 可疑病灶", QColor(255, 210, 70)


class _TicChart(QWidget):
    """QPainter 自绘折线图：X = P0…Pn，Y = 各序列平均 HU；多 ROI 不同颜色。"""

    def __init__(self, rois, parent=None):
        super().__init__(parent)
        self._rois = rois
        self.setMinimumSize(640, 360)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor(24, 24, 26))

        series = []
        for i, roi in enumerate(self._rois):
            vals = list(roi.get("series_values") or [])
            if any(v is not None for v in vals):
                series.append((i, vals, _SERIES_COLORS[i % len(_SERIES_COLORS)]))
        if not series:
            p.setPen(QColor(180, 180, 180))
            p.drawText(self.rect(), Qt.AlignCenter, "暂无 ROI 数据")
            p.end()
            return

        n = max(len(vals) for _, vals, _ in series)
        flat = [v for _, vals, _ in series for v in vals if v is not None]
        ymin, ymax = min(flat), max(flat)
        if ymax - ymin < 1e-6:
            ymin, ymax = ymin - 1.0, ymax + 1.0
        pad = (ymax - ymin) * 0.15
        ymin -= pad
        ymax += pad

        left, right, top, bottom = 66.0, 26.0, 30.0, 46.0
        plot = QRectF(left, top, max(10.0, self.width() - left - right),
                      max(10.0, self.height() - top - bottom))

        def x_at(i):
            if n <= 1:
                return plot.left() + plot.width() / 2.0
            return plot.left() + i / (n - 1) * plot.width()

        def to_pt(i, v):
            y = plot.bottom() - (v - ymin) / (ymax - ymin) * plot.height()
            return QPointF(x_at(i), y)

        # 网格 + Y 轴刻度
        grid = QPen(QColor(58, 58, 62))
        grid.setWidth(1)
        text_col = QColor(180, 184, 190)
        p.setFont(QFont("Microsoft YaHei", 9))
        for k in range(5):
            y = plot.bottom() - k / 4.0 * plot.height()
            p.setPen(grid)
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            val = ymin + k / 4.0 * (ymax - ymin)
            p.setPen(text_col)
            p.drawText(QRectF(0, y - 9, left - 8, 18),
                       Qt.AlignRight | Qt.AlignVCenter, f"{val:.0f}")
        p.setPen(QPen(QColor(110, 110, 116), 1))
        p.drawLine(plot.bottomLeft(), plot.bottomRight())

        # X 轴 P0…Pn
        for i in range(n):
            p.setPen(text_col)
            p.drawText(QRectF(x_at(i) - 18, plot.bottom() + 6, 36, 18),
                       Qt.AlignCenter, f"P{i}")

        # 折线（Catmull-Rom 转三次贝塞尔 → 平滑）+ 数据点
        for _idx, vals, color in series:
            pts = [to_pt(i, v) for i, v in enumerate(vals) if v is not None]
            if len(pts) >= 2:
                path = QPainterPath(pts[0])
                for i in range(len(pts) - 1):
                    p0 = pts[i - 1] if i > 0 else pts[i]
                    p1, p2 = pts[i], pts[i + 1]
                    p3 = pts[i + 2] if i + 2 < len(pts) else pts[i + 1]
                    c1 = QPointF(p1.x() + (p2.x() - p0.x()) / 6.0,
                                 p1.y() + (p2.y() - p0.y()) / 6.0)
                    c2 = QPointF(p2.x() - (p3.x() - p1.x()) / 6.0,
                                 p2.y() - (p3.y() - p1.y()) / 6.0)
                    path.cubicTo(c1, c2, p2)
                line_pen = QPen(color)
                line_pen.setWidthF(2.2)
                p.setPen(line_pen)
                p.setBrush(Qt.NoBrush)
                p.drawPath(path)
            p.setPen(QPen(QColor(20, 20, 22), 1))
            p.setBrush(color)
            for pt in pts:
                p.drawEllipse(pt, 3.6, 3.6)
            p.setBrush(Qt.NoBrush)

        # 图例（右上角）
        p.setFont(QFont("Microsoft YaHei", 9))
        lx, ly = plot.right() - 120, plot.top() + 4
        for i, (idx, _vals, color) in enumerate(series):
            y = ly + i * 20
            p.setPen(Qt.NoPen)
            p.setBrush(color)
            p.drawRoundedRect(QRectF(lx, y + 4, 12, 10), 2, 2)
            p.setPen(text_col)
            p.drawText(QRectF(lx + 18, y, 100, 18),
                       Qt.AlignLeft | Qt.AlignVCenter, f"ROI {idx + 1}")
        p.end()


class TicWindow(QDialog):
    """TIC 分析弹窗：顶部彩色分型提示 + 多 ROI 曲线图。"""

    def __init__(self, rois, parent=None):
        super().__init__(parent)
        self.setWindowTitle("乳腺 TIC 分析")
        self.setMinimumSize(780, 540)
        self.setStyleSheet("""
            QDialog { background-color: #1E1E20; }
            QLabel#TicTitle { color: #E8EAED; font-size: 15px; font-weight: bold; }
            QLabel#TicHint { color: #9AA0A6; font-size: 11px; }
        """)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(6)

        title = QLabel("乳腺 TIC — 时间-信号强度曲线")
        title.setObjectName("TicTitle")
        lay.addWidget(title)

        # 每个 ROI 一行彩色分型判断（核心临床提示）
        for i, roi in enumerate(rois):
            text, color = classify_tic(roi.get("series_values") or [])
            lab = QLabel(f"ROI {i + 1}：{text}")
            lab.setStyleSheet(
                f"color: {color.name()}; font-size: 14px; font-weight: bold;")
            lay.addWidget(lab)

        hint = QLabel("I 型：持续上升（良性倾向）　II 型：平台（可疑）　"
                      "III 型：流出（恶性倾向）")
        hint.setObjectName("TicHint")
        lay.addWidget(hint)

        chart = _TicChart(rois)
        lay.addWidget(chart, 1)
