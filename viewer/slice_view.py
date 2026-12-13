# -*- coding: utf-8 -*-
"""单平面切片视图：QImage 渲染 + 窗宽窗位/平移/缩放/十字线/笔刷。"""
import math

import numpy as np
from PySide6.QtCore import Qt, QPoint, QPointF, QRect, QRectF, Signal, QTimer
from PySide6.QtGui import (
    QImage, QPainter, QPen, QColor, QFont, QFontMetrics, QPolygonF, QWheelEvent,
    QMouseEvent,
)
from PySide6.QtWidgets import QWidget, QToolTip

from .controller import InteractionMode, ViewerController

# (视图) -> 切片提取与像素坐标说明（数组按 (z, y, x) 存储，LPS 方位）
# AXIAL:    data[k]        平面轴 (y, x)  A 在上、P 在下，R 在左、L 在右
# SAGITTAL: data[:, :, j]  平面轴 (z, y)  S 在上、I 在下，A 在左、P 在右
# CORONAL:  data[:, i, :]  平面轴 (z, x)  S 在上、I 在下，R 在左、L 在右

_PLANE_AXES = ((1, 2), (0, 1), (0, 2))  # (row_axis, col_axis)，按 (z,y,x) 索引

# 方向标记：(上, 下, 左, 右)
_ORIENTATION = {
    ViewerController.AXIAL: ("A", "P", "R", "L"),
    ViewerController.SAGITTAL: ("S", "I", "A", "P"),
    ViewerController.CORONAL: ("S", "I", "R", "L"),
}

# 十字准星颜色（对齐 3D Slicer 规范）
_CROSSHAIR_COLORS = {
    ViewerController.AXIAL: QColor(255, 64, 64),     # 红
    ViewerController.SAGITTAL: QColor(64, 220, 96),  # 绿
    ViewerController.CORONAL: QColor(255, 210, 60),  # 黄
}

# 四角 overlay 统一字色（中灰 #AAAAAA）：2D 用 QColor，3D 用同一 RGB 换算给 VTK
OVERLAY_TEXT_RGB = (170, 170, 170)
OVERLAY_TEXT_COLOR = QColor(*OVERLAY_TEXT_RGB)

_MASK_RGBA = (255, 60, 60, 77)      # 77/255 ≈ 0.30 不透明度

# DICOM Tag 简写 → SimpleITK Group|Element 键（Series / Instance 级皆可）
# 键名语义 = 人类可读英文，值 = SimpleITK 的原始 key
_DICOM_TAGS = {
    "PatientID":        "0010|0020",
    "PatientName":      "0010|0010",
    "PatientSex":       "0010|0040",     # M / F / O
    "PatientAge":       "0010|1010",     # "034Y" 格式
    "StudyDate":        "0008|0020",     # YYYYMMDD
    "KVP":              "0018|0060",     # Peak kV
    "TubeCurrent":       "0018|1151",     # mA
    "ExposureTime":      "0018|1150",     # ms
    "SliceThickness":    "0018|0050",     # mm
    "Manufacturer":      "0008|0070",
    "Modality":          "0008|0060",     # CT / MR / DX ...
    "SeriesDescription": "0008|1030",
}


def _safe_meta(metadata, key, default=""):
    """按人类可读 tag 名取 metadata 值；兼容空值和 SimpleITK 多值 "40\\400"。"""
    if not metadata:
        return default
    raw = metadata.get(key)
    if raw in (None, ""):
        # fallback: 直接按 SimpleITK 原始 key 取（有时 metadata 是扁平的）
        raw = metadata.get(_DICOM_TAGS.get(key, ""))
    if raw in (None, ""):
        return default
    return str(raw).replace("\\", "/").strip()


def _fmt_age(raw_age: str) -> str:
    """PatientAge "034Y" → "34岁"；格式异常就原样返回。"""
    if not raw_age:
        return ""
    s = raw_age.strip()
    if s.endswith("Y") and s[:-1].isdigit():
        return f"{int(s[:-1])}岁"
    if s.endswith("y") and s[:-1].isdigit():
        return f"{int(s[:-1])}岁"
    return s


def _fmt_kvp(raw: str) -> str:
    try:
        f = float(raw)
        return f"{f:.0f} kV" if f == int(f) else f"{f:.1f} kV"
    except (ValueError, TypeError):
        return ""


def _fmt_mas(tube_current: str, exposure_time: str) -> str:
    """mAs = TubeCurrent(mA) × ExposureTime(ms) / 1000。"""
    try:
        ma = float(tube_current)
        ms = float(exposure_time)
    except (ValueError, TypeError):
        return ""
    if ma <= 0 or ms <= 0:
        return ""
    mas = ma * ms / 1000.0
    return f"{mas:.1f} mAs"


def _fmt_thickness(raw: str) -> str:
    try:
        f = float(raw)
        return f"层厚 {f:.2f} mm"
    except (ValueError, TypeError):
        return ""


def _overlay_data(vol) -> dict:
    """从 Volume 提取 overlay 所需全部字段；DICOM 与 NIfTI 自动降级。"""
    if vol is None:
        return {"is_dicom": False}
    meta = vol.metadata or {}
    is_dicom = bool(meta.get("dicom") or meta.get("modality")
                    or _safe_meta(meta, "Modality"))

    data = {"is_dicom": is_dicom}

    if is_dicom:
        data["modality"] = (_safe_meta(meta, "Modality")
                            or meta.get("modality", "")
                            or "CT").upper()
        data["patient_id"] = _safe_meta(meta, "PatientID")
        data["patient_name"] = _safe_meta(meta, "PatientName")
        data["sex"] = _safe_meta(meta, "PatientSex")
        data["age"] = _fmt_age(_safe_meta(meta, "PatientAge"))
        data["study_date"] = _safe_meta(meta, "StudyDate")
        data["manufacturer"] = _safe_meta(meta, "Manufacturer")
        data["kvp"] = _fmt_kvp(_safe_meta(meta, "KVP"))
        data["mas"] = _fmt_mas(_safe_meta(meta, "TubeCurrent"),
                               _safe_meta(meta, "ExposureTime"))
        data["thickness"] = _fmt_thickness(
            _safe_meta(meta, "SliceThickness"))
    else:
        # NIfTI / 降级：只显示维度与物理间距
        data["modality"] = "NIfTI"
        z, y, x = vol.data.shape
        data["shape"] = f"{z}×{y}×{x}"
        sx, sy, sz = (vol.spacing if len(vol.spacing) == 3
                      else (1.0, 1.0, 1.0))
        data["spacing"] = f"({sx:.2f}, {sy:.2f}, {sz:.2f}) mm"

    return data


def _merge2d(base, edit):
    """两维平面级合并（逻辑或），避免每次访问都合并整个 3D 体数据。"""
    if base is None and edit is None:
        return None
    if base is None:
        return np.ascontiguousarray(edit)
    if edit is None:
        return np.ascontiguousarray(base)
    return np.ascontiguousarray(np.maximum(base, edit))


class SliceView(QWidget):
    request_slice_change = Signal(int)      # 点击定位时上报本视图新索引
    status = Signal(str)

    def __init__(self, view_id: int, ctrl: ViewerController, title: str, parent=None):
        super().__init__(parent)
        self.view_id = view_id
        self.ctrl = ctrl
        self.title = title
        # 供全局 QSS 用 ID 选择器锁定纯黑背景（不受主题 #2b2b2b 影响）
        self.setObjectName("SliceView")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setMinimumSize(220, 220)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)

        self._zoom = 1.0
        self._pan = QPointF(0, 0)          # 视图平移（像素）
        self.view_active = False            # 是否当前激活视图（由 MPRWidget 同步）
        self._drag = None                   # (button, last_pos)
        self._cursor_view_pos = None        # 鼠标位置（画刷圆形指示圈）
        self._probe_info = None             # 像素探针：跟随鼠标的悬浮取值
        self._erase_measure_hover = None    # 清除测量子模式：当前悬停高亮的测量/探针记录
        # 乳腺 ROI：拖拽中的临时框 / 选中项 / 预览脏矩形
        self._roi_drag = None               # {"a0","b0","a1","b1"} 拖拽中的像素坐标
        self._roi_selected = None           # 当前选中的 ROI 记录（点击变红，Delete 删除）
        self._roi_preview_rect = None       # 上一帧预览脏矩形（局部重绘去残影）
        # 全局唯一悬停项 ID（取 id(记录 dict)）。任意时刻只有这一个 ID 允许高亮，
        # None 表示当前无悬停。mouseMoveEvent 每次先清空再重算，杜绝多项同时高亮。
        self.current_hovered_measurement_id = None
        self._img_rect = None               # 最近绘制的图像矩形
        self._src_rect = None               # 绘制源矩形 (b0, a0, bw, bh)，裁黑边后

        # 缓存：当前切片的灰度 QImage 和 mask 叠加层 QImage
        self._cached_plane = None           # 当前切片的 2D NumPy 数组
        self._cached_msk = None             # 当前切片的 mask 合并平面
        self._cached_gray_img = None        # 灰度 QImage
        self._cached_gray_arr = None        # 灰度数组（供高质量重采样复用）
        self._disp_img = None               # 目标尺寸预缩放图
        self._disp_key = None               # 预缩放图缓存键
        self._cached_mask_img = None        # mask 叠加层 QImage
        self._cache_slice_idx = -1          # 缓存对应的切片索引

        # 手绘轮廓预览（draw 工具）：已落点 + 橡皮筋
        self._poly_points = []
        self._cursor_px = None
        self._rubber_rect = None            # 上一次橡皮筋的脏矩形

        # 自动勾勒预览（trace 工具）：跟随鼠标实时显示轮廓，左键确认才落笔
        self._preview_region = None
        self._preview_px = None             # 预览对应的切片像素
        self._preview_img = None
        self._preview_dst = None            # 预览图在控件中的目标矩形
        self._preview_rect = None           # 预览区域脏矩形
        self._pending_pos = None
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(60)   # 节流：最多 ~16 次/秒
        self._preview_timer.timeout.connect(self._run_trace_preview)

        # 测量叠加层（独立 Overlay，绝不修改底层 Numpy 数据）
        # 已完成测量统一存放在 controller（按 view_id 分组），undo/redo 在此层操作；
        # 每条测量记录：{"type": "line"/"angle", "slice": 层号,
        #                 "pts": [(a,b)...] 显示平面像素, "value": 物理量}
        self._measure_pending = None         # 进行中：橡皮筋预览，含 cursor（仅本视图临时态）

        ctrl.volume_changed.connect(self._reset_view)
        ctrl.slice_changed.connect(self._invalidate_cache)
        ctrl.window_changed.connect(self._invalidate_cache)
        ctrl.mask_changed.connect(self._invalidate_cache)
        ctrl.mask_reverted.connect(self._invalidate_cache)
        ctrl.mask_display_changed.connect(self._invalidate_cache)
        ctrl.mode_changed.connect(self._on_mode_changed)
        ctrl.volume_changed.connect(self._cancel_polygon)
        ctrl.slice_changed.connect(self._cancel_polygon)
        # 测量增删/撤销/清空后重绘（不重建底层图像缓存，仅刷新叠加层）
        ctrl.measurements_changed.connect(self.update)
        # 切换病例清空测量；切层取消进行中的测量（测量与所在层绑定）
        ctrl.volume_changed.connect(self._clear_measurements)
        ctrl.slice_changed.connect(self._cancel_measurement)
        # 滚动切片/切换到其他视图的新切片时，旧位置的实时探针已失效，必须立刻清除
        ctrl.slice_changed.connect(self._clear_probe)
        # ROI 增删/撤销后重绘叠加层
        ctrl.rois_changed.connect(self.update)

    # ---------- 切片 ----------
    def _slice2d(self):
        v = self.ctrl.volume
        if v is None:
            return None, None
        k, j, i = (self.ctrl.index(ViewerController.AXIAL),
                   self.ctrl.index(ViewerController.SAGITTAL),
                   self.ctrl.index(ViewerController.CORONAL))
        b, e = v.base_mask, v.edit_mask
        if self.view_id == ViewerController.AXIAL:
            img = v.data[k]
            mb = None if b is None else b[k]
            me = None if e is None else e[k]
        elif self.view_id == ViewerController.SAGITTAL:
            img = v.data[:, :, j]       # (z, y)
            mb = None if b is None else b[:, :, j]
            me = None if e is None else e[:, :, j]
        else:
            img = v.data[:, i, :]       # (z, x)
            mb = None if b is None else b[:, i, :]
            me = None if e is None else e[:, i, :]
        # 只在 2D 平面级合并，避免 v.mask 属性合并整个 3D 数组
        msk = _merge2d(mb, me)
        if self.view_id != ViewerController.AXIAL:
            # 体数据按 (z, y, x) 存储，z=0 是脚侧；屏幕行 0 在顶部，
            # 因此矢状/冠状必须上下翻转，保证 S 在上、I 在下
            img = img[::-1]
            msk = None if msk is None else msk[::-1]
        return np.ascontiguousarray(img), msk

    def _to_gray_qimage(self, plane: np.ndarray) -> QImage:
        # 严格的 Window/Level 线性映射，与 3D Slicer 完全一致：
        # float32 全程运算 → clip 到 0-255 → 再转 uint8，不做任何整数截断，
        # 也不对黑场点做任何额外抬升（抬升会让画面整体偏暗）。
        wl, ww = self.ctrl.wl, self.ctrl.ww
        values = plane.astype(np.float32)
        lo, hi = wl - ww / 2.0, wl + ww / 2.0
        if hi <= lo:
            hi = lo + 1.0
        g = (values - lo) / (hi - lo) * 255.0
        g = np.clip(g, 0, 255).astype(np.uint8)
        self._cached_gray_arr = g
        h, w = g.shape
        img = QImage(g.data, w, h, w, QImage.Format_Grayscale8)
        return img.copy()  # copy: 脱离 numpy 缓冲生命周期

    # ---------- 坐标变换 ----------
    def reset_view(self):
        """恢复初始平移与缩放（不影响切片、窗宽窗位和已勾画的 Mask）。"""
        self._reset_view()
        self.update()

    def _reset_view(self):
        self._zoom = 1.0
        self._pan = QPointF(0, 0)
        self._invalidate_cache()

    def _invalidate_cache(self):
        """使缓存失效（切换切片、窗宽窗位变化、mask 完整更新时调用）。"""
        self._cached_plane = None
        self._cached_msk = None
        self._cached_gray_img = None
        self._cached_gray_arr = None
        self._cached_mask_img = None
        self._cache_slice_idx = -1
        self._disp_img = None
        self._disp_key = None
        self.update()

    def release_cache(self):
        """切换病例前释放本视图的切片 / 叠加层 / 预览缓存，避免内存累积。"""
        self._invalidate_cache()
        self._src_rect = None
        self._img_rect = None
        self._preview_img = None
        self._preview_dst = None
        self._poly_points = []
        self._cursor_view_pos = None
        self._drag = None
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._clear_measurements(repaint=False)

    def _ensure_slice_cache(self):
        """按切片索引缓存 2D 平面，拖动勾画时不再反复切片/拷贝。"""
        idx = self.ctrl.index(self.view_id)
        if self._cache_slice_idx == idx and self._cached_plane is not None:
            return self._cached_plane, self._cached_msk
        plane, msk = self._slice2d()
        self._cached_plane = plane
        self._cached_msk = msk
        self._cached_gray_img = None
        self._cached_mask_img = None
        self._cache_slice_idx = idx
        return plane, msk

    def _fit_and_transform(self, img_w, img_h):
        """计算图像在控件中的绘制矩形（fit + zoom + pan），返回 QRectF。

        三个视图统一按整幅切片的物理尺寸等比缩放，绝不做任何像素级拉伸，
        也**不再按各视图各自的内容范围裁剪**——裁剪会让同一体素在不同视图
        落在不同的相对位置（准星看起来错位），这里统一用整幅图像，
        保证三个视图的坐标映射完全一致。
        绘制源矩形写入 self._src_rect，供准星/箭头/文字/鼠标反算共用。
        """
        from PySide6.QtCore import QRectF
        cw, ch = self.width(), self.height()
        if img_w == 0 or img_h == 0:
            return QRectF()

        # spacing 顺序 (sx, sy, sz)；_PLANE_AXES[view_id] = (row_axis, col_axis) 按 (z,y,x) 索引
        sx, sy, sz = (1.0, 1.0, 1.0)
        v = self.ctrl.volume
        if v is not None and len(v.spacing) == 3:
            # 某些头文件会出现负 spacing，物理尺寸取绝对值
            sx, sy, sz = (abs(float(s)) if s else 1.0 for s in v.spacing)
        row_axis, col_axis = _PLANE_AXES[self.view_id]
        spacing_axis = (sz, sy, sx)   # 对齐 (z,y,x)
        s_row = spacing_axis[row_axis]
        s_col = spacing_axis[col_axis]

        base = min(cw / (img_w * s_col), ch / (img_h * s_row))
        # 四周留白仅作用于“DICOM 序列的轴位”（NIfTI 及其它视图保持原样）
        is_dicom = bool(v is not None and v.metadata.get("dicom"))
        _MARGIN_RATIO = (0.12 if (self.view_id == ViewerController.AXIAL and is_dicom)
                         else 0.0)
        base *= (1.0 - 2.0 * _MARGIN_RATIO)
        self._src_rect = (0, 0, img_w, img_h)
        phys_w, phys_h = img_w * s_col, img_h * s_row

        scale = base * self._zoom
        new_w = max(1, int(round(phys_w * scale)))
        new_h = max(1, int(round(phys_h * scale)))
        # 绝对居中：装得下就死锁正中，装不下才允许平移（且不允许拽出空白）
        offset_x = self._centered_offset(new_w, cw, "x")
        offset_y = self._centered_offset(new_h, ch, "y")
        return QRectF(QRect(offset_x, offset_y, new_w, new_h))

    def _centered_offset(self, size, cell, axis):
        """一维定位：默认居中，拖拽时允许平移，但至少保留 24px 可见。"""
        pan = self._pan.x() if axis == "x" else self._pan.y()
        limit = max(0.0, (size + cell) / 2.0 - 24)
        pan = max(-limit, min(limit, pan))
        if axis == "x":
            self._pan.setX(pan)
        else:
            self._pan.setY(pan)
        return int(round((cell - size) / 2.0 + pan))

    def view_to_pixel(self, pos: QPointF):
        """控件坐标 -> 切片像素 (a=行, b=列)；越界返回 None。

        用当前绘制矩形与源矩形的 scale/offset 精确反算，保证勾画与准星对齐。
        """
        r = self._img_rect
        src = self._src_rect
        if r is None or src is None or r.width() <= 0 or r.height() <= 0:
            return None
        plane, _ = self._ensure_slice_cache()
        if plane is None:
            return None
        h, w = plane.shape
        b0, a0, bw, bh = src
        if bw <= 0 or bh <= 0:
            return None
        b = int((pos.x() - r.x()) * bw / r.width()) + b0
        a = int((pos.y() - r.y()) * bh / r.height()) + a0
        # 只认可见影像区域：点在外围黑边时不改变定位
        if b0 <= b < b0 + bw and a0 <= a < a0 + bh and 0 <= a < h and 0 <= b < w:
            return a, b
        return None

    # ---------- 绘制 ----------
    def paintEvent(self, event):
        p = QPainter(self)
        # 只填充本次需要重绘的区域（脏矩形），不是整个控件
        p.fillRect(event.rect(), QColor(0, 0, 0))
        plane, msk = self._ensure_slice_cache()
        if plane is None:
            p.setPen(QColor(160, 160, 160))
            p.drawText(self.rect(), Qt.AlignCenter, f"{self.title}\n未加载数据")
            p.end()
            return

        # 跨层生长验证：三个视图在实际 paintEvent 中打印当前平面的 Mask 像素数。
        # 只有勾选 3D 跨层时输出，避免日常调窗/平移刷爆日志。
        if getattr(self.ctrl, "grow_3d", False):
            mask_pixels = 0 if msk is None else int(np.count_nonzero(msk))
            print(f"{self.title} drawing mask, pixels={mask_pixels}", flush=True)

        # 灰度图缓存
        if self._cached_gray_img is None:
            self._cached_gray_img = self._to_gray_qimage(plane)
        qimg = self._cached_gray_img

        rect = self._fit_and_transform(qimg.width(), qimg.height())
        self._img_rect = rect
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)
        p.setRenderHint(QPainter.Antialiasing, True)
        # 优先用高质量重采样预渲染到目标尺寸，再 1:1 贴图：
        # 单次重采样（放大 BICUBIC / 缩小 LANCZOS），避免双线性缩放的发虚与块状
        disp = self._display_image(rect)
        if disp is not None:
            p.setRenderHint(QPainter.SmoothPixmapTransform, False)
            p.drawImage(QPointF(rect.x(), rect.y()), disp)
            p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        else:
            self._draw_image_clipped(p, rect, qimg)

        # mask 叠加层（红，约 30% 透明），同样只画脏矩形对应的子块
        if msk is not None and self.ctrl.show_mask_2d:
            if self._cached_mask_img is None:
                self._cached_mask_img = self._build_mask_overlay()
            if self._cached_mask_img is not None:
                self._draw_image_clipped(p, rect, self._cached_mask_img)

        # 十字线（虚线贯穿整个控件，箭头在控件最外缘）
        self._draw_crosshair(p, rect, plane.shape)

        # 右侧竖直物理标尺（按 PixelSpacing 换算毫米）
        self._draw_scale_bar(p, rect)

        # 方向字母（A/P/R/L/S/I）：暂时隐藏，避免与 overlay 角标重叠
        # self._draw_orientation_markers(p, QRectF(self.rect()))

        # 手绘轮廓预览（点在图上，未填充的折线）
        self._draw_polygon_preview(p)

        # 画刷/橡皮的圆形指示圈（最上层，跟随鼠标）
        self._draw_brush_cursor(p)

        # 自动勾勒预览（绿色半透明 + 亮边），左键确认后才真正写入 mask
        if self._preview_img is not None and self._preview_dst is not None:
            p.drawImage(self._preview_dst, self._preview_img)

        # 标题与窗信息：悬浮在控件左上角 / 左下角，像贴在玻璃上
        self._draw_overlay_text(p)

        # 测量叠加层：独立图层，paintEvent 最末绘制（不碰底层 Numpy 数据）
        self._draw_measurements(p)

        # 乳腺 ROI：矩形/圆形框（固定蓝色、选中红色、拖拽半透明蓝虚线）
        self._draw_rois(p)

        # 像素探针：青色文字直接叠在图像上，无底框（对齐 Slicer 的取色提示）
        self._draw_probe_overlay(p)
        p.end()

    # ---------- 像素探针叠加层 ----------

    def _probe_font(self) -> QFont:
        """探针文本字体：11px 无衬线，与参考图的取色提示一致。"""
        f = QFont("Microsoft YaHei")
        f.setPixelSize(11)
        return f

    def _probe_bounds(self, info=None) -> QRect:
        """探针标记与文本可能出现的区域（用于局部重绘，避免整屏刷新）。"""
        info = info or self._probe_info
        if not info:
            return QRect()
        fm = QFontMetrics(self._probe_font())
        lines = info["lines"]
        tw = max(fm.horizontalAdvance(l) for l in lines)
        th = fm.height() * len(lines)
        a = info["pos"]
        # 文本可能画在光标右下或左上，取并集再留余量
        return QRect(int(a.x()) - tw - 40, int(a.y()) - th - 40,
                     tw * 2 + 80, th * 2 + 80)

    def _clear_probe(self):
        """清除跟随鼠标的悬浮取值（钉住的标记走撤销栈，不在这里清）。"""
        if self._probe_info is None:
            return
        dirty = self._probe_bounds()
        self._probe_info = None
        if not dirty.isNull():
            self.update(dirty)

    def _clear_probe_hover(self):
        """同 _clear_probe：只清悬浮值，保留已钉住的探针标记。"""
        self._clear_probe()

    def _probe_spacing(self):
        """体数据物理间距 (sx, sy, sz)；缺失时退化为 1mm。"""
        v = self.ctrl.volume
        sp = getattr(v, "spacing", None) if v is not None else None
        try:
            sx, sy, sz = (float(sp[0]), float(sp[1]), float(sp[2]))
            if sx > 0 and sy > 0 and sz > 0:
                return sx, sy, sz
        except (TypeError, ValueError, IndexError):
            pass
        return 1.0, 1.0, 1.0

    def _probe_lines(self, mm, value):
        """两行探针文字：物理坐标（L/A/F, mm）+ 密度值。"""
        l_val, a_val, f_val = mm
        val_str = "—" if value is None else f"{float(value):.1f}"
        return [f"L:{l_val:.1f}  A:{a_val:.1f}  F:{f_val:.1f}",
                f"Value:{val_str} HU"]

    def _probe_data_at(self, pos):
        """把鼠标位置换算成探针数据；黑边/越界返回 None。

        返回的 dict 同时可直接作为一条可撤销的测量记录（type=probe）。
        """
        px = self.view_to_pixel(pos)
        if px is None:
            return None
        a, b = px
        va, vb = self._to_vol(px)
        gray = self.ctrl.gray_value_at(self.view_id, va, vb)
        # 三轴索引：根据视图类型把平面坐标映射回体数据的 (z, y, x)
        idx = self.ctrl._idx
        view = self.view_id
        if view == ViewerController.AXIAL:
            z_coord = idx[0]
            y_coord, x_coord = va, vb
        elif view == ViewerController.SAGITTAL:
            x_coord = idx[1]
            z_coord, y_coord = va, vb
        else:  # CORONAL
            y_coord = idx[2]
            z_coord, x_coord = va, vb
        sx, sy, sz = self._probe_spacing()
        mm = (x_coord * sx, y_coord * sy, z_coord * sz)
        return {
            "type": "probe",
            "slice": self.ctrl.index(self.view_id),
            "pts": [(a, b)],
            "value": 0.0 if gray is None else float(gray),
            "coords": (int(x_coord), int(y_coord), int(z_coord)),
            "mm": tuple(float(v) for v in mm),
            "lines": self._probe_lines(mm, gray),
            "pos": QPointF(pos),
        }

    def _draw_probe_marker(self, p: QPainter, center: QPointF, color: QColor):
        """取值标记：固定颜色的细十字（与参考图一致，无箭头）。

        先描 1px 深色底再画彩线，亮器官/暗背景上都是同一颜色，不会“变色”。
        """
        cx, cy = center.x(), center.y()
        arm = 9.0
        p.save()
        p.setRenderHint(QPainter.Antialiasing, True)
        for width, col in ((2.6, QColor(0, 0, 0, 150)), (1.2, color)):
            pen = QPen(col, width)
            pen.setCapStyle(Qt.FlatCap)
            p.setPen(pen)
            p.drawLine(QPointF(cx - arm, cy), QPointF(cx + arm, cy))
            p.drawLine(QPointF(cx, cy - arm), QPointF(cx, cy + arm))
        p.restore()

    def _draw_probe_item(self, p: QPainter, info, color: QColor):
        """绘制一组探针标记 + 两行数值文字（无底框，深色描边提升可读性）。"""
        a = info["pos"]
        lines = info["lines"]
        self._draw_probe_marker(p, a, color)

        fm = p.fontMetrics()
        line_h = fm.height()
        text_w = max(fm.horizontalAdvance(l) for l in lines)
        text_h = line_h * len(lines)
        w, h = float(self.width()), float(self.height())
        # 默认在标记右侧，越界自动翻到左侧/上方，保证文字完整可见
        x = a.x() + 14
        y = a.y() - text_h / 2.0 + fm.ascent()
        if x + text_w > w - 4:
            x = a.x() - 14 - text_w
        y = min(max(y, fm.ascent() + 4.0),
                h - 4.0 - text_h + fm.ascent())
        x = max(4.0, x)

        # 深色描边提升亮区可读性
        p.setPen(QColor(0, 0, 0, 170))
        for i, line in enumerate(lines):
            p.drawText(QPointF(x + 1, y + i * line_h + 1), line)
        p.setPen(color)
        for i, line in enumerate(lines):
            p.drawText(QPointF(x, y + i * line_h), line)

    def _draw_probe_overlay(self, p: QPainter):
        """跟随鼠标的悬浮取值（钉住的标记由 _draw_measurements 统一绘制）。"""
        if self._probe_info is None:
            return
        p.save()
        p.setRenderHint(QPainter.TextAntialiasing, True)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setFont(self._probe_font())
        self._draw_probe_item(p, self._probe_info, self._PROBE_COLOR)
        p.restore()

    # ---------- DICOM / NIfTI Overlay ----------

    def _draw_overlay_text(self, p: QPainter):
        """四角信息叠加层：与 3D 视图统一的字号、配色与底衬。

        微软雅黑 8/9px、浅灰 #E8E8E8、淡黑圆角底、边距 6px；
        左上视图名+患者信息、右上厂家+模态、左下扫描参数、右下动态值。
        """
        v = self.ctrl.volume
        data = _overlay_data(v)

        margin = 6
        w, h = self.width(), self.height()
        if w <= 2 * margin or h <= 2 * margin:
            return

        font = QFont(p.font())
        font.setFamily("Microsoft YaHei")
        font.setPixelSize(9 if w >= 420 else 8)
        font.setBold(False)
        p.setFont(font)

        fm = p.fontMetrics()
        pad = 3
        gap = 6
        line_h = fm.height()          # 逐行步长=字高，紧凑不重叠

        def measure(lines):
            lines = [l for l in lines if l and l.strip()]
            if not lines:
                return None
            bw = min(max(fm.horizontalAdvance(l) for l in lines),
                     w - 2 * margin)
            return lines, QRect(0, 0, bw + 2 * pad, line_h * len(lines) + 2 * pad)

        tl = measure(self._overlay_top_left(data))
        tr = measure(self._overlay_top_right(data))
        bl = measure(self._overlay_bottom_left(data))
        br = measure(self._overlay_bottom_right())

        # 左上：视图名 + 患者信息
        if tl:
            lines, r = tl
            r.moveTopLeft(QPoint(margin, margin))
            self._draw_overlay_block(p, r, lines, False, pad, line_h)
            tl_right, tl_bottom = r.right(), r.bottom()
        else:
            tl_right, tl_bottom = margin, margin

        # 右上：厂家 + 模态；与左上撞车时下移
        if tr:
            lines, r = tr
            x = w - margin - r.width()
            y = margin if x > tl_right + gap else tl_bottom + gap
            r.moveTopLeft(QPoint(x, y))
            self._draw_overlay_block(p, r, lines, True, pad, line_h)

        # 左下：扫描参数 / spacing
        if bl:
            lines, r = bl
            r.moveTopLeft(QPoint(margin, h - margin - r.height()))
            self._draw_overlay_block(p, r, lines, False, pad, line_h)
            bl_right, bl_top = r.right(), r.top()
        else:
            bl_right, bl_top = margin, h - margin

        # 右下：WL / WW、Slice、Zoom；与左下撞车时上移
        if br:
            lines, r = br
            x = w - margin - r.width()
            y = h - margin - r.height()
            if x <= bl_right + gap:
                y = bl_top - gap - r.height()
            r.moveTopLeft(QPoint(x, y))
            self._draw_overlay_block(p, r, lines, True, pad, line_h)

    def _draw_overlay_block(self, p: QPainter, rect: QRect, lines: list,
                            right_align: bool, pad: int, line_h: int):
        """在 rect 内逐行画一块 overlay：淡黑圆角底 + 细描边 + 高亮浅灰字。"""
        if rect.width() <= 0 or rect.height() <= 0 or not lines:
            return

        # 与 3D 视图一致的淡黑圆角底衬
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 95))
        p.drawRoundedRect(QRectF(rect), 2, 2)
        p.setBrush(Qt.NoBrush)

        text_rect = rect.adjusted(pad, pad, -pad, -pad)
        flags = (Qt.AlignRight if right_align else Qt.AlignLeft) | Qt.AlignVCenter

        for i, line in enumerate(lines):
            row = QRect(text_rect.x(), text_rect.y() + i * line_h,
                        text_rect.width(), line_h)
            # 细黑描边，保证极亮/极暗背景下都可读
            p.setPen(QColor(0, 0, 0, 150))
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                p.drawText(row.translated(dx, dy), flags, line)
            # 中灰主字（#AAAAAA），与 3D 视图统一
            p.setPen(OVERLAY_TEXT_COLOR)
            p.drawText(row, flags, line)

    # ---------- 四角内容生成 ----------

    def _overlay_top_left(self, data: dict) -> list:
        """左上：视图名 / 患者ID / 日期 / 性别,年龄（与 3D 视图一致）。"""
        lines = [self.title]
        if data.get("is_dicom"):
            if data.get("patient_id"):
                lines.append(data["patient_id"])
            if data.get("study_date"):
                lines.append(data["study_date"])
            sex_age = ",".join(
                x for x in (data.get("sex"), data.get("age")) if x)
            if sex_age:
                lines.append(sex_age)
        elif data.get("shape"):
            lines.append(f"Shape {data['shape']}")
        return lines

    def _overlay_top_right(self, data: dict) -> list:
        """右上：设备厂家 + 模态。"""
        out = []
        if data.get("manufacturer"):
            out.append(data["manufacturer"])
        if data.get("modality"):
            out.append(data["modality"])
        return out

    def _overlay_bottom_left(self, data: dict) -> list:
        """左下：扫描参数（kV / mAs / 层厚）；NIfTI 显示 spacing。"""
        if not data.get("is_dicom"):
            out = []
            if data.get("spacing"):
                out.append(f"Spacing {data['spacing']}")
            return out
        scan_parts = []
        if data.get("kvp"):
            scan_parts.append(data["kvp"])
        if data.get("mas"):
            scan_parts.append(data["mas"])
        if data.get("thickness"):
            scan_parts.append(data["thickness"])
        return ["  ".join(scan_parts)] if scan_parts else []

    def _overlay_bottom_right(self) -> list:
        """右下角：WL / WW / Slice / Zoom —— 全部动态。"""
        v = self.ctrl.volume
        if v is None:
            return []
        z, y, x = v.shape_zyx
        total = {self.ctrl.AXIAL: z,
                 self.ctrl.SAGITTAL: x,
                 self.ctrl.CORONAL: y}[self.view_id]
        cur = self.ctrl.index(self.view_id) + 1
        return [
            f"WL {self.ctrl.wl:.0f} / WW {self.ctrl.ww:.0f}",
            f"Slice {cur}/{total}",
            f"Zoom {self._zoom:.2f}×",
        ]

    def _draw_image_clipped(self, p: QPainter, rect: QRectF, img: QImage):
        """只绘制 clip 区域对应的图像子块，实现脏矩形局部刷新。

        源矩形取 self._src_rect（裁过黑边），保证与准星/文字使用同一几何。
        """
        src = self._src_rect
        if rect.width() <= 0 or rect.height() <= 0 or src is None:
            return
        b0, a0, bw, bh = src
        if bw <= 0 or bh <= 0:
            return
        full_src = QRectF(b0, a0, bw, bh)
        clip = p.clipBoundingRect()
        if clip.isEmpty() or clip.contains(rect):
            p.drawImage(rect, img, full_src)
            return

        # clip（控件坐标）-> 切片像素 -> 再映射回本块的目标矩形
        kx = bw / rect.width()
        ky = bh / rect.height()
        x0 = max(b0, int((clip.x() - rect.x()) * kx + b0) - 1)
        y0 = max(a0, int((clip.y() - rect.y()) * ky + a0) - 1)
        x1 = min(b0 + bw, int((clip.right() - rect.x()) * kx + b0) + 2)
        y1 = min(a0 + bh, int((clip.bottom() - rect.y()) * ky + a0) + 2)
        if x1 <= x0 or y1 <= y0:
            return
        block = QRectF(x0, y0, x1 - x0, y1 - y0)
        dst = QRectF(rect.x() + (x0 - b0) / kx, rect.y() + (y0 - a0) / ky,
                     (x1 - x0) / kx, (y1 - y0) / ky)
        p.drawImage(dst, img, block)

    def _display_image(self, rect: QRectF):
        """用 vtkImageReslice 把当前切片按目标尺寸重采样，返回 1:1 贴图。

        矢状/冠状的层厚方向（本数据 1.7mm 对 0.379mm）需要拉伸约 2.7 倍，
        直接让 QPainter 缩放容易在层间产生硬边。这里交给 VTK 的
        SetInterpolationModeToLinear 在 CPU 上做双线性插值，按目标像素一次
        算好，避免层状条纹。结果按（切片、窗值、尺寸、裁剪框）缓存。
        """
        src = self._src_rect
        arr = self._cached_gray_arr
        if src is None or arr is None:
            return None
        b0, a0, bw, bh = src
        dw, dh = int(round(rect.width())), int(round(rect.height()))
        if dw < 2 or dh < 2:
            return None
        # 放大倍数过大时交给 QPainter，避免每次重采样巨图造成卡顿
        if dw * dh > 6 * max(1, self.width() * self.height()):
            return None

        key = (self._cache_slice_idx, float(self.ctrl.wl), float(self.ctrl.ww),
               dw, dh, src)
        if key == self._disp_key and self._disp_img is not None:
            return self._disp_img

        h, w = arr.shape
        x0, y0 = max(0, b0), max(0, a0)
        x1, y1 = min(w, b0 + bw), min(h, a0 + bh)
        if x1 <= x0 or y1 <= y0:
            return None
        crop = np.ascontiguousarray(arr[y0:y1, x0:x1])
        # 只在当前这一张切面上做层厚方向的线性插值（毫秒级），
        # 不动 3D 体积，内存保持原始大小
        crop = self._stretch_rows(crop, self._row_scale(), dh)
        out = self._reslice_linear(crop, dw, dh)
        if out is None:
            return None
        img = QImage(out.data, dw, dh, out.strides[0], QImage.Format_Grayscale8).copy()
        self._disp_img = img
        self._disp_key = key
        return img

    def _row_scale(self) -> float:
        """当前视图行方向的层厚拉伸倍数（轴位为 1，矢状/冠状约 4.5）。"""
        vol = self.ctrl.volume
        if vol is None:
            return 1.0
        sx, sy, sz = vol.spacing
        per_axis = (sz, sy, sx)            # 与 _PLANE_AXES 的 (z, y, x) 对齐
        try:
            r, c = _PLANE_AXES[self.view_id]
        except Exception:
            return 1.0
        rs, cs = per_axis[r], per_axis[c]
        if rs <= 0 or cs <= 0:
            return 1.0
        return max(1.0, float(rs) / float(min(rs, cs)))

    @staticmethod
    def _stretch_rows(arr: np.ndarray, factor: float, target_h: int = 0):
        """把一张 2D 切片的行方向做线性插值（仅当前切面，不做全局体积）。

        target_h 用来封顶：控件本身只需这么多行时就不额外超采样，
        避免“先插到 538 行再缩到 264 行”造成二次重采样和摩尔纹。
        """
        if factor <= 1.01:
            return arr
        h = arr.shape[0]
        out_h = max(h, int(round(h * factor)))
        if target_h > 0:
            out_h = min(out_h, max(h, int(target_h)))
        if out_h <= h:
            return arr
        zi = np.arange(out_h, dtype=np.float32) * ((h - 1) / max(1, out_h - 1))
        z0 = np.floor(zi).astype(np.int32)
        z1 = np.minimum(z0 + 1, h - 1)
        t = (zi - z0).astype(np.float32)[:, None]
        a = arr[z0].astype(np.float32)
        b = arr[z1].astype(np.float32)
        return np.clip(a + (b - a) * t, 0, 255).astype(np.uint8)

    @staticmethod
    def _reslice_linear(crop: np.ndarray, dw: int, dh: int):
        """单次高质量重采样：放大 BICUBIC、缩小 LANCZOS。

        用 PIL 而不是 vtkImageReslice：VTK 首次调用要初始化渲染/重采样管线
        （实测约 2.2 秒），会正好卡在用户第一笔/首次绘制时；PIL 稳定在 2ms。
        """
        try:
            from PIL import Image as _PILImage

            h0, w0 = crop.shape
            if (w0, h0) == (dw, dh):
                return np.ascontiguousarray(crop)
            pic = _PILImage.fromarray(crop)
            resample = (_PILImage.BICUBIC if (dw > w0 or dh > h0)
                        else _PILImage.LANCZOS)
            return np.ascontiguousarray(np.asarray(pic.resize((dw, dh), resample)))
        except Exception:
            return None

    # ---------- mask 叠加层 ----------
    def _mask_rgba(self):
        """Mask 叠加层配色：半自动勾画（区域生长 / K-Means）统一亮黄。

        两种算法结果不再分红绿，避免医生视觉疲劳；
        手动画笔/橡皮等仍沿用默认红色叠加。
        """
        if (self.ctrl.mode == InteractionMode.PAINT
                and self.ctrl.brush_shape in ("grow", "kmeans")):
            return (255, 200, 0, 100)
        return _MASK_RGBA

    def _recolor_mask_overlay(self):
        """切换半自动工具时重建叠加层缓存，让 Mask 颜色随算法即时变化。"""
        self._cached_mask_img = None
        self.update()

    def _build_mask_overlay(self):
        """由当前切片合并结果生成完整 RGBA 叠加层（缓存未命中时调用）。"""
        plane = self._cached_plane
        if plane is None:
            return None
        h, w = plane.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        if self._cached_msk is not None:
            rgba[self._cached_msk > 0] = self._mask_rgba()
        return QImage(rgba.data, w, h, w * 4,
                      QImage.Format_RGBA8888).copy()

    def _mask_patch(self, a0, a1, b0, b1):
        """只取画笔附近的小块 mask（平面级合并，不碰整个 3D 数组）。"""
        v = self.ctrl.volume
        if v is None:
            return None
        b, e = v.base_mask, v.edit_mask
        if b is None and e is None:
            return None
        k = self.ctrl.index(ViewerController.AXIAL)
        j = self.ctrl.index(ViewerController.SAGITTAL)
        i = self.ctrl.index(ViewerController.CORONAL)
        if self.view_id == ViewerController.AXIAL:
            pb = None if b is None else b[k, a0:a1, b0:b1]
            pe = None if e is None else e[k, a0:a1, b0:b1]
        elif self.view_id == ViewerController.SAGITTAL:
            # 矢状位平面 (z, y) 且显示时上下翻转过：显示行 -> 体素行再翻回来
            nz = b.shape[0] if b is not None else e.shape[0]
            r0, r1 = nz - a1, nz - a0
            pb = None if b is None else b[r0:r1, b0:b1, j][::-1]
            pe = None if e is None else e[r0:r1, b0:b1, j][::-1]
        else:
            # 冠状位平面 (z, x)，同样需要把显示行映射回体素行
            nz = b.shape[0] if b is not None else e.shape[0]
            r0, r1 = nz - a1, nz - a0
            pb = None if b is None else b[r0:r1, i, b0:b1][::-1]
            pe = None if e is None else e[r0:r1, i, b0:b1][::-1]
        return _merge2d(pb, pe)

    def _patch_mask_overlay(self, a0, a1, b0, b1):
        """把画笔刚改动的小块同步到缓存的叠加层 QImage 上（Source 覆盖）。"""
        if self._cached_mask_img is None:
            self._cached_mask_img = self._build_mask_overlay()
            if self._cached_mask_img is None:
                return
        patch = self._mask_patch(a0, a1, b0, b1)
        if patch is None or patch.size == 0:
            return
        dh, dw = patch.shape
        rgba = np.zeros((dh, dw, 4), dtype=np.uint8)
        rgba[patch > 0] = self._mask_rgba()
        img = QImage(rgba.data, dw, dh, dw * 4,
                     QImage.Format_RGBA8888).copy()
        p = QPainter(self._cached_mask_img)
        p.setCompositionMode(QPainter.CompositionMode_Source)
        p.drawImage(b0, a0, img)
        p.end()

    def _pixel_rect_to_widget(self, a0, a1, b0, b1):
        """切片像素矩形 -> 控件坐标矩形（用于 update(dirty_rect)）。

        必须减去源矩形原点 (b0, a0)，与 _draw_image_clipped 使用同一几何。
        """
        rect = self._img_rect
        src = self._src_rect
        if rect is None or src is None or rect.width() <= 0 or rect.height() <= 0:
            return None
        sb, sa, bw, bh = src
        if bw <= 0 or bh <= 0:
            return None
        sx, sy = rect.width() / bw, rect.height() / bh
        m = 2   # 外扩，覆盖抗锯齿边缘
        x0 = rect.x() + (b0 - sb - m) * sx
        y0 = rect.y() + (a0 - sa - m) * sy
        x1 = rect.x() + (b1 - sb + m) * sx
        y1 = rect.y() + (a1 - sa + m) * sy
        return QRectF(x0, y0, x1 - x0, y1 - y0).toAlignedRect()

    def prewarm_paint(self):
        """进入勾画模式 / 首次落笔前预热：分配 edit_mask、切片缓存与叠加层。

        ensure_mask() 首次要为整卷分配 edit_mask（本数据约 96MB），
        _build_mask_overlay() 也要分配整幅 RGBA，全部提前到这里做，
        避免第一笔时界面卡住。
        """
        v = self.ctrl.volume
        if v is None:
            return
        v.ensure_mask()
        plane, _ = self._ensure_slice_cache()
        if plane is not None and self._cached_gray_img is None:
            self._cached_gray_img = self._to_gray_qimage(plane)
        if self._cached_mask_img is None:
            self._cached_mask_img = self._build_mask_overlay()
        # 顺带把当前切片的目标尺寸贴图也算好，避免进入模式后首帧重采样
        if self._cached_gray_img is not None:
            rect = self._fit_and_transform(self._cached_gray_img.width(),
                                           self._cached_gray_img.height())
            self._img_rect = rect
            self._display_image(rect)
        self.update()

    def _refresh_brush_area(self, a: int, b: int):
        """画笔/橡皮落到 (a, b)：只刷新增量像素并局部重绘。"""
        plane = self._cached_plane
        if plane is None:
            return
        h, w = plane.shape
        r = int(self.ctrl.brush_radius) + 1
        a0, a1 = max(0, a - r), min(h, a + r + 1)
        b0, b1 = max(0, b - r), min(w, b + r + 1)
        if a1 <= a0 or b1 <= b0:
            return
        self._patch_mask_overlay(a0, a1, b0, b1)
        wr = self._pixel_rect_to_widget(a0, a1, b0, b1)
        if wr is not None:
            self.update(wr)      # ← 只重绘这一小块

    # ---------- 手绘轮廓预览 ----------
    def _on_mode_changed(self, _mode=None):
        """切换交互模式：清掉手绘/自动勾勒预览、进行中测量，并切换光标。"""
        self._cancel_polygon()
        self._cursor_view_pos = None
        # 切出测量模式只取消“进行中”的橡皮筋，已完成的测量线保留
        self._cancel_measurement()
        self._recolor_mask_overlay()     # 工具配色随模式刷新
        self._clear_probe()              # 切模式立刻清掉探针文字
        # probe tooltip：切换到非 probe 子模式时隐藏
        if self.ctrl.mode == InteractionMode.MEASURE:
            self.setCursor(Qt.CrossCursor)
            if self.ctrl.measure_sub_mode != "probe":
                QToolTip.hideText()
        elif self.ctrl.mode == InteractionMode.ROI:
            # ROI 绘制：十字准星，左键拖拽画框
            self.setCursor(Qt.CrossCursor)
            QToolTip.hideText()
        elif (self.ctrl.mode == InteractionMode.ERASE
                and self.ctrl.erase_sub_mode == "measure"):
            # 清除测量：隐藏系统光标，由 paintEvent 画一个红色空心大圆圈
            # （半径为清除画笔圆圈的 1.75 倍），提示这是大范围删除工具，
            # 且该模式下左键只删测量线、绝不写 Edit_Mask。
            self.setCursor(Qt.BlankCursor)
            QToolTip.hideText()
        else:
            self.unsetCursor()
            QToolTip.hideText()
        self._erase_measure_hover = None   # 切模式 / 子模式清掉悬停高亮
        self.current_hovered_measurement_id = None
        # 切换模式清掉未完成的 ROI 拖拽与选中（已固定的 ROI 保留，用 Delete 显式删除）
        self._roi_drag = None
        self._roi_selected = None
        self._roi_preview_rect = None
        self.update()

    def _brush_ring_radius(self) -> float:
        """画刷指示圈在控件上的半径（像素）。物理半径按 spacing 等比换算。"""
        rect = self._img_rect
        src = self._src_rect
        v = self.ctrl.volume
        if rect is None or src is None or v is None or rect.width() <= 0:
            return 0.0
        if len(v.spacing) != 3:
            return 0.0
        _, _, bw, _ = src
        if bw <= 0:
            return 0.0
        sx, sy, sz = (abs(float(s)) if s else 1.0 for s in v.spacing)
        per_axis = (sz, sy, sx)
        try:
            r_axis, c_axis = _PLANE_AXES[self.view_id]
        except Exception:
            return 0.0
        s_row, s_col = per_axis[r_axis], per_axis[c_axis]
        if s_col <= 0:
            return 0.0
        r_mm = self.ctrl.brush_radius * min(s_row, s_col)
        return r_mm * rect.width() / (bw * s_col)

    def _ring_dirty_rect(self, pos) -> QRect:
        r = self._brush_ring_radius()
        # 清除测量的指示圈放大 1.75 倍，脏矩形也要相应放大，避免移动残影
        if (self.ctrl.mode == InteractionMode.ERASE
                and self.ctrl.erase_sub_mode == "measure"):
            r *= 1.75
        r += 6
        return QRectF(pos.x() - r, pos.y() - r, 2 * r, 2 * r).toAlignedRect()

    def _draw_scale_bar(self, p: QPainter, rect):
        """右侧竖直物理标尺：长度用 PixelSpacing 换算成毫米并标注。

        取一个“整数毫米”刻度（5/10/20/50/100…），其屏幕长度控制在控件
        高度的 ~30% 以内；随缩放实时变化，pan 不影响（标尺贴控件右缘）。
        """
        v = self.ctrl.volume
        src = self._src_rect
        if v is None or src is None or rect is None or len(v.spacing) != 3:
            return
        _, _, bw, _ = src
        if bw <= 0 or rect.width() <= 0:
            return
        sx, sy, sz = (abs(float(s)) if s else 1.0 for s in v.spacing)
        try:
            row_axis, col_axis = _PLANE_AXES[self.view_id]
        except Exception:
            return
        s_col = (sz, sy, sx)[col_axis]
        if s_col <= 0:
            return
        px_per_mm = rect.width() / (bw * s_col)
        if px_per_mm <= 0:
            return

        target = self.height() * 0.30
        mm = 5
        for cand in (5, 10, 20, 50, 100, 200, 500):
            if cand * px_per_mm <= target:
                mm = cand
            else:
                break

        length = mm * px_per_mm
        x = self.width() - 18.0
        cy = self.height() / 2.0
        y0, y1 = cy - length / 2.0, cy + length / 2.0
        if y1 - y0 < 6:
            return

        p.save()
        p.setRenderHint(QPainter.Antialiasing, True)
        for lw, color in ((3, QColor(0, 0, 0, 160)),
                          (1, QColor(232, 232, 232))):
            pen = QPen(color)
            pen.setWidth(lw)
            pen.setCapStyle(Qt.FlatCap)
            p.setPen(pen)
            p.drawLine(QPointF(x, y0), QPointF(x, y1))          # 竖线
            p.drawLine(QPointF(x - 5, y0), QPointF(x + 5, y0))  # 上下端帽
            p.drawLine(QPointF(x - 5, y1), QPointF(x + 5, y1))

        font = QFont("Microsoft YaHei")
        font.setPixelSize(9 if self.width() >= 420 else 8)
        font.setBold(False)
        p.setFont(font)
        p.setPen(QColor(232, 232, 232))
        p.drawText(QRectF(x - 64, cy - 8, 56, 16),
                   Qt.AlignRight | Qt.AlignVCenter, "%d mm" % mm)
        p.restore()

    def _brush_cursor_active(self) -> bool:
        """只有圆形笔刷和橡皮才需要指示圈；自动勾勒/手绘轮廓不需要。"""
        mode = self.ctrl.mode
        if mode == InteractionMode.ERASE:
            # 清除画笔 / 清除测量 都显示指示圈（清除测量是放大的红色空心圆）
            return True
        return mode == InteractionMode.PAINT and self.ctrl.brush_shape == "circle"

    def _draw_brush_cursor(self, p: QPainter):
        """在鼠标处画圆环，直观显示笔刷/橡皮会作用到哪里。"""
        if not self._brush_cursor_active():
            return
        pos = self._cursor_view_pos
        if pos is None:
            return
        r = self._brush_ring_radius()
        if r < 1.0:
            return
        mode = self.ctrl.mode
        erase = mode == InteractionMode.ERASE
        # 清除测量：大范围删除工具，圆圈放大 1.75 倍 + 红色描边，视觉压迫感更强
        erase_measure = erase and self.ctrl.erase_sub_mode == "measure"
        if erase_measure:
            r *= 1.75
            color = QColor(255, 70, 70)
        elif erase:
            color = QColor(255, 120, 96)
        else:
            color = QColor(255, 214, 90)
        p.save()
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setBrush(Qt.NoBrush)
        pen = QPen(QColor(0, 0, 0, 160))      # 深色描边，亮背景上也看得清
        pen.setWidth(4 if erase_measure else 3)
        p.setPen(pen)
        p.drawEllipse(pos, r, r)
        pen = QPen(color)
        pen.setWidth(2 if erase_measure else 1)
        p.setPen(pen)
        p.drawEllipse(pos, r, r)
        p.restore()

    def _cancel_polygon(self):
        self._clear_trace_preview()
        if self._poly_points or self._rubber_rect is not None:
            self._poly_points = []
            self._cursor_px = None
            self._rubber_rect = None
            self.update()

    # ---------- 自动勾勒预览 ----------
    def _schedule_trace_preview(self, pos: QPointF):
        """鼠标移动时按 60ms 节流重算预览区域（单次约 10~30ms）。"""
        self._pending_pos = pos
        if not self._preview_timer.isActive():
            self._preview_timer.start()

    def _run_trace_preview(self):
        pos = self._pending_pos
        if pos is None:
            return
        px = self.view_to_pixel(pos)
        if px is None:
            self._clear_trace_preview()
            return
        if px == self._preview_px:
            return
        self._preview_px = px
        va, vb = self._to_vol(px)
        self._set_trace_preview(self.ctrl.auto_region(self.view_id, va, vb))

    def _set_trace_preview(self, region):
        """更新预览图并按新旧脏矩形局部重绘。"""
        old = self._preview_rect
        if region is None or not region.any():
            self._preview_region = None
            self._preview_img = None
            self._preview_dst = None
            self._preview_rect = None
            if old is not None:
                self.update(old)
            return
        self._preview_region = region
        self._preview_img, self._preview_dst, self._preview_rect = \
            self._build_preview_image(region)
        if self._preview_img is None:
            return
        dirty = self._preview_rect if old is None else self._preview_rect.united(old)
        self.update(dirty)

    def _build_preview_image(self, region):
        """把区域裁剪成局部 RGBA 预览图（填充半透明 + 边界高亮）。"""
        plane = self._cached_plane
        rect = self._img_rect
        src = self._src_rect
        if plane is None or rect is None or src is None or self._preview_px is None:
            return None, None, None
        sb, sa, bw, bh = src
        if bw <= 0 or bh <= 0:
            return None, None, None
        h, w = plane.shape
        # 区域在体数据坐标里，与本视图的显示（已上下翻转）对齐
        disp = region[::-1] if self.view_id != ViewerController.AXIAL else region
        # 按区域实际外接框裁剪：trace 是局部小窗，区域生长/K-Means 可能铺满全图
        ys, xs = np.nonzero(disp)
        if ys.size == 0:
            return None, None, None
        a0 = max(0, int(ys.min()) - 2)
        a1 = min(h, int(ys.max()) + 3)
        b0 = max(0, int(xs.min()) - 2)
        b1 = min(w, int(xs.max()) + 3)
        sub = disp[a0:a1, b0:b1]
        if not sub.any():
            return None, None, None
        core = sub.copy()
        core[1:, :] &= sub[:-1, :]
        core[:-1, :] &= sub[1:, :]
        core[:, 1:] &= sub[:, :-1]
        core[:, :-1] &= sub[:, 1:]
        edge = sub & ~core

        rgba = np.zeros(sub.shape + (4,), dtype=np.uint8)
        # 预览配色：半自动勾画统一半透明亮黄，与落笔后的 Mask 颜色一致
        if self.ctrl.brush_shape in ("grow", "kmeans"):
            fill_c, edge_c = (255, 200, 0, 100), (255, 220, 80, 245)
        else:
            fill_c, edge_c = (255, 215, 0, 70), (255, 240, 0, 245)
        rgba[sub] = fill_c                   # 半透明填充
        rgba[edge] = edge_c                  # 高亮轮廓
        dh, dw = sub.shape
        img = QImage(rgba.data, dw, dh, dw * 4, QImage.Format_RGBA8888).copy()

        sx, sy = rect.width() / bw, rect.height() / bh
        dst = QRectF(rect.x() + (b0 - sb) * sx, rect.y() + (a0 - sa) * sy,
                     dw * sx, dh * sy)
        box = self._pixel_rect_to_widget(a0, a1, b0, b1)
        return img, dst, box

    def _clear_trace_preview(self):
        self._preview_timer.stop()
        self._pending_pos = None
        self._preview_px = None
        self._preview_region = None
        self._preview_img = None
        self._preview_dst = None
        old = self._preview_rect
        self._preview_rect = None
        if old is not None:
            self.update(old)

    def pixel_to_view(self, a: int, b: int) -> QPointF:
        """切片像素坐标 -> 控件坐标（取像素中心），与 _src_rect 对齐。"""
        rect = self._img_rect
        src = self._src_rect
        if rect is None or src is None or rect.width() <= 0 or rect.height() <= 0:
            return QPointF(0, 0)
        sb, sa, bw, bh = src
        if bw <= 0 or bh <= 0:
            return QPointF(0, 0)
        return QPointF(rect.x() + (b - sb + 0.5) * rect.width() / bw,
                       rect.y() + (a - sa + 0.5) * rect.height() / bh)

    def _update_rubber_band(self, pos: QPointF):
        """橡皮筋线段只重绘新旧线段包围盒，避免整窗重绘。"""
        self._cursor_px = pos
        last = self.pixel_to_view(*self._poly_points[-1])
        seg = QRectF(last, QPointF(pos.x(), pos.y())).normalized()
        seg = seg.adjusted(-4, -4, 4, 4).toAlignedRect()
        dirty = seg
        if self._rubber_rect is not None:
            dirty = dirty.united(self._rubber_rect)
        self._rubber_rect = seg
        self.update(dirty)

    def _draw_polygon_preview(self, p: QPainter):
        if not self._poly_points or self._img_rect is None:
            return
        pts = [self.pixel_to_view(a, b) for a, b in self._poly_points]
        pen = QPen(QColor(64, 220, 255))
        pen.setWidth(2)
        pen.setStyle(Qt.DashLine)
        p.setPen(pen)
        if len(pts) >= 2:
            p.drawPolyline(pts)
        # 橡皮筋：最后一个点到当前鼠标
        if self._cursor_px is not None:
            p.drawLine(pts[-1], self._cursor_px)
        # 顶点
        p.setPen(QPen(QColor(255, 255, 255), 1))
        p.setBrush(QColor(64, 220, 255))
        for pt in pts:
            p.drawEllipse(pt, 2.5, 2.5)
        p.setBrush(Qt.NoBrush)

    # ---------- 测量叠加层 ----------
    # 亮青线 + 白字黑描边，与红色 mask / 彩色准星明显区分
    _MEASURE_COLOR = QColor(80, 220, 255)
    _PROBE_COLOR = QColor(48, 226, 226)   # 探针固定青色：不随底图/器官变化
    _HOVER_COLOR = QColor(255, 70, 70)    # 清除测量：悬停高亮 = 红色（提示即将删除）
    _MEASURE_PREVIEW = QColor(80, 220, 255, 150)

    def _plane_spacing(self):
        """当前显示平面 (行, 列) 对应的物理间距 (s_row, s_col) mm。"""
        v = self.ctrl.volume
        sx, sy, sz = 1.0, 1.0, 1.0
        if v is not None and len(v.spacing) == 3:
            sx, sy, sz = (abs(float(s)) if s else 1.0 for s in v.spacing)
        per_axis = (sz, sy, sx)        # 对齐 (z, y, x)
        row_axis, col_axis = _PLANE_AXES[self.view_id]
        return per_axis[row_axis], per_axis[col_axis]

    def _measure_distance(self, p1, p2) -> float:
        """两显示像素点间的物理距离（mm），按各向异性 spacing 换算。"""
        s_row, s_col = self._plane_spacing()
        da = (p2[0] - p1[0]) * s_row
        db = (p2[1] - p1[1]) * s_col
        return float(math.hypot(da, db))

    def _measure_angle(self, p1, p2, p3) -> float:
        """以 p2 为顶点的夹角（度）。在物理空间计算，避免 spacing 拉伸畸变。"""
        s_row, s_col = self._plane_spacing()
        v1 = ((p1[0] - p2[0]) * s_row, (p1[1] - p2[1]) * s_col)
        v2 = ((p3[0] - p2[0]) * s_row, (p3[1] - p2[1]) * s_col)
        n1, n2 = math.hypot(*v1), math.hypot(*v2)
        if n1 < 1e-6 or n2 < 1e-6:
            return 0.0
        cosv = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
        cosv = max(-1.0, min(1.0, cosv))
        return math.degrees(math.acos(cosv))

    def _cancel_measurement(self):
        """取消进行中的测量橡皮筋（已完成的测量线保留）。"""
        if self._measure_pending is not None:
            self._measure_pending = None
            self.update()

    def _clear_measurements(self, repaint=True):
        """切换病例/序列时释放测量数据（不入撤销栈）；repaint=False 用于视图销毁前。"""
        self.ctrl.reset_measurements(self.view_id)
        self._measure_pending = None
        if repaint:
            self.update()

    def _is_hovered(self, item) -> bool:
        """数据层唯一悬停判定：只有 ID 等于 current_hovered_measurement_id 的项才高亮。

        线段、端点、角度弧、数值文字框、探针标记都通过这一个判定取色，
        保证 is_hovered=True 时整个测量对象（含文字）强制同色，绝不分开判断。
        """
        return (self.current_hovered_measurement_id is not None
                and id(item) == self.current_hovered_measurement_id)

    def _draw_measurements(self, p: QPainter):
        if self._img_rect is None:
            return
        cur = self.ctrl.index(self.view_id)
        items = self.ctrl.measurements(self.view_id)
        for m in items:
            if m.get("slice") == cur:
                self._draw_measurement_item(p, m, preview=False)
        if (self._measure_pending is not None
                and self._measure_pending.get("slice") == cur):
            self._draw_measurement_item(p, self._measure_pending, preview=True)

    def _draw_measurement_item(self, p: QPainter, item, preview: bool):
        # 像素探针标记：与测量记录同栈（可撤销），单独绘制十字 + 数值
        if item.get("type") == "probe":
            if not preview:
                self._draw_probe_record(p, item)
            return
        pts_px = item["pts"]
        if not pts_px:
            return
        pts = [self.pixel_to_view(a, b) for a, b in pts_px]
        cursor = item.get("cursor")
        # 统一在数据层取一次悬停态：整项（线段+端点+角弧+文字）共用同一颜色
        hover = self._is_hovered(item)
        if hover:
            color = self._HOVER_COLOR
        else:
            color = self._MEASURE_PREVIEW if preview else self._MEASURE_COLOR

        p.save()
        p.setRenderHint(QPainter.Antialiasing, True)
        pen = QPen(color)
        if preview:
            pen.setWidth(1)
        else:
            pen.setWidth(3 if hover else 2)
        if preview:
            pen.setStyle(Qt.DashLine)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)

        dot_r = 4.5 if hover else 3.0

        if item["type"] == "line":
            if len(pts) >= 2:
                p.drawLine(pts[0], pts[1])
                if not preview:
                    self._draw_endpoints(p, pts[:2], color, dot_r)
                    self._draw_line_label(p, pts, item["value"], color)
            if cursor is not None and pts:
                p.drawLine(pts[-1], cursor)
        else:  # angle
            if len(pts) >= 2:
                p.drawLine(pts[0], pts[1])
            if len(pts) >= 3:
                p.drawLine(pts[2], pts[1])
                if not preview:
                    self._draw_endpoints(p, pts, color, dot_r)
                    self._draw_angle_arc(p, pts)
                    if item["value"] > 0:
                        self._draw_measure_label(
                            p, f"{item['value']:.0f}\u00b0",
                            self._angle_label_pos(pts), color)
            if cursor is not None and pts:
                p.drawLine(pts[-1], cursor)
        p.restore()

    def _draw_probe_record(self, p: QPainter, item):
        """绘制一条已钉住的探针记录（来自统一测量/撤销栈）。"""
        pts = item.get("pts") or []
        if not pts:
            return
        a, b = pts[0]
        center = self.pixel_to_view(a, b)
        mm = item.get("mm")
        if mm is None:
            coords = item.get("coords") or (0, 0, 0)
            sx, sy, sz = self._probe_spacing()
            mm = (coords[0] * sx, coords[1] * sy, coords[2] * sz)
        info = {"pos": center,
                "lines": self._probe_lines(mm, item.get("value"))}
        p.save()
        p.setRenderHint(QPainter.TextAntialiasing, True)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setFont(self._probe_font())
        # 探针整体（十字标记 + 两行文字）随唯一悬停 ID 强制同色
        if self._is_hovered(item):
            color = self._HOVER_COLOR
        else:
            color = self._PROBE_COLOR
        self._draw_probe_item(p, info, color)
        p.restore()

    # ---------- 乳腺 ROI（TIC）叠加层 ----------

    _ROI_COLOR = QColor(70, 170, 255)        # 固定 ROI：亮蓝
    _ROI_SELECTED_COLOR = QColor(255, 70, 70)  # 选中 ROI：红
    _ROI_PREVIEW_COLOR = QColor(70, 170, 255, 170)  # 拖拽预览：半透明蓝

    def _roi_view_rect(self, roi) -> QRectF:
        """ROI 在控件坐标下的外接矩形。

        - 矩形：两对角点 a0/b0 → a1/b1；
        - 圆形/椭圆：优先用拖拽中的外接框 a0..b1（保证预览 100% 跟手），
          固定后则用中心 (a,b) 与半径 (ry 行方向, rx 列方向) 还原外接框。
        """
        if roi.get("shape") == "circle":
            if roi.get("a0") is not None and roi.get("b0") is not None:
                tl = self.pixel_to_view(int(roi["a0"]), int(roi["b0"]))
                br = self.pixel_to_view(int(roi["a1"]), int(roi["b1"]))
            else:
                a = float(roi.get("a", 0.0))
                b = float(roi.get("b", 0.0))
                ry = float(roi.get("ry", roi.get("r", 0.0)))
                rx = float(roi.get("rx", roi.get("r", 0.0)))
                tl = self.pixel_to_view(int(a - ry), int(b - rx))
                br = self.pixel_to_view(int(a + ry), int(b + rx))
        else:
            tl = self.pixel_to_view(int(roi.get("a0", 0)), int(roi.get("b0", 0)))
            br = self.pixel_to_view(int(roi.get("a1", 0)), int(roi.get("b1", 0)))
        return QRectF(tl, br).normalized()

    def _draw_roi_shape(self, p: QPainter, roi, color: QColor, width: float):
        """按形状画一个虚线 ROI 框（矩形 / 椭圆）。"""
        r = self._roi_view_rect(roi)
        if r.isNull() or r.width() <= 0 or r.height() <= 0:
            return
        pen = QPen(color)
        pen.setWidthF(width)
        pen.setStyle(Qt.DashLine)
        pen.setCosmetic(True)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        if roi.get("shape") == "circle":
            p.drawEllipse(r)
        else:
            p.drawRect(r)

    def _draw_rois(self, p: QPainter):
        """绘制当前切片上的 ROI：固定为蓝框，选中为红框；拖拽时叠加半透明预览。"""
        if self._img_rect is None:
            return
        cur = self.ctrl.index(self.view_id)
        p.save()
        p.setRenderHint(QPainter.Antialiasing, True)
        for roi in self.ctrl.rois():
            if roi.get("view") != self.view_id or roi.get("slice") != cur:
                continue
            selected = roi is self._roi_selected
            color = (self._ROI_SELECTED_COLOR if selected
                     else self._ROI_COLOR)
            self._draw_roi_shape(p, roi, color, 2.5 if selected else 1.8)
        if self._roi_drag is not None:
            preview = dict(self._roi_drag)
            preview["shape"] = self.ctrl.roi_shape
            self._draw_roi_shape(p, preview, self._ROI_PREVIEW_COLOR, 1.6)
        p.restore()

    def _roi_preview_dirty(self) -> QRect:
        """拖拽预览的脏矩形（旧/新预览各算一次，局部重绘避免整屏闪烁）。"""
        if self._roi_drag is None:
            return QRect()
        preview = dict(self._roi_drag)
        preview["shape"] = self.ctrl.roi_shape
        r = self._roi_view_rect(preview)
        if r.isNull():
            return QRect()
        return r.toAlignedRect().adjusted(-6, -6, 6, 6)

    def _hit_test_roi(self, pos):
        """点击选 ROI：命中外接框及其 6px 边距内即算点中（后画的优先）。"""
        cur = self.ctrl.index(self.view_id)
        for roi in reversed(self.ctrl.rois()):
            if roi.get("view") != self.view_id or roi.get("slice") != cur:
                continue
            if self._roi_view_rect(roi).adjusted(-6, -6, 6, 6).contains(pos):
                return roi
        return None

    # ---------- 命中测试 ----------

    @staticmethod
    def _dist_point_seg(px, py, seg):
        """点到线段的距离。"""
        (x1, y1), (x2, y2) = seg
        dx, dy = x2 - x1, y2 - y1
        if dx == 0 and dy == 0:
            return math.hypot(px - x1, py - y1)
        t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
        t = max(0.0, min(1.0, t))
        return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))

    def _measure_font(self) -> QFont:
        """测量数值标签字体（与 _draw_measure_label 保持一致，命中测试复用）。"""
        f = QFont("Microsoft YaHei")
        f.setPixelSize(11)
        f.setBold(True)
        return f

    def _measure_label_rect(self, item) -> QRectF:
        """数值文字标注在视图坐标下的包围盒（参与命中测试）。

        与绘制逻辑 _draw_line_label / _draw_measure_label / _draw_probe_item
        保持同一套几何，保证“点在文字附近也能命中”。无标签返回空矩形。
        """
        pts = [self.pixel_to_view(a, b) for a, b in item.get("pts", [])]
        if not pts:
            return QRectF()
        if item.get("type") == "probe":
            a = pts[0]
            mm = item.get("mm")
            if mm is None:
                coords = item.get("coords") or (0, 0, 0)
                sx, sy, sz = self._probe_spacing()
                mm = (coords[0] * sx, coords[1] * sy, coords[2] * sz)
            lines = self._probe_lines(mm, item.get("value"))
            fm = QFontMetrics(self._probe_font())
            line_h = fm.height()
            text_w = max((fm.horizontalAdvance(l) for l in lines), default=0)
            text_h = line_h * len(lines)
            w = float(self.width())
            x = a.x() + 14
            if x + text_w > w - 4:
                x = a.x() - 14 - text_w
            y = a.y() - text_h / 2.0
            return QRectF(x, y, text_w, text_h)
        # line / angle 的数值标签
        fm = QFontMetrics(self._measure_font())
        if item.get("type") == "line" and len(pts) >= 2:
            mid = QPointF((pts[0].x() + pts[1].x()) / 2.0,
                          (pts[0].y() + pts[1].y()) / 2.0)
            dx, dy = pts[1].x() - pts[0].x(), pts[1].y() - pts[0].y()
            L = math.hypot(dx, dy) or 1.0
            label = QPointF(mid.x() + (-dy / L) * 12, mid.y() + (dx / L) * 12)
            text = f"{item.get('value', 0):.1f} mm"
        elif item.get("type") == "angle" and len(pts) >= 3:
            label = self._angle_label_pos(pts)
            text = f"{item.get('value', 0):.0f}\u00b0"
        else:
            return QRectF()
        self._clamp_label(label)
        w = fm.horizontalAdvance(text)
        h = fm.height()
        return QRectF(label.x() - w / 2 - 6, label.y() - h / 2 - 2,
                      w + 12, h + 4)

    def _hit_test_measure(self, pos, tol: float = 10.0):
        """找鼠标附近（<=tol 吸附容差）的测量/探针记录；多根时取最近的一根。

        命中 = 点到任意线段（含端点）的垂直距离 <= tol，**或** 落在数值文字
        标注框向外扩 tol 的范围内。线段本身只有 1px 宽，加上 tol 的“吸附范围”
        后实际可点面积大幅增加，医生随便点在线附近就能选中/删除。
        """
        cur = self.ctrl.index(self.view_id)
        best, best_d = None, float(tol)
        for m in self.ctrl.measurements(self.view_id):
            if m.get("slice") != cur:
                continue
            pts = [self.pixel_to_view(a, b) for a, b in m.get("pts", [])]
            if not pts:
                continue
            if m.get("type") == "probe" or len(pts) == 1:
                d = math.hypot(pts[0].x() - pos.x(), pts[0].y() - pos.y())
            else:
                d = min(self._dist_point_seg(
                    pos.x(), pos.y(),
                    ((pts[i].x(), pts[i].y()), (pts[i + 1].x(), pts[i + 1].y())))
                    for i in range(len(pts) - 1))
            # 文字标注框也参与命中：点在标注框 tol 像素内同样算点中
            lrect = self._measure_label_rect(m)
            if not lrect.isNull():
                expanded = lrect.adjusted(-tol, -tol, tol, tol)
                if expanded.contains(pos):
                    d_label = 0.0
                else:
                    cx = max(expanded.left(), min(pos.x(), expanded.right()))
                    cy = max(expanded.top(), min(pos.y(), expanded.bottom()))
                    d_label = math.hypot(pos.x() - cx, pos.y() - cy)
                d = min(d, d_label)
            if d < best_d:
                best, best_d = m, d
        return best

    @staticmethod
    def _draw_endpoints(p: QPainter, pts, color, r=3.0):
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        for pt in pts:
            p.drawEllipse(pt, r, r)
        p.setBrush(Qt.NoBrush)

    def _draw_line_label(self, p: QPainter, pts, value: float,
                         color: QColor = None):
        mid = QPointF((pts[0].x() + pts[1].x()) / 2.0,
                      (pts[0].y() + pts[1].y()) / 2.0)
        dx, dy = pts[1].x() - pts[0].x(), pts[1].y() - pts[0].y()
        L = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / L, dx / L           # 线段法线方向
        label = QPointF(mid.x() + nx * 12, mid.y() + ny * 12)
        self._clamp_label(label)
        self._draw_measure_label(p, f"{value:.1f} mm", label, color)

    def _draw_angle_arc(self, p: QPainter, pts):
        """在顶点处画一小段圆弧，直观标识夹角开口。"""
        v = pts[1]
        def unit(pq):
            dx, dy = pq.x() - v.x(), pq.y() - v.y()
            L = math.hypot(dx, dy) or 1.0
            return dx / L, dy / L
        a0 = math.degrees(math.atan2(*unit(pts[0])[::-1]))
        a1 = math.degrees(math.atan2(*unit(pts[2])[::-1]))
        r = 22.0
        rect = QRectF(v.x() - r, v.y() - r, 2 * r, 2 * r)
        span = ((a1 - a0 + 180.0) % 360.0) - 180.0   # 取较短的那段弧
        p.drawArc(rect, int(a0 * 16), int(span * 16))

    def _angle_label_pos(self, pts) -> QPointF:
        """角度文字位置：沿角平分线向外偏移。"""
        v = pts[1]
        def unit(pq):
            dx, dy = pq.x() - v.x(), pq.y() - v.y()
            L = math.hypot(dx, dy) or 1.0
            return dx / L, dy / L
        ax, ay = unit(pts[0])
        cx, cy = unit(pts[2])
        bx, by = ax + cx, ay + cy
        L = math.hypot(bx, by)
        if L < 1e-6:
            bx, by, L = ax, ay, 1.0
        label = QPointF(v.x() + bx / L * 34.0, v.y() + by / L * 34.0)
        self._clamp_label(label)
        return label

    def _clamp_label(self, pos: QPointF):
        """把文字位置夹紧在控件内，避免被边缘裁切。"""
        m = 30
        pos.setX(max(m, min(max(m, self.width() - m), pos.x())))
        pos.setY(max(m, min(max(m, self.height() - m), pos.y())))

    def _draw_measure_label(self, p: QPainter, text: str, center: QPointF,
                            color: QColor = None):
        font = QFont("Microsoft YaHei")
        font.setPixelSize(11)
        font.setBold(True)
        p.setFont(font)
        fm = p.fontMetrics()
        w = fm.horizontalAdvance(text)
        h = fm.height()
        rect = QRectF(center.x() - w / 2 - 6, center.y() - h / 2 - 2,
                      w + 12, h + 4)
        # 深色圆角底衬 + 描边，保证亮/暗背景上都可读
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 170))
        p.drawRoundedRect(rect, 3, 3)
        p.setBrush(Qt.NoBrush)
        # 悬停 / 选中态：底衬加一圈彩色描边，让标签和线段一起整体高亮
        if color is not None:
            pen = QPen(color)
            pen.setWidth(2)
            p.setPen(pen)
            p.drawRoundedRect(rect, 3, 3)
        flags = Qt.AlignCenter
        text_color = color if color is not None else QColor(255, 255, 255)
        p.setPen(QColor(0, 0, 0))
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            p.drawText(rect.translated(*d), flags, text)
        p.setPen(text_color)
        p.drawText(rect, flags, text)

    def _measure_press(self, btn, px):
        """测量模式下的左键落点 / 右键取消。"""
        if btn == Qt.RightButton:
            self._cancel_measurement()
            return
        if btn != Qt.LeftButton:
            return
        # 命中测试与选中已由 mousePressEvent 统一处理（含 Ctrl/Shift 多选）；此处只负责落点
        sl = self.ctrl.index(self.view_id)
        if self.ctrl.measure_sub_mode == "line":
            # 直线：按下记起点 -> 移动橡皮筋 -> 松开固定
            self._measure_pending = {"type": "line", "slice": sl,
                                     "pts": [px], "cursor": None}
            self.update()
            return
        # 角度：逐点点击，第三点固定
        if self._measure_pending is None:
            self._measure_pending = {"type": "angle", "slice": sl,
                                     "pts": [px], "cursor": None}
        else:
            self._measure_pending["pts"].append(px)
            if len(self._measure_pending["pts"]) >= 3:
                p1, p2, p3 = self._measure_pending["pts"][:3]
                val = self._measure_angle(p1, p2, p3)
                # 角度第三点即完成：入统一撤销栈（measure 动作）
                self.ctrl.add_measurement(self.view_id, {
                    "type": "angle", "slice": sl,
                    "pts": [p1, p2, p3], "value": val})
                self._measure_pending = None
        self.update()

    def _finalize_line(self, px):
        """松开左键：把橡皮筋直线固定为一条已完成测量。"""
        pend = self._measure_pending
        if pend is None or pend["type"] != "line" or not pend["pts"]:
            return
        start = pend["pts"][0]
        if px == start:
            self._cancel_measurement()
            return
        val = self._measure_distance(start, px)
        # 直线松键即完成：入统一撤销栈（measure 动作）
        self.ctrl.add_measurement(self.view_id, {
            "type": "line", "slice": pend["slice"],
            "pts": [start, px], "value": val})
        self._measure_pending = None
        self.update()

    def _draw_crosshair(self, p: QPainter, rect, shape):
        v = self.ctrl.volume
        if v is None:
            return
        h, w = shape
        k = self.ctrl.index(ViewerController.AXIAL)
        j = self.ctrl.index(ViewerController.SAGITTAL)
        i = self.ctrl.index(ViewerController.CORONAL)
        if self.view_id == ViewerController.AXIAL:
            row, col = i, j          # 行=y(冠状索引)，列=x(矢状索引)
        elif self.view_id == ViewerController.SAGITTAL:
            row, col = h - 1 - k, i  # 平面 (z, y)，已上下翻转
        else:
            row, col = h - 1 - k, j  # 平面 (z, x)，已上下翻转
        # 用裁剪后的源矩形换算，保证准星与新放大后的图像像素严格对齐
        src = self._src_rect
        if src is None or rect.width() <= 0 or rect.height() <= 0:
            return
        sb, sa, bw, bh = src
        if bw <= 0 or bh <= 0:
            return
        if not (sb <= col < sb + bw and sa <= row < sa + bh):
            return
        # 统一走 pixel_to_view：裁剪 / 缩放 / 平移全部由同一套几何换算，
        # 保证准星与图像、画笔、mask 使用完全一致的坐标映射
        pt = self.pixel_to_view(row, col)
        cx, cy = pt.x(), pt.y()
        color = _CROSSHAIR_COLORS.get(self.view_id, QColor(255, 210, 60))

        # 虚线贯穿整个控件（含黑边），与联影一致；cx/cy 仍由图像矩形精确换算
        W, H = float(self.width() - 1), float(self.height() - 1)
        p.save()
        p.setRenderHint(QPainter.Antialiasing, False)
        pen = QPen(color)
        pen.setWidth(1)
        pen.setCosmetic(True)
        pen.setStyle(Qt.DashLine)
        pen.setDashPattern([3.0, 3.0])
        p.setPen(pen)
        p.drawLine(QPointF(0.0, cy), QPointF(W, cy))
        p.drawLine(QPointF(cx, 0.0), QPointF(cx, H))

        # 四边短箭头必须落在准星线上（而不是控件正中），并夹紧在边缘内
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        inset, length, half = 2.0, 8.0, 3.5
        mx = min(max(cx, inset + length), W - inset - length)
        my = min(max(cy, inset + length), H - inset - length)
        top, bottom = inset, H - inset
        left, right = inset, W - inset
        for polygon in (
            QPolygonF([QPointF(mx, top + length),
                       QPointF(mx - half, top), QPointF(mx + half, top)]),
            QPolygonF([QPointF(mx, bottom - length),
                       QPointF(mx - half, bottom), QPointF(mx + half, bottom)]),
            QPolygonF([QPointF(left + length, my),
                       QPointF(left, my - half), QPointF(left, my + half)]),
            QPolygonF([QPointF(right - length, my),
                       QPointF(right, my - half), QPointF(right, my + half)]),
        ):
            p.drawPolygon(polygon)
        p.restore()

    def _draw_orientation_markers(self, p: QPainter, rect: QRectF):
        """在图像四边绘制方向字母（A/P/R/L/S/I），淡灰半透明不遮挡图像。"""
        if rect.width() <= 0 or rect.height() <= 0:
            return
        top, bottom, left, right = _ORIENTATION.get(
            self.view_id, ("A", "P", "R", "L"))

        font = QFont(p.font())
        font.setPointSize(10)
        font.setBold(True)
        p.setFont(font)
        p.setPen(QColor(200, 200, 200, 190))

        box = 18
        # 箭头贴在图像边缘中点（占 3..11px），方向字母内缩到箭头内侧，
        # 并严格以准星轴线为中心，避免出现"字母偏离中线"的错位观感
        inset = 13
        p.drawText(QRectF(rect.x(), rect.y() + inset, rect.width(), box),
                   Qt.AlignHCenter | Qt.AlignTop, top)
        p.drawText(QRectF(rect.x(), rect.bottom() - inset - box,
                          rect.width(), box),
                   Qt.AlignHCenter | Qt.AlignBottom, bottom)
        p.drawText(QRectF(rect.x() + inset, rect.y(), box, rect.height()),
                   Qt.AlignLeft | Qt.AlignVCenter, left)
        p.drawText(QRectF(rect.right() - inset - box, rect.y(), box, rect.height()),
                   Qt.AlignRight | Qt.AlignVCenter, right)

    # ---------- 交互 ----------
    def _update_erase_measure_hover(self, pos):
        """清除测量子模式：维护全局唯一悬停 ID。

        每次鼠标移动都先把上一处悬停清空（ID 置 None），再重新计算当前命中项；
        命中变化时整视图重绘（不用局部脏矩形），从根本上消除“半红”和旧高亮残留。
        任意时刻最多只有 current_hovered_measurement_id 指向的一项会被画成红色。
        """
        prev = self._erase_measure_hover
        # 1) 先清空上一次状态
        self._erase_measure_hover = None
        self.current_hovered_measurement_id = None
        # 2) 重新计算当前鼠标是否悬停在某个测量项上（15px 容差）
        hit = self._hit_test_measure(pos, tol=15.0)
        if hit is not None:
            self._erase_measure_hover = hit
            self.current_hovered_measurement_id = id(hit)
        # 3) 状态变化才重绘；整视图刷新确保旧项恢复原色、新项整体变红
        if hit is not prev:
            self.update()

    def mousePressEvent(self, e: QMouseEvent):
        if self.ctrl.volume is None:
            return
        self.setFocus()
        mode = self.ctrl.mode
        px = self.view_to_pixel(e.position())

        # 测量模式：探针左键钉住取值；line/angle 左键落点起笔。
        # 删除测量统一走橡皮复合按钮的“清除测量”子模式，测量模式本身不选中、不删除。
        if mode == InteractionMode.MEASURE:
            pos = e.position()
            if self.ctrl.measure_sub_mode == "probe":
                # 探针：鼠标移动时实时悬浮取值（旧位置立即清除）；
                # 左键点击才钉住一条固定数值记录，可钉多个点对比。
                if e.button() == Qt.LeftButton:
                    data = self._probe_data_at(pos)
                    if data is not None:
                        # 只保留可序列化的字段；pos/lines 在绘制时重算
                        item = {k: v for k, v in data.items()
                                if k in ("type", "slice", "pts", "value",
                                         "coords", "mm")}
                        self.ctrl.add_measurement(self.view_id, item)
                        self.update()
                return
            if px is not None:
                self._measure_press(e.button(), px)
            return

        # ROI 模式：左键拖拽画矩形/圆形；点中已有 ROI 则选中（变红）；右键取消
        if mode == InteractionMode.ROI:
            if e.button() == Qt.RightButton:
                self._roi_drag = None
                self._roi_preview_rect = None
                self._roi_selected = None
                self.update()
                return
            if e.button() == Qt.LeftButton:
                hit = self._hit_test_roi(e.position())
                if hit is not None:
                    self._roi_selected = hit
                    self.update()
                    return
                px = self.view_to_pixel(e.position())
                if px is not None:
                    self._roi_selected = None
                    self._roi_drag = {"a0": px[0], "b0": px[1],
                                      "a1": px[0], "b1": px[1]}
                    self.update()
                return

        # 清除测量子模式：左键点中测量线即删（入统一撤销栈，Ctrl+Z 可恢复）；
        # 点空白不执行任何操作。该分支 return，绝不落入下方擦除 Edit_Mask 的逻辑。
        if (mode == InteractionMode.ERASE
                and self.ctrl.erase_sub_mode == "measure"):
            if e.button() == Qt.LeftButton:
                hit = self._hit_test_measure(e.position(), tol=15.0)
                if hit is not None:
                    self.ctrl.remove_measurement(self.view_id, hit)
                    self._erase_measure_hover = None
                    self.current_hovered_measurement_id = None
                    # remove_measurement 已广播 measurements_changed 触发重绘
            return

        if mode in (InteractionMode.PAINT, InteractionMode.ERASE) and px:
            self.prewarm_paint()          # 首笔前确保 mask/叠加层已就绪，避免卡顿
            # 橡皮固定走圆形笔刷（对标 3D Slicer 的 Erase）：不再复用
            # “手绘轮廓 / 自动勾勒”的整块填充，否则会出现一圈擦掉一大片
            if mode == InteractionMode.ERASE and self._poly_points:
                self._cancel_polygon()    # 丢弃切换到橡皮时残留的手绘预览
            tool = self.ctrl.brush_shape if mode == InteractionMode.PAINT else "brush"
            erase = (mode == InteractionMode.ERASE)
            if tool == "draw":
                self._draw_click(e.button(), px, erase)
                return
            if tool in ("trace", "grow", "kmeans"):
                if e.button() == Qt.LeftButton:
                    self._run_trace(px, erase)
                elif e.button() == Qt.RightButton:
                    self._clear_trace_preview()
                return
            # 圆形笔刷
            self._drag = (e.button(), e.position())
            if e.button() == Qt.LeftButton:
                self.ctrl.begin_stroke(self.view_id)
                self._push_brush(px, erase)
            return

        self._drag = (e.button(), e.position())
        if e.button() == Qt.LeftButton and mode == InteractionMode.WINDOW:
            self._locate(px)   # 单击定位十字线（联动其它两个视图）

    # ---------- 手绘轮廓 ----------
    def _draw_click(self, btn, px, erase: bool):
        if btn == Qt.LeftButton:
            if not self._poly_points:
                self.ctrl.begin_stroke(self.view_id)   # 记录第一笔前快照
            self._poly_points.append(px)
            self.update()
        elif btn == Qt.RightButton:
            self._finish_polygon(erase)

    def _finish_polygon(self, erase: bool):
        if len(self._poly_points) < 3:
            self._poly_points = []
            self._cursor_px = None
            self.update()
            return
        pts = [self._to_vol(p) for p in self._poly_points]
        ok = self.ctrl.fill_polygon(self.view_id, pts, erase=erase)
        self._poly_points = []
        self._cursor_px = None
        if ok:
            self.ctrl.end_stroke()
            self._invalidate_cache()
        else:
            self.update()

    # ---------- 自动勾勒 ----------
    def _run_trace(self, px, erase: bool):
        a, b = self._to_vol(px)
        if erase:
            self.ctrl.begin_stroke(self.view_id)
            ok = self.ctrl.trace_and_fill(self.view_id, a, b, erase=True)
            self.ctrl.end_stroke()
            if ok:
                self._invalidate_cache()
            return

        # 灰度勾画 + 3D 跨层：点击即启动后台多层生长，主界面不卡，
        # 结果由控制器一次性写入并压入统一撤销栈（Ctrl+Z 一步撤回多层）
        if (self.ctrl.brush_shape == "grow"
                and getattr(self.ctrl, "grow_3d", False)):
            # 跨层结果会落在点击体素周围；另外两个 MPR 也必须定位到该体素，
            # 否则它们仍显示旧切片，即使缓存已刷新也看不到新长出的 Mask。
            self._locate(px)
            if self.ctrl.start_grow_3d(self.view_id, a, b):
                self._clear_trace_preview()
                self.status.emit("3D 跨层生长中…完成后自动填充，可 Ctrl+Z 整次撤回")
            else:
                self.status.emit("3D 跨层生长正在进行，请稍候")
            return

        # 预览已就位 → 本次点击才算确认落笔
        region = None
        if self._preview_px == px and self._preview_region is not None:
            region = self._preview_region
        if region is None:
            # 还没有预览：第一次点击只显示轮廓，不写 mask
            self._preview_px = px
            region = self.ctrl.auto_region(self.view_id, a, b)
            self._set_trace_preview(region)
            if region is None:
                self.status.emit("未识别到明确边界：请在病灶内部点击，或改用圆形笔刷/手绘轮廓")
            else:
                self.status.emit("已显示自动轮廓：再次左键确认填充，右键取消")
            return

        self.ctrl.begin_stroke(self.view_id)
        ok = self.ctrl.trace_and_fill(self.view_id, a, b, region=region)
        self.ctrl.end_stroke()
        self._clear_trace_preview()
        if ok:
            self._invalidate_cache()

    def _push_brush(self, px, erase: bool):
        """画笔/橡皮单点：改数组（局部视图）+ 局部重绘，绝不触发 3D。"""
        a, b = px
        self._ensure_slice_cache()   # 保证缓存存在，避免首点丢失
        va, vb = self._to_vol(px)
        self.ctrl.paint_at(self.view_id, va, vb, erase=erase)
        self._refresh_brush_area(a, b)

    def mouseMoveEvent(self, e: QMouseEvent):
        if self.ctrl.volume is None:
            return
        pos = e.position()

        # 测量模式：probe 悬浮显示 HU/XYZ；line/angle 只刷新橡皮筋预览
        if self.ctrl.mode == InteractionMode.MEASURE:
            if self.ctrl.measure_sub_mode == "probe":
                data = self._probe_data_at(pos)
                if data is None:
                    # 黑边/视图外：只清悬浮标记，钉住的标记保留
                    self._clear_probe_hover()
                    return
                old = self._probe_bounds()
                self._probe_info = data
                dirty = self._probe_bounds()
                if not old.isNull():
                    dirty = dirty.united(old)
                self.update(dirty)
                return
            # line / angle：先清掉探针残影，再刷新橡皮筋预览
            self._clear_probe()
            if self._measure_pending is not None:
                self._measure_pending["cursor"] = QPointF(pos)
                self.update()
            return

        # ROI 模式：拖拽中实时更新预览框（只重绘新旧两个矩形，避免整屏闪烁）
        if self.ctrl.mode == InteractionMode.ROI:
            if self._roi_drag is not None:
                px = self.view_to_pixel(pos)
                if px is not None:
                    old = self._roi_preview_dirty()
                    self._roi_drag["a1"], self._roi_drag["b1"] = px[0], px[1]
                    new = self._roi_preview_dirty()
                    dirty = new if old.isNull() else old.united(new)
                    if not dirty.isNull():
                        self.update(dirty)
            return

        # 清除测量子模式：跟随鼠标画红色大圆圈 + 悬停高亮（距线 15px 内 → 红色加粗），
        # 不拖拽、不擦除；该分支 return，绝不落入下方写 Edit_Mask 的逻辑。
        if (self.ctrl.mode == InteractionMode.ERASE
                and self.ctrl.erase_sub_mode == "measure"):
            old = self._cursor_view_pos
            self._cursor_view_pos = pos
            self._update_erase_measure_hover(pos)
            dirty = self._ring_dirty_rect(pos)
            if old is not None:
                dirty = dirty.united(self._ring_dirty_rect(old))
            self.update(dirty)
            return

        # 圆形笔刷/橡皮：实时更新指示圈（只重绘新旧两个小矩形）；
        # 自动勾勒/手绘轮廓不需要圈，切换时把残留的圈清掉
        if self._brush_cursor_active():
            old = self._cursor_view_pos
            self._cursor_view_pos = pos
            dirty = self._ring_dirty_rect(pos)
            if old is not None:
                dirty = dirty.united(self._ring_dirty_rect(old))
            self.update(dirty)
        elif self._cursor_view_pos is not None:
            dirty = self._ring_dirty_rect(self._cursor_view_pos)
            self._cursor_view_pos = None
            self.update(dirty)

        # 自动勾勒 / 半自动勾画：跟随鼠标实时预览轮廓（未确认前不写 mask）
        if (self.ctrl.mode == InteractionMode.PAINT
                and self.ctrl.brush_shape in ("trace", "grow", "kmeans")):
            self._schedule_trace_preview(pos)
            # 悬浮灰度提示：帮助判断容差 / 聚类该选哪一档
            px = self.view_to_pixel(pos)
            if px is not None:
                va, vb = self._to_vol(px)
                gray = self.ctrl.gray_value_at(self.view_id, va, vb)
                if gray is not None:
                    QToolTip.showText(e.globalPosition().toPoint(),
                                      "灰度：%.0f" % gray, self)
            return

        # 手绘轮廓：只更新橡皮筋预览，不改数组
        if (self.ctrl.mode == InteractionMode.PAINT
                and self.ctrl.brush_shape == "draw"
                and self._poly_points):
            self._update_rubber_band(pos)
            return

        if self._drag is None:
            return
        btn, last = self._drag
        delta = pos - last
        self._drag = (btn, pos)

        if btn == Qt.LeftButton:
            mode = self.ctrl.mode
            if mode == InteractionMode.WINDOW:
                # 水平 = 窗宽，垂直 = 窗位
                self.ctrl.set_window(self.ctrl.wl + delta.y() * 2,
                                     self.ctrl.ww + delta.x() * 4)
            elif mode == InteractionMode.PAN:
                self._pan += delta
                self.update()
            elif mode in (InteractionMode.PAINT, InteractionMode.ERASE):
                px = self.view_to_pixel(pos)
                if px:
                    self._push_brush(px, erase=(mode == InteractionMode.ERASE))
        elif btn == Qt.MiddleButton:
            self._pan += delta
            self.update()

    def mouseReleaseEvent(self, e: QMouseEvent):
        # ROI：松开左键完成绘制，立即提取全部序列均值并入撤销栈
        if self.ctrl.mode == InteractionMode.ROI:
            if self._roi_drag is not None and e.button() == Qt.LeftButton:
                px = self.view_to_pixel(e.position())
                if px is not None:
                    self._roi_drag["a1"], self._roi_drag["b1"] = px[0], px[1]
                d = self._roi_drag
                self._roi_drag = None
                self._roi_preview_rect = None
                a0, a1 = sorted((d["a0"], d["a1"]))
                b0, b1 = sorted((d["b0"], d["b1"]))
                # 太小的框视为误点，不生成 ROI
                if (a1 - a0) >= 2 and (b1 - b0) >= 2:
                    roi = {
                        "view": self.view_id,
                        "slice": self.ctrl.index(self.view_id),
                        "volume": self.ctrl.current_volume_index,
                        "shape": self.ctrl.roi_shape,
                    }
                    if roi["shape"] == "circle":
                        # 外接矩形逻辑：中心 = 两对角点中点，半径 = 各自方向半边长
                        # （椭圆；与矩形拖拽手感一致，不再以起点为圆心）
                        roi.update({"a": (a0 + a1) / 2.0,      # 行中心
                                    "b": (b0 + b1) / 2.0,      # 列中心
                                    "ry": (a1 - a0) / 2.0,     # 行半径
                                    "rx": (b1 - b0) / 2.0})    # 列半径
                    else:
                        roi.update({"a0": a0, "b0": b0, "a1": a1, "b1": b1})
                    # 画完立刻提取 P0…Pn 均值，供 TIC 分析
                    roi["series_values"] = self.ctrl.roi_series_means(
                        self.view_id, roi, ref_index=roi["slice"])
                    self.ctrl.add_roi(roi)
                    self._roi_selected = roi
                self.update()
            return

        # 测量：probe 子模式不处理松开；line 松开左键固定直线；角度在 press 时已逐点完成
        if self.ctrl.mode == InteractionMode.MEASURE:
            if self.ctrl.measure_sub_mode == "probe":
                return
            px = self.view_to_pixel(e.position())
            if px is not None:
                self._finalize_line(px)
            return
        # 画笔/橡皮松开：只把本次涂抹入撤销栈，3D 由“应用并更新 3D”按钮手动触发
        if self._drag is not None:
            btn, _ = self._drag
            if (btn == Qt.LeftButton
                    and self.ctrl.mode in (InteractionMode.PAINT,
                                           InteractionMode.ERASE)):
                self.ctrl.end_stroke()
                self._invalidate_cache()
        self._drag = None

    def _to_vol(self, px):
        """屏幕像素 (行, 列) -> 体数据平面坐标（矢状/冠状需上下回翻）。"""
        a, b = px
        vol = self.ctrl.volume
        if self.view_id == ViewerController.AXIAL or vol is None:
            return a, b
        return vol.shape_zyx[0] - 1 - a, b

    def _locate(self, px):
        """点击切片上一点：更新另外两个视图的索引，实现十字线定位。"""
        a, b = self._to_vol(px)
        if self.view_id == ViewerController.AXIAL:
            self.ctrl.set_index(ViewerController.CORONAL, a)    # a=y
            self.ctrl.set_index(ViewerController.SAGITTAL, b)   # b=x
        elif self.view_id == ViewerController.SAGITTAL:
            self.ctrl.set_index(ViewerController.AXIAL, a)      # a=z
            self.ctrl.set_index(ViewerController.CORONAL, b)    # b=y
        else:
            self.ctrl.set_index(ViewerController.AXIAL, a)      # a=z
            self.ctrl.set_index(ViewerController.SAGITTAL, b)   # b=x

    def wheelEvent(self, e: QWheelEvent):
        if self.ctrl.volume is None:
            return
        if not self.view_active:
            # 滚轮只作用于激活（蓝框）视图；未激活格子直接放行，不翻层不缩放
            e.ignore()
            return
        if e.modifiers() & Qt.ControlModifier:
            # Ctrl+滚轮 = 缩放
            factor = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
            self._zoom = max(0.2, min(20.0, self._zoom * factor))
            self.update()
        else:
            # 滚轮 = 翻层
            step = 1 if e.angleDelta().y() > 0 else -1
            self.ctrl.set_index(self.view_id, self.ctrl.index(self.view_id) - step)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_R:
            self._reset_view()
        elif e.key() == Qt.Key_Escape:
            self._cancel_polygon()      # 取消当前手绘轮廓 / 自动勾勒预览
            self._cancel_measurement()  # 取消进行中的测量橡皮筋
        elif e.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            # ROI 模式：删除当前选中的 ROI（入统一撤销栈，Ctrl+Z 可恢复）
            if (self.ctrl.mode == InteractionMode.ROI
                    and self._roi_selected is not None):
                self.ctrl.remove_roi(self._roi_selected)
                self._roi_selected = None
                e.accept()
                return
            super().keyPressEvent(e)
        else:
            super().keyPressEvent(e)

    def leaveEvent(self, e):
        # 鼠标离开视图：清掉自动勾勒预览、画刷指示圈、测量橡皮筋与悬浮探针，避免残影
        # 注意：左键钉住的探针标记保留，直到右键清除或切换工具
        self._clear_trace_preview()
        self._clear_probe_hover()
        QToolTip.hideText()
        if self._cursor_view_pos is not None:
            dirty = self._ring_dirty_rect(self._cursor_view_pos)
            self._cursor_view_pos = None
            self.update(dirty)
        if self._measure_pending is not None:
            self._measure_pending["cursor"] = None
            self.update()
        if self._roi_drag is not None:
            dirty = self._roi_preview_dirty()
            self._roi_drag = None
            self._roi_preview_rect = None
            if not dirty.isNull():
                self.update(dirty)
        if self._erase_measure_hover is not None:
            self._erase_measure_hover = None
            self.current_hovered_measurement_id = None
            self.update()   # 离开视图整刷，彻底清除悬停高亮
        super().leaveEvent(e)
