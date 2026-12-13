# -*- coding: utf-8 -*-
"""统一协调器：多模态体数据 + 当前序列索引 + 切片 + 窗宽窗位 + 交互模式。

核心变化：``volume``（单） → ``volumes``（list） + ``current_volume_index``。
所有既有代码通过 ``self.current_volume`` 属性继续兼容。
"""
from enum import Enum, auto
from collections import deque
from typing import Optional

import numpy as np
from scipy import ndimage
from scipy.cluster.vq import kmeans2
from PySide6.QtCore import QObject, QThread, Signal

from .models import Volume


class _Grow3DThread(QThread):
    """后台 3D 跨层区域生长：只读体数据，结果交回主线程写 Mask。

    跨层生长要跑多层 ROI + 形态学，绝不能在 GUI 线程执行，
    否则 896x896 多层计算会让主界面假死。

    注意：结果通过 self.result 传递而不是 Signal(dict)——
    PySide6 的 dict 信号跨线程携带 numpy 数组会被转成空字典。
    """
    done = Signal()
    failed = Signal()

    def __init__(self, ctrl, view, a, b):
        super().__init__()
        self._ctrl = ctrl
        self._view = view
        self._a = a
        self._b = b
        self.result = {}

    def run(self):
        try:
            regions = self._ctrl.grow_region_3d(self._view, self._a, self._b)
        except Exception:
            self.failed.emit()
            return
        self.result = regions or {}
        self.done.emit()


class InteractionMode(Enum):
    WINDOW = auto()
    PAN = auto()
    PAINT = auto()
    ERASE = auto()
    MEASURE = auto()          # 测量：子模式见 measure_sub_mode（line / angle）
    ROI = auto()              # 乳腺 ROI：拖拽画矩形/圆形，供 TIC 分析


class ViewerController(QObject):
    volumes_changed = Signal()          # volumes 列表整体变更（新数据集载入）
    volume_changed = Signal()           # 当前序列切换或数据变化
    mask_changed = Signal()             # 完整 mask 变更（用于 3D 重建）
    mask_edited = Signal()              # 快速 mask 编辑（只用于 2D 叠加层刷新）
    slice_changed = Signal()
    window_changed = Signal()
    mode_changed = Signal()
    lesion_changed = Signal()           # 3D 皮肤透明度变化
    render_mode_changed = Signal()        # 3D Volume / MIP 模式变化
    tumor_volume_changed = Signal(float)  # 肿瘤体积（cm³）
    mask_display_changed = Signal()       # 2D 病灶叠加显隐变化
    busy_changed = Signal(bool)           # 3D 重建忙碌提示
    history_changed = Signal()            # 撤销/重做栈变化（驱动按钮亮灰联动）
    mask_reverted = Signal()              # 撤销/重做后 2D 需整体刷新（Mask 类）
    measurements_changed = Signal()       # 测量增删/清空后 2D 重绘（不触发未保存标记）
    measurements_edited = Signal()        # 测量被用户改动（标记未保存，保存后才落盘）
    rois_changed = Signal()               # ROI 增删/撤销后 2D 重绘
    grow3d_busy = Signal(bool)            # 3D 跨层生长后台计算中（Loading 提示）

    AXIAL, SAGITTAL, CORONAL = 0, 1, 2

    def __init__(self, parent=None):
        super().__init__(parent)
        self.volumes: list[Volume] = []
        self.current_volume_index: int = -1
        self.mode = InteractionMode.WINDOW
        self.wl = 100.0
        self.ww = 200.0
        self.brush_radius = 6
        self.brush_shape = "circle"      # circle / draw / trace / grow / kmeans
        # 半自动勾画参数：灰度勾画容差（灰度单位）与 K-Means 聚类数
        self.grow_tolerance = 40.0
        self.kmeans_k = 4
        # 3D 跨层生长：单方向最多 grow_3d_layers 层，且受物理厚度上限约束
        self.grow_3d = False
        self.grow_3d_layers = 3
        self.grow_3d_max_mm = 12.0
        self._grow3d_thread = None
        self._grow3d_target = None
        self.measure_sub_mode = "probe"  # 测量子模式：probe（像素探针，默认）/ line / angle
        self.erase_sub_mode = "mask"     # 橡皮子模式：mask（清除画笔，默认）/ measure（清除测量）
        self.show_mask = True
        self.show_mask_2d = True
        # 勾画是否有未保存修改：画笔/橡皮/撤销/重做/清除/载入 GT 时置 True，
        # 成功保存到硬盘后由界面清零，切换病例前据此拦截提醒。
        self.has_unsaved_changes = False
        self.mask_edited.connect(self._mark_unsaved)
        self.mask_reverted.connect(self._mark_unsaved)
        self.measurements_edited.connect(self._mark_unsaved)
        # 3D 皮肤外壳透明度：0.05~1.0，越大越不透明（越看不清内部肿瘤）
        self.skin_opacity = 0.35
        self.xray_lesion = False         # 透视病灶：外壳压到极低透明度
        self.volume_render_mode = "volume"  # volume（体渲染）/ mip（最大密度投影）
        # 3D 模式按病例记忆：{patient_id: "volume"/"mip"}。
        # 绝不全局共享——骨科 CT 选过 MIP，不能影响下一例乳腺 MRI。
        self.patient_3d_modes: dict = {}
        self.current_patient_id = None      # 当前病例 ID（记忆键）
        self.current_modality = ""          # 当前数据模态（MRI 强制 Volume 判据）
        self.tumor_volume_cm3 = 0.0
        self._idx = [0, 0, 0]
        # 每个序列各自的 mask（DICOM 载入时按 SeriesUID 分组）
        self._masks: list[Optional[np.ndarray]] = []
        # 统一撤销栈：存“动作对象”dict，覆盖 brush / measure / clear 三类交互，
        # 所有交互走同一对 undo/redo 按钮。deque 限长 20 步。
        self._undo: deque = deque(maxlen=20)
        self._redo: deque = deque(maxlen=20)
        self._stroke_snapshot = None     # (view, idx, 涂抹前的切片副本)
        self._stroke_changed = False
        # 测量状态上移到协调层：按 view_id 分组，undo/redo 可直接操作并广播
        self._measurements: dict[int, list] = {
            self.AXIAL: [], self.SAGITTAL: [], self.CORONAL: [],
        }

    # ---------- 兼容旧单 volume API ----------
    @property
    def volume(self) -> Optional[Volume]:
        if 0 <= self.current_volume_index < len(self.volumes):
            return self.volumes[self.current_volume_index]
        return None

    @property
    def current_volume(self) -> Optional[Volume]:
        return self.volume

    # ---------- 多模态载入 ----------
    def set_volumes(self, volumes: list[Volume]):
        """载入一整组多模态序列（DICOM 扫描结果）。"""
        self.volumes = list(volumes)
        self.current_volume_index = 0 if volumes else -1
        self._masks = [None] * len(volumes)
        self._rois = []                  # ROI 属于病例，换数据即清空
        self.volumes_changed.emit()
        self._after_volume_switch(emit_signal=True)

    def set_volume(self, volume: Volume):
        """单序列模式：清空列表，只放这一个。"""
        self.set_volumes([volume])

    def add_volume(self, volume: Volume):
        self.volumes.append(volume)
        self._masks.append(None)
        self.volumes_changed.emit()

    def switch_to(self, index: int):
        """切换当前序列。"""
        if not (0 <= index < len(self.volumes)):
            return
        if index == self.current_volume_index:
            return
        self.current_volume_index = index
        self._after_volume_switch(emit_signal=True)

    def clear_volumes(self):
        """切换病例前清空当前序列引用，便于旧数据被回收。"""
        self.volumes = []
        self.current_volume_index = -1
        self._masks = []
        self._rois = []
        self._undo.clear()
        self._redo.clear()
        self._idx = [0, 0, 0]
        self._stroke_snapshot = None
        self.has_unsaved_changes = False
        # 清空病例上下文：3D 模式回到 Volume，避免上一例的 MIP 残留到下一例
        self.current_patient_id = None
        self.current_modality = ""
        self.volume_render_mode = "volume"
        self._measurements = {
            self.AXIAL: [], self.SAGITTAL: [], self.CORONAL: [],
        }
        # 乳腺 TIC：2D ROI 列表（矩形/圆形），每个元素记 view/slice/shape/坐标/各序列均值
        self._rois: list[dict] = []
        self.roi_shape = "rect"          # 当前 ROI 形状：rect / circle

    def _clear_history(self):
        """切换序列或重新载入 GT 时清空历史，避免跨序列撤销污染。"""
        self._undo.clear()
        self._redo.clear()
        self._stroke_snapshot = None
        self._stroke_changed = False
        self.history_changed.emit()

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def _after_volume_switch(self, emit_signal: bool = True):
        v = self.volume
        if v is None:
            return
        self._clear_history()
        # 序列自带的 base_mask（GT / 已有勾画）优先；否则 fallback 到 per-seq _masks
        if v.base_mask is None and self.current_volume_index < len(self._masks):
            v.base_mask = self._masks[self.current_volume_index]
        z, y, x = v.shape_zyx
        # 索引语义：轴位=z、矢状位=x、冠状位=y（与解剖方位一致）
        self._idx = [z // 2, x // 2, y // 2]
        # 窗宽窗位已在加载线程预计算好，主线程直接取用；
        # 未预计算（异常路径）才回落到现场抽样，避免主线程 percentile 卡顿。
        cached_window = getattr(v, "_precomputed_window", None)
        if cached_window is not None:
            self.ww, self.wl = cached_window
        else:
            self.ww, self.wl = v.default_window()
        # 记录当前模态：MRI 强制 Volume、CT 走按病例记忆的判断都依赖它
        meta = v.metadata or {}
        self.current_modality = str(
            meta.get("modality") or meta.get("modality_inferred") or ""
        ).strip().upper()
        # 记录初始状态：供“重置窗宽窗位 / 重置切片”两个按钮独立恢复
        self._init_wl, self._init_ww = self.wl, self.ww
        self._init_idx = list(self._idx)
        if emit_signal:
            self.volume_changed.emit()
            self.window_changed.emit()
            self.slice_changed.emit()

    # ---------- mask ----------
    def _mark_unsaved(self):
        """任何实际勾画改动都标记为未保存。"""
        self.has_unsaved_changes = True

    def set_mask(self, mask: np.ndarray):
        """载入 GT：覆盖 Base_Mask（只读层），并清空 Edit_Mask 防止脏数据残留。"""
        v = self.volume
        if v is None:
            return
        v.base_mask = mask.astype(np.uint8)
        v.edit_mask = None  # 清空编辑层
        self._clear_history()
        self.mask_changed.emit()
        self.mask_edited.emit()

    # ---------- 切片索引 ----------
    def index(self, view: int) -> int:
        return self._idx[view]

    def set_index(self, view: int, value: int):
        v = self.volume
        if v is None:
            return
        z, y, x = v.shape_zyx
        limits = (z, x, y)      # 轴位=z、矢状位=x、冠状位=y
        value = max(0, min(limits[view] - 1, int(value)))
        if value != self._idx[view]:
            self._idx[view] = value
            self.slice_changed.emit()

    # ---------- 窗宽窗位 ----------
    def set_window(self, wl: float, ww: float):
        self.wl, self.ww = float(wl), max(1.0, float(ww))
        self.window_changed.emit()

    def reset_window(self):
        """只恢复初始窗宽窗位：不动切片索引、不动 mask。"""
        wl = getattr(self, "_init_wl", None)
        ww = getattr(self, "_init_ww", None)
        if wl is None or ww is None:
            return
        self.set_window(wl, ww)

    def reset_slices(self):
        """只恢复初始切片索引：不动窗宽窗位、不动 mask。"""
        init = getattr(self, "_init_idx", None)
        if not init or len(init) != len(self._idx):
            return
        self._idx = list(init)
        self.slice_changed.emit()

    # ---------- 3D 皮肤透明度 ----------
    def set_skin_opacity(self, value: float):
        value = min(1.0, max(0.05, float(value)))
        if abs(value - self.skin_opacity) < 1e-6:
            return
        self.skin_opacity = value
        self.lesion_changed.emit()

    @property
    def effective_skin_opacity(self) -> float:
        """实际生效的外壳透明度：透视模式下压到 3%，专注观察病灶。"""
        return 0.03 if self.xray_lesion else self.skin_opacity

    def set_xray_lesion(self, on: bool):
        """透视病灶：外壳近乎透明，红球 360° 无遮挡。"""
        on = bool(on)
        if on == self.xray_lesion:
            return
        self.xray_lesion = on
        self.lesion_changed.emit()

    def patient_3d_mode(self, patient_id=None) -> str:
        """读取某病例记忆的 3D 模式；无记录时默认 Volume。"""
        pid = self.current_patient_id if patient_id is None else patient_id
        if pid is None:
            return "volume"
        return self.patient_3d_modes.get(pid, "volume")

    def set_volume_render_mode(self, mode: str, remember: bool = True) -> bool:
        """切换 3D 显示模式：volume（体渲染）或 mip（最大密度投影）。

        返回是否切换成功。MRI 软组织不适用 MIP，会直接拒绝（返回 False），
        避免用户误点后画面全黑/不可读。
        remember=True 表示用户主动点击，会记入当前病例的 patient_3d_modes；
        自动套用默认值时传 remember=False，不写入记忆。
        """
        if mode not in ("volume", "mip"):
            return False
        if mode == "mip" and self.current_modality.startswith("MR"):
            return False                       # MRI 强制 Volume
        if remember and self.current_patient_id is not None:
            self.patient_3d_modes[self.current_patient_id] = mode
        if mode == self.volume_render_mode:
            return True
        self.volume_render_mode = mode
        self.render_mode_changed.emit()
        return True

    # ---------- 肿瘤体积 ----------
    def set_tumor_volume(self, cm3: float):
        self.tumor_volume_cm3 = float(cm3)
        self.tumor_volume_changed.emit(self.tumor_volume_cm3)

    # ---------- 2D 病灶显隐 ----------
    def set_show_mask_2d(self, flag: bool):
        self.show_mask_2d = bool(flag)
        self.mask_display_changed.emit()

    # ---------- 模式 ----------
    def set_mode(self, mode: InteractionMode):
        self.mode = mode
        self.mode_changed.emit()

    def set_measure_sub_mode(self, sub: str):
        """测量子模式：line（直线测距）/ angle（角度测量）/ probe（像素探针）。

        probe 模式下：鼠标悬浮显示 HU 与坐标，不画任何测量线。
        切换子模式时广播 mode_changed，让各视图立即清掉残留的实时探针并刷新光标。
        """
        if sub not in ("line", "angle", "probe"):
            return
        if self.measure_sub_mode == sub:
            return
        self.measure_sub_mode = sub
        self.mode_changed.emit()

    def set_erase_sub_mode(self, sub: str):
        """橡皮子模式：mask（清除画笔，擦除 Edit_Mask）/ measure（清除测量，点删测量线）。

        切换子模式时广播 mode_changed，让各视图刷新光标与状态机（如 ForbiddenCursor）。
        """
        if sub not in ("mask", "measure"):
            return
        if self.erase_sub_mode == sub:
            return
        self.erase_sub_mode = sub
        self.mode_changed.emit()

    # ---------- 勾画 ----------
    def set_brush_shape(self, shape: str):
        """笔刷工具：circle / draw / trace / grow（区域生长）/ kmeans（聚类）。"""
        if shape in ("circle", "draw", "trace", "grow", "kmeans"):
            self.brush_shape = shape

    def set_grow_tolerance(self, value):
        """灰度勾画容差：与种子点灰度差不超过该值的相邻像素会被纳入。"""
        self.grow_tolerance = max(1.0, float(value))

    def set_kmeans_k(self, k):
        """K-Means 聚类数：2~6，便于细分背景/脂肪/肌肉/病灶。"""
        self.kmeans_k = min(6, max(2, int(k)))

    def gray_value_at(self, view: int, a: int, b: int):
        """鼠标悬浮提示用：返回当前视图某体素位置的原始灰度值。"""
        plane = self._data_slice(view)
        if plane is None:
            return None
        h, w = plane.shape
        if not (0 <= a < h and 0 <= b < w):
            return None
        return float(plane[a, b])

    def _brush_region(self, h, w, ca, cb, s_row=1.0, s_col=1.0):
        """物理圆形笔刷命中区域，返回 (mask, a0, a1, b0, b1)。

        brush_radius 以层内（最细）间距为基准换算成物理半径，再分别除以
        行/列方向的真实 spacing 得到像素半径——这样矢状/冠状里 Z 向 1.70mm
        与 XY 向 0.379mm 不同也不会把笔刷拉成椭圆。
        """
        s_row = s_row if s_row > 0 else 1.0
        s_col = s_col if s_col > 0 else 1.0
        r_mm = self.brush_radius * min(s_row, s_col)
        ry = max(1, int(round(r_mm / s_row)))
        rx = max(1, int(round(r_mm / s_col)))
        a0, a1 = max(0, ca - ry), min(h, ca + ry + 1)
        b0, b1 = max(0, cb - rx), min(w, cb + rx + 1)
        aa, bb = np.ogrid[a0:a1, b0:b1]
        m = ((aa - ca) / float(ry)) ** 2 + ((bb - cb) / float(rx)) ** 2 <= 1.0
        return m, a0, a1, b0, b1

    def _data_slice(self, view: int):
        """当前视图/层号下的灰度平面。"""
        v = self.volume
        if v is None:
            return None
        k = self.index(self.AXIAL)
        j = self.index(self.SAGITTAL)
        i = self.index(self.CORONAL)
        if view == self.AXIAL:
            return v.data[k]
        if view == self.SAGITTAL:
            return v.data[:, :, j]      # (z, y)：S-I × A-P
        return v.data[:, i, :]          # (z, x)：S-I × R-L

    def fill_polygon(self, view: int, points, erase: bool = False) -> bool:
        """把闭合多边形填充进 edit_mask（PIL 光栅化，奇偶填充）。"""
        v = self.volume
        if v is None or len(points) < 3:
            return False
        from PIL import Image, ImageDraw

        e = v.ensure_mask()
        sl = self._edit_slice(e, view, self.index(view))
        h, w = sl.shape
        img = Image.new("L", (w, h), 0)
        # points 是 (row, col)，PIL 需要 (x, y)
        ImageDraw.Draw(img).polygon(
            [(float(c), float(r)) for r, c in points], fill=1)
        region = np.array(img, dtype=bool)
        if not region.any():
            return False
        sl[region] = 0 if erase else 1
        self._stroke_changed = True
        self.mask_edited.emit()
        return True

    @staticmethod
    def _flood_span(allowed: np.ndarray, sr: int, sc: int) -> np.ndarray:
        """扫描线洪水填充：返回与种子连通、且在 allowed 内的区域。"""
        h, w = allowed.shape
        filled = np.zeros((h, w), dtype=bool)
        if not allowed[sr, sc]:
            return filled
        stack = [(sr, sc)]
        while stack:
            r, c = stack.pop()
            if filled[r, c] or not allowed[r, c]:
                continue
            c0 = c
            while c0 > 0 and allowed[r, c0 - 1] and not filled[r, c0 - 1]:
                c0 -= 1
            c1 = c
            while c1 < w - 1 and allowed[r, c1 + 1] and not filled[r, c1 + 1]:
                c1 += 1
            filled[r, c0:c1 + 1] = True
            for nr in (r - 1, r + 1):
                if not (0 <= nr < h):
                    continue
                row = allowed[nr, c0:c1 + 1] & ~filled[nr, c0:c1 + 1]
                idxs = np.flatnonzero(row)
                if idxs.size == 0:
                    continue
                # 每段连续像素只压一个种子
                breaks = np.where(np.diff(idxs) > 1)[0]
                starts = np.r_[idxs[0], idxs[breaks + 1]] if breaks.size else idxs[:1]
                for s in starts:
                    stack.append((nr, c0 + int(s)))
        return filled

    @staticmethod
    def _otsu(plane: np.ndarray) -> float:
        """Otsu 阈值：把局部窗口分成「偏亮 / 偏暗」两类。"""
        lo, hi = np.percentile(plane, (0.5, 99.5))
        vals = plane[(plane >= lo) & (plane <= hi)]
        if vals.size == 0:
            return float(lo)
        hist, edges = np.histogram(vals, bins=256)
        hist = hist.astype(np.float64)
        centers = (edges[:-1] + edges[1:]) / 2.0
        w0 = np.cumsum(hist)
        w1 = w0[-1] - w0
        m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
        m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
        return float(centers[int(np.argmax(w0 * w1 * (m0 - m1) ** 2))])

    @staticmethod
    def _fill_holes(m: np.ndarray) -> np.ndarray:
        """填充不与数据边界连通的内部孔洞。"""
        h, w = m.shape
        bg = np.ones((h + 2, w + 2), dtype=bool)   # 外扩 1px，保证四周背景连通
        bg[1:-1, 1:-1] = ~m
        outside = ViewerController._flood_span(bg, 0, 0)
        return m | (bg & ~outside)[1:-1, 1:-1]

    @staticmethod
    def _dilate(m: np.ndarray) -> np.ndarray:
        out = m.copy()
        out[1:, :] |= m[:-1, :]
        out[:-1, :] |= m[1:, :]
        out[:, 1:] |= m[:, :-1]
        out[:, :-1] |= m[:, 1:]
        return out

    @classmethod
    def _erode(cls, m: np.ndarray) -> np.ndarray:
        return ~cls._dilate(~m)

    # 自动勾勒参数（在真实乳腺 MRI + GT 上调参：IoU 中位 0.90 / 召回 0.99）
    _TRACE_ROI = 64          # 种子周围局部窗口半径（像素）
    _TRACE_K = 1.15          # Otsu 阈值收紧系数
    _TRACE_RATIO = 0.55      # 相对种子强度的比例阈值
    _TRACE_MAX_COVER = 0.55  # 区域超过窗口该比例视为误点背景
    _KMEANS_ROI = 64         # 聚类勾画 ROI 半径（像素），即约 128x128 局部窗口
    _GROW_ROI = 64           # 灰度勾画 ROI 半径（像素），即约 128x128 生长上限

    @property
    def trace_roi(self) -> int:
        """自动勾勒局部窗口半径（2D 视图据此裁剪预览图）。"""
        return self._TRACE_ROI

    def auto_region(self, view: int, a: int, b: int):
        """预览用：返回当前视图上种子点对应的自动分割区域（整幅 bool），失败 None。

        按当前勾画子模式分派：trace=自适应阈值，grow=区域生长，kmeans=K-Means。
        """
        plane = self._data_slice(view)
        if plane is None:
            return None
        h, w = plane.shape
        if not (0 <= a < h and 0 <= b < w):
            return None
        return self._region_for(plane, a, b)

    def _region_for(self, plane: np.ndarray, a: int, b: int):
        """按当前 brush_shape 选择半自动分割算法。"""
        if self.brush_shape == "grow":
            return self._grow_region(plane, a, b)
        if self.brush_shape == "kmeans":
            return self._kmeans_region(plane, a, b)
        return self._auto_region(plane, a, b)

    def _grow_region(self, plane: np.ndarray, a: int, b: int):
        """灰度勾画（区域生长）：ROI 限定 + 容差生长 + 只保留种子连通域。

        防止“顺着胸壁一路蔓延到心脏/肌肉”：
        1. ROI：生长被硬性限制在以种子为中心约 128x128 的窗口内，
           绝不可能扩散到整张 896x896 图像；
        2. 连通域：ndimage.label 后只保留包含点击点的那一块，
           偶然搭桥的杂散像素直接抹除；
        3. 容差过大铺满整个 ROI 时判定为无效，不返回结果。
        """
        h, w = plane.shape
        r = self._GROW_ROI
        a0, a1 = max(0, a - r), min(h, a + r + 1)
        b0, b1 = max(0, b - r), min(w, b + r + 1)
        sub = plane[a0:a1, b0:b1].astype(np.float32)
        sa, sb = a - a0, b - b0

        v0 = float(sub[sa, sb])
        tol = float(self.grow_tolerance)
        cand = np.abs(sub - v0) <= tol
        region = self._flood_span(cand, sa, sb)
        if not region.any():
            return None
        # 连通域过滤：只保留包含点击点的那个连通块
        lab, _ = ndimage.label(region)
        seed_lab = int(lab[sa, sb])
        if seed_lab == 0:
            return None
        region = lab == seed_lab
        # 形态学前先判失控：区域占满 ROI（容差过大，或点到了背景/脂肪）
        # 直接拒绝；放到闭运算之后会被边界效应绕过
        if region.sum() > 0.9 * region.size:
            return None
        # 3x3 闭运算：只填灰度不均造成的小洞与细缝，不把边缘糊成一大片；
        # 再补内部孔洞，让区域生长结果实心而不外扩
        region = ndimage.binary_closing(
            region, structure=np.ones((3, 3), dtype=bool), iterations=1)
        region = self._fill_holes(region)
        # 再做一次轻微开运算：磨掉狗啃状的细碎锯齿与外凸毛刺，让边缘圆润。
        # 若开运算会把区域掏空或削掉种子点，则保留未开运算版本
        opened = ndimage.binary_opening(
            region, structure=np.ones((3, 3), dtype=bool), iterations=1)
        if opened.any() and opened[sa, sb]:
            region = opened
        full = np.zeros((h, w), dtype=bool)
        full[a0:a1, b0:b1] = region
        return full

    def _kmeans_region(self, plane: np.ndarray, a: int, b: int):
        """聚类勾画（K-Means）：局部 ROI 聚类 + 连通域限制，只取点击点所在那块。

        两道保险，避免“心脏/肌肉与病灶灰度接近被一起染色”：
        1. ROI：只在以种子为中心的 ~128x128 局部窗口内聚类，不全图计算，
           远处器官既不参与质心估计，也不可能进入结果；
        2. 连通域：用 ndimage.label 取包含种子的那一块，ROI 内不相邻的
           同簇像素同样被剔除。
        """
        h, w = plane.shape
        r = self._KMEANS_ROI
        a0, a1 = max(0, a - r), min(h, a + r + 1)
        b0, b1 = max(0, b - r), min(w, b + r + 1)
        sub = plane[a0:a1, b0:b1].astype(np.float32)
        sa, sb = a - a0, b - b0

        flat = sub.ravel()
        k = int(self.kmeans_k)
        if flat.size < k:
            return None
        if float(flat.max()) <= float(flat.min()):
            return None                     # 整片同灰度，没有聚类意义
        try:
            import warnings
            with warnings.catch_warnings():
                # 空簇/除零警告不影响结果，空簇质心随后会被丢弃
                warnings.simplefilter("ignore")
                # ROI 只有约 1.6 万像素，直接全量聚类，无需再抽样
                centroids, _ = kmeans2(flat, k, minit="++", iter=20, seed=7)
        except Exception:
            return None
        centroids = np.asarray(centroids, dtype=np.float32)
        centroids = np.sort(centroids[np.isfinite(centroids)])
        if centroids.size < 2:
            return None
        # 质心中点做边界，O(log K) 查表给 ROI 内每个像素打簇标签
        mids = (centroids[:-1] + centroids[1:]) * 0.5
        labels = np.searchsorted(mids, sub)

        cand = labels == labels[sa, sb]
        # 二次灰度过滤：同簇但灰度离点击点太远的像素（多是被误吞的脂肪）剔除。
        # 阈值取种子 5x5 邻域波动与 ROI 动态范围的较大者，避免把病灶内部
        # 正常的灰度不均也切掉。
        v0 = float(sub[sa, sb])
        local = sub[max(0, sa - 2):sa + 3, max(0, sb - 2):sb + 3]
        span = float(sub.max() - sub.min())
        gray_tol = max(3.0 * float(local.std()), 0.15 * span, 1.0)
        cand &= np.abs(sub - v0) <= gray_tol
        # 连通域：只保留包含点击点的那一块（4 连通，更不易沿细桥泄漏）
        lab, _ = ndimage.label(cand)
        seed_lab = int(lab[sa, sb])
        if seed_lab == 0:
            return None
        region = lab == seed_lab
        # 形态学平滑：3x3 闭运算填平边缘锯齿与小缺口，再补内部孔洞，
        # 只作用于种子所在连通块，不会把其它组织重新连进来
        region = ndimage.binary_closing(
            region, structure=np.ones((3, 3), dtype=bool), iterations=1)
        region = self._fill_holes(region)
        # 轻微收边即可：只腐蚀 1px，保留病灶原本的凹凸轮廓，
        # 避免反复平滑把 Mask 磨成过于规则的几何图形；
        # 若会把区域掏空或削掉种子点，则保留未腐蚀版本
        eroded = ndimage.binary_erosion(
            region, structure=np.ones((3, 3), dtype=bool), iterations=1)
        if eroded.any() and eroded[sa, sb]:
            region = eroded
        # 只挡“整个 ROI 完全是同一簇”的无效结果；心脏等大器官在 128 窗口内
        # 占比接近 100% 是正常的，真正防误涂靠 ROI 范围 + 连通域
        if region.all():
            return None
        full = np.zeros((h, w), dtype=bool)
        full[a0:a1, b0:b1] = region
        return full

    def _auto_region(self, plane: np.ndarray, a: int, b: int):
        """种点自适应阈值分割：返回整幅切片上的 bool 区域，失败返回 None。"""
        h, w = plane.shape
        r = self._TRACE_ROI
        a0, a1 = max(0, a - r), min(h, a + r + 1)
        b0, b1 = max(0, b - r), min(w, b + r + 1)
        sub = plane[a0:a1, b0:b1].astype(np.float32)
        v0 = float(sub[a - a0, b - b0])

        thr = self._otsu(sub)
        if v0 >= thr:
            # 亮病灶：阈值取「Otsu 收紧」与「相对种子」的较大者
            cut = min(max(thr * self._TRACE_K, v0 * self._TRACE_RATIO), v0)
            bw = sub >= cut
        else:
            # 暗病灶：对称处理
            cut = max(min(thr / self._TRACE_K, v0 / self._TRACE_RATIO), v0)
            bw = sub <= cut
        region = self._flood_span(bw, a - a0, b - b0)
        if not region.any():
            return None
        region = self._fill_holes(region)
        if region.sum() > self._TRACE_MAX_COVER * region.size:
            return None      # 点到了背景/脂肪：整个窗口几乎连成一片
        # 区域被局部窗口截断（贴边）说明没找到完整边界，多半是背景组织
        edges = []
        if a0 > 0:
            edges.append(region[0, :])
        if a1 < h:
            edges.append(region[-1, :])
        if b0 > 0:
            edges.append(region[:, 0])
        if b1 < w:
            edges.append(region[:, -1])
        n_edge = sum(e.size for e in edges)
        if n_edge and sum(int(e.sum()) for e in edges) / n_edge > 0.02:
            return None
        # 一次开运算去掉毛刺，再补洞保证实心
        region = self._fill_holes(self._erode(self._dilate(region)))
        full = np.zeros((h, w), dtype=bool)
        full[a0:a1, b0:b1] = region
        return full

    # ---------- 3D 跨层区域生长 ----------
    def set_grow_3d(self, enabled: bool):
        """顶栏【3D 跨层生长】勾选框：开=点击后沿层法向上下扩散，关=纯 2D。"""
        self.grow_3d = bool(enabled)

    def set_grow_3d_layers(self, n: int):
        """单方向跨层层数，1~5，防止无限制扩散带来的计算与内存膨胀。"""
        self.grow_3d_layers = max(1, min(5, int(n)))

    def _data_slice_at(self, view: int, idx: int):
        """任意层号的灰度平面（跨层生长用），轴向与 _data_slice 一致。"""
        v = self.volume
        if v is None:
            return None
        if view == self.AXIAL:
            return v.data[idx]
        if view == self.SAGITTAL:
            return v.data[:, :, idx]
        return v.data[:, idx, :]

    def grow_region_3d(self, view: int, a: int, b: int) -> dict:
        """3D 跨层区域生长：返回 {层号: 该层 bool 区域}，不写 Mask。

        - 当前层用与 2D 完全相同的 ROI/容差/形态学流程；
        - 相邻层取同一 (a, b) 位置的灰度作为新种子继续生长；
        - 种子灰度较上一层跳变超过容差、或结果与上一层不重叠时停止，
          防止一路漂移到胸壁/脂肪等无关组织；
        - 层数受 grow_3d_layers 与 grow_3d_max_mm 双重限制，
          其中物理厚度用该轴 spacing 换算，保证 3D 形态符合真实解剖比例。
        本方法在后台线程执行，只读数据，不触发任何信号。
        """
        v = self.volume
        if v is None:
            return {}
        idx0 = self.index(view)
        plane0 = self._data_slice_at(view, idx0)
        if plane0 is None:
            return {}
        h, w = plane0.shape
        if not (0 <= a < h and 0 <= b < w):
            return {}
        base = self._grow_region(plane0, a, b)
        if base is None or not base.any():
            return {}
        regions = {idx0: base}

        axis = {self.AXIAL: 0, self.SAGITTAL: 1, self.CORONAL: 2}[view]
        # spacing 元组顺序为 (sx, sy, sz)，而数据轴顺序是 (z, y, x)，
        # 跨层必须用“层法向”那一根轴的层间距，否则物理厚度限制会算错
        sp_axis = {0: 2, 1: 1, 2: 0}[axis]
        try:
            sp = abs(float(v.spacing[sp_axis])) or 1.0
        except Exception:
            sp = 1.0
        by_mm = int(self.grow_3d_max_mm // sp)   # 物理厚度允许的最大单层数
        n_layers = max(0, min(int(self.grow_3d_layers), by_mm))
        n_total = v.data.shape[axis]
        tol = float(self.grow_tolerance)
        seed0 = float(plane0[a, b])

        for direction in (1, -1):
            prev = base
            for step in range(1, n_layers + 1):
                idx = idx0 + direction * step
                if idx < 0 or idx >= n_total:
                    break
                plane = self._data_slice_at(view, idx)
                seed = float(plane[a, b])
                # 与“最初点击点”的灰度比较（而不是逐层链式比较），
                # 避免相邻层正常灰度波动导致跨层提前中断
                if abs(seed - seed0) > tol:
                    break                    # 已离开病灶灰度带，停止该方向
                region = self._grow_region(plane, a, b)
                if region is None or not region.any():
                    break
                if not np.logical_and(region, self._dilate(prev)).any():
                    break                    # 与上一层不重叠，避免另起孤岛
                regions[idx] = region
                prev = region
        return regions

    def start_grow_3d(self, view: int, a: int, b: int) -> bool:
        """启动后台 3D 跨层生长；返回 False 表示正在计算中或无数据。"""
        if self.volume is None or self._grow3d_thread is not None:
            return False
        th = _Grow3DThread(self, view, a, b)
        self._grow3d_thread = th
        self._grow3d_target = (self.volume, view, th)
        self.grow3d_busy.emit(True)
        # 连接到控制器（主线程 QObject）的槽，自动排队回 GUI 线程执行
        th.done.connect(self._on_grow3d_done)
        th.failed.connect(self._on_grow3d_failed)
        th.finished.connect(th.deleteLater)
        th.start()
        return True

    def _on_grow3d_failed(self):
        self._grow3d_thread = None
        self._grow3d_target = None
        self.grow3d_busy.emit(False)

    def _on_grow3d_done(self):
        target = self._grow3d_target
        self._grow3d_thread = None
        self._grow3d_target = None
        try:
            # 计算期间切换了病例/序列：直接丢弃，绝不写到新病例上
            if target is not None and self.volume is target[0]:
                regions = getattr(target[2], "result", {}) or {}
                self._apply_grow_3d(target[1], regions)
        finally:
            self.grow3d_busy.emit(False)

    def _apply_grow_3d(self, view: int, regions: dict):
        """主线程一次性写入多层 Mask，并作为【一个】动作压入统一撤销栈。"""
        v = self.volume
        if v is None or not regions:
            return
        e = v.ensure_mask()
        items = []
        for idx, region in regions.items():
            sl = self._edit_slice(e, view, idx)
            before = sl.copy()
            sl[region] = 1
            after = sl.copy()
            if not np.array_equal(before, after):
                items.append((idx, before, after))
        if not items:
            return
        self._undo.append({
            "action_type": "brush3d",
            "view": view,
            "items": items,          # [(层号, 写前快照, 写后快照), ...]
        })
        self._redo.clear()
        self.history_changed.emit()
        self.mask_edited.emit()
        # 多层同时被改写，三个 2D 视图都要整体重建缓存（含未显示的相邻层）
        self.mask_reverted.emit()
        # 通知右下角 3D 渲染器重建病灶网格（volume_render 内部有防抖）
        self.mask_changed.emit()

        # 调试：确认 3D 数组确实发生了跨层变化，而不是只写了当前层
        coords = np.where(e > 0)
        if coords[0].size:
            ranges = " × ".join(
                f"{int(c.min())}~{int(c.max())}" for c in coords)
            print(f"[3D生长] view={view} 本次写入层={sorted(regions.keys())} "
                  f"有效动作层数={len(items)} 全局Mask范围(z,y,x)={ranges} "
                  f"总体素={int((e > 0).sum())}", flush=True)
        else:
            print(f"[3D生长] view={view} 未产生任何 Mask 体素", flush=True)

    def trace_and_fill(self, view: int, a: int, b: int,
                       erase: bool = False, region=None) -> bool:
        """自动/半自动勾勒：点击病灶内部，提取边界并直接填充 edit_mask。

        ``region`` 为预览阶段已算好的整幅 bool 区域，传入时直接复用，避免重复计算。
        与画笔共用 begin_stroke/end_stroke，因此 Ctrl+Z 可整笔撤回。
        """
        plane = self._data_slice(view)
        v = self.volume
        if plane is None or v is None:
            return False
        h, w = plane.shape
        if not (0 <= a < h and 0 <= b < w):
            return False

        e = v.ensure_mask()
        sl = self._edit_slice(e, view, self.index(view))
        if erase:
            # 橡皮：只擦掉当前切片里种子所在的那块已勾画区域
            filled = self._flood_span(sl > 0, a, b)
            if not filled.any():
                return False
            sl[filled] = 0
        else:
            if region is None:
                region = self._region_for(plane, a, b)
            if region is None:
                return False
            sl[region] = 1
        self._stroke_changed = True
        self.mask_edited.emit()
        return True

    def paint_at(self, view: int, a: int, b: int, erase: bool = False):
        """画笔/橡皮：只修改 edit_mask，触发 mask_edited（2D 快速刷新），不触发 mask_changed（3D）。"""
        v = self.volume
        if v is None:
            return
        edit_mask = v.ensure_mask()  # 确保 edit_mask 存在
        k, j, i = self._idx
        val = 0 if erase else 1
        # 各向异性 spacing：笔刷必须按物理半径折算成像素半径
        if len(v.spacing) == 3:
            sx, sy, sz = (abs(float(s)) if s else 1.0 for s in v.spacing)
        else:
            sx = sy = sz = 1.0

        if view == self.AXIAL:
            m, a0, a1, b0, b1 = self._brush_region(
                *edit_mask.shape[1:], a, b, sy, sx)
            if a1 <= a0 or b1 <= b0:
                return
            edit_mask[k, a0:a1, b0:b1][m] = val
        elif view == self.SAGITTAL:
            # 矢状位平面 (z, y)：行=z，列=y
            m, a0, a1, b0, b1 = self._brush_region(
                edit_mask.shape[0], edit_mask.shape[1], a, b, sz, sy)
            if a1 <= a0 or b1 <= b0:
                return
            edit_mask[a0:a1, b0:b1, j][m] = val
        else:
            # 冠状位平面 (z, x)：行=z，列=x
            m, a0, a1, b0, b1 = self._brush_region(
                edit_mask.shape[0], edit_mask.shape[2], a, b, sz, sx)
            if a1 <= a0 or b1 <= b0:
                return
            edit_mask[a0:a1, i, b0:b1][m] = val

        self._stroke_changed = True
        # 只触发 2D 快速刷新，不触发 3D 重建
        self.mask_edited.emit()

    # ---------- 测量 ----------
    def measurements(self, view_id: int):
        """返回指定视图已完成的测量列表（供 2D 绘制遍历）。"""
        return self._measurements.get(view_id, [])

    def add_measurement(self, view_id: int, item: dict):
        """完成一条测量（直线/角度）：入栈一个 measure 动作并广播重绘。"""
        self._measurements.setdefault(view_id, []).append(item)
        self._undo.append({
            "action_type": "measure",
            "view": view_id,
            "item": item,
        })
        self._redo.clear()
        self.measurements_changed.emit()
        self.measurements_edited.emit()    # 标记未保存：必须点“保存”才落盘
        self.history_changed.emit()

    def remove_measurement(self, view_id: int, item: dict):
        """删除单条测量/探针（可撤销）：供橡皮“清除测量”子模式使用。"""
        items = self._measurements.get(view_id)
        if items is None:
            return
        try:
            items.remove(item)
        except ValueError:
            return
        self._undo.append({
            "action_type": "unmeasure",
            "view": view_id,
            "item": item,
        })
        self._redo.clear()
        self.measurements_changed.emit()
        self.measurements_edited.emit()
        self.history_changed.emit()

    # ---------- 乳腺 ROI（TIC） ----------

    def rois(self) -> list:
        """当前病例已绘制的 ROI 列表（副本）。"""
        return list(self._rois)

    def set_roi_shape(self, shape: str):
        """切换 ROI 形状：rect（矩形）/ circle（圆形）。"""
        if shape in ("rect", "circle"):
            self.roi_shape = shape

    def add_roi(self, roi: dict):
        """新增 ROI（入统一撤销栈，Ctrl+Z 可撤回）。"""
        self._rois.append(roi)
        self._undo.append({"action_type": "roi", "item": roi})
        self._redo.clear()
        self.rois_changed.emit()
        self.history_changed.emit()

    def remove_roi(self, roi: dict):
        """删除 ROI（入统一撤销栈，Ctrl+Z 可恢复）。"""
        try:
            self._rois.remove(roi)
        except ValueError:
            return
        self._undo.append({"action_type": "unroi", "item": roi})
        self._redo.clear()
        self.rois_changed.emit()
        self.history_changed.emit()

    def clear_rois(self):
        """非撤销场景清空 ROI（切换病例时调用）。"""
        if self._rois:
            self._rois = []
            self.rois_changed.emit()

    # ---------- 乳腺 TIC：ROI 均值提取 ----------

    def _view_plane(self, volume, view_id: int, idx: int):
        """取与 2D 视图完全一致的平面（矢状/冠状含上下翻转）。

        AXIAL -> (y, x)；SAGITTAL -> (z, y)；CORONAL -> (z, x)。
        idx 为本视图对应的层索引，越界时夹紧。
        """
        d = volume.data
        if view_id == self.AXIAL:
            k = min(max(int(idx), 0), d.shape[0] - 1)
            return d[k]
        if view_id == self.SAGITTAL:
            j = min(max(int(idx), 0), d.shape[2] - 1)
            return d[:, :, j][::-1]
        i = min(max(int(idx), 0), d.shape[1] - 1)
        return d[:, i, :][::-1]

    @staticmethod
    def _scale_index(val, n_ref: int, n_dst: int) -> int:
        """把参考序列的层索引按长度比例映射到目标序列（尺寸可比时四舍五入）。"""
        if n_ref <= 1 or n_dst <= 1:
            return 0
        return int(round(val * (n_dst - 1) / (n_ref - 1)))

    @staticmethod
    def _circle_mean(plane, a: int, b: int, ry: float,
                     rx: Optional[float] = None) -> Optional[float]:
        """圆形/椭圆 ROI 的平面均值（rx=None 时按正圆；半径<=0 视为无效）。"""
        h, w = plane.shape
        rx = ry if rx is None else rx
        if ry <= 0 or rx <= 0:
            return None
        a0, a1 = max(0, int(a - ry)), min(h - 1, int(a + ry))
        b0, b1 = max(0, int(b - rx)), min(w - 1, int(b + rx))
        if a1 < a0 or b1 < b0:
            return None
        yy, xx = np.ogrid[a0:a1 + 1, b0:b1 + 1]
        mask = ((yy - a) / ry) ** 2 + ((xx - b) / rx) ** 2 <= 1.0
        if not mask.any():
            return None
        return float(np.mean(plane[a0:a1 + 1, b0:b1 + 1][mask]))

    def roi_series_means(self, view_id: int, roi: dict,
                         ref_index: Optional[int] = None) -> list:
        """乳腺 TIC 底层函数：按 2D ROI 提取所有序列（P0…Pn）的平均 HU。

        roi 两种形式（坐标为当前视图的平面像素，与 view_to_pixel 一致）：
          {"shape": "rect", "a0": 行1, "b0": 列1, "a1": 行2, "b1": 列2}
          {"shape": "circle", "a": 行, "b": 列, "r": 半径像素}

        ref_index 为 ROI 所在层索引；缺省取当前视图索引。TIC 分析传入
        ROI 创建时记录的层号，避免用户后续翻层导致取样位置漂移。
        以当前序列为坐标参考；序列尺寸不同时按相对比例映射层索引与 ROI 坐标。
        返回 [v0, v1, ...]（按 self.volumes 顺序），无效 ROI 的序列返回 None。
        同时把结果打印到终端，便于确认。
        """
        volumes = list(self.volumes)
        ref = self.volume
        if not volumes or ref is None:
            print("[TIC] 未加载序列，无法提取 ROI 均值", flush=True)
            return []

        ref_idx = self.index(view_id) if ref_index is None else int(ref_index)
        h_ref, w_ref = self._view_plane(ref, view_id, ref_idx).shape
        roi = roi or {}
        shape = roi.get("shape", "rect")

        values = []
        for vol in volumes:
            # 1) 层索引：把参考序列当前层按比例映射到目标序列
            d = vol.data
            if view_id == self.AXIAL:
                n_ref, n_dst = ref.shape_zyx[0], d.shape[0]
            elif view_id == self.SAGITTAL:
                n_ref, n_dst = ref.shape_zyx[2], d.shape[2]
            else:
                n_ref, n_dst = ref.shape_zyx[1], d.shape[1]
            idx = self._scale_index(ref_idx, n_ref, n_dst)
            plane = self._view_plane(vol, view_id, idx)
            h, w = plane.shape
            # 2) ROI 坐标按平面尺寸比例映射
            sy = (h - 1) / (h_ref - 1) if h_ref > 1 and h > 1 else 1.0
            sx = (w - 1) / (w_ref - 1) if w_ref > 1 and w > 1 else 1.0

            if shape == "circle":
                a = int(round(float(roi.get("a", 0)) * sy))
                b = int(round(float(roi.get("b", 0)) * sx))
                # 椭圆半径：行方向 ry、列方向 rx（旧数据只有 r 时按正圆兼容）
                ry = float(roi.get("ry", roi.get("r", 0))) * sy
                rx = float(roi.get("rx", roi.get("r", 0))) * sx
                val = self._circle_mean(plane, a, b, ry, rx)
            else:
                a0 = int(round(min(roi.get("a0", 0), roi.get("a1", 0)) * sy))
                a1 = int(round(max(roi.get("a0", 0), roi.get("a1", 0)) * sy))
                b0 = int(round(min(roi.get("b0", 0), roi.get("b1", 0)) * sx))
                b1 = int(round(max(roi.get("b0", 0), roi.get("b1", 0)) * sx))
                a0, a1 = max(0, a0), min(h - 1, a1)
                b0, b1 = max(0, b0), min(w - 1, b1)
                if a1 < a0 or b1 < b0:
                    val = None
                else:
                    val = float(np.mean(plane[a0:a1 + 1, b0:b1 + 1]))
            values.append(val)

        # 3) 终端打印，供确认
        print(f"[TIC] 视图={view_id} ROI={roi}", flush=True)
        for i, (vol, val) in enumerate(zip(volumes, values)):
            name = vol.name or vol.path or f"series{i}"
            text = "None" if val is None else f"{val:.2f} HU"
            print(f"  P{i} {name}: {text}", flush=True)
        print(f"[TIC] 均值列表 = {values}", flush=True)
        return values

    def clear_all_measurements(self):
        """工具栏“清除”（测量模式）：把所有视图测量整体作为一个可撤销动作。"""
        saved = {view: list(self._measurements.get(view, []))
                 for view in (self.AXIAL, self.SAGITTAL, self.CORONAL)}
        if not any(saved.values()):
            return
        for view in saved:
            self._measurements[view] = []
        self._undo.append({
            "action_type": "clear",
            "kind": "measure",
            "saved": saved,
        })
        self._redo.clear()
        self.measurements_changed.emit()
        self.measurements_edited.emit()
        self.history_changed.emit()

    def reset_measurements(self, view_id: Optional[int] = None):
        """非撤销场景清空测量（切病例/切序列），不入历史栈。"""
        if view_id is None:
            for view in (self.AXIAL, self.SAGITTAL, self.CORONAL):
                self._measurements[view] = []
        else:
            self._measurements[view_id] = []

    def export_measurements(self) -> dict:
        """导出全部测量为可 JSON 序列化的结构（保存到病例文件用）。"""
        out = {}
        for view in (self.AXIAL, self.SAGITTAL, self.CORONAL):
            items = []
            for m in self._measurements.get(view, []):
                try:
                    entry = {
                        "type": str(m.get("type", "line")),
                        "slice": int(m.get("slice", 0)),
                        "pts": [[float(x), float(y)]
                                for x, y in m.get("pts", [])],
                        "value": float(m.get("value", 0.0)),
                    }
                    # 探针记录额外保存物理坐标（mm）与体素索引
                    if m.get("coords") is not None:
                        entry["coords"] = [int(c) for c in m["coords"]]
                    if m.get("mm") is not None:
                        entry["mm"] = [float(v) for v in m["mm"]]
                    items.append(entry)
                except (TypeError, ValueError):
                    continue
            out[str(view)] = items
        return out

    def set_measurements(self, data: dict):
        """载入磁盘测量：只刷新 2D，不标记未保存、不入撤销栈。"""
        for view in (self.AXIAL, self.SAGITTAL, self.CORONAL):
            items = []
            for m in (data or {}).get(str(view), []):
                try:
                    entry = {
                        "type": str(m.get("type", "line")),
                        "slice": int(m.get("slice", 0)),
                        "pts": [(float(p[0]), float(p[1]))
                                for p in m.get("pts", [])],
                        "value": float(m.get("value", 0.0)),
                    }
                    if m.get("coords") is not None:
                        entry["coords"] = tuple(int(c) for c in m["coords"])
                    if m.get("mm") is not None:
                        entry["mm"] = tuple(float(v) for v in m["mm"])
                    items.append(entry)
                except (TypeError, ValueError, IndexError):
                    continue
            self._measurements[view] = items
        self.measurements_changed.emit()

    def has_any_measurements(self) -> bool:
        return any(self._measurements.values())

    # ---------- 撤销 / 重做 ----------
    def _edit_slice(self, edit_mask: np.ndarray, view: int, idx: int):
        """取 edit_mask 在某一视图/层号下的 2D 视图（写入即生效）。"""
        if view == ViewerController.AXIAL:
            return edit_mask[idx]
        if view == ViewerController.SAGITTAL:
            return edit_mask[:, :, idx]
        return edit_mask[:, idx, :]

    def begin_stroke(self, view: int):
        """落笔前记录该切片快照（松开时才入栈）。"""
        v = self.volume
        self._stroke_changed = False
        if v is None:
            self._stroke_snapshot = None
            return
        e = v.ensure_mask()
        self._stroke_snapshot = (
            view, self.index(view),
            self._edit_slice(e, view, self.index(view)).copy(),
        )

    def end_stroke(self):
        """松开鼠标：若确有改动，捕获 before/after 两份切片快照，推一个 brush 动作。"""
        if self._stroke_snapshot is not None and self._stroke_changed:
            view, idx, before = self._stroke_snapshot
            after = None
            v = self.volume
            if v is not None:
                e = v.ensure_mask()
                after = self._edit_slice(e, view, idx).copy()
            self._undo.append({
                "action_type": "brush",
                "view": view,
                "idx": idx,
                "before": before,
                "after": after,
            })
            self._redo.clear()
            self.history_changed.emit()
        self._stroke_snapshot = None
        self._stroke_changed = False

    def undo(self):
        """弹出栈顶动作并反向恢复，再压入 redo 栈。"""
        if not self._undo:
            return
        action = self._undo.pop()
        self._redo.append(action)
        self._revert_action(action)
        self._after_history_step(action)

    def redo(self):
        """从 redo 栈弹出动作并正向重放，再压回 undo 栈。"""
        if not self._redo:
            return
        action = self._redo.pop()
        self._undo.append(action)
        self._apply_action(action)
        self._after_history_step(action)

    def _revert_action(self, action: dict):
        """按动作类型反向恢复数据，并发出对应的重绘信号。"""
        t = action["action_type"]
        if t == "brush":
            v = self.volume
            if v is not None:
                e = v.ensure_mask()
                self._edit_slice(e, action["view"], action["idx"])[...] = action["before"]
            self.mask_reverted.emit()
        elif t == "brush3d":
            # 3D 跨层生长：整次操作（多层）一步撤回
            v = self.volume
            if v is not None:
                e = v.ensure_mask()
                for idx, before, _after in action["items"]:
                    self._edit_slice(e, action["view"], idx)[...] = before
            self.mask_reverted.emit()
        elif t == "measure":
            items = self._measurements.get(action["view"])
            if items is not None:
                try:
                    items.remove(action["item"])
                except ValueError:
                    pass
            self.measurements_changed.emit()
            self.measurements_edited.emit()
        elif t == "unmeasure":
            # 撤销“删除单条”：把记录放回原视图
            self._measurements.setdefault(action["view"], []).append(action["item"])
            self.measurements_changed.emit()
            self.measurements_edited.emit()
        elif t == "roi":
            # 撤销“新增 ROI”：从列表移除
            try:
                self._rois.remove(action["item"])
            except ValueError:
                pass
            self.rois_changed.emit()
        elif t == "unroi":
            # 撤销“删除 ROI”：放回列表
            self._rois.append(action["item"])
            self.rois_changed.emit()
        elif t == "clear":
            if action["kind"] == "mask":
                v = self.volume
                saved = action["saved"]
                if v is not None and saved is not None:
                    e = v.ensure_mask()
                    if e.shape == saved.shape:
                        e[:] = saved
                self.mask_reverted.emit()
            else:   # 清空测量：恢复清除前各视图的完整列表
                saved = action["saved"]
                for view in (self.AXIAL, self.SAGITTAL, self.CORONAL):
                    self._measurements[view] = list(saved.get(view, []))
                self.measurements_changed.emit()
                self.measurements_edited.emit()

    def _apply_action(self, action: dict):
        """按动作类型正向重放数据，并发出对应的重绘信号（与 _revert_action 对称）。"""
        t = action["action_type"]
        if t == "brush":
            v = self.volume
            if v is not None:
                e = v.ensure_mask()
                self._edit_slice(e, action["view"], action["idx"])[...] = action["after"]
            self.mask_reverted.emit()
        elif t == "brush3d":
            v = self.volume
            if v is not None:
                e = v.ensure_mask()
                for idx, _before, after in action["items"]:
                    self._edit_slice(e, action["view"], idx)[...] = after
            self.mask_reverted.emit()
        elif t == "measure":
            self._measurements.setdefault(action["view"], []).append(action["item"])
            self.measurements_changed.emit()
            self.measurements_edited.emit()
        elif t == "unmeasure":
            # 重做“删除单条”：再次移除该记录
            items = self._measurements.get(action["view"])
            if items is not None:
                try:
                    items.remove(action["item"])
                except ValueError:
                    pass
            self.measurements_changed.emit()
            self.measurements_edited.emit()
        elif t == "roi":
            # 重做“新增 ROI”：重新加入
            self._rois.append(action["item"])
            self.rois_changed.emit()
        elif t == "unroi":
            # 重做“删除 ROI”：再次移除
            try:
                self._rois.remove(action["item"])
            except ValueError:
                pass
            self.rois_changed.emit()
        elif t == "clear":
            if action["kind"] == "mask":
                v = self.volume
                if v is not None:
                    e = v.ensure_mask()
                    e[:] = 0
                self.mask_reverted.emit()
            else:   # 清空测量：再次清空各视图列表
                for view in (self.AXIAL, self.SAGITTAL, self.CORONAL):
                    self._measurements[view] = []
                self.measurements_changed.emit()
                self.measurements_edited.emit()

    def _after_history_step(self, action: dict):
        """撤销/重做后统一广播栈状态及 3D Mask 更新。"""
        self.history_changed.emit()
        action_type = action.get("action_type")
        mask_changed = action_type in ("brush", "brush3d") or (
            action_type == "clear" and action.get("kind") == "mask")
        if mask_changed:
            # mask_reverted 只驱动 2D；3D 必须重新读取撤销/重做后的最新数组。
            self.mask_changed.emit()

    def apply_mask_to_3d(self):
        """手动触发 3D 重建（仅供“应用并更新 3D”按钮调用）。"""
        self.busy_changed.emit(True)
        try:
            self.mask_changed.emit()
        finally:
            self.busy_changed.emit(False)

    def begin_3d_update(self):
        """提前点亮"正在更新 3D"提示，给 UI 一个绘制机会。"""
        self.busy_changed.emit(True)

    def clear_mask(self):
        """清除勾画：只把 Edit_Mask 清零，Base_Mask（GT）只读且永久保留。

        清除作为一个可撤销动作入栈（不再清空历史），之后可通过“撤销”恢复。
        清除后 Combined_Mask = Base_Mask | Edit_Mask 立即回落到 GT 原始形状，
        3D 红球与体积也随之恢复到刚载入 GT 时的状态。
        """
        v = self.volume
        if v is None or v.edit_mask is None or not v.edit_mask.any():
            return
        saved = v.edit_mask.copy()
        v.edit_mask[:] = 0
        self._undo.append({
            "action_type": "clear",
            "kind": "mask",
            "saved": saved,
        })
        self._redo.clear()
        self.history_changed.emit()
        self.mask_edited.emit()     # 2D 叠加层局部刷新
        self.mask_changed.emit()    # 3D 按合并结果重建红球 + 重算体积
