# -*- coding: utf-8 -*-
"""3D 面板：pyvistaqt + QtInteractor 原生嵌入 Qt。

直接在主进程里尝试构造 QtInteractor。如果硬件 OpenGL 有问题（核显误分配/
驱动拦截），VTK_DEBUG=1 会在终端打印具体的 OpenGL 报错。
"""
import os
import time
import traceback

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (QButtonGroup, QHBoxLayout, QLabel,
                               QPushButton, QVBoxLayout, QWidget)

from .controller import ViewerController
from .slice_view import OVERLAY_TEXT_RGB


def _to_grid(arr: np.ndarray, spacing):
    import pyvista as pv
    grid = pv.ImageData()
    grid.dimensions = (arr.shape[2], arr.shape[1], arr.shape[0])
    grid.spacing = (spacing[0], spacing[1], spacing[2])
    # VTK 点序要求 x 变化最快；arr 是 (z, y, x)，必须用 C 序展平。
    # 用 F 序（z 最快）会把体数据揉成周期性“砖块”伪影。
    grid.point_data["values"] = np.ascontiguousarray(arr).ravel(order="C")
    return grid


def _is_binary_fast(arr: np.ndarray) -> bool:
    """快速判断是否二值体数据。

    大体积主数据（CT/MRI）不可能是二值，而 ``np.unique`` 对 9600 万点要数秒，
    因此超大数组直接判否，只对小数组（通常是 Mask）做唯一值统计。
    """
    if arr.dtype == np.bool_:
        return True
    if arr.size > 4_000_000:
        return False
    uniq = np.unique(arr)
    return uniq.size <= 2 and 0 in uniq


def _downsample_3d(arr: np.ndarray, max_dim: int = 256):
    """按轴独立降采样，返回 (降采样数据, (fx, fy, fz))。

    只压缩超过 max_dim 的轴：本数据 120×896×896 会变成 120×224×224，
    保留层厚方向的全部分辨率，3D 细节比统一 4 倍降采样好得多。
    二值数据块内取最大值（保留连通性）；灰度数据用步长切片。
    """
    nz, ny, nx = arr.shape
    fz = max(1, int(np.ceil(nz / max_dim)))
    fy = max(1, int(np.ceil(ny / max_dim)))
    fx = max(1, int(np.ceil(nx / max_dim)))
    factors = (fx, fy, fz)          # 与 spacing 的 (x, y, z) 顺序对齐
    if fx == fy == fz == 1:
        return arr, factors

    is_binary = _is_binary_fast(arr)

    if is_binary:
        nz2, ny2, nx2 = nz // fz, ny // fy, nx // fx
        if nz2 == 0 or ny2 == 0 or nx2 == 0:
            return arr[::fz, ::fy, ::fx], factors
        crop = arr[:nz2 * fz, :ny2 * fy, :nx2 * fx]
        crop = crop.reshape(nz2, fz, ny2, fy, nx2, fx)
        return crop.max(axis=(1, 3, 5)).astype(arr.dtype), factors
    return arr[::fz, ::fy, ::fx], factors


class _GridPrepThread(QThread):
    """后台把 Numpy 体数据转成 PyVista ImageData（含降采样）。

    这一步是 3D 首帧的最大开销之一（展平 + 点数据写入），放主线程会明显卡顿；
    QtInteractor / add_volume 仍必须在主线程执行，所以只把「计算」搬到这里。
    """

    ready = Signal(object)      # dict: token / grid / data_ds / factors / is_binary / max_dim
    failed = Signal(str)

    def __init__(self, data, spacing, max_dim, token, parent=None):
        super().__init__(parent)
        self._data = data
        self._spacing = spacing
        self._max_dim = max_dim
        self.token = token

    def run(self):
        try:
            data_ds, factors = _downsample_3d(self._data, self._max_dim)
            spacing_ds = tuple(s * f for s, f in zip(self._spacing, factors))
            grid = _to_grid(data_ds, spacing_ds)
            self.ready.emit({
                "token": self.token,
                "grid": grid,
                "data_ds": data_ds,
                "factors": factors,
                "is_binary": _is_binary_fast(data_ds),
                "max_dim": self._max_dim,
            })
        except Exception as e:
            self.failed.emit("%s: %s" % (type(e).__name__, e))


class VolumeRenderWidget(QWidget):
    render_ready = Signal()          # 3D 重建完成（用于撤掉加载遮罩）
    MAX_DIM = 256                    # 高精度体渲染最大边长
    FIRST_MAX_DIM = 128              # 首帧强降采样：先出粗糙轮廓

    def __init__(self, ctrl: ViewerController, parent=None):
        super().__init__(parent)
        self.ctrl = ctrl
        self._built = False
        self._downsample_factors = (1, 1, 1)   # 各轴 (fx, fy, fz)
        self.plotter = None      # 3D 渲染器懒初始化；未就绪时为 None
        self._main_actors = []     # 皮肤 / 病灶 / 体绘制 actor
        self._mask_actors = []     # 勾画 mask 叠加 actor
        self._volume_actor = None  # 体绘制 actor（更新传递函数用）
        self._clim = None          # 体绘制灰度映射区间
        self._mip_range = None     # MIP 映射区间（高分位归一，防过曝）
        self._background_cutoff = None  # 空气/无效背景阈值，始终完全透明

        # 3D 数据准备（numpy → ImageData）在后台线程完成，主线程只负责 add_*
        self._prep_thread = None
        self._prep_token = 0       # 切换病例时自增，用于丢弃过期结果
        self._pending_grid_key = None
        self._grid_key = None
        self._grid_payload = None
        self._first_pass = True    # 首次用低精度，2 秒后静默升级
        self._t_rebuild = None     # 3D 初始化计时起点

        # 供全局 QSS 用 ID 选择器锁定纯黑背景（不受主题 #2b2b2b 影响）
        self.setObjectName("VolumeView")
        self.setAttribute(Qt.WA_StyledBackground, True)

        # 先放一个降级占位，防止任何初始化失败导致窗口打不开
        self._fallback_label = QLabel("3D 初始化中…")
        self._fallback_label.setAlignment(Qt.AlignCenter)
        self._fallback_label.setStyleSheet(
            "background:#000000; color:#999; border:1px solid #333;"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self._fallback_label)

        # 窗宽窗位拖动时防抖：等停手 220ms 再重建等值面，避免连续重建卡界面
        self._rebuild_timer = QTimer(self)
        self._rebuild_timer.setSingleShot(True)
        self._rebuild_timer.setInterval(220)
        self._rebuild_timer.timeout.connect(self._on_window_debounce)
        # 记录上次真正重建时的参数签名，用于跳过重复重建
        self._last_rebuild_sig = None

        # 切换序列：先立刻清空旧场景（释放 GPU 资源），3D 重建延后 100ms，
        # 让 2D 三视图先把画面铺出来——体渲染初始化很重，不能挡住第一眼看到的切面。
        self._defer_timer = QTimer(self)
        self._defer_timer.setSingleShot(True)
        self._defer_timer.setInterval(100)
        self._defer_timer.timeout.connect(self._safe_rebuild)

        # 首帧低精度渲染完成后，等用户停止操作 2 秒，再静默替换成高精度模型
        self._upgrade_timer = QTimer(self)
        self._upgrade_timer.setSingleShot(True)
        self._upgrade_timer.setInterval(2000)
        self._upgrade_timer.timeout.connect(self._upgrade_quality)

        # 绑定信号（即使渲染管线挂了，切换序列等操作也不崩）
        ctrl.volume_changed.connect(self._on_volume_changed)
        ctrl.window_changed.connect(self._rebuild_timer.start)
        ctrl.mask_changed.connect(self._safe_update_mask_only)
        ctrl.lesion_changed.connect(self._on_skin_opacity_changed)
        ctrl.render_mode_changed.connect(self._on_render_mode_changed)

        # ---- 四角信息 ----
        # 不再使用 Qt 的 QLabel 叠加层：QtInteractor 是原生窗口，半透明 QLabel
        # 压在它上面会被重复绘制一份（左上/左下文字出现 4px 重影）。
        # 改为用 vtkTextActor 在 3D 渲染管线里绘制，保证只画一次，且字号固定。
        self._corner_actors = []

        # ---- Volume / MIP 切换：放在右下角，不遮挡中央模型 ----
        self.mode_switch = QWidget(self)
        self.mode_switch.setObjectName("ModeSwitch")
        self.mode_switch.setAttribute(Qt.WA_StyledBackground, True)
        sw_lay = QHBoxLayout(self.mode_switch)
        sw_lay.setContentsMargins(1, 1, 1, 1)
        sw_lay.setSpacing(0)
        self._btn_volume = QPushButton("Volume")
        self._btn_mip = QPushButton("MIP")
        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        for btn in (self._btn_volume, self._btn_mip):
            btn.setCheckable(True)
            btn.setFlat(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setFocusPolicy(Qt.NoFocus)
            btn.setFixedHeight(22)
            sw_lay.addWidget(btn)
            self._mode_group.addButton(btn)
        self.mode_switch.setStyleSheet(
            "QWidget#ModeSwitch { background:rgba(8,8,8,200);"
            " border:1px solid rgba(255,255,255,50); border-radius:5px; }"
            "QPushButton { background:transparent; color:#AAAAAA; border:none;"
            " padding:2px 10px; font-family:'Microsoft YaHei'; font-size:9px; }"
            "QPushButton:checked { color:#E8E8E8;"
            " background:rgba(255,255,255,34); border-radius:4px; }"
            "QPushButton:hover { color:#CCCCCC; }")
        self._btn_volume.clicked.connect(
            lambda: self._on_mode_button("volume"))
        self._btn_mip.clicked.connect(
            lambda: self._on_mode_button("mip"))
        self.mode_switch.adjustSize()
        self._btn_volume.setToolTip("体渲染（适合观察软组织、病灶与解剖结构）")
        self._btn_mip.setToolTip("最大密度投影（适合观察骨骼、血管与高密度物质）")

        # CT 载入时的 MIP 提示条（水印质感，3 秒自动消失）
        self._hint_label = QLabel(self)
        self._hint_label.setObjectName("ModeHint")
        self._hint_label.setAttribute(Qt.WA_StyledBackground, True)
        self._hint_label.setStyleSheet(
            "QLabel#ModeHint { background:rgba(0,0,0,180); color:#CCCCCC;"
            " border:none; border-radius:4px; padding:2px 7px;"
            " font-family:'Microsoft YaHei'; font-size:9px; }")
        self._hint_label.hide()
        self._hint_timer = QTimer(self)
        self._hint_timer.setSingleShot(True)
        self._hint_timer.setInterval(3000)      # 3 秒后自动隐藏
        self._hint_timer.timeout.connect(self._hint_label.hide)
        self._hint_shown = set()                # 已提示过的序列，避免重复弹出

        # 直接在主进程里构造 QtInteractor。
        # VTK_DEBUG=1 会在终端打印具体的 OpenGL 驱动报错，方便定位。
        # Python 层异常 try/except 兜住；C++ 层访问违规会杀进程但能看到日志。
        self._try_init_plotter()
        self.mode_switch.show()
        self.mode_switch.raise_()
        self._update_corner_texts()
        self._update_mode_label()

    # ---------- 悬浮控件 ----------
    # 中文字体（VTK 默认 Arial 没有汉字，必须指定字体文件）
    _FONT_FILES = (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyh.ttf")
    # 与 SliceView 的 overlay 完全对齐：边距 6px、字号 9px（窄视图 8px）
    _OVERLAY_MARGIN = 6
    _OVERLAY_FONT = 9
    _OVERLAY_FONT_SMALL = 8

    def _render_scale(self) -> float:
        """渲染窗口像素 / Qt 逻辑像素（≈ devicePixelRatio）。"""
        try:
            width = int(self.plotter.render_window.GetSize()[0])
            logical = max(1, self.width())
            if width > 0:
                return min(3.0, max(1.0, width / float(logical)))
        except Exception:
            pass
        return 1.0

    def _overlay_font_px(self) -> int:
        """与 2D overlay 使用完全相同的像素字号（9px / 窄视图 8px）。

        VTK 渲染窗口与 Qt 控件处于同一设备分辨率，vtkTextProperty 的
        FontSize 即为像素字号，因此这里不再乘任何 DPR / 缩放系数，
        四宫格与全屏下字号都跟 2D 视图一致。
        """
        return (self._OVERLAY_FONT if self.width() >= 420
                else self._OVERLAY_FONT_SMALL)

    @staticmethod
    def _apply_cjk_font(text_prop) -> None:
        """给 VTK 文字指定微软雅黑字体文件，保证中文正常显示。"""
        try:
            import vtk
            for font_file in VolumeRenderWidget._FONT_FILES:
                if os.path.isfile(font_file):
                    text_prop.SetFontFamily(vtk.VTK_FONT_FILE)
                    text_prop.SetFontFile(font_file)
                    break
        except Exception:
            pass

    def _make_corner_actor(self, text: str, right: bool, top: bool):
        """创建一块四角文字（固定像素字号，不随窗口缩放）。"""
        import vtk
        actor = vtk.vtkTextActor()
        actor.SetTextScaleModeToNone()
        tp = actor.GetTextProperty()
        tp.SetFontSize(self._overlay_font_px())
        tp.SetLineSpacing(1.35)            # 行距对齐 2D QFontMetrics 的紧凑排版
        tp.SetColor(*(c / 255.0 for c in OVERLAY_TEXT_RGB))   # 与 2D 同一 #AAAAAA
        if right:
            tp.SetJustificationToRight()
        else:
            tp.SetJustificationToLeft()
        if top:
            tp.SetVerticalJustificationToTop()
        else:
            tp.SetVerticalJustificationToBottom()
        self._apply_cjk_font(tp)
        actor.SetInput(text)
        return actor

    def _place_corner_actor(self, actor, right: bool, top: bool) -> None:
        """把文字贴到对应角落（VTK 坐标单位是渲染窗口的物理像素）。

        2D 视图的文字起点是「边距 6 + 底板内边距 3」，这里同样加上 3，
        保证四宫格里 3D 与 2D 的文字边缘对齐。
        """
        margin = int(round((self._OVERLAY_MARGIN + 3) * self._render_scale()))
        w, h = self.plotter.render_window.GetSize()
        actor.GetTextProperty().SetFontSize(self._overlay_font_px())
        actor.SetPosition((w - margin) if right else margin,
                          (h - margin) if top else margin)

    def _apply_corner_texts(self, texts: dict) -> None:
        """在渲染窗口内绘制四角信息：左上 / 右上 / 左下，多行用 "\\n" 分隔。"""
        if self.plotter is None:
            return
        try:
            renderer = self.plotter.renderer
            for actor, _, _ in self._corner_actors:
                try:
                    renderer.RemoveActor2D(actor)
                except Exception:
                    pass
            self._corner_actors = []
            for text, right, top in (
                (texts.get("tl", ""), False, True),
                (texts.get("tr", ""), True, True),
                (texts.get("bl", ""), False, False),
            ):
                if not text:
                    continue
                actor = self._make_corner_actor(text, right, top)
                self._place_corner_actor(actor, right, top)
                renderer.AddActor2D(actor)
                self._corner_actors.append((actor, right, top))
        except Exception:
            pass

    def _layout_corner_texts(self) -> None:
        """窗口尺寸变化后重新贴角，并按新的 DPR 修正字号。"""
        if self.plotter is None or not self._corner_actors:
            return
        try:
            for actor, right, top in self._corner_actors:
                self._place_corner_actor(actor, right, top)
            self.plotter.render()
        except Exception:
            pass

    def _layout_overlays(self):
        """把 Volume / MIP 切换按钮摆到右下角，并提到最上层。"""
        m = 6
        w, h = self.width(), self.height()
        sw = getattr(self, "mode_switch", None)
        if sw is not None:
            sw.adjustSize()
            sw.move(max(0, w - m - sw.width()),
                    max(0, h - m - sw.height()))
            sw.raise_()
        hint = getattr(self, "_hint_label", None)
        if hint is not None and sw is not None and hint.isVisible():
            hint.adjustSize()
            hint.move(max(0, w - m - hint.width()),
                      max(0, sw.y() - 12 - hint.height()))   # 与按钮留出空隙
            hint.raise_()

    def _update_corner_texts(self):
        """按当前数据填充四角信息：与 2D 视图完全一致的字段与顺序。"""
        from .slice_view import _overlay_data
        tl_lines, tr_lines, bl_parts = [], [], []
        v = self.ctrl.volume
        if v is not None:
            d = _overlay_data(v)
            if d.get("is_dicom"):
                if d.get("patient_id"):
                    tl_lines.append(d["patient_id"])
                if d.get("study_date"):
                    tl_lines.append(d["study_date"])
                sex_age = ",".join(
                    x for x in (d.get("sex"), d.get("age")) if x)
                if sex_age:
                    tl_lines.append(sex_age)
                if d.get("manufacturer"):
                    tr_lines.append(d["manufacturer"])
                for key in ("kvp", "mas", "thickness"):
                    if d.get(key):
                        bl_parts.append(d[key])
            else:
                # 非 DICOM 不再重复显示 Shape / Spacing：2D 视图角落已有，
                # 3D 只保留模态，避免四角信息重复。
                pass
            if d.get("modality"):
                tr_lines.append(d["modality"])
        self._apply_corner_texts({
            "tl": "\n".join(tl_lines),     # 左上：患者信息
            "tr": "\n".join(tr_lines),     # 右上：厂家 + 模态
            "bl": "  ".join(bl_parts),     # 左下：扫描参数 / spacing
        })

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._layout_overlays()
        # 渲染窗口尺寸在 Qt 布局完成后才更新，延后一帧再重新贴角
        QTimer.singleShot(0, self._layout_corner_texts)

    def _try_init_plotter(self):
        """构造 pyvistaqt QtInteractor。失败时打印完整 traceback 到终端和日志。"""
        from pyvistaqt import QtInteractor

        try:
            self.plotter = QtInteractor(self)
            self.plotter.set_background("#000000")
            # 抗锯齿：消除 MIP/等值面边缘的锯齿噪点（FXAA 开销小，体绘制也适用）
            try:
                self.plotter.enable_anti_aliasing("fxaa")
            except Exception:
                pass

            # 替换占位 label 为 interactor
            self._fallback_label.setParent(None)
            self._fallback_label.deleteLater()
            self.layout().addWidget(self.plotter.interactor)

            # 不用 pv.Sphere() 做启动自检：其内部 rotate_y 会在部分 VTK
            # 运行库上触发 0xc06d007f 并直接杀死进程。空场景 + 坐标轴
            # 已足够验证 QtInteractor，真实病例随后会重建体数据与 Mask。
            self.plotter.clear()
            self._reset_lights()
            self.plotter.add_text(
                "3D ready - loads volume on open",
                position="lower_left", color="#e8e8e8", font_size=9,
            )
            self.plotter.add_axes()
            self._update_mode_label()
            # 左键点中任意模型（尤其是红色肿瘤）→ 打印世界坐标
            try:
                self.plotter.enable_mesh_picking(
                    callback=self._on_pick,
                    left_clicking=True, show=False, show_message=False,
                )
            except Exception:
                pass
            # 半透明外壳要看到内部病灶，需要深度剥离才能正确排序透明面片
            try:
                self.plotter.enable_depth_peeling(
                    number_of_peels=8, occlusion_ratio=0.0)
            except Exception:
                pass
            self.plotter.reset_camera()
            self.plotter.render()
        except Exception as e:
            tb = traceback.format_exc()
            print("===== 3D QtInteractor 构造失败 =====", flush=True)
            print(tb, flush=True)
            print("===== 3D 错误详情 END =====", flush=True)
            self._fallback_label.setText(
                f"3D 渲染不可用\n\n"
                f"{type(e).__name__}: {e}\n\n"
                f"详见终端 VTK 日志"
            )
            self.plotter = None

    def _on_pick(self, picked_mesh=None):
        """3D 拾取回调：打印点击位置的世界坐标（mm）。"""
        if picked_mesh is None:
            return
        pt = getattr(self.plotter, "picked_point", None)
        if pt is None:
            return
        try:
            x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
        except Exception:
            return
        print(f"[3D 拾取] 世界坐标 (mm): x={x:.2f}, y={y:.2f}, z={z:.2f}",
              flush=True)

    # ---------- 安全包装 ----------
    def _on_volume_changed(self):
        """载入/切换序列：先清场景释放旧病例资源，再显示加载占位并延迟重建。"""
        self.clear_case()
        self._apply_modality_defaults()     # 按模态智能推荐 Volume / MIP
        self._rebuild_timer.stop()          # 让 3D 统一走下面的 100ms 延迟重建
        self.begin_loading()
        self._defer_timer.start()

    # ---------- 模态智能推荐 ----------

    def _modality(self) -> str:
        v = self.ctrl.volume
        if v is None or not v.metadata:
            return ""
        # DICOM 用真实标签；NIfTI 用 io 里的启发式推断结果
        mod = (v.metadata.get("modality")
               or v.metadata.get("modality_inferred") or "")
        return str(mod).strip().upper()

    def _apply_modality_defaults(self):
        """按模态重置 3D 渲染模式，并按病例恢复用户此前的选择。

        规则（跨病例绝不串味）：
        - MRI：强制 Volume（软组织不适用 MIP），无论上一例选过什么；
        - CT：优先用“该病例”上次选的模式（默认 Volume），首次弹骨骼提示；
        - 未知模态：按病例记忆，默认 Volume。
        """
        mod = self._modality()
        v = self.ctrl.volume

        if mod.startswith("MR"):
            # 硬重置，且不读写记忆，确保 MRI 永远不会是 MIP
            self.ctrl.set_volume_render_mode("volume", remember=False)
            self.ctrl.set_skin_opacity(0.28)   # 软组织：更通透的体绘制
            self._clear_mip_hint()
            self._update_mode_label()
            return

        target = self.ctrl.patient_3d_mode()   # 按病例 ID 查，无记录默认 volume
        self.ctrl.set_volume_render_mode(target, remember=False)

        if mod in ("CT", "CTA", "CTP", "CECT"):
            self.ctrl.set_skin_opacity(0.35)
            # 已经是 MIP 就没必要再提示；每条序列只提示一次
            key = id(v)
            if target == "volume" and key not in self._hint_shown:
                self._hint_shown.add(key)
                self._hint_mip()
        else:
            self._clear_mip_hint()
        self._update_mode_label()

    def _on_mode_button(self, mode: str):
        """用户点击 Volume/MIP：写入该病例记忆；MRI 拒绝 MIP 并给轻提示。"""
        ok = self.ctrl.set_volume_render_mode(mode)
        self._clear_mip_hint()
        if not ok and mode == "mip":
            self._hint_label.setText("MRI 软组织建议使用 Volume 模式")
            self._hint_label.show()
            self._layout_overlays()
            self._hint_timer.start()

    def _hint_mip(self):
        """CT 首次进入 3D 时的轻提示：深色水印条，3 秒后自动淡出。"""
        self._hint_label.setText("CT：点击 MIP 可查看骨骼")
        self._hint_label.show()
        self._layout_overlays()
        self._hint_timer.start()

    def _clear_mip_hint(self):
        self._hint_timer.stop()
        self._hint_label.hide()

    def begin_loading(self):
        """3D 重建等待期间：清空旧场景并保持纯黑底（提示交给 Qt 遮罩）。"""
        if self.plotter is None:
            return
        try:
            self.plotter.clear()
            self.plotter.set_background("#000000")
            self.plotter.render()
        except Exception:
            pass

    def clear_case(self):
        """立即释放上一个病例的 3D 场景、Actor 与 OpenGL 资源。

        旧场景不清理会导致显存/上下文累积，越切越卡（wglMakeCurrent failed）。
        同时作废还在后台跑的数据准备结果，避免旧病例的 grid 晚到后误渲染。
        """
        self._last_rebuild_sig = None
        self._built = False
        self._main_actors = []
        self._mask_actors = []
        self._corner_actors = []
        self._volume_actor = None
        self._clim = None
        self._mip_range = None
        self._background_cutoff = None
        self._prep_token += 1
        self._pending_grid_key = None
        self._grid_key = None
        self._grid_payload = None
        self._first_pass = True
        self._upgrade_timer.stop()
        if self.plotter is not None:
            try:
                self.plotter.clear()
                self.plotter.render()
            except Exception:
                pass

    def _volume_sig(self):
        """3D 重建真正依赖的参数（序列、窗宽窗位、渲染模式）。"""
        v = self.ctrl.volume
        try:
            wl, ww = round(float(self.ctrl.wl), 4), round(float(self.ctrl.ww), 4)
        except Exception:
            wl = ww = None
        return (id(v), wl, ww, getattr(self.ctrl, "render_mode", None))

    def _on_window_debounce(self):
        """窗宽窗位停手后的防抖重建。

        载入序列时 volume_changed 已经同步重建过一次，紧接着 window_changed
        又会把 220ms 防抖定时器拉起——如果不比对签名，就会在用户刚开始勾画
        的第一笔前后做一次几秒级的重复 3D 重建，表现为“第一笔卡顿”。
        """
        if self._volume_sig() == self._last_rebuild_sig:
            return
        self._safe_rebuild()

    def _safe_rebuild(self):
        try:
            self.rebuild()
        except Exception as e:
            if self._fallback_label is None or not self._fallback_label.parent():
                self._show_error(f"3D 重建失败: {e}")

    def _safe_update_mask_only(self):
        """mask_changed 信号入口，与跨层后的显式调用共用同一重建路径。"""
        self.update_mask_mesh()

    def clear_mask_mesh(self, render=False):
        """只移除 Mask 病灶 actor，保留体数据、皮肤、坐标轴和相机。"""
        if self.plotter is not None:
            for actor in self._mask_actors:
                try:
                    self.plotter.remove_actor(actor, render=False)
                except Exception:
                    pass
        self._mask_actors = []
        if render and self.plotter is not None:
            self.plotter.render()

    def update_mask_mesh(self, combined_mask=None):
        """先清旧 actor，再按最新 Mask 重建；空 Mask 直接渲染空场景。"""
        mask = combined_mask
        if mask is None and self.ctrl.volume is not None:
            mask = self.ctrl.volume.mask
        voxels = 0 if mask is None else int(np.count_nonzero(mask))
        self.clear_mask_mesh(render=False)
        if not self._built or self.plotter is None:
            print(f"[3D Mask] 延迟网格更新 built={self._built} "
                  f"plotter={self.plotter is not None}", flush=True)
            if self.plotter is not None:
                self.plotter.render()       # 旧 actor 即使未 built 也不能残留
                self._defer_timer.start()
            return
        if voxels == 0 or not self.ctrl.show_mask:
            self.ctrl.set_tumor_volume(0.0)
            self.plotter.render()
            print("[3D Mask] 空 Mask：旧 actor 已清除 actors=0 voxels=0",
                  flush=True)
            return
        try:
            self._update_mask_only(mask)
            print(f"[3D Mask] 网格重建完成 actors={len(self._mask_actors)} "
                  f"voxels={voxels}", flush=True)
        except Exception:
            traceback.print_exc()

    def _on_skin_opacity_changed(self):
        """皮肤透明度滑块变动：只重算体绘制传递函数，不动肿瘤网格。"""
        if self.plotter is None or not self._built:
            self._rebuild_timer.start()
            return
        if self._volume_actor is not None and self._clim is not None:
            try:
                self._apply_volume_render_mode()
                self.plotter.render()
            except Exception:
                pass

    def _on_render_mode_changed(self):
        """Volume/MIP 原地切换：保留相机、体数据和病灶网格，不重建场景。"""
        if self.plotter is None:
            return
        if self._built and self._volume_actor is not None:
            self._apply_volume_render_mode()
        self._update_mode_label()
        self.plotter.render()

    def _update_mode_label(self):
        """同步 Volume / MIP 分段按钮的选中状态。"""
        mip = self.ctrl.volume_render_mode == "mip"
        btn_v = getattr(self, "_btn_volume", None)
        btn_m = getattr(self, "_btn_mip", None)
        if btn_v is not None and btn_m is not None:
            for btn, on in ((btn_v, not mip), (btn_m, mip)):
                btn.blockSignals(True)
                btn.setChecked(on)
                btn.blockSignals(False)
        self._layout_overlays()

    def _apply_volume_render_mode(self):
        """把当前 Volume/MIP 模式及对应传递函数应用到已有体绘制 actor。"""
        if self._volume_actor is None or self._clim is None:
            return
        mip = self.ctrl.volume_render_mode == "mip"
        mapper = self._volume_actor.GetMapper()
        if mip:
            mapper.SetBlendModeToMaximumIntensity()
        else:
            mapper.SetBlendModeToComposite()
        ctf, otf = self._build_transfer(*self._clim)
        if mip:
            # MIP 用体数据的高分位数区间，而不是 2D 窗宽窗位：
            # WW375 窗口会把骨骼以上全部截断成满白，整个投影糊成一块白板
            rng = self._mip_range or self._clim
            ctf, otf = self._build_mip_transfer(*rng)
        prop = self._volume_actor.GetProperty()
        prop.SetColor(ctf)
        prop.SetScalarOpacity(otf)
        # MIP 也保留梯度着色：骨骼才有明暗起伏，不像一张平的白纸
        prop.SetShade(1)
        if mip:
            prop.SetAmbient(0.75)
            prop.SetDiffuse(0.25)
            prop.SetSpecular(0.05)
            prop.SetSpecularPower(24)
        else:
            prop.SetAmbient(0.2)
            prop.SetDiffuse(0.8)
            prop.SetSpecular(0.3)

    def _show_error(self, msg: str):
        self._fallback_label.setText(msg)

    def _reset_lights(self):
        """plotter.clear() 会连灯光一起删掉（renderer.clear() → remove_all_lights），
        之后场景只剩 ambient，看起来就是全黑。每次清空场景后必须补灯。"""
        import pyvista as pv
        try:
            self.plotter.remove_all_lights()
        except Exception:
            pass
        # 首选 pyvista 默认的 5 灯 LightKit，亮度与立体感最接近 Slicer
        try:
            self.plotter.enable_lightkit()
            return
        except Exception:
            pass
        try:
            # 降级：头灯 + 侧上方补光
            head = pv.Light(light_type="cameralight", intensity=1.0)
            head.position = (0.0, 0.0, 1.0)
            self.plotter.add_light(head)
            fill = pv.Light(light_type="scenelight", intensity=0.55)
            fill.position = (1.0, 1.0, 1.0)
            fill.focal_point = (0.0, 0.0, 0.0)
            self.plotter.add_light(fill)
        except Exception:
            pass

    # ---------- 正常渲染 ----------
    def rebuild(self):
        """两段式重建：后台准备 ImageData → 主线程构建场景。

        首帧用低精度（FIRST_MAX_DIM）尽快出轮廓，随后 2 秒静默升级到高精度。
        """
        if self.plotter is None:
            return
        v = self.ctrl.volume
        self._t_rebuild = time.perf_counter()
        if v is None:
            self._render_empty_scene()
            return
        max_dim = self.FIRST_MAX_DIM if self._first_pass else self.MAX_DIM
        key = (id(v), max_dim)
        if self._grid_key == key and self._grid_payload is not None:
            self._build_scene(self._grid_payload)
            return
        self._start_grid_prep(v, max_dim, key)

    def _render_empty_scene(self):
        """无数据占位场景。"""
        import pyvista as pv
        self.plotter.clear()
        try:
            self.plotter.set_background("#000000")
        except Exception:
            pass
        self._reset_lights()
        self._built = False
        self._main_actors = []
        self._mask_actors = []
        self._volume_actor = None
        self._downsample_factors = (1, 1, 1)
        self._update_corner_texts()
        self.plotter.add_mesh(
            pv.Sphere(radius=1.0), color="#5b9dff",
            smooth_shading=True, opacity=0.85,
        )
        self.plotter.add_text(
            "3D ready - loads volume on open",
            position="lower_left", color="#e8e8e8", font_size=9,
        )
        self.plotter.add_axes()
        self._update_mode_label()
        self.plotter.reset_camera()
        self.plotter.render()
        self.render_ready.emit()

    def _start_grid_prep(self, v, max_dim, key):
        """启动后台线程把 numpy 转成 ImageData；已在跑则排队等它结束。"""
        if self._prep_thread is not None and self._prep_thread.isRunning():
            self._pending_grid_key = key
            return
        self._prep_token += 1
        t = _GridPrepThread(v.data, tuple(v.spacing), max_dim,
                            self._prep_token)
        t.ready.connect(lambda payload: self._on_grid_ready(payload, key))
        t.failed.connect(self._on_grid_failed)
        t.finished.connect(self._on_grid_thread_finished)
        t.finished.connect(t.deleteLater)   # 线程结束后自行释放，避免对象堆积
        self._prep_thread = t
        t.start()

    def _on_grid_ready(self, payload, key):
        if payload["token"] != self._prep_token:
            return                       # 切换病例后迟到的旧结果，直接丢弃
        v = self.ctrl.volume
        if v is None or key[0] != id(v):
            return
        self._grid_payload = payload
        self._grid_key = key
        self._build_scene(payload)

    def _on_grid_failed(self, msg):
        print("[3D] 体数据准备失败：%s" % msg, flush=True)
        self.render_ready.emit()

    def _on_grid_thread_finished(self):
        self._prep_thread = None
        key = self._pending_grid_key
        self._pending_grid_key = None
        if key is None or self.plotter is None:
            return
        v = self.ctrl.volume
        if v is None or key[0] != id(v):
            return
        self._start_grid_prep(v, key[1], key)

    def _build_scene(self, payload):
        """在主线程构建 3D 场景（add_volume / 等值面），grid 已由后台备好。"""
        v = self.ctrl.volume
        if self.plotter is None or v is None:
            return
        # 已构建过（窗口调整 / 高精度静默升级）时保留用户当前视角，
        # 避免 2 秒后升级把医生刚转好的角度重置回等轴侧。
        prev_cam = None
        if self._built:
            try:
                cam = self.plotter.camera
                prev_cam = (cam.GetPosition(), cam.GetFocalPoint(),
                            cam.GetViewUp())
            except Exception:
                prev_cam = None
        self.plotter.clear()
        try:
            self.plotter.set_background("#000000")
        except Exception:
            pass
        self._reset_lights()
        self._downsample_factors = payload["factors"]
        self._built = False
        self._main_actors = []
        self._mask_actors = []
        self._volume_actor = None
        self._clim = None
        self._mip_range = None
        self._background_cutoff = None
        self._update_corner_texts()
        try:
            self._render_main(payload["grid"], payload["data_ds"],
                              payload["is_binary"])
            if prev_cam is not None:
                cam = self.plotter.camera
                cam.SetPosition(*prev_cam[0])
                cam.SetFocalPoint(*prev_cam[1])
                cam.SetViewUp(*prev_cam[2])
                self.plotter.reset_camera_clipping_range()
            else:
                self._set_anatomy_camera()
            self.plotter.add_axes()
            self._built = True
        except Exception as e:
            self.plotter.add_text(
                f"3D render fail\n{type(e).__name__}: {e}",
                color="white", font_size=10, position="upper_right",
            )
        self._update_mode_label()
        self._last_rebuild_sig = self._volume_sig()
        self.plotter.render()
        if self._t_rebuild is not None:
            level = "低精度" if payload["max_dim"] == self.FIRST_MAX_DIM else "高精度"
            print("[加载] 3D渲染初始化耗时：%.2fs（%s max_dim=%d）"
                  % (time.perf_counter() - self._t_rebuild, level,
                     payload["max_dim"]), flush=True)
        self.render_ready.emit()
        # 先出轮廓再补细节：肿瘤网格延后叠加，避免首帧被 Marching Cubes 拖慢
        QTimer.singleShot(120, self._safe_update_mask_only)
        if self._first_pass:
            self._first_pass = False
            self._upgrade_timer.start()

    def _upgrade_quality(self):
        """首帧低精度之后，静默换成高精度体渲染（后台重新准备 grid）。"""
        if self.plotter is None:
            return
        v = self.ctrl.volume
        if v is None:
            return
        key = (id(v), self.MAX_DIM)
        if self._grid_key == key and self._grid_payload is not None:
            return
        self._t_rebuild = time.perf_counter()
        self._start_grid_prep(v, self.MAX_DIM, key)

    def _set_anatomy_camera(self):
        """标准等轴侧视角：先按包围盒居中，再套 iso 方向并贴合视口。"""
        try:
            cam = self.plotter.camera
            cam.parallel_projection = False
            self.plotter.reset_camera()                # 以数据包围盒居中
            self.plotter.view_isometric(render=False)  # 标准 3/4 等轴侧方向
            self.plotter.reset_camera()                # 保持方向，重新贴合包围盒
            self.plotter.reset_camera_clipping_range()
        except Exception:
            try:
                self.plotter.reset_camera()
            except Exception:
                pass

    def _render_main(self, grid, data_ds, is_binary=None):
        """二值 → 0.5 等值面；灰度 → 半透明肉色体绘制（肿瘤由 Mask 网格叠加）。"""
        if is_binary is None:
            is_binary = _is_binary_fast(data_ds)
        if is_binary:
            self._add_surface(grid, level=0.5, color="#5b9dff")
            return
        self._add_volume(grid)

    def _build_transfer(self, cmin: float, cmax: float):
        """纯皮肤传递函数：黑 → 暗棕 → 肌肉 → 肉色，整段低透明度。

        透明度整体由 ``ctrl.skin_opacity`` 缩放，供右侧滑块调节“皮肤外壳透明感”；
        勾选“透视病灶”时改用 ``effective_skin_opacity``（≈3%）让外壳几乎透明。
        返回 (vtkColorTransferFunction, vtkPiecewiseFunction)。
        """
        from pyvista import _vtk

        span = max(cmax - cmin, 1e-6)
        # 以默认 0.35 为基准，滑块越大皮肤越不透明
        k = float(np.clip(self.ctrl.effective_skin_opacity, 0.01, 1.0)) / 0.35
        cutoff = self._background_cutoff

        def val(a: float) -> float:
            return cmin + span * a

        ctf = _vtk.vtkColorTransferFunction()
        # 组织段：黑 → 暗棕 → 肌肉 → 脂肪/皮肤（肉色）
        for a, (r, g, b) in (
            (0.00, (0.00, 0.00, 0.00)),
            (0.10, (0.15, 0.07, 0.05)),
            (0.30, (0.50, 0.26, 0.18)),
            (0.55, (0.78, 0.48, 0.36)),
            (0.78, (0.93, 0.74, 0.60)),
            (1.00, (0.98, 0.86, 0.76)),
        ):
            x = val(a)
            if cutoff is not None and x <= cutoff:
                r = g = b = 0.0
            ctf.AddRGBPoint(x, r, g, b)

        otf = _vtk.vtkPiecewiseFunction()
        for a, o in ((0.00, 0.0), (0.10, 0.0), (0.30, 0.03),
                     (0.55, 0.09), (0.78, 0.18), (1.00, 0.22)):
            x = val(a)
            if cutoff is not None and x <= cutoff:
                o = 0.0
            otf.AddPoint(x, float(min(o * k, 0.98)))
        if cutoff is not None and cmin < cutoff < cmax:
            ctf.AddRGBPoint(cutoff, 0.0, 0.0, 0.0)
            otf.AddPoint(cutoff, 0.0)
        return ctf, otf

    def _build_mip_transfer(self, cmin: float, cmax: float):
        """MIP 灰度映射：软组织压暗、高密度结构亮而不饱和（灰度 ≤0.92，不透明度 ≤0.85）。"""
        from pyvista import _vtk

        span = max(cmax - cmin, 1e-6)
        cutoff = self._background_cutoff

        def val(a: float) -> float:
            return cmin + span * a

        ctf = _vtk.vtkColorTransferFunction()
        for a, gray in ((0.00, 0.00), (0.10, 0.10),
                        (0.35, 0.45), (0.65, 0.78), (1.00, 0.92)):
            x = val(a)
            if cutoff is not None and x <= cutoff:
                gray = 0.0
            ctf.AddRGBPoint(x, gray, gray, gray)

        otf = _vtk.vtkPiecewiseFunction()
        # 低值近透明，最高只到 0.85：保留灰度过渡，避免高密度区过曝成纯白
        for a, opacity in ((0.00, 0.0), (0.10, 0.10), (0.35, 0.35),
                           (0.65, 0.68), (1.00, 0.85)):
            x = val(a)
            if cutoff is not None and x <= cutoff:
                opacity = 0.0
            otf.AddPoint(x, opacity)
        if cutoff is not None and cmin < cutoff < cmax:
            ctf.AddRGBPoint(cutoff, 0.0, 0.0, 0.0)
            otf.AddPoint(cutoff, 0.0)
        return ctf, otf

    @staticmethod
    def _smooth_mesh(surf, n_iter: int = 60):
        """拉普拉斯平滑消除阶梯感；超大网格先减面，兼顾速度与圆润度。"""
        if surf.n_points > 400_000:
            try:
                surf = surf.decimate(0.5)
            except Exception:
                pass
        it = n_iter if surf.n_points <= 150_000 else max(20, n_iter // 2)
        return surf.smooth(n_iter=it, relaxation_factor=0.25)

    def _add_surface(self, grid, level: float = 0.5, color: str = "#5b9dff"):
        """Marching Cubes 提取等值面并平滑后渲染。"""
        surf = grid.contour([level])
        if surf.n_points == 0:
            return
        surf = self._smooth_mesh(surf, n_iter=50)
        actor = self.plotter.add_mesh(
            surf, color=color,
            smooth_shading=True, lighting=True, opacity=0.85,
        )
        self._main_actors.append(actor)

    def _add_volume(self, grid):
        """Slicer 风格体绘制：肤色传递函数 + 低不透明度，皮肤半透明可见内部。"""
        values = grid["values"]
        dmin, dmax = float(values.min()), float(values.max())
        self._background_cutoff = -950.0 if dmin < -100.0 else 10.0
        wl, ww = self.ctrl.wl, self.ctrl.ww
        lo, hi = wl - ww / 2, wl + ww / 2
        cmin, cmax = max(dmin, lo), min(dmax, hi)
        if cmax <= cmin:            # 窗宽窗位与数据范围不重叠
            cmin, cmax = dmin, dmax

        # 不透明度按物理距离归一，不同 spacing 下浓淡一致
        try:
            unit = float(np.mean(grid.spacing))
        except Exception:
            unit = 1.0

        kwargs = dict(
            scalars="values", clim=(cmin, cmax),
            blending=("maximum" if self.ctrl.volume_render_mode == "mip"
                      else "composite"),
            opacity_unit_distance=unit,
            # 更强的光影层次：环境光偏低、漫反射为主、少量高光
            shade=True, ambient=0.2, diffuse=0.8, specular=0.3,
        )
        try:
            # 医学视图不需要体绘制标量条，避免挡住模型
            actor = self.plotter.add_volume(
                grid, show_scalar_bar=False, **kwargs)
        except TypeError:
            actor = self.plotter.add_volume(grid, **kwargs)
            try:
                self.plotter.remove_scalar_bar()
            except Exception:
                pass

        # 用当前模式对应的自定义传递函数覆盖默认映射
        self._clim = (cmin, cmax)
        # MIP 独立标定：取有效体素（>10，排除空气）的 98.5 分位作为上限。
        # 直接按 2D 窗宽窗位映射会把高密度区整体削顶，投影一片惨白。
        step = max(1, values.size // 200_000)
        sample = values[::step]
        nz = sample[sample > 10]
        hi = float(np.percentile(nz, 98.5)) if nz.size else dmax
        self._mip_range = (dmin, hi if hi > dmin else dmax)
        self._volume_actor = actor
        try:
            self._apply_volume_render_mode()
        except Exception:
            pass

        self._main_actors.append(actor)

    def _update_mask_only(self, combined_mask=None):
        """Mask/GT 叠加：二值标签 → 实心红色肿瘤网格，并统计真实体积。"""
        if not self._built or self.plotter is None:
            return
        for a in self._mask_actors:
            try:
                self.plotter.remove_actor(a, render=False)
            except Exception:
                pass
        self._mask_actors = []

        v = self.ctrl.volume
        if v is None:
            self.ctrl.set_tumor_volume(0.0)
            self.plotter.render()
            return
        mask = v.mask if combined_mask is None else combined_mask
        if not (mask is not None and self.ctrl.show_mask and mask.any()):
            self.ctrl.set_tumor_volume(0.0)
            self.plotter.render()
            return

        try:
            surf = self._mask_surface(mask, v.spacing)
            if surf is not None and surf.n_points > 0:
                # 体积用未平滑的等值面计算，避免平滑收缩导致偏小
                volume_mm3 = self._mesh_volume(surf, mask, v.spacing)
                self.ctrl.set_tumor_volume(volume_mm3 / 1000.0)   # mm³ → cm³
                # 只做很轻的平滑：保留 MRI 分割的分叶/毛刺，避免变成完美球体
                sm = surf.smooth(n_iter=6, relaxation_factor=0.1)
                # Mask 实体统一醒目亮红，配合自发光穿透半透明外壳。
                actor = self.plotter.add_mesh(
                    sm, color="#FF0000", opacity=1.0,
                    smooth_shading=True, lighting=True,
                    pbr=True, metallic=0.0, roughness=0.35,
                    specular=1.0, specular_power=60,
                    ambient=0.55, diffuse=0.90,
                )
                self._make_lesion_glow(actor)
                self._mask_actors.append(actor)
            else:
                self.ctrl.set_tumor_volume(0.0)
        except Exception:
            traceback.print_exc()
            self.ctrl.set_tumor_volume(0.0)
        self.plotter.render()

    @staticmethod
    def _make_lesion_glow(actor):
        """亮红实体 + 红色自发光，避免被半透明皮肤外壳遮住。"""
        try:
            prop = actor.GetProperty()
            prop.SetInterpolationToPBR()
            prop.SetColor(1.0, 0.0, 0.0)              # 醒目亮红 #FF0000
            prop.SetEmissiveFactor(0.90, 0.04, 0.04)  # 增强红色自发光
            prop.SetAmbient(0.70)
            prop.SetAmbientColor(1.0, 0.12, 0.12)
            prop.SetDiffuse(0.90)
            prop.SetSpecular(1.0)
            prop.SetSpecularPower(60)
            prop.SetMetallic(0.0)
            prop.SetRoughness(0.35)
        except Exception:
            pass

    @staticmethod
    def _mask_surface(mask: np.ndarray, spacing):
        """在 mask 包围盒内以全分辨率提取 0.5 等值面。

        直接在原分辨率裁剪后做 Marching Cubes，避免整体降采样导致肿瘤
        “变小 / 边缘被吃掉”；只有非常大的标签（如整个乳腺）才降采样。
        """
        import pyvista as pv
        nz, ny, nx = mask.shape
        nzm = mask.astype(bool)
        zs, ys, xs = np.nonzero(nzm)
        if zs.size == 0:
            return None

        pad = 2
        z0, z1 = max(0, int(zs.min()) - pad), min(nz, int(zs.max()) + pad + 1)
        y0, y1 = max(0, int(ys.min()) - pad), min(ny, int(ys.max()) + pad + 1)
        x0, x1 = max(0, int(xs.min()) - pad), min(nx, int(xs.max()) + pad + 1)
        crop = nzm[z0:z1, y0:y1, x0:x1].astype(np.float32)

        sp = list(spacing)
        if crop.size > 40_000_000:      # 超大标签才降采样（全分辨率太慢）
            crop, f = _downsample_3d(crop, 256)
            crop = crop.astype(np.float32)
            sp = [sp[0] * f[0], sp[1] * f[1], sp[2] * f[2]]

        grid = pv.ImageData()
        grid.dimensions = (crop.shape[2], crop.shape[1], crop.shape[0])
        grid.spacing = tuple(sp)
        grid.origin = (x0 * spacing[0], y0 * spacing[1], z0 * spacing[2])
        grid.point_data["values"] = np.ascontiguousarray(crop).ravel(order="C")
        return grid.contour([0.5])

    @staticmethod
    def _mesh_volume(surf, mask: np.ndarray, spacing) -> float:
        """优先用 mesh.volume（mm³）；表面不闭合时退回体素计数。"""
        try:
            vol = float(surf.volume)
            if np.isfinite(vol) and vol > 0:
                return vol
        except Exception:
            pass
        vox = float(np.count_nonzero(mask))
        return vox * spacing[0] * spacing[1] * spacing[2]
