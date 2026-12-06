# -*- coding: utf-8 -*-
"""体数据模型：统一 numpy (z, y, x) + spacing，所有视图/勾画共用。"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


def _meta_float(metadata, keys):
    """从元数据里按候选键取一个有限浮点数（兼容 DICOM 多值 "40\\400"）。"""
    if not metadata:
        return None
    for key in keys:
        raw = metadata.get(key)
        if raw in (None, ""):
            continue
        for token in str(raw).replace("\\", " ").split():
            try:
                val = float(token)
            except ValueError:
                continue
            if np.isfinite(val):
                return val
    return None


def auto_adjust_window(data, metadata=None):
    """智能窗宽窗位初始化，返回 (wl, ww)。

    1) DICOM：优先用原生 WindowCenter/WindowWidth；没有标签则用 CT 预设
       WL 40 / WW 400（腹部软组织窗）。
    2) NIfTI / 其它：剔除 0 值背景后取 2%~98% 分位自适应；
       若数据最大值 > 1000（HU 量级，CT）则回落 CT 预设。

    大体积数据按步长抽样统计，避免 percentile 在加载时卡顿。
    """
    metadata = metadata or {}
    is_dicom = bool(metadata.get("dicom") or metadata.get("modality"))

    if is_dicom:
        wc = _meta_float(metadata, ("window_center", "0028|1050", "WindowCenter"))
        ww = _meta_float(metadata, ("window_width", "0028|1051", "WindowWidth"))
        if wc is not None and ww is not None and ww > 0:
            return float(wc), float(ww)
        return 40.0, 400.0

    arr = np.asarray(data)
    if arr.size == 0:
        return 40.0, 400.0
    step = max(1, arr.size // 2_000_000)
    sample = arr.ravel()[::step]
    if sample.dtype.kind == "f":
        sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        return 40.0, 400.0

    # NIfTI 里的 CT（HU 量级）也走软组织窗
    if float(sample.max()) > 1000.0:
        return 40.0, 400.0

    # MRI / 未知数据：复刻 3D Slicer Auto —— 剔除背景后取 1%/99% 分位
    valid = sample[sample > 0]
    base = valid if valid.size > 0 else sample
    lower = float(np.percentile(base, 1))
    upper = float(np.percentile(base, 99))
    wl = (upper + lower) / 2.0
    ww = upper - lower
    if ww <= 0:
        ww = 1.0
    return wl, ww


@dataclass
class Volume:
    data: np.ndarray                 # (z, y, x)
    spacing: tuple = (1.0, 1.0, 1.0)  # (sx, sy, sz) mm
    name: str = ""
    path: str = ""                   # 源文件路径（保存 mask 时取几何参考用）
    metadata: dict = field(default_factory=dict)  # DICOM/NIfTI 元数据（窗宽窗位等）
    # Base_Mask：初始加载的 GT，只读；Edit_Mask：用户画笔/橡皮修改的层，可写
    base_mask: np.ndarray = field(default=None, repr=False)
    edit_mask: np.ndarray = field(default=None, repr=False)

    @property
    def shape_zyx(self):
        return self.data.shape

    @property
    def mask(self) -> Optional[np.ndarray]:
        """合并 base_mask 和 edit_mask（逻辑或）。"""
        if self.base_mask is None and self.edit_mask is None:
            return None
        if self.base_mask is None:
            return self.edit_mask
        if self.edit_mask is None:
            return self.base_mask
        # 合并：base_mask OR edit_mask（保留 GT 和编辑后的结果）
        return np.maximum(self.base_mask, self.edit_mask)

    def ensure_mask(self):
        """确保 edit_mask 存在（用于画笔/橡皮写入）。"""
        if self.edit_mask is None or self.edit_mask.shape != self.data.shape:
            self.edit_mask = np.zeros(self.data.shape, dtype=np.uint8)
        return self.edit_mask

    # 默认窗宽窗位：走智能初始化（DICOM 标签 → CT 预设 → MRI 自适应）
    def default_window(self):
        wl, ww = auto_adjust_window(self.data, self.metadata)
        print("[智能窗宽窗位] %s -> WL=%.1f WW=%.1f"
              % (self.name or self.path or "volume", wl, ww), flush=True)
        return float(ww), float(wl)  # (width, level)
