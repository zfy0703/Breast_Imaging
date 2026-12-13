"""病例影像异步加载线程。

耗时操作（DICOM 序列读取、SimpleITK 转换、LPS 重排、窗宽窗位计算）
全部放在子线程里执行，主线程只负责接收信号后更新界面，避免切病例时卡死。

分工原则（先出画面，再补细节）：
- ``VolumeLoadThread``：只读影像主数据 + 预计算窗宽窗位，读完立刻返回。
  绝不在这里读历史 Mask——那会让 2D 首帧等一个可能上百 MB 的 nii.gz。
- ``MaskLoadThread``：2D 出图之后再在后台补读历史勾画，读完挂到对应序列。
"""

import os
import time

from PySide6.QtCore import QThread, Signal

from . import io


class VolumeLoadThread(QThread):
    """读取一个病例（NIfTI 文件或 DICOM 目录）并返回 Volume 列表。

    命中 LRU 缓存时传入 ``preloaded``：直接复用内存中的 Volume 对象，
    跳过磁盘读取，只做（缺失的）窗宽窗位预计算。
    """

    loaded = Signal(object)     # dict: volumes / cached / read_s / window_s
    failed = Signal(str)        # 错误信息
    meta_ready = Signal(object)  # 仅头部的患者信息（像素读完前先更新 UI）

    def __init__(self, path: str, image_type: str = "",
                 preloaded=None, parent=None):
        super().__init__(parent)
        self.path = path
        self.image_type = (image_type or "").strip()
        self.preloaded = preloaded

    def run(self):
        try:
            t0 = time.perf_counter()
            cached = self.preloaded is not None
            if cached:
                volumes = list(self.preloaded)
            elif self.image_type == "NIfTI":
                volumes = [io.read_volume(self.path)]
            else:
                # 先只读一个文件头，把患者信息推给 UI（不等像素读完）
                try:
                    meta = io.peek_dicom_meta(self.path)
                    if meta:
                        self.meta_ready.emit(meta)
                except Exception:
                    pass
                volumes = [s.volume for s in io.scan_dicom_series(self.path)]
            if not volumes:
                raise RuntimeError("没有读到任何影像序列")
            read_s = time.perf_counter() - t0

            # 窗宽窗位预计算放在子线程：大体积 percentile 抽样在主线程会明显卡顿
            t1 = time.perf_counter()
            for v in volumes:
                if getattr(v, "_precomputed_window", None) is None:
                    v._precomputed_window = v.default_window()
            window_s = time.perf_counter() - t1

            self.loaded.emit({
                "volumes": volumes,
                "cached": cached,
                "read_s": read_s,
                "window_s": window_s,
            })
        except Exception as e:      # 线程内异常必须自己捕获，否则会静默退出
            self.failed.emit("%s: %s" % (type(e).__name__, e))


class MultiPhaseLoadThread(QThread):
    """多期序列（如乳腺 P0…P5）后台加载：逐个读取 NIfTI，保持传入顺序。

    与 VolumeLoadThread 的区别：一次读多个文件并在同一线程内完成，读完后
    作为 volumes 列表交给主线程（2D/3D 默认显示 P0，全量缓存供 TIC 提取）。
    """

    loaded = Signal(object)      # dict: volumes / read_s / window_s
    failed = Signal(str)         # 错误信息
    progress = Signal(int, int)  # 已完成数 / 总数

    def __init__(self, paths, parent=None):
        super().__init__(parent)
        self.paths = list(paths)

    def run(self):
        try:
            t0 = time.perf_counter()
            volumes = []
            total = len(self.paths)
            for i, path in enumerate(self.paths, 1):
                v = io.read_volume(path)
                if getattr(v, "_precomputed_window", None) is None:
                    v._precomputed_window = v.default_window()
                volumes.append(v)
                self.progress.emit(i, total)
            if not volumes:
                raise RuntimeError("没有读到任何影像序列")
            self.loaded.emit({
                "volumes": volumes,
                "read_s": time.perf_counter() - t0,
                "window_s": 0.0,
            })
        except Exception as e:      # 线程内异常必须自己捕获，否则会静默退出
            self.failed.emit("%s: %s" % (type(e).__name__, e))


class MaskLoadThread(QThread):
    """后台读取病例的历史勾画（nii.gz）与测量（json）。

    2D 首帧不再等待这些附属数据：先让影像出来，读完后再挂载并刷新叠加层。
    """

    loaded = Signal(object)     # dict: {"mask": ndarray|None, "measurements": dict|None}
    failed = Signal(str)

    def __init__(self, patient_id, parent=None):
        super().__init__(parent)
        self.patient_id = patient_id

    def run(self):
        try:
            payload = {"mask": None, "measurements": None}
            mask_path = io.mask_file_for(self.patient_id)
            if mask_path and os.path.isfile(mask_path):
                payload["mask"] = io.read_mask_nifti(mask_path)
            meas_path = io.measurements_file_for(self.patient_id)
            if meas_path and os.path.isfile(meas_path):
                payload["measurements"] = io.load_measurements(meas_path)
            self.loaded.emit(payload)
        except Exception as e:
            self.failed.emit("%s: %s" % (type(e).__name__, e))
