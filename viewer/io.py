# -*- coding: utf-8 -*-
"""SimpleITK 读取封装：NIfTI / NRRD / DICOM。

关键坑：SimpleITK 在 Windows 上无法打开含非 ASCII 字符的路径
（中文路径会直接抛 RuntimeError）。解决方案——对每个输入路径
用临时 ASCII 目录做一次性拷贝，用完由 ``finally`` 清理。
"""
from __future__ import annotations

import os
import re
import json
import shutil
import string
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk

from .models import Volume

# 病例 Mask 统一存放目录：<项目根>/masks/{Patient_ID}_mask.nii.gz
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MASKS_DIR = os.path.join(PROJECT_ROOT, "masks")


def mask_file_for(patient_id) -> str:
    """按病例 ID 生成 Mask 的标准路径；无 ID 时返回空串。"""
    if patient_id is None or not str(patient_id).strip():
        return ""
    safe = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]", "_", str(patient_id).strip())
    return os.path.join(MASKS_DIR, f"{safe}_mask.nii.gz")


def read_mask_nifti(path: str) -> np.ndarray:
    """读取 Mask 为 (z, y, x) uint8 数组（二值化）。"""
    with path_context(path) as safe:
        img = sitk.ReadImage(safe)
    return (sitk.GetArrayFromImage(img) > 0).astype(np.uint8)


def measurements_file_for(patient_id) -> str:
    """按病例 ID 生成测量数据的标准路径（与 Mask 同目录）；无 ID 返回空串。"""
    if patient_id is None or not str(patient_id).strip():
        return ""
    safe = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]", "_", str(patient_id).strip())
    return os.path.join(MASKS_DIR, f"{safe}_measurements.json")


def save_measurements(path: str, data: dict):
    """原子写入测量 JSON（先写临时文件再替换，避免中途损坏）。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def load_measurements(path: str) -> dict:
    """读取测量 JSON；文件不存在或格式异常时返回空 dict。"""
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as e:
        print("[测量] 读取失败 %s: %s" % (path, e), flush=True)
        return {}


def _has_non_ascii(path: str) -> bool:
    return not all(c in string.printable for c in path)


@contextmanager
def path_context(src: str):
    """把单个文件拷贝到临时 ASCII 路径，with 内可用，退出即清理。"""
    if not _has_non_ascii(src):
        yield src
        return
    tmpdir = tempfile.mkdtemp(prefix="medview_")
    try:
        suffix = ".nii.gz" if src.endswith(".nii.gz") else os.path.splitext(src)[1]
        safe = os.path.join(tmpdir, "vol" + suffix)
        shutil.copyfile(src, safe)
        yield safe
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


@contextmanager
def folder_context(src_dir: str):
    """把整个目录拷贝到临时 ASCII 目录，退出即清理。"""
    if not _has_non_ascii(src_dir):
        yield src_dir
        return
    tmpdir = tempfile.mkdtemp(prefix="medview_dcm_")
    safe = os.path.join(tmpdir, "series")
    shutil.copytree(src_dir, safe)
    try:
        yield safe
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _ascii_safe_copy(path: str) -> str:
    """同步拷贝（兼容旧调用）。调用方自己负责清。"""
    if not _has_non_ascii(path):
        return path
    tmpdir = tempfile.mkdtemp(prefix="medview_")
    if os.path.isdir(path):
        safe = os.path.join(tmpdir, "series")
        shutil.copytree(path, safe)
    else:
        suffix = ".nii.gz" if path.endswith(".nii.gz") else os.path.splitext(path)[1]
        safe = os.path.join(tmpdir, "vol" + suffix)
        shutil.copyfile(path, safe)
    return safe


def _sitk_to_volume(img, name: str, src_path: str) -> Volume:
    arr = sitk.GetArrayFromImage(img)  # (z, y, x)
    try:
        meta = {k: img.GetMetaData(k) for k in img.GetMetaDataKeys()}
    except Exception:
        meta = {}
    # 加载时打印真实数据范围，便于核对窗宽窗位是否合理
    try:
        step = max(1, arr.size // 1_000_000)
        sample = arr.ravel()[::step]
        print("[数据范围] %s | shape=%s dtype=%s | min=%s max=%s p99=%.1f | spacing=%s"
              % (name or src_path, arr.shape, arr.dtype, sample.min(), sample.max(),
                 float(np.percentile(sample, 99)),
                 tuple(round(float(s), 3) for s in img.GetSpacing())), flush=True)
    except Exception:
        pass
    return Volume(
        data=np.ascontiguousarray(arr),
        spacing=tuple(float(s) for s in img.GetSpacing()),
        name=name,
        path=src_path,
        metadata=meta,
    )


def _infer_modality(path: str, meta: dict, data) -> str:
    """NIfTI 模态启发式推断：文本线索优先，其次按灰度分布近似 HU 特征。

    返回 "CT" / "MR"，无法判断时返回 ""。
    """
    text = (path or "").lower()
    for key in ("descrip", "aux_file", "intent_name"):
        val = str(meta.get(key, "") or "").lower()
        if val:
            text += " " + val
    if any(k in text for k in ("computed", "ct_", "_ct", "-ct", "ct.", "kvp")):
        return "CT"
    if any(k in text for k in ("t1", "t2", "flair", "dwi", "dce", "mri", "mr_",
                               "磁共振")):
        return "MR"

    try:
        sample = data[::4, ::2, ::2]
        if sample.size == 0:
            return ""
        sample = sample.astype(np.float32, copy=False)
        hi = float(sample.max())
        body = sample[sample > 0]
        if body.size == 0:
            return ""
        lo_nonzero = float(body.min())
        p50 = float(np.percentile(body, 50))
        p99 = float(np.percentile(body, 99))
        # 归一化到 0~1 的浮点数据基本不是 CT
        if hi <= 5.0:
            return "MR"
        # CT：空气/脂肪负值（HU≈-1000），或软组织集中在低值、上端温和
        if float(sample.min()) <= -300.0 or lo_nonzero <= -300.0:
            return "CT"
        if p50 <= 120.0 and p99 <= 400.0 and hi <= 3000.0:
            return "CT"
        return "MR"
    except Exception:
        return ""


def read_volume(path: str, name: str = "") -> Volume:
    with path_context(path) as safe:
        img = sitk.ReadImage(safe)
        # NIfTI / NRRD 与 DICOM 一样必须先统一到 LPS 标准方位：
        # 否则数组轴序/极性可能与约定 (z, y, x) 不一致，spacing 也就对不上轴，
        # 表现为 MPR 比例失真（矢状位被拉长变窄）和十字准星跨视图错位。
        try:
            meta = {k: img.GetMetaData(k) for k in img.GetMetaDataKeys()}
        except Exception:
            meta = {}
        try:
            before = (tuple(int(n) for n in img.GetSize()),
                      tuple(round(float(s), 3) for s in img.GetSpacing()))
            img = sitk.DICOMOrient(img, "LPS")
            after = (tuple(int(n) for n in img.GetSize()),
                     tuple(round(float(s), 3) for s in img.GetSpacing()))
            if before != after:
                print("[NIfTI] 已重排为 LPS: size/spacing %s -> %s"
                      % (before, after), flush=True)
        except Exception:
            pass
    vol = _sitk_to_volume(img, name=name or os.path.basename(path),
                          src_path=path)
    if meta:
        merged = dict(meta)
        merged.update(vol.metadata)
        vol.metadata = merged
    # NIfTI 没有 DICOM 模态标签，按文件名/描述与灰度分布做启发式推断
    if not vol.metadata.get("modality"):
        inferred = _infer_modality(path, vol.metadata, vol.data)
        if inferred:
            vol.metadata["modality_inferred"] = inferred
    return vol


@dataclass
class DicomSeriesInfo:
    uid: str
    description: str
    modality: str
    num_slices: int
    volume: Volume


# 只读取这些标签就能完成排序、几何重建与患者信息展示：
# 不碰 PixelData，头部扫描非常快（每文件 ~1ms）。
_DICOM_HEADER_TAGS = (
    "SeriesInstanceUID", "SOPInstanceUID", "ImagePositionPatient",
    "ImageOrientationPatient", "PixelSpacing", "Rows", "Columns",
    "SliceThickness", "SpacingBetweenSlices", "RescaleSlope",
    "RescaleIntercept", "PhotometricInterpretation", "BitsAllocated",
    "PixelRepresentation", "NumberOfFrames", "Modality",
    "SeriesDescription", "PatientID", "PatientName", "PatientSex",
    "PatientAge", "StudyDate", "Manufacturer", "KVP", "XRayTubeCurrent",
    "ExposureTime", "WindowCenter", "WindowWidth", "InstanceNumber",
)

# pydicom 关键字 → SimpleITK 风格的 "GGGG|EEEE" 键，保持与既有 overlay 代码兼容
_PYDICOM_META_TAGS = {
    "PatientID": "0010|0020",
    "PatientName": "0010|0010",
    "PatientSex": "0010|0040",
    "PatientAge": "0010|1010",
    "StudyDate": "0008|0020",
    "Modality": "0008|0060",
    "Manufacturer": "0008|0070",
    "KVP": "0018|0060",
    "XRayTubeCurrent": "0018|1151",
    "ExposureTime": "0018|1150",
    "SliceThickness": "0018|0050",
    "SeriesDescription": "0008|1030",
    "WindowCenter": "0028|1050",
    "WindowWidth": "0028|1051",
}


def _pydicom_metadata(ds) -> dict:
    """把 pydicom Dataset 转成 SimpleITK 风格 metadata（多值用反斜杠连接）。"""
    meta = {}
    for kw, tag in _PYDICOM_META_TAGS.items():
        val = getattr(ds, kw, None)
        if val is None or str(val) == "":
            continue
        try:
            if hasattr(val, "__iter__") and not isinstance(val, (str, bytes)):
                meta[tag] = "\\".join(str(x) for x in val)
            else:
                meta[tag] = str(val)
        except Exception:
            meta[tag] = str(val)
    return meta


def _read_dicom_header(path: str, pydicom):
    """读取单个文件的头部（不含像素）。非 DICOM 或解析失败返回 None。"""
    try:
        ds = pydicom.dcmread(
            path, stop_before_pixels=True, specific_tags=_DICOM_HEADER_TAGS,
            force=True)
    except Exception:
        return None
    if not getattr(ds, "SeriesInstanceUID", None):
        return None
    return ds


def peek_dicom_meta(folder: str) -> dict:
    """只读第一个 DICOM 文件头，供加载过程中先显示患者信息。"""
    try:
        import pydicom
    except Exception:
        return {}
    try:
        with os.scandir(folder) as it:
            for entry in it:
                if not entry.is_file():
                    continue
                ds = _read_dicom_header(entry.path, pydicom)
                if ds is None:
                    continue
                if not getattr(ds, "ImagePositionPatient", None):
                    continue
                return _pydicom_metadata(ds)
    except Exception:
        pass
    return {}


def _scan_dicom_series_pydicom(folder: str):
    """pydicom 快速解析：头扫描排序 → 预分配 numpy → 逐片填像素。

    相比 SimpleITK.ImageSeriesReader 的优势：
    1. 头部与像素分两阶段，头部只读标签（不碰 PixelData）；
    2. 排序用 ImagePositionPatient 在法向量上的投影，O(n log n)；
    3. 预分配整个体数组后逐片写入，避免底层库生成大量临时对象；
    4. 不经过 folder_context 的整目录拷贝，中文路径也能直接读。
    任何异常/不支持的编码（多帧、MONOCHROME1、尺寸不一致等）都返回 None，
    由上层回退到 SimpleITK 保证正确性。
    """
    try:
        import pydicom
    except Exception:
        return None

    t0 = time.perf_counter()
    paths = []
    try:
        with os.scandir(folder) as it:
            for entry in it:
                if entry.is_file() and not entry.name.startswith("."):
                    paths.append(entry.path)
    except Exception:
        return None
    if not paths:
        return None

    groups: dict[str, list] = {}
    for path in paths:
        ds = _read_dicom_header(path, pydicom)
        if ds is None:
            continue                        # README / DICOMDIR 之类，跳过
        try:
            if int(getattr(ds, "NumberOfFrames", 1) or 1) > 1:
                return None                 # 多帧序列交给 SimpleITK
            if not (getattr(ds, "ImagePositionPatient", None)
                    and getattr(ds, "ImageOrientationPatient", None)
                    and getattr(ds, "PixelSpacing", None)):
                return None                 # 几何不完整，交给 SimpleITK
        except Exception:
            return None
        groups.setdefault(str(ds.SeriesInstanceUID), []).append((path, ds))

    if not groups:
        return None
    t1 = time.perf_counter()
    print("[DICOM] 头部扫描 %d 个文件 / %d 个序列，耗时 %.2fs"
          % (len(paths), len(groups), t1 - t0), flush=True)

    out = []
    try:
        for uid, entries in groups.items():
            out.append(_build_series_from_headers(uid, entries, folder, pydicom))
    except Exception as e:
        print("[DICOM] 快速像素填充失败，回退 SimpleITK：%s" % e, flush=True)
        return None
    return out


def _build_series_from_headers(uid, entries, folder, pydicom):
    """把同一 Series 的头部列表排序后读成 Volume。"""
    first_ds = entries[0][1]
    rows = int(first_ds.Rows)
    cols = int(first_ds.Columns)
    ps = [float(v) for v in first_ds.PixelSpacing]
    iop = [float(v) for v in first_ds.ImageOrientationPatient]
    if len(ps) < 2 or len(iop) != 6:
        raise RuntimeError("几何标签不完整")

    row_cos = np.asarray(iop[:3], dtype=np.float64)
    col_cos = np.asarray(iop[3:6], dtype=np.float64)
    normal = np.cross(row_cos, col_cos)
    n_len = float(np.linalg.norm(normal))
    if n_len < 1e-6:
        raise RuntimeError("方向余弦退化")
    normal /= n_len

    records = []
    for path, ds in entries:
        ipp = [float(v) for v in ds.ImagePositionPatient]
        if int(ds.Rows) != rows or int(ds.Columns) != cols:
            raise RuntimeError("切片尺寸不一致")
        records.append((ipp, path))
    records.sort(key=lambda r: float(np.dot(r[0], normal)))

    proj = [float(np.dot(r[0], normal)) for r in records]
    dz = 0.0
    if len(proj) >= 2:
        dz = float(np.median(np.abs(np.diff(proj))))
    if dz < 1e-6:
        dz = float(getattr(first_ds, "SpacingBetweenSlices", 0)
                   or getattr(first_ds, "SliceThickness", 0) or 1.0)

    photo = str(getattr(first_ds, "PhotometricInterpretation", "")).upper()
    if photo.startswith("MONOCHROME1"):
        raise RuntimeError("MONOCHROME1 需要取反，交给 SimpleITK")

    def fnum(val, default=0.0):
        try:
            return float(val)
        except (TypeError, ValueError):
            return default

    slope = fnum(getattr(first_ds, "RescaleSlope", 1.0), 1.0)
    inter = fnum(getattr(first_ds, "RescaleIntercept", 0.0), 0.0)
    bits = int(getattr(first_ds, "BitsAllocated", 16))
    signed = int(getattr(first_ds, "PixelRepresentation", 0))
    if slope != 1.0 or inter != 0.0:
        dtype = np.float32
    elif bits == 8:
        dtype = np.int8 if signed else np.uint8
    elif bits == 32:
        dtype = np.int32 if signed else np.uint32
    else:
        dtype = np.int16 if signed else np.uint16

    volume_data = np.empty((len(records), rows, cols), dtype=dtype)
    for i, (_, path) in enumerate(records):
        ds = pydicom.dcmread(path)
        arr = ds.pixel_array
        if arr.shape != (rows, cols):
            raise RuntimeError("pixel_array 形状与 Rows/Columns 不一致")
        if dtype is np.float32:
            s = fnum(getattr(ds, "RescaleSlope", 1.0), 1.0)
            b = fnum(getattr(ds, "RescaleIntercept", 0.0), 0.0)
            volume_data[i] = arr.astype(np.float32) * s + b
        else:
            volume_data[i] = arr

    # 用 SimpleITK 做一次 DICOMOrient(LPS)，保证与原有读取路径的轴序/翻转完全一致
    img = sitk.GetImageFromArray(volume_data)
    img.SetSpacing((ps[1], ps[0], dz))
    img.SetOrigin(tuple(float(v) for v in records[0][0]))
    direction = np.column_stack([row_cos, col_cos, normal]).ravel(order="C")
    img.SetDirection(tuple(float(v) for v in direction))
    try:
        img = sitk.DICOMOrient(img, "LPS")
    except Exception:
        pass

    desc = str(getattr(first_ds, "SeriesDescription", "") or "")
    modality = str(getattr(first_ds, "Modality", "") or "")
    volume = _sitk_to_volume(
        img, name=desc or f"Series {uid[:8]}", src_path=folder)
    meta = _pydicom_metadata(first_ds)
    volume.metadata.update(meta)
    volume.metadata["dicom"] = True
    volume.metadata["modality"] = modality
    for tag, key in (("0028|1050", "window_center"),
                     ("0028|1051", "window_width")):
        if meta.get(tag):
            volume.metadata[key] = meta[tag]

    print("[DICOM元数据] %s: PatientID=%s, Modality=%s, Series=%s"
          % (desc or "Series " + uid[:8],
             meta.get("0010|0020", ""), modality, len(records)), flush=True)
    return DicomSeriesInfo(
        uid=uid, description=desc, modality=modality,
        num_slices=len(records), volume=volume,
    )


def scan_dicom_series(folder: str) -> list[DicomSeriesInfo]:
    """扫描一个 DICOM 目录，按 SeriesInstanceUID 分组并全部读进内存。

    优先走 pydicom 快速路径（中文路径直接读，无整目录拷贝），
    失败时回退到 SimpleITK.ImageSeriesReader 保证兼容性。
    """
    t0 = time.perf_counter()
    fast = _scan_dicom_series_pydicom(folder)
    if fast:
        print("[DICOM] 解析完成，总耗时 %.2fs（pydicom 快速路径）"
              % (time.perf_counter() - t0), flush=True)
        return fast
    return _scan_dicom_series_sitk(folder)


def _scan_dicom_series_sitk(folder: str) -> list[DicomSeriesInfo]:
    """扫描一个 DICOM 目录，按 SeriesInstanceUID 分组并全部读进内存。"""
    with folder_context(folder) as safe:
        series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(safe)
        if not series_ids:
            raise RuntimeError(f"目录里没有 DICOM 序列: {folder}")

        out: list[DicomSeriesInfo] = []
        reader = sitk.ImageSeriesReader()
        for uid in series_ids:
            files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(safe, uid)
            reader.SetFileNames(files)
            img = reader.Execute()

            # --- 在 DICOMOrient 之前，先从第一个 DICOM 文件抽出所有元数据 ---
            # sitk.DICOMOrient 会重建 Image，丢掉所有非几何标签，必须先存起来。
            first_file_meta: dict[str, str] = {}
            desc, modality = "", ""
            try:
                ds = sitk.ReadImage(files[0])
                for k in ds.GetMetaDataKeys():
                    try:
                        first_file_meta[k] = ds.GetMetaData(k)
                    except Exception:
                        pass
                desc = ds.GetMetaData("0008|1030") or ""
                modality = ds.GetMetaData("0008|0060") or ""
            except Exception:
                ds = None

            # 统一到标准 LPS 方位（只做轴置换/翻转，不插值）：
            # 不同机器的俯卧/仰卧、FeetFirst 等采集方向会导致切面朝向错乱
            try:
                img = sitk.DICOMOrient(img, "LPS")
            except Exception:
                pass

            # --- 把第一个文件的所有元数据拷回 orient 后的 Image ---
            # reader.Execute() 出来的 img 本身可能也带了一批标签（序列级），
            # 全部拷到 Volume.metadata；先拷 orient 后 Image 剩余的标签，
            # 再用 first_file_meta（实例级）覆盖/补齐，保证 PatientID 等不丢。
            volume = _sitk_to_volume(
                img,
                name=desc or f"Series {uid[:8]}",
                src_path=folder,
            )
            volume.metadata.update(first_file_meta)

            # DICOM 原生窗宽窗位（技师拍片时调好的），供智能初始化优先使用
            volume.metadata["dicom"] = True
            if ds is not None:
                volume.metadata["modality"] = modality
                for tag, key in (("0028|1050", "window_center"),
                                 ("0028|1051", "window_width")):
                    raw = first_file_meta.get(tag, "")
                    if raw:
                        volume.metadata[key] = raw

            # 调试：加载时打印关键 DICOM 标签，便于排查 overlay 空的问题
            _DICOM_DISPLAY_TAGS = [
                ("PatientID",        "0010|0020"),
                ("PatientSex",       "0010|0040"),
                ("PatientAge",       "0010|1010"),
                ("StudyDate",        "0008|0020"),
                ("Modality",         "0008|0060"),
                ("Manufacturer",     "0008|0070"),
                ("KVP",              "0018|0060"),
                ("TubeCurrent(mA)",  "0018|1151"),
                ("ExposureTime(ms)", "0018|1150"),
                ("SliceThickness",   "0018|0050"),
            ]
            picked = {name: volume.metadata.get(sitk_key, "")
                      for name, sitk_key in _DICOM_DISPLAY_TAGS}
            print(f"[DICOM元数据] {desc or 'Series ' + uid[:8]}: {picked}",
                  flush=True)

            out.append(DicomSeriesInfo(
                uid=uid, description=desc, modality=modality,
                num_slices=len(files), volume=volume,
            ))
    return out


def load(path: str, name: str = "") -> Volume:
    if os.path.isdir(path):
        series = scan_dicom_series(path)
        if not series:
            raise RuntimeError(f"目录中没有序列: {path}")
        return series[0].volume
    return read_volume(path, name)


def save_mask_nifti(mask: np.ndarray, volume: Volume, out_path: str):
    img = sitk.GetImageFromArray(mask.astype(np.uint8))
    img.SetSpacing(tuple(float(s) for s in volume.spacing))
    if volume.path and os.path.isfile(volume.path):
        try:
            with path_context(volume.path) as safe:
                ref = sitk.ReadImage(safe)
            img.SetOrigin(ref.GetOrigin())
            img.SetDirection(ref.GetDirection())
        except Exception:
            pass
    if not _has_non_ascii(out_path):
        sitk.WriteImage(img, out_path)
    else:
        tmp = os.path.join(tempfile.mkdtemp(prefix="medview_out_"), "mask.nii.gz")
        sitk.WriteImage(img, tmp)
        shutil.copyfile(tmp, out_path)
