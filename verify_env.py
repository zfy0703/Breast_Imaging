# -*- coding: utf-8 -*-
"""
环境终极验证脚本。
必须在 med_desktop 新环境里跑：
  conda activate med_desktop
  python f:\MedicalApp\verify_env.py
三层检查：import → Qt 启动 → VTK/PyVista 渲染，外加真实 NIfTI 读取。
"""
import sys
import os
import traceback

PASS = "\033[92mOK  \033[0m" if sys.platform != "win32" else "OK  "
FAIL = "\033[91mFAIL\033[0m" if sys.platform != "win32" else "FAIL"

def check(label, fn):
    try:
        fn()
        print(f"  [{PASS}] {label}")
        return True
    except Exception as e:
        print(f"  [{FAIL}] {label}  →  {type(e).__name__}: {e}")
        traceback.print_exc(limit=2)
        return False

all_ok = True

# ========== 第一层：import ==========
print("\n===== 1. 包导入 =====")

def test_numpy():
    import numpy as np
    a = np.zeros((10, 10), dtype=np.float32)
    assert a.shape == (10, 10)
check("numpy", test_numpy) or (all_ok := False)

def test_simpleitk():
    import SimpleITK as sitk
    _ = sitk.Version.VersionString()
check("SimpleITK", test_simpleitk) or (all_ok := False)

def test_pydicom():
    import pydicom
    assert hasattr(pydicom, "dcmread")
check("pydicom", test_pydicom) or (all_ok := False)

def test_nibabel():
    import nibabel as nib
    assert hasattr(nib, "load")
check("nibabel", test_nibabel) or (all_ok := False)

def test_pyside6_no_gtk():
    """只 import PySide6.QtCore，不触发 QApplication。
    如果这里就崩，说明 PySide6 DLL 本身就有问题。"""
    import PySide6
    from PySide6.QtCore import qVersion
    v = qVersion()
    print(f"    PySide6 QtCore version: {v}")
check("PySide6.QtCore", test_pyside6_no_gtk) or (all_ok := False)

# ========== 第二层：Qt 启动（核心）==========
print("\n===== 2. Qt 平台插件 =====")

def test_qapplication():
    # 不指定 QT_QPA_PLATFORM，让 Qt 自动选（就是用户实际跑 GUI 的方式）
    from PySide6.QtWidgets import QApplication
    app = QApplication(sys.argv)
    plat = app.platformName()
    assert plat not in (None, "", "offscreen"), f"Qt 选了 {plat}，不是真实 GUI 平台"
    print(f"    platform = {plat}")
    # 不调 app.exec()，验证完立即退出
    app.quit()
check("QApplication 启动", test_qapplication) or (all_ok := False)

# ========== 第三层：VTK / PyVista 渲染 ==========
print("\n===== 3. VTK / PyVista 渲染 =====")

def test_vtk_render_window():
    import vtk
    renWin = vtk.vtkRenderWindow()
    renWin.SetOffScreenRendering(1)
    ren = vtk.vtkRenderer()
    renWin.AddRenderer(ren)
    renWin.SetSize(64, 64)
    renWin.Render()
    # 取一帧验证渲染管线真的跑了
    wc = vtk.vtkWindowToImageFilter()
    wc.SetInput(renWin)
    wc.Update()
    assert wc.GetOutput().GetNumberOfPoints() > 0
    print(f"    VTK version: {vtk.VTK_VERSION}, render OK")
check("VTK 离屏渲染", test_vtk_render_window) or (all_ok := False)

def test_pyvista():
    import pyvista as pv
    print(f"    pyvista {pv.__version__}")
    # 不创建 Qt plotter（会卡事件循环），只验证核心网格操作
    mesh = pv.Sphere(radius=1.0)
    assert mesh.n_points > 0
check("PyVista 基础网格", test_pyvista) or (all_ok := False)

def test_pyvista_qt_available():
    """pyvistaqt 能 import 就够了（BackgroundPlotter 不在这里启动）"""
    import pyvistaqt  # noqa: F401
    print(f"    pyvistaqt import OK")
check("pyvistaqt import", test_pyvista_qt_available) or (all_ok := False)

# ========== 第四层：真实数据读取 ==========
print("\n===== 4. NIfTI 数据集读取 =====")

def test_real_data():
    from SimpleITK import ReadImage, GetArrayFromImage
    # 你的数据集
    p = r"F:\乳腺癌数据集\1\P0.nii.gz"
    import os
    if not os.path.exists(p):
        print(f"    跳过：{p} 不存在")
        return
    img = ReadImage(p)
    arr = GetArrayFromImage(img)
    print(f"    shape={arr.shape}, dtype={arr.dtype}, spacing={img.GetSpacing()}")
    assert arr.ndim == 3 and arr.shape[0] > 0
check("P0.nii.gz 读取", test_real_data) or (all_ok := False)

# ========== 总结 ==========
print("\n" + "=" * 50)
if all_ok:
    print(f"{PASS} 全部通过！DLL 冲突已彻底解决，可以放心跑 main.py 了。")
    sys.exit(0)
else:
    print(f"{FAIL} 有项目失败，先解决再动 main.py。")
    sys.exit(1)
