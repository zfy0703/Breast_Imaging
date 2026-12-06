# -*- coding: utf-8 -*-
"""极简 3D 渲染测试脚本。

在主进程里直接跑，不套子进程。用来看 VTK 的底层 OpenGL 报错。
运行: D:\\Anaconda3\\envs\\med_desktop\\python.exe F:\\MedicalApp\\test_3d.py
"""
import os
os.environ["VTK_DEBUG"] = "1"
os.environ["VTK_VERBOSE"] = "1"
os.environ.pop("QT_PLUGIN_PATH", None)
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)

import PySide6 as _p
if not hasattr(_p, "__version__"):
    _p.__version__ = "6.8.3"

import pyvista as pv

plotter = pv.Plotter()
plotter.add_mesh(pv.Sphere())
plotter.show()
