# -*- coding: utf-8 -*-
"""病例数据库：项目根目录 patients.db 的 SQLite 增删改查封装。"""
import os
import sqlite3

DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "patients.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS patients (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_name TEXT    NOT NULL,
    patient_id   TEXT    DEFAULT '',
    age          INTEGER DEFAULT 0,
    gender       TEXT    DEFAULT '',
    image_path   TEXT    NOT NULL,
    image_type   TEXT    DEFAULT 'NIfTI'
)
"""


def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """建库建表（幂等），返回数据库绝对路径。"""
    with _connect() as conn:
        conn.execute(_SCHEMA)
    return DB_PATH


def add_patient(patient_name, patient_id="", age=0, gender="",
                image_path="", image_type="NIfTI"):
    """新增一条病例，返回自增 id。"""
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO patients"
            " (patient_name, patient_id, age, gender, image_path, image_type)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (patient_name, patient_id, int(age), gender, image_path, image_type),
        )
        return cur.lastrowid


def get_all_patients():
    """按添加顺序返回全部病例（sqlite3.Row 列表）。"""
    with _connect() as conn:
        return conn.execute("SELECT * FROM patients ORDER BY id").fetchall()


def get_patient(patient_id):
    with _connect() as conn:
        return conn.execute(
            "SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone()


def update_patient(row_id, **fields):
    """按字段名更新，只允许表内字段。"""
    allowed = {"patient_name", "patient_id", "age", "gender",
               "image_path", "image_type"}
    fields = {k: v for k, v in fields.items() if k in allowed}
    if not fields:
        return
    sets = ", ".join(f"{k} = ?" for k in fields)
    with _connect() as conn:
        conn.execute(f"UPDATE patients SET {sets} WHERE id = ?",
                     (*fields.values(), row_id))


def delete_patient(row_id):
    with _connect() as conn:
        conn.execute("DELETE FROM patients WHERE id = ?", (row_id,))


def patient_id_exists(patient_id: str) -> bool:
    """检查患者编号是否已存在（空字符串永远返回 False）。"""
    if not patient_id:
        return False
    with _connect() as conn:
        row = conn.execute(
            "SELECT id FROM patients WHERE patient_id = ?",
            (patient_id,)).fetchone()
        return row is not None


def detect_image_type(path):
    """按路径猜测影像类型：单文件 NIfTI / 目录 DICOM。"""
    if os.path.isdir(path):
        return "DICOM"
    low = path.lower()
    if low.endswith((".nii", ".nii.gz")):
        return "NIfTI"
    return "DICOM"
