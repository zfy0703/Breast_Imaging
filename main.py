import sys
import os
import re
import time
import sqlite3
import hmac
import hashlib
import secrets
from contextlib import closing
from pathlib import Path

# === VTK / OpenGL 调试日志 ===
# 在 import pyvista/vtk 之前打开 VTK 底层详细报错，方便排查 OpenGL 驱动问题。
os.environ.setdefault("VTK_DEBUG", "1")
os.environ.setdefault("VTK_VERBOSE", "1")
os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkWin32OpenGLRenderWindow")
# 强制 Qt 不做 DPI 缩放上的奇怪处理，避免 Optimus 双显卡误分配到核显
os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "0")
os.environ.setdefault("QT_SCALE_FACTOR", "1")

# === Qt 环境防御 ===
# 只删 Library\plugins（Qt 插件目录，可能有冲突），
# 保留 Library\bin——VTK / SimpleITK / scipy 等大量库的 DLL 都在那。
os.environ.pop("QT_PLUGIN_PATH", None)
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)

_path = os.environ.get("PATH", "")
_conda_prefix = os.environ.get("CONDA_PREFIX", "")
if _conda_prefix:
    _bad_tokens = (
        os.path.join(_conda_prefix, "Library", "plugins"),
    )
    _kept = []
    for p in _path.split(os.pathsep):
        p_norm = os.path.normcase(os.path.normpath(p))
        if any(p_norm == os.path.normcase(t) for t in _bad_tokens):
            continue
        _kept.append(p)
    _path = os.pathsep.join(_kept)
os.environ["PATH"] = _path

# === qtpy / pyvistaqt 兼容性补丁 ===
# conda-forge 版 PySide6 不暴露 __version__ 属性，qtpy 扫描不到就抛
# QtBindingsNotFoundError。在任何 import qtpy / pyvistaqt 之前补上即可。
import PySide6 as _pyside6
if not hasattr(_pyside6, "__version__"):
    try:
        from importlib.metadata import version
        _pyside6.__version__ = version("PySide6")
    except Exception:
        _pyside6.__version__ = "6.8.3"  # 兜底版本号

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QLineEdit,
    QPushButton, QVBoxLayout, QHBoxLayout, QMessageBox, QFrame,
    QGraphicsDropShadowEffect,
)

# 使用绝对路径，避免工作目录不同导致连到不同的库文件
DB_PATH = Path(__file__).resolve().parent / "users.db"
PBKDF2_ROUNDS = 200_000
MIN_PASSWORD_LEN = 6
USERNAME_MIN_LEN = 3
USERNAME_MAX_LEN = 32
MAX_LOGIN_ATTEMPTS = 5
LOCK_SECONDS = 60
# 字母、数字、下划线或中文，长度 3-32
USERNAME_PATTERN = re.compile(rf"\w{{{USERNAME_MIN_LEN},{USERNAME_MAX_LEN}}}")


def hash_password(password: str) -> str:
    """生成 salt$hash 格式的哈希串，salt 每次随机。"""
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ROUNDS)
    return f"{salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """用存储中的 salt 重新计算哈希，常量时间比较。"""
    try:
        salt_hex, digest_hex = stored.split("$", 1)
        salt = bytes.fromhex(salt_hex)
    except ValueError:
        return False
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ROUNDS)
    return hmac.compare_digest(digest.hex(), digest_hex)


def _is_hashed(stored: str) -> bool:
    """判断字段是否已是 salt$hash 格式（32 位 salt + 64 位摘要）。"""
    try:
        salt_hex, digest_hex = stored.split("$", 1)
        bytes.fromhex(salt_hex)
        bytes.fromhex(digest_hex)
    except (ValueError, AttributeError):
        return False
    return len(salt_hex) == 32 and len(digest_hex) == 64


def migrate_plaintext_passwords(conn):
    """把历史明文密码就地转成哈希，可重复执行。"""
    rows = conn.execute("SELECT id, password FROM users").fetchall()
    for user_id, stored in rows:
        if _is_hashed(stored):
            continue
        conn.execute(
            "UPDATE users SET password=? WHERE id=?",
            (hash_password(stored), user_id),
        )


# 初始化数据库（如果没有表就建一个，并把旧明文密码迁移为哈希）
def init_db():
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL
            )
        """)
        migrate_plaintext_passwords(conn)
        conn.commit()


# 全局浅色医疗主题（在 __main__ 里通过 app.setStyleSheet 应用）
LIGHT_QSS = """
/* ================= 全局 ================= */
QWidget {
    background-color: #F3F4F6;
    color: #1F2937;
    font-family: "Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", "PingFang SC";
    font-size: 13px;
}
QDialog, QMessageBox { background-color: #FFFFFF; }
QLabel { background: transparent; color: #333333; }

/* 悬浮提示：纯白底 + 极细浅灰线代替阴影（全局生效） */
QToolTip {
    background-color: #FFFFFF;
    color: #222222;
    border: 1px solid #D0D0D0;
    border-radius: 2px;
    padding: 2px 6px;
    font-family: "Microsoft YaHei";
    font-size: 12px;
}

/* 登录页 / 欢迎页：浅冷灰底 */
QWidget#LoginRoot, QWidget#MainRoot { background-color: #F3F4F6; }

/* 影像视图 / 3D 视图：内部必须纯黑（ViewerCell 的分隔线/高亮边框由自身 QSS 管理） */
QWidget#SliceView, QWidget#VolumeView {
    background-color: #000000;
    border: none;
    margin: 0px;
    padding: 0px;
}
QWidget#ViewerCell {
    background-color: #000000;
    margin: 0px;
    padding: 0px;
}

/* 四宫格：纯黑背景；分隔线与激活边框由各 ViewerCell 绘制 */
QWidget#ViewerGrid {
    background-color: #000000;
    border: none;
    margin: 0px;
    padding: 0px;
}

/* ================= 分组框 ================= */
QGroupBox {
    border: 1px solid #E5E7EB;
    border-radius: 8px;
    margin-top: 1.6em;
    background-color: transparent;
    padding: 8px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 4px;
    color: #1F2937;
    font-weight: 700;
    background-color: transparent;
}

/* ================= 输入控件 ================= */
QLineEdit, QSpinBox, QDoubleSpinBox {
    background-color: #FFFFFF;
    border: 1px solid #D1D5DB;
    border-radius: 6px;
    padding: 4px 8px;
    color: #111827;
    selection-background-color: #2563EB;
    selection-color: #FFFFFF;
}
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover {
    border: 1px solid #9CA3AF;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #2563EB;
    background-color: #FFFFFF;
}

/* ================= 下拉框：浅色界面保持浅色，导出列表文字必须深色 ================= */
QComboBox {
    background-color: #FFFFFF;
    color: #111827;
    border: 1px solid #D1D5DB;
    border-radius: 6px;
    padding: 4px 8px;
}
QComboBox:hover {
    border: 1px solid #9CA3AF;
}
QComboBox:focus {
    border: 1px solid #2563EB;
}
QComboBox QAbstractItemView {
    background-color: #FFFFFF;
    color: #111827;
    border: 1px solid #D1D5DB;
    selection-background-color: #2563EB;
    selection-color: #FFFFFF;
    outline: none;
}
QComboBox QAbstractItemView::item {
    min-height: 24px;
    padding-left: 8px;
}
QComboBox QAbstractItemView::item:hover {
    background-color: #F3F4F6;
}

/* ================= 按钮（白底 → 选中亮蓝） ================= */
QPushButton {
    background-color: #FFFFFF;
    border: 1px solid #D1D5DB;
    border-radius: 6px;
    padding: 6px 14px;
    color: #333333;
}
QPushButton:hover {
    background-color: #F3F4F6;
    border: 1px solid #9CA3AF;
}
QPushButton:pressed {
    background-color: #E5E7EB;
}
QPushButton:checked {
    background-color: #2563EB;
    border: 1px solid #2563EB;
    color: #FFFFFF;
}
QPushButton:checked:hover {
    background-color: #1D4ED8;
    border-color: #1D4ED8;
}
QPushButton:disabled {
    background-color: #F9FAFB;
    border-color: #E5E7EB;
    color: #9CA3AF;
}

/* ================= 滑块 / 分隔条 / 滚动条 ================= */
QSlider::groove:horizontal {
    height: 6px; background: #E5E7EB; border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #2563EB; border-radius: 3px;
}
QSlider::handle:horizontal {
    width: 14px; background: #FFFFFF; border: 1px solid #9CA3AF;
    margin: -5px 0; border-radius: 7px;
}
QSlider::handle:horizontal:hover { border-color: #2563EB; }

QSplitter::handle { background-color: #E5E7EB; }
QSplitter::handle:horizontal { width: 4px; }

QScrollBar:vertical {
    background: #F3F4F6; width: 10px; margin: 0;
}
QScrollBar::handle:vertical {
    background: #D1D5DB; min-height: 30px; border-radius: 5px;
}
QScrollBar::handle:vertical:hover { background: #9CA3AF; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }

/* ================= 登录 / 主界面 ================= */
#card {
    background-color: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 16px;
}
#title { font-size: 26px; font-weight: 700; color: #1F2937; }
#mainTitle { font-size: 28px; font-weight: 700; color: #1F2937; }
#subtitle { font-size: 12px; color: #6B7280; }
#status { font-size: 12px; color: #6B7280; }
#primaryBtn {
    background-color: #2563EB;
    border: 1px solid #2563EB;
    border-radius: 6px;
    color: #FFFFFF;
    font-size: 15px;
    font-weight: 600;
}
#primaryBtn:hover { background-color: #1D4ED8; border-color: #1D4ED8; }
#primaryBtn:pressed { background-color: #1E40AF; border-color: #1E40AF; }
#primaryBtn:disabled { background-color: #BFDBFE; border-color: #BFDBFE; color: #F9FAFB; }
#secondaryBtn {
    background-color: #FFFFFF;
    border: 1px solid #D1D5DB;
    border-radius: 6px;
    color: #333333;
    font-size: 13px;
}
#secondaryBtn:hover { background-color: #F9FAFB; border-color: #9CA3AF; color: #111827; }
#secondaryBtn:pressed { background-color: #E5E7EB; border-color: #9CA3AF; }
#secondaryBtn:disabled { color: #9CA3AF; border-color: #E5E7EB; }
"""


def add_card_shadow(card: QWidget, blur: int = 64, dy: int = 10,
                    alpha: int = 36) -> None:
    """给卡片加极轻柔的悬浮阴影（浅色主题）。"""
    eff = QGraphicsDropShadowEffect(card)
    eff.setBlurRadius(blur)
    eff.setOffset(0, dy)
    eff.setColor(QColor(17, 24, 39, alpha))
    card.setGraphicsEffect(eff)


def center_window(widget: QWidget, reference: QWidget = None) -> None:
    """把窗口居中到所在屏幕的可用区域（自动避让任务栏，超屏时先收缩）。

    ``reference`` 用于指定参考屏幕：例如子窗口跟随主窗口所在的那块显示器。
    """
    ref = reference if reference is not None else widget
    screen = (ref.screen() if ref is not None else None) \
        or QApplication.primaryScreen()
    if screen is None:
        return
    avail = screen.availableGeometry()
    fg = widget.frameGeometry()
    # 标题栏/边框占用的额外尺寸（未显示时为 0，显示后为真实值）
    extra_w = max(0, fg.width() - widget.width())
    extra_h = max(0, fg.height() - widget.height())
    # 窗口（含边框）比可用区域大时先收缩，保证完整可见
    w = max(1, min(widget.width(), avail.width() - extra_w))
    h = max(1, min(widget.height(), avail.height() - extra_h))
    if (w, h) != (widget.width(), widget.height()):
        widget.resize(w, h)
    fw, fh = w + extra_w, h + extra_h
    x = avail.x() + (avail.width() - fw) // 2
    y = avail.y() + (avail.height() - fh) // 2
    widget.move(max(avail.x(), x), max(avail.y(), y))



class LoginWindow(QWidget):
    def __init__(self):
        super().__init__()
        init_db()  # 不依赖 __main__ 入口，作为模块导入时同样保证表存在

        self.setWindowTitle("医学影像桌面端 - 登录/注册")
        self.setObjectName("LoginRoot")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.resize(460, 560)
        self.setMinimumSize(420, 520)

        self._busy = False
        # 登录失败计数：{用户名: {"count": 连续失败次数, "locked_until": 解锁时间}}
        self._failed_attempts = {}

        # 外层布局：让卡片在窗口（包括放大/最大化）中始终水平垂直居中
        outer = QVBoxLayout(self)
        outer.setContentsMargins(40, 40, 40, 40)  # 留出阴影绘制空间

        card = QFrame()
        card.setObjectName("card")
        card.setFixedWidth(360)  # 固定宽度，窗口放大时卡片不会被拉伸
        add_card_shadow(card)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(32, 36, 32, 36)
        card_layout.setSpacing(8)

        title = QLabel("医学影像系统")
        title.setObjectName("title")
        title.setAlignment(Qt.AlignCenter)

        subtitle = QLabel("请登录或注册账号")
        subtitle.setObjectName("subtitle")
        subtitle.setAlignment(Qt.AlignCenter)

        # 创建控件
        self.username_edit = QLineEdit()
        self.username_edit.setPlaceholderText("请输入用户名")
        self.username_edit.setFixedHeight(38)

        self.password_edit = QLineEdit()
        self.password_edit.setPlaceholderText(f"请输入密码（至少 {MIN_PASSWORD_LEN} 位）")
        self.password_edit.setEchoMode(QLineEdit.Password)  # 密码掩码
        self.password_edit.setFixedHeight(38)

        self.login_btn = QPushButton("登录")
        self.login_btn.setObjectName("primaryBtn")
        self.login_btn.setFixedSize(170, 46)
        self.login_btn.setCursor(Qt.PointingHandCursor)

        self.register_btn = QPushButton("注册")
        self.register_btn.setObjectName("secondaryBtn")
        self.register_btn.setFixedSize(110, 46)
        self.register_btn.setCursor(Qt.PointingHandCursor)

        # 状态栏固定高度，避免提示文字出现/消失时界面上下跳动
        self.status_label = QLabel("")
        self.status_label.setObjectName("status")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setFixedHeight(22)

        # 按钮水平排列
        btn_row = QHBoxLayout()
        btn_row.setSpacing(12)
        btn_row.addWidget(self.login_btn)
        btn_row.addWidget(self.register_btn)

        # 卡片内垂直排布
        card_layout.addWidget(title)
        card_layout.addWidget(subtitle)
        card_layout.addSpacing(12)
        card_layout.addWidget(QLabel("用户名"))
        card_layout.addWidget(self.username_edit)
        card_layout.addSpacing(4)
        card_layout.addWidget(QLabel("密码"))
        card_layout.addWidget(self.password_edit)
        card_layout.addSpacing(4)
        card_layout.addWidget(self.status_label)
        card_layout.addLayout(btn_row)

        # 卡片居中
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(card)
        row.addStretch()
        outer.addStretch()
        outer.addLayout(row)
        outer.addStretch()

        self.username_edit.setFocus()

        # 绑定按钮点击事件
        self.register_btn.clicked.connect(self.handle_register)
        self.login_btn.clicked.connect(self.handle_login)
        # 回车直接登录
        self.username_edit.returnPressed.connect(self.handle_login)
        self.password_edit.returnPressed.connect(self.handle_login)

    def get_input(self):
        # 只对用户名去空格，密码保持原样
        return self.username_edit.text().strip(), self.password_edit.text()

    def _set_busy(self, busy: bool):
        """数据库操作期间禁用按钮，避免重复提交。"""
        self.login_btn.setEnabled(not busy)
        self.register_btn.setEnabled(not busy)

    def _lock_seconds_left(self, username: str) -> int:
        """返回该用户名剩余锁定秒数，0 表示未锁定。"""
        record = self._failed_attempts.get(username)
        if not record:
            return 0
        remaining = record["locked_until"] - time.monotonic()
        return max(0, int(remaining + 0.999)) if remaining > 0 else 0

    def _record_failure(self, username: str):
        record = self._failed_attempts.setdefault(
            username, {"count": 0, "locked_until": 0.0}
        )
        record["count"] += 1
        if record["count"] >= MAX_LOGIN_ATTEMPTS:
            record["locked_until"] = time.monotonic() + LOCK_SECONDS

    def handle_register(self):
        if self._busy:
            return
        username, password = self.get_input()
        if not username or not password:
            self.status_label.setText("用户名和密码不能为空")
            return
        if not USERNAME_PATTERN.fullmatch(username):
            self.status_label.setText(
                f"用户名需为 {USERNAME_MIN_LEN}-{USERNAME_MAX_LEN} 位字母、数字、下划线或中文"
            )
            return
        if len(password) < MIN_PASSWORD_LEN:
            self.status_label.setText(f"密码至少需要 {MIN_PASSWORD_LEN} 位")
            return

        self._busy = True
        self._set_busy(True)
        try:
            with closing(sqlite3.connect(DB_PATH)) as conn:
                conn.execute(
                    "INSERT INTO users (username, password) VALUES (?, ?)",
                    (username, hash_password(password)),
                )
                conn.commit()
        except sqlite3.IntegrityError:
            self.status_label.setText("用户名已存在")
        except sqlite3.Error:
            self.status_label.setText("数据库异常，请稍后重试")
            QMessageBox.warning(self, "提示", "数据库异常，请稍后重试")
        else:
            self.status_label.setText("注册成功，可以登录")
            self.username_edit.clear()
            self.password_edit.clear()
            self.username_edit.setFocus()
        finally:
            self._busy = False
            self._set_busy(False)

    def handle_login(self):
        if self._busy:
            return
        username, password = self.get_input()
        if not username or not password:
            self.status_label.setText("用户名和密码不能为空")
            return
        if len(password) < MIN_PASSWORD_LEN:
            self.status_label.setText(f"密码至少需要 {MIN_PASSWORD_LEN} 位")
            return
        remaining = self._lock_seconds_left(username)
        if remaining > 0:
            self.status_label.setText(f"尝试次数过多，请 {remaining} 秒后再试")
            return

        self._busy = True
        self._set_busy(True)
        try:
            with closing(sqlite3.connect(DB_PATH)) as conn:
                row = conn.execute(
                    "SELECT password FROM users WHERE username=?", (username,)
                ).fetchone()
        except sqlite3.Error:
            self.status_label.setText("数据库异常，请稍后重试")
            QMessageBox.warning(self, "提示", "数据库异常，请稍后重试")
            return
        finally:
            self._busy = False
            self._set_busy(False)

        if row and verify_password(password, row[0]):
            self._failed_attempts.pop(username, None)
            self.status_label.setText("登录成功")
            self.open_main(username)
        else:
            self._record_failure(username)
            remaining = self._lock_seconds_left(username)
            if remaining > 0:
                self.status_label.setText(f"密码错误次数过多，请 {remaining} 秒后再试")
            else:
                self.status_label.setText("用户名或密码错误")

    def reset_for_logout(self):
        """从主界面返回登录页时，清掉上一次输入和提示。"""
        self.status_label.clear()
        self.username_edit.clear()
        self.password_edit.clear()
        self.username_edit.setFocus()

    def open_main(self, username: str):
        self.password_edit.clear()
        self.main_window = MainWindow(username, self)
        center_window(self.main_window, self)   # 先定位，避免出现瞬间跳动
        self.main_window.show()
        center_window(self.main_window, self)   # 原生窗口创建后按真实边框再校准
        self.hide()


class MainWindow(QWidget):
    def __init__(self, username: str, login_window: LoginWindow):
        super().__init__()
        self.login_window = login_window
        self.setWindowTitle("医学影像桌面端 - 主界面")
        self.setObjectName("MainRoot")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.resize(760, 520)
        self.setMinimumSize(520, 400)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(48, 48, 48, 48)  # 留出阴影绘制空间

        card = QFrame()
        card.setObjectName("card")
        card.setFixedWidth(420)
        add_card_shadow(card, blur=72, dy=14)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(40, 40, 40, 40)
        card_layout.setSpacing(8)

        title = QLabel(f"欢迎，{username}")
        title.setObjectName("mainTitle")
        title.setAlignment(Qt.AlignCenter)

        subtitle = QLabel("医学影像系统 · 桌面端")
        subtitle.setObjectName("subtitle")
        subtitle.setAlignment(Qt.AlignCenter)

        viewer_btn = QPushButton("影像浏览")
        viewer_btn.setObjectName("primaryBtn")
        viewer_btn.setFixedSize(220, 46)
        viewer_btn.setCursor(Qt.PointingHandCursor)
        viewer_btn.clicked.connect(self.open_viewer)

        logout_btn = QPushButton("退出登录")
        logout_btn.setObjectName("secondaryBtn")
        logout_btn.setFixedSize(140, 38)
        logout_btn.setCursor(Qt.PointingHandCursor)
        logout_btn.clicked.connect(self.logout)

        card_layout.addStretch()
        card_layout.addWidget(title)
        card_layout.addWidget(subtitle)
        card_layout.addSpacing(24)
        card_layout.addWidget(viewer_btn, 0, Qt.AlignCenter)
        card_layout.addSpacing(10)
        card_layout.addWidget(logout_btn, 0, Qt.AlignCenter)
        card_layout.addStretch()

        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(card)
        row.addStretch()
        layout.addStretch()
        layout.addLayout(row)
        layout.addStretch()

    def open_viewer(self):
        from viewer.mpr_widget import MPRWidget  # 延迟导入：缺依赖时不影响登录
        try:
            self.viewer = MPRWidget()
        except Exception as e:
            QMessageBox.critical(self, "影像浏览不可用", f"{type(e).__name__}: {e}")
            return
        self.viewer.setWindowTitle("影像浏览 - MPR / 3D")
        # 顶部工具栏为单行模块化布局，需要足够宽度才能完整展开；
        # 屏幕较小时 center_window() 会自动收缩，工具栏则出现横向滚动条。
        self.viewer.resize(1700, 920)
        center_window(self.viewer, self)   # 先定位，避免出现瞬间跳动
        self.viewer.show()
        center_window(self.viewer, self)   # 原生窗口创建后按真实边框再校准

    def logout(self):
        self.login_window.reset_for_logout()
        center_window(self.login_window, self)
        self.login_window.show()
        self.close()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")            # 统一各平台控件外观，保证 QSS 一致生效
    app.setStyleSheet(LIGHT_QSS)      # 全局浅色医疗主题
    from viewer.tooltip import install_global_tooltip
    install_global_tooltip(app)       # 深灰圆角悬浮提示（替代原生 QToolTip）
    window = LoginWindow()
    center_window(window)      # 启动即居中（先定位，避免闪烁）
    window.show()
    center_window(window)      # 原生窗口创建后按真实边框再校准
    sys.exit(app.exec())
