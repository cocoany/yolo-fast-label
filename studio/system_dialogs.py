from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import List, Optional


_picker_lock = threading.Lock()


def _pick_windows(title: str, initial_path: str) -> Optional[str]:
    script = r"""
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$dialog = New-Object System.Windows.Forms.FolderBrowserDialog
$dialog.Description = $env:STUDIO_PICKER_TITLE
$dialog.ShowNewFolderButton = $true
if ($env:STUDIO_PICKER_INITIAL -and (Test-Path -LiteralPath $env:STUDIO_PICKER_INITIAL -PathType Container)) {
    $dialog.SelectedPath = $env:STUDIO_PICKER_INITIAL
}
$owner = New-Object System.Windows.Forms.Form
$owner.TopMost = $true
$owner.ShowInTaskbar = $false
$owner.StartPosition = 'Manual'
$screen = [System.Windows.Forms.Screen]::PrimaryScreen.WorkingArea
$owner.Location = New-Object System.Drawing.Point(($screen.Left + [int]($screen.Width / 2)), ($screen.Top + [int]($screen.Height / 2)))
$owner.Size = New-Object System.Drawing.Size(1, 1)
$owner.Opacity = 0
$owner.Show()
$owner.Activate()
$result = $dialog.ShowDialog($owner)
$owner.Close()
$owner.Dispose()
if ($result -eq [System.Windows.Forms.DialogResult]::OK) {
    [Console]::Out.WriteLine($dialog.SelectedPath)
}
"""
    env = os.environ.copy()
    env["STUDIO_PICKER_TITLE"] = title or "选择文件夹"
    env["STUDIO_PICKER_INITIAL"] = initial_path or ""
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.run(
        ["powershell.exe", "-NoProfile", "-STA", "-Command", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        creationflags=creationflags,
        timeout=900,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        raise RuntimeError(detail[-1] if detail else "文件夹选择窗口启动失败")
    lines = [line.strip() for line in (proc.stdout or "").splitlines() if line.strip()]
    return lines[-1] if lines else None


def _extensions(extensions) -> List[str]:
    exts = []
    for ext in extensions or [".pt"]:
        value = str(ext).strip().lower()
        if value and not value.startswith("."):
            value = "." + value
        if value:
            exts.append(value)
    return exts or [".pt"]


def _file_filter(extensions) -> str:
    exts = _extensions(extensions)
    patterns = ";".join("*" + ext for ext in exts)
    labels = ", ".join(ext.lstrip(".").upper() for ext in exts)
    return "%s 文件 (%s)|%s|所有文件 (*.*)|*.*" % (labels, patterns, patterns)


def _pick_file_windows(title: str, initial_path: str, filter_text: str) -> Optional[str]:
    script = r"""
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$dialog = New-Object System.Windows.Forms.OpenFileDialog
$dialog.Title = $env:STUDIO_PICKER_TITLE
$dialog.Filter = $env:STUDIO_PICKER_FILTER
$dialog.CheckFileExists = $true
$dialog.Multiselect = $false
$initial = $env:STUDIO_PICKER_INITIAL
if ($initial) {
    if (Test-Path -LiteralPath $initial -PathType Leaf) {
        $dialog.InitialDirectory = Split-Path -Parent $initial
        $dialog.FileName = Split-Path -Leaf $initial
    } elseif (Test-Path -LiteralPath $initial -PathType Container) {
        $dialog.InitialDirectory = $initial
    }
}
$owner = New-Object System.Windows.Forms.Form
$owner.TopMost = $true
$owner.ShowInTaskbar = $false
$owner.StartPosition = 'Manual'
$screen = [System.Windows.Forms.Screen]::PrimaryScreen.WorkingArea
$owner.Location = New-Object System.Drawing.Point(($screen.Left + [int]($screen.Width / 2)), ($screen.Top + [int]($screen.Height / 2)))
$owner.Size = New-Object System.Drawing.Size(1, 1)
$owner.Opacity = 0
$owner.Show()
$owner.Activate()
$result = $dialog.ShowDialog($owner)
$owner.Close()
$owner.Dispose()
if ($result -eq [System.Windows.Forms.DialogResult]::OK) {
    [Console]::Out.WriteLine($dialog.FileName)
}
"""
    env = os.environ.copy()
    env["STUDIO_PICKER_TITLE"] = title or "选择模型文件"
    env["STUDIO_PICKER_INITIAL"] = initial_path or ""
    env["STUDIO_PICKER_FILTER"] = filter_text
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.run(
        ["powershell.exe", "-NoProfile", "-STA", "-Command", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        creationflags=creationflags,
        timeout=900,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        raise RuntimeError(detail[-1] if detail else "文件选择窗口启动失败")
    lines = [line.strip() for line in (proc.stdout or "").splitlines() if line.strip()]
    return lines[-1] if lines else None


_MAC_PICKER = """
on run argv
    set promptText to item 1 of argv
    try
        if (count of argv) is 1 then
            set picked to choose folder with prompt promptText
        else
            set fileTypes to items 2 thru -1 of argv
            set picked to choose file with prompt promptText of type fileTypes
        end if
        return POSIX path of picked
    on error number -128
        return ""
    end try
end run
"""


def _pick_posix(title: str, initial: str, extensions: Optional[List[str]] = None) -> Optional[str]:
    # A folder has no extensions. Pass user strings as arguments to each picker.
    mac = sys.platform == "darwin"
    native = shutil.which("osascript" if mac else "zenity")
    if native:
        if mac:
            command = [native, "-", title] + [ext.lstrip(".") for ext in extensions or []]
        else:
            command = [native, "--file-selection", "--title=" + title]
            if extensions:
                patterns = " ".join("*" + ext for ext in extensions)
                command.append("--file-filter=模型文件 | " + patterns)
            else:
                command.append("--directory")
            if initial:
                path = Path(initial).absolute()
                command.append("--filename=" + (os.path.join(str(path), "") if path.is_dir() else str(path)))
        try:
            proc = subprocess.run(
                command, input=_MAC_PICKER if mac else None, capture_output=True,
                text=True, encoding="utf-8", errors="replace",
            )
        except OSError:
            pass  # The native program could not start. Try Tk below.
        else:
            if proc.returncode == 0:
                value = proc.stdout.rstrip("\r\n")
                return os.path.normpath(value) if value else None
            # Zenity also exits with 1 when GTK cannot connect to a display.
            if not mac and proc.returncode == 1 and "open display" not in proc.stderr.lower():
                return None

    return _pick_tk(title, initial, extensions)


def _pick_tk(title: str, initial: str, extensions: Optional[List[str]]) -> Optional[str]:
    # FastAPI calls us on worker threads. Tk needs its own main thread.
    helper = Path(__file__).with_name("tk_picker.py")
    try:
        proc = subprocess.run(
            [sys.executable, str(helper), title, initial] + (extensions or []),
            capture_output=True, text=True, encoding="utf-8", check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        native_name = "osascript" if sys.platform == "darwin" else "zenity"
        raise RuntimeError(
            "请在运行标循环的电脑上登录图形桌面，并检查 %s 或 Python 的 tkinter 是否可用" % native_name
        ) from exc
    return proc.stdout or None


def select_folder(title: str = "选择文件夹", initial_path: str = "") -> Optional[str]:
    """Open the native OS folder picker on the machine running this server."""
    if not _picker_lock.acquire(blocking=False):
        raise RuntimeError("另一个文件夹选择窗口已经打开，请先完成或取消它")
    try:
        initial = str(initial_path or "").strip()
        if initial:
            p = Path(initial).expanduser()
            initial = str(p) if p.is_dir() else ""
        if sys.platform.startswith("win"):
            return _pick_windows(title, initial)
        return _pick_posix(title or "选择文件夹", initial)
    finally:
        _picker_lock.release()


def select_file(
    title: str = "选择文件", initial_path: str = "", extensions=None
) -> Optional[str]:
    """Open the native OS file picker on the machine running this server."""
    if not _picker_lock.acquire(blocking=False):
        raise RuntimeError("另一个文件选择窗口已经打开，请先完成或取消它")
    try:
        initial = str(initial_path or "").strip()
        if initial:
            p = Path(initial).expanduser()
            initial = str(p) if p.exists() else ""
        if sys.platform.startswith("win"):
            return _pick_file_windows(title, initial, _file_filter(extensions))
        return _pick_posix(title or "选择文件", initial, _extensions(extensions))
    finally:
        _picker_lock.release()


def open_folder(path: str) -> None:
    if not path:
        raise ValueError("还没有选择文件夹")
    target = Path(path).expanduser()
    if not target.exists():
        raise ValueError("文件夹不存在：%s" % path)
    if not target.is_dir():
        raise ValueError("这个路径不是文件夹")
    if sys.platform.startswith("win"):
        os.startfile(str(target))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(target)])
    else:
        opener = shutil.which("xdg-open")
        if not opener:
            raise RuntimeError("当前 Linux 环境没有 xdg-open，无法打开文件管理器")
        subprocess.Popen([opener, str(target)])
