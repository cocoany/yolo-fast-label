from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional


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


def _file_filter(extensions) -> str:
    exts = []
    for ext in extensions or [".pt"]:
        value = str(ext).strip().lower()
        if value and not value.startswith("."):
            value = "." + value
        if value:
            exts.append(value)
    if not exts:
        exts = [".pt"]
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


def _pick_file_macos(title: str, filter_text: str) -> Optional[str]:
    safe_title = (title or "选择文件").replace('"', "'")
    filters = [part.split("|")[-1] for part in filter_text.split("|")[1::2]]
    of_type = " or ".join(filters) if filters else "public.item"
    command = [
        "osascript",
        "-e",
        'POSIX path of (choose file with prompt "%s" of type {%s})' % (safe_title, of_type),
    ]
    proc = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        if "canceled" in (proc.stderr or "").lower() or "cancelled" in (proc.stderr or "").lower():
            return None
        raise RuntimeError((proc.stderr or "文件选择窗口启动失败").strip())
    value = (proc.stdout or "").strip()
    return value or None


def _pick_file_linux(title: str, filter_text: str) -> Optional[str]:
    zenity = shutil.which("zenity")
    if not zenity:
        raise RuntimeError("当前 Linux 环境没有 zenity，无法打开图形文件选择器")
    pattern = filter_text.split("|")[1] if "|" in filter_text else "*.pt"
    command = [
        zenity,
        "--file-selection",
        "--title=%s" % (title or "选择文件"),
        "--file-filter=%s | %s" % ("模型文件", pattern),
    ]
    proc = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        return None
    value = (proc.stdout or "").strip()
    return value or None


def _pick_macos(title: str, initial_path: str) -> Optional[str]:
    safe_title = (title or "选择文件夹").replace('"', "'")
    command = ['osascript', '-e', 'POSIX path of (choose folder with prompt "%s")' % safe_title]
    proc = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        if "canceled" in (proc.stderr or "").lower() or "cancelled" in (proc.stderr or "").lower():
            return None
        raise RuntimeError((proc.stderr or "文件夹选择窗口启动失败").strip())
    value = (proc.stdout or "").strip()
    return value.rstrip("/") or None


def _pick_linux(title: str, initial_path: str) -> Optional[str]:
    zenity = shutil.which("zenity")
    if not zenity:
        raise RuntimeError("当前 Linux 环境没有 zenity，无法打开图形文件夹选择器")
    command = [zenity, "--file-selection", "--directory", "--title=%s" % (title or "选择文件夹")]
    if initial_path and Path(initial_path).is_dir():
        command.append("--filename=%s%s" % (initial_path, os.sep))
    proc = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        return None
    value = (proc.stdout or "").strip()
    return value or None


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
        if sys.platform == "darwin":
            return _pick_macos(title, initial)
        return _pick_linux(title, initial)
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
        filter_text = _file_filter(extensions)
        if sys.platform.startswith("win"):
            return _pick_file_windows(title, initial, filter_text)
        if sys.platform == "darwin":
            return _pick_file_macos(title, filter_text)
        return _pick_file_linux(title, filter_text)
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
