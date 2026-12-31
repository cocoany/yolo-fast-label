"""Exercise the dialog dispatch and result handling without a desktop."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import system_dialogs as dialogs


def result(code=0, stdout="", stderr=""):
    return subprocess.CompletedProcess([], code, stdout, stderr)


@patch.object(dialogs.sys, "platform", "linux")
@patch.object(dialogs.shutil, "which", return_value="zenity")
@patch.object(dialogs.subprocess, "run")
class DialogTests(unittest.TestCase):
    def test_missing_zenity_uses_tk_for_both_pickers(self, run, which):
        which.return_value = None
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "演示 模型.pt"
            model.touch()
            run.side_effect = [result(stdout=folder), result(stdout=str(model))]
            self.assertEqual(dialogs.select_folder(initial_path=folder), folder)
            self.assertEqual(dialogs.select_file("模型", str(model), ["PT", ".onnx"]), str(model))
            self.assertEqual(run.call_args_list[0].args[0][2:], ["选择文件夹", folder])
            self.assertEqual(run.call_args.args[0][2:], ["模型", str(model), ".pt", ".onnx"])

    def test_zenity_cancel_does_not_open_a_second_dialog(self, run, which):
        run.return_value = result(1)
        self.assertIsNone(dialogs.select_file(extensions=["pt", ".onnx"]))
        run.assert_called_once()
        self.assertIn("--file-filter=模型文件 | *.pt *.onnx", run.call_args.args[0])

    def test_zenity_startup_errors_try_tk(self, run, which):
        for failure in (OSError(), result(255), result(1, stderr="Gtk-WARNING: Failed to open display")):
            with self.subTest(failure=failure):
                run.side_effect = [failure, result(stdout="选中的目录")]
                self.assertEqual(dialogs.select_folder(), "选中的目录")

    def test_tk_cancel_returns_none(self, run, which):
        which.return_value = None
        run.return_value = result()
        self.assertIsNone(dialogs.select_file())

    def test_no_desktop_reports_error_and_releases_lock(self, run, which):
        which.return_value = None
        run.side_effect = [subprocess.CalledProcessError(1, [], stderr="private details"), result()]
        with self.assertRaisesRegex(RuntimeError, "图形桌面") as error:
            dialogs.select_folder()
        self.assertNotIn("private details", str(error.exception))
        self.assertIsNone(dialogs.select_file())

    def test_mac_passes_extensions_as_arguments_and_preserves_cancel(self, run, which):
        with patch.object(dialogs.sys, "platform", "darwin"):
            which.return_value = "osascript"
            run.return_value = result(stdout="\n")
            self.assertIsNone(dialogs.select_file('选择 "模型"', extensions=["pt", ".onnx"]))
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0], ["osascript", "-", '选择 "模型"', "pt", "onnx"])

    def test_mac_folder_without_osascript_uses_tk(self, run, which):
        with patch.object(dialogs.sys, "platform", "darwin"):
            which.return_value = None
            run.return_value = result(stdout="/")
            self.assertEqual(dialogs.select_folder(), "/")

    def test_windows_keeps_native_dialogs(self, run, which):
        with patch.object(dialogs.sys, "platform", "win32"), \
                patch.object(dialogs, "_pick_windows") as folder, \
                patch.object(dialogs, "_pick_file_windows") as file:
            dialogs.select_folder()
            dialogs.select_file()
            folder.assert_called_once_with("选择文件夹", "")
            file.assert_called_once_with("选择文件", "", "PT 文件 (*.pt)|*.pt|所有文件 (*.*)|*.*")
            which.assert_not_called()
            run.assert_not_called()
