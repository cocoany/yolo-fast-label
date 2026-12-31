"""Optional file dialog helper. Run in a separate process, never on a server thread."""

import sys
from pathlib import Path


def pick(title, initial, *extensions):
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    try:
        options = {"parent": root, "title": title}
        if initial:
            path = Path(initial).absolute()
            if path.is_file():
                options["initialfile"] = path.name
                path = path.parent
            options["initialdir"] = str(path)
        if extensions:
            patterns = tuple("*" + ext for ext in extensions)
            return filedialog.askopenfilename(
                filetypes=[("模型文件", patterns), ("所有文件", "*")], **options
            )
        return filedialog.askdirectory(mustexist=True, **options)
    finally:
        root.destroy()


if __name__ == "__main__":
    sys.stdout.buffer.write((pick(*sys.argv[1:]) or "").encode("utf-8"))
