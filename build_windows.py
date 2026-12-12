"""在已安装 requirements-dev.txt 的 Windows x64 虚拟环境中构建便携版。"""

import importlib.metadata
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
NAME = "SpeakerFreqOptimizer-1.0.0-windows-x64"


def build():
    if sys.platform != "win32" or platform.machine().lower() != "amd64" or sys.maxsize <= 2**32:
        raise SystemExit("请使用 Windows x64 Python 构建")
    output = ROOT / "build"
    output.mkdir(exist_ok=True)
    notices = [("Speaker Frequency Optimizer", ROOT / "LICENSE"),
               ("Python", Path(sys.base_prefix) / "LICENSE.txt")]
    for package in ["numpy", "soundfile", "cffi", "pycparser", "flask", "werkzeug",
                    "blinker", "click", "itsdangerous", "jinja2", "markupsafe", "colorama"]:
        dist = importlib.metadata.distribution(package)
        for path in dist.files:
            if path.name.upper().startswith(("LICENSE", "COPYING")):
                name = package + " " + dist.version
                if "_soundfile_data" in path.parts:
                    name = "libsndfile (bundled with " + name + ") https://github.com/libsndfile/libsndfile"
                notices.append((name, dist.locate_file(path)))
    (output / "licenses.txt").write_text(
        "\n\n".join(f"{name}\n{path.read_text(encoding='utf-8', errors='replace')}"
                   for name, path in notices), encoding="utf-8")
    subprocess.run([
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--onefile", "--console",
        "--name", NAME, "--specpath", str(output), "--noupx",
        "--add-data", f"{ROOT / 'index.html'};.",
        "--add-data", f"{ROOT / 'static'};static",
        "--add-data", f"{output / 'licenses.txt'};static",
        "--collect-all", "_soundfile_data", "app.py"
    ], cwd=ROOT, check=True)


if __name__ == "__main__":
    build()
