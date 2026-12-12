"""Run the same muted Chromium checks on the source app or the packaged EXE."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile

import numpy as np

from signals import pink, wav


ROOT = Path(__file__).resolve().parents[1]


def check():
    portable = len(sys.argv) > 1
    command = [str(Path(sys.argv[1]).resolve())] if portable else [sys.executable, str(ROOT / "app.py")]
    with tempfile.TemporaryDirectory(prefix="speaker test ") as directory:
        folder = Path(directory)
        for name, signal in [
            ("peak", pink(peak=6, seconds=12)), ("cut", pink(highpass=80, seconds=12)),
            ("tone", 0.125 * np.sin(np.arange(48000 * 20) * 2 * np.pi / 48)),
            ("bass", 0.99 * np.sin(np.arange(48000 * 12) * 2 * np.pi / 1200)),
            ("silent", np.zeros(48000)),
        ]:
            (folder / (name + ".wav")).write_bytes(wav(signal))
        env = os.environ.copy()
        if portable:
            env["PATH"] = os.path.join(os.environ["SystemRoot"], "System32")
            for key in ["PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"]:
                env.pop(key, None)
        server = subprocess.Popen(command + ["--no-browser"], cwd=folder,
                                  stdout=subprocess.PIPE, env=env,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            line = server.stdout.readline().decode("ascii").strip()
            assert line.startswith("Speaker Frequency Optimizer"), line
            url = line.split()[-1]
            subprocess.run(["node", "tests/browser_check.js", url, directory,
                            "portable" if portable else "source"], cwd=ROOT, timeout=90, check=True)
        finally:
            if server.poll() is None:
                if portable and sys.platform == "win32":
                    subprocess.run(["taskkill", "/PID", str(server.pid), "/T", "/F"], check=True)
                else:
                    server.terminate()
            server.wait(timeout=10)


if __name__ == "__main__":
    check()
