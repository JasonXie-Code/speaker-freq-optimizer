"""音箱频响优化工具的本地网页和 API。"""

import argparse
from contextlib import redirect_stderr
import io
import logging
import math
import mimetypes
import sys
import threading
import webbrowser

from flask import Flask, jsonify, request, send_from_directory
import numpy as np
from werkzeug.serving import make_server

from optimizer import AdvancedPinkNoiseAnalyzer, validate_range

mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024


@app.get("/")
def serve_frontend():
    return send_from_directory(app.root_path, "index.html")


@app.get("/api/version")
def version():
    return jsonify(version="1.0.0", portable=bool(getattr(sys, "frozen", False)))


@app.errorhandler(413)
def too_large(_):
    return jsonify(success=False, error="本次上传总大小超过 200 MB，请减少文件"), 413


def number(value):
    if isinstance(value, bool):
        raise ValueError("参数必须是数字")
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("频率和采样率必须为有效数字") from exc
    if not math.isfinite(result):
        raise ValueError("频率和采样率必须为有限数字")
    return result


def options(data):
    rate = number(data.get("sample_rate", 48000))
    if not rate.is_integer() or not 44100 <= rate <= 384000:
        raise ValueError("试听采样率须在 44100–384000 Hz 之间")
    low = number(data.get("target_low_freq", 20))
    high = number(data.get("target_high_freq", 20000))
    validate_range(low, high)
    smoothing = str(data.get("enable_smoothing", True)).lower()
    if smoothing not in ("true", "false"):
        raise ValueError("算法参数无效")
    return AdvancedPinkNoiseAnalyzer(int(rate)), low, high, smoothing == "true"


@app.post("/api/analyze")
def analyze():
    files = request.files.getlist("audio_files")
    if not 1 <= len(files) <= 10:
        return jsonify(success=False, error="请选择 1 至 10 个音频文件"), 400
    try:
        analyzer, low, high, smooth = options(request.form)
        sources = [(file.filename or "未命名录音", file.stream) for file in files]
        frequencies, diff, count, notes = analyzer.measure(sources)
        result = analyzer.optimize(frequencies, diff, low, high, smooth)
        result.update(files_processed=count, warnings=notes,
                      speaker_issues=analyzer.analyze_speaker_issues_5_bands(frequencies, diff))
        return jsonify(result)
    except ValueError as exc:
        return jsonify(success=False, error=str(exc)), 400


@app.post("/api/reoptimize")
def reoptimize_eq():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(success=False, error="缺少频响数据"), 400
    try:
        analyzer, low, high, smooth = options(data)
        f, diff = data.get("frequencies"), data.get("measured_spectrum_diff")
        if not (isinstance(f, list) and isinstance(diff, list) and 2 <= len(f) <= 65536
                and len(f) == len(diff)):
            raise ValueError("频率和频谱数组须长度相同且有效")
        f = np.array([number(x) for x in f])
        diff = np.array([number(x) for x in diff])
        if f[0] < 19.99999 or f[-1] > 20000.00001 or not np.all(np.diff(f) > 0):
            raise ValueError("频率应在 20–20000 Hz 范围内严格递增")
        if np.max(np.abs(diff)) > 300:
            raise ValueError("测量偏差超出范围")
        return jsonify(analyzer.optimize(f, diff, low, high, smooth))
    except ValueError as exc:
        return jsonify(success=False, error=str(exc)), 400


def main():
    parser = argparse.ArgumentParser(description="音箱频响优化工具")
    parser.add_argument("--no-browser", action="store_true", help="只启动本地服务")
    parser.add_argument("--port", type=int, default=8088, help="本地端口，0 表示自动选择")
    args = parser.parse_args()
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    if args.port == 8088:
        try:
            # Windows 可能已保留 8088。仅在备用端口也失败时显示绑定错误。
            with redirect_stderr(io.StringIO()):
                server = make_server("127.0.0.1", args.port, app, threaded=True)
        except (OSError, SystemExit):
            server = make_server("127.0.0.1", 0, app, threaded=True)
    else:
        server = make_server("127.0.0.1", args.port, app, threaded=True)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Speaker Frequency Optimizer   {url}", flush=True)
    print("音箱频响优化工具\n请保持此窗口开启。如浏览器未打开，请访问上方网址。\n关闭窗口或按 Ctrl+C 退出。", flush=True)
    if not args.no_browser:
        threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    main()
