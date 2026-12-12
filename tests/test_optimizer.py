from io import BytesIO

import numpy as np
import pytest

from app import AdvancedPinkNoiseAnalyzer, app
from signals import pink, wav


@pytest.fixture
def client():
    return app.test_client()


def analyze(client, *data, **options):
    return client.post("/api/analyze", data={
        "audio_files": [(BytesIO(blob), f"{i}.wav") for i, blob in enumerate(data)], **options
    })


def reoptimize(client, **changes):
    frequencies = np.geomspace(20, 20000, 200)
    data = dict(frequencies=frequencies.tolist(), measured_spectrum_diff=[0.] * 200,
                target_low_freq=80, target_high_freq=12000)
    return client.post("/api/reoptimize", json={**data, **changes})


@pytest.mark.parametrize("smooth", [True, False])
def test_neutral_range_and_nonzero_target(client, smooth):
    d = reoptimize(client, enable_smoothing=smooth).get_json()
    for n in [15, 31]:
        assert d[f"eq_{n}_settings"] == [0] * n
        assert np.max(np.abs(d[f"eq_{n}_applied_diff"])) < 1e-9
    d = reoptimize(client, measured_spectrum_diff=[5.] * 200, enable_smoothing=smooth).get_json()
    for n in [15, 31]:
        bands = getattr(AdvancedPinkNoiseAnalyzer(), f"eq_{n}_freqs")
        gains = np.array(d[f"eq_{n}_settings"])
        assert all(g == 0 for hz, g in zip(bands, gains) if not 80 <= hz <= 12000)
        assert -12 <= gains.min() < -1 and gains.max() <= 12


@pytest.mark.parametrize("invalid", [
    {"target_low_freq": 1000, "target_high_freq": 1000},
    {"target_low_freq": 1100}, {"target_low_freq": None}, {"target_high_freq": 20001},
    {"target_low_freq": "NaN"}, {"enable_smoothing": "maybe"}, {"sample_rate": 32000},
    {"frequencies": [20, 50]}, {"frequencies": [20] * 200},
    {"measured_spectrum_diff": ["inf"] * 200}
])
def test_invalid_request(client, invalid):
    r = reoptimize(client, **invalid)
    assert r.status_code == 400 and not r.json["success"]


def test_independent_optimizers():
    f = np.geomspace(20, 20000, 481)
    diff = -10 * np.log10(1 + (80 / f) ** 4)
    analyzer = AdvancedPinkNoiseAnalyzer()
    before = analyzer.optimize(f, diff)
    analyzer.eq_15_q_factor = 4.31
    after = analyzer.optimize(f, diff)
    assert before["eq_15_settings"] != after["eq_15_settings"]
    assert before["eq_31_settings"] == after["eq_31_settings"]
    analyzer.eq_31_q_factor = 2
    assert after["eq_15_settings"] == analyzer.optimize(f, diff)["eq_15_settings"]
    for n in [15, 31]:
        assert np.linalg.norm(before[f"eq_{n}_applied_diff"]) < 0.4 * np.linalg.norm(diff)


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
def test_audio_preview_and_repeatability(client, rate):
    y = pink(rate=rate, peak=6)
    d = analyze(client, wav(y, rate), sample_rate=rate, enable_smoothing="false").get_json()
    assert d["success"] and d["sample_rate"] == rate
    assert d["files_processed"] == 1 and d["algorithm_used"] == "precise"
    chart = d["chart_data"]
    f = chart["frequencies"]
    again = reoptimize(client, frequencies=f, measured_spectrum_diff=chart["measured_spectrum_diff"],
                       target_low_freq=20, target_high_freq=20000, enable_smoothing=False,
                       sample_rate=rate).get_json()
    for n in [15, 31]:
        assert d[f"eq_{n}_settings"] == again[f"eq_{n}_settings"]
        assert np.linalg.norm(chart[f"eq_{n}_applied_diff"]) < np.linalg.norm(chart["measured_spectrum_diff"])
    assert all(x in f for x in [20, 25, 31.5, 40, 50])
    assert d["eq_31_settings"][18] < -3


def test_native_low_frequency_resolution():
    analyzer = AdvancedPinkNoiseAnalyzer()
    frequencies, _ = analyzer.compute_spectrum(pink())
    assert frequencies[1] - frequencies[0] == pytest.approx(48000 / 65536)
    assert len(set(np.argmin(abs(frequencies - hz)) for hz in [20, 25, 31.5, 40, 50])) == 5


def test_invalid_and_mixed_uploads(client):
    good = pink()
    for signal, rate, cause in [
        (np.zeros(48000), 48000, "静音"), (good[:3000], 48000, "不足"),
        (good, 16000, "kHz"), (np.column_stack((good, -good)), 48000, "相消"),
        (np.clip(good * 6, -1, 1), 48000, "削波"),
        (np.sin(2 * np.pi * np.arange(96000) / 48) * 0.8, 48000, "宽带")
    ]:
        response = analyze(client, wav(signal, rate))
        assert response.status_code == 400 and cause in response.json["error"]
    data = analyze(client, wav(good), b"bad", wav(good[:3000])).get_json()
    assert data["files_processed"] == 1 and len(data["warnings"]) == 2
    assert "1.wav" in data["warnings"][0] and "2.wav" in data["warnings"][1]
    assert analyze(client, *([wav(good)] * 10)).json["files_processed"] == 10
    assert analyze(client, *([wav(good)] * 11)).status_code == 400


def test_lossy_and_mixed_rates(client):
    data = analyze(client, wav(pink(44100), 44100, "FLAC"), wav(pink())).json
    assert data["files_processed"] == 2
    data = analyze(client, wav(pink(), fmt="MP3")).json
    assert data["success"] and any("有损" in note for note in data["warnings"])
    y = pink()
    spectrum = np.fft.rfft(y)
    spectrum[np.fft.rfftfreq(len(y), 1/48000) > 15000] = 0
    data = analyze(client, wav(np.fft.irfft(spectrum))).json
    assert data["warnings"] and data["chart_data"]["frequencies"][-1] < 15000
    assert data["eq_31_settings"][-2:] == [0, 0]


def test_index_and_public_assets(client):
    assert client.get("/").status_code == 200
    assert client.get("/app.py").status_code == 404
    for asset in ["layout.css", "controls.css", "app.js", "peak-guard.js", "response.js"]:
        assert client.get("/static/" + asset).status_code == 200
