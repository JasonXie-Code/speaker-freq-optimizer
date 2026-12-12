"""图示均衡器拟合及频响预测。"""

import math
import numpy as np

from diagnostics import SpeakerDiagnostics
from measurement import measure_recordings, welch_spectrum


def validate_range(low, high):
    if not 20 <= low <= 1000 <= high <= 20000 or low >= high:
        raise ValueError("低频须为 20–1000 Hz，高频须为 1000–20000 Hz，且低频必须小于高频")


def response_terms(frequencies, centers, q, rate):
    # RBJ 峰值滤波器分子、分母的共同项。使用同一表达式计算优化和最终曲线。
    w = 2 * np.pi * np.asarray(frequencies)[:, None] / rate
    w0 = 2 * np.pi * np.asarray(centers)[None, :] / rate
    return (np.cos(w) - np.cos(w0)) ** 2, (np.sin(w) * np.sin(w0) / (2 * q)) ** 2


def band_response(terms, gains):
    x, y = terms
    amplitude = 10 ** (np.asarray(gains, dtype=float) / 20)
    return 10 * np.log10((x + y * amplitude) / (x + y / amplitude))


class AdvancedPinkNoiseAnalyzer(SpeakerDiagnostics):
    def __init__(self, sample_rate=48000):
        self.sample_rate = sample_rate

        # 标准15段EQ频率点 (Hz) - 精确Q值
        self.eq_15_freqs = [25, 40, 63, 100, 160, 250, 400, 630, 1000, 1600, 2500, 4000, 6300, 10000, 16000]
        self.eq_15_q_factor = 2.15

        # 标准31段EQ频率点 (Hz) - 精确Q值
        self.eq_31_freqs = [20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500,
                           630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300,
                           8000, 10000, 12500, 16000, 20000]
        self.eq_31_q_factor = 4.31

        # 5频段分析定义
        self.frequency_bands = {
            'sub_bass': {'range': (20, 60), 'name': '超低频', 'critical_freqs': [25, 31.5, 40, 50]},
            'bass': {'range': (60, 250), 'name': '低频', 'critical_freqs': [63, 80, 100, 125, 160, 200]},
            'midrange': {'range': (250, 2000), 'name': '中频', 'critical_freqs': [250, 315, 400, 500, 630, 800, 1000, 1250, 1600]},
            'treble': {'range': (2000, 8000), 'name': '高频', 'critical_freqs': [2000, 2500, 3150, 4000, 5000, 6300]},
            'air': {'range': (8000, 20000), 'name': '超高频', 'critical_freqs': [8000, 10000, 12500, 16000, 20000]}
        }

    def measure(self, sources):
        grid = np.unique(np.r_[np.geomspace(20, 20000, 481), self.eq_31_freqs, self.eq_15_freqs])
        return measure_recordings(sources, grid)

    def compute_spectrum(self, audio_data, nperseg=65536):
        samples = np.asarray(audio_data).reshape(-1, 1)
        size = min(nperseg, len(samples))
        if size < 2:
            raise ValueError("录音太短")
        blocks = (samples[i:i + size] for i in range(0, len(samples) - size + 1, size // 2))
        f, db = welch_spectrum(blocks, self.sample_rate, size)
        keep = (f >= 20) & (f <= 20000)
        return f[keep], db[keep]

    @staticmethod
    def get_theoretical_pink_noise_spectrum(freqs):
        return -10 * np.log10(np.asarray(freqs) / 1000)

    @staticmethod
    def normalize_spectrum(freqs, spectrum, reference_freq=1000):
        return np.asarray(spectrum) - np.interp(reference_freq, freqs, spectrum)

    def calculate_biquad_peaking_response(self, frequency, center_freq, Q, gain_db):
        if not all(map(math.isfinite, (frequency, center_freq, Q, gain_db))) or Q <= 0:
            return 0.0
        terms = response_terms([frequency], [center_freq], Q, self.sample_rate)
        return float(band_response(terms, [gain_db])[0, 0])

    def apply_eq_precise(self, freqs, spectrum, eq_freqs, eq_gains, is_31_band=False):
        q = self.eq_31_q_factor if is_31_band else self.eq_15_q_factor
        terms = response_terms(freqs, eq_freqs, q, self.sample_rate)
        response = band_response(terms, eq_gains).sum(axis=1)
        return spectrum + response, response

    @staticmethod
    def calculate_frequency_limits(freqs, spectrum, threshold_db=-6):
        ref = np.argmin(np.abs(freqs - 1000))
        above = spectrum >= spectrum[ref] + threshold_db
        low = np.flatnonzero(above & (freqs < 1000))
        high = np.flatnonzero(~above[ref:])
        return (float(freqs[low[0]]) if low.size else None,
                float(freqs[ref + high[0] - 1] if high.size else freqs[-1]))

    def _fit(self, freqs, error, centers, q, low, high, smooth):
        """分别拟合每套串联滤波器，仅将范围内的滑块作为变量。"""
        centers = np.asarray(centers)
        active = (centers >= max(low, freqs[0])) & (centers <= min(high, freqs[-1]))
        inside = (freqs >= low) & (freqs <= high)
        settings = np.zeros(len(centers))
        if not np.any(active) or not np.any(inside):
            return settings

        bands = centers[active]
        terms = response_terms(freqs[inside], bands, q, self.sample_rate)
        target = -error[inside]
        gains = np.zeros(len(bands))
        # 岭正则抑制过拟合。平滑模式对 400 Hz 以上相邻频段的二阶差分另加惩罚。
        identity = np.eye(len(bands))
        penalty = 0.3 * identity
        if smooth:
            curvature = np.diff(identity[bands >= 400], n=2, axis=0)
            penalty = np.vstack((penalty, 1.5 * curvature))
        for _ in range(6):
            response = band_response(terms, gains)
            residual = target - response.sum(axis=1)
            jacobian = (band_response(terms, gains + 0.01) - response) / 0.01
            # 某一段触及 ±12 dB 后，重新求解剩余频段，避免用不可实现的增益预测邻段。
            design = np.vstack((jacobian, penalty))
            rhs = np.r_[residual, -penalty @ gains]
            free = np.ones(len(bands), dtype=bool)
            step = np.zeros_like(gains)
            while np.any(free):
                remaining = rhs - design[:, ~free] @ step[~free]
                step[free] = np.linalg.lstsq(design[:, free], remaining, rcond=None)[0]
                proposal = gains + step
                excess = np.where(free, np.abs(proposal) - 12, 0)
                if excess.max() <= 0:
                    break
                idx = np.argmax(excess)
                step[idx] = np.sign(proposal[idx]) * 12 - gains[idx]
                free[idx] = False
            updated = np.clip(gains + step, -12, 12)
            change = np.max(np.abs(updated - gains))
            gains = updated
            if change < 0.01:
                break
        settings[active] = gains.round(1)
        return settings

    def calculate_smart_eq_suggestions(self, freqs, measured_spectrum, reference_spectrum,
                                       target_low_freq=20, target_high_freq=20000,
                                       enable_midrange_smoothing=True):
        validate_range(target_low_freq, target_high_freq)
        error = np.asarray(measured_spectrum) - reference_spectrum
        options = target_low_freq, target_high_freq, enable_midrange_smoothing
        eq15 = self._fit(freqs, error, self.eq_15_freqs, self.eq_15_q_factor, *options)
        eq31 = self._fit(freqs, error, self.eq_31_freqs, self.eq_31_q_factor, *options)
        return eq15, eq31, measured_spectrum, np.abs(eq15) >= 12, np.abs(eq31) >= 12

    def calculate_eq_with_frequency_limits(self, freqs, measured_spectrum, target_spectrum,
                                           target_low_freq, target_high_freq, enable_smoothing=True):
        return self.calculate_smart_eq_suggestions(
            freqs, measured_spectrum, target_spectrum, target_low_freq, target_high_freq,
            enable_smoothing)[:2]

    calculate_eq_with_frequency_limits_fixed = calculate_eq_with_frequency_limits

    def optimize(self, freqs, diff, low=20, high=20000, smooth=True):
        eq15, eq31, _, clipped15, clipped31 = self.calculate_smart_eq_suggestions(
            freqs, diff, np.zeros_like(diff), low, high, smooth)
        reference = self.get_theoretical_pink_noise_spectrum(freqs)
        chart = dict(frequencies=freqs.tolist(), measured_spectrum_diff=diff.tolist(),
                     reference_spectrum=reference.tolist(),
                     original_measured_spectrum=(diff + reference).tolist())
        result = dict(success=True, eq_suggestions={}, chart_data=chart, frequency_limits={},
                      target_frequency_range=dict(low=low, high=high), optimization_stats={},
                      sample_rate=self.sample_rate, smoothing_enabled=smooth,
                      algorithm_used="smoothed" if smooth else "precise")
        for count, centers, gains, clipped in [(15, self.eq_15_freqs, eq15, clipped15),
                                                (31, self.eq_31_freqs, eq31, clipped31)]:
            key = f"eq_{count}"
            curve, _ = self.apply_eq_precise(freqs, diff, centers, gains, count == 31)
            lower, upper = self.calculate_frequency_limits(freqs, curve)
            result["frequency_limits"][key] = dict(low=lower, high=upper)
            result["eq_suggestions"][key] = [
                dict(freq=f"{hz:g}Hz", adjustment=f"{db:+.1f}dB") for hz, db in zip(centers, gains)]
            result[key + "_q_factor"] = getattr(self, key + "_q_factor")
            result[key + "_clipped"] = clipped.tolist()
            result[key + "_settings"] = gains.tolist()
            result[key + "_applied_diff"] = chart[key + "_applied_diff"] = curve.tolist()
            result["optimization_stats"][key + "_active_bands"] = int(np.count_nonzero(gains))
            result["optimization_stats"][key + "_max_correction"] = float(np.max(np.abs(gains)))
        return result

    def process_audio_files(self, file_paths):
        f, diff, count, notes = self.measure([(str(path), path) for path in file_paths])
        result = self.optimize(f, diff)
        result.update(result["chart_data"])
        result.update(files_processed=count, warnings=notes, frequency_data=f.tolist(),
                      eq_15_suggestions=result["eq_15_settings"],
                      eq_31_suggestions=result["eq_31_settings"],
                      speaker_issues=self.analyze_speaker_issues_5_bands(f, diff))
        return result
