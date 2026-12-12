"""以原始采样率估计功率谱，再将各录音对齐到同一对数频率轴。"""

import numpy as np
import soundfile as sf


class InvalidRecording(ValueError):
    """录音无法用于宽带频响测量。"""


def welch_spectrum(blocks, rate, length):
    # 周期 Hann 窗，50% 重叠。逐块累积功率，长文件也只保留一个分析窗。
    window = np.hanning(length + 1)[:-1]
    power = np.zeros(length // 2 + 1)
    energy = mono_energy = clipped = samples = count = 0
    for block in blocks:
        if block.shape[0] != length:
            break
        if not np.isfinite(block).all():
            raise InvalidRecording("音频含有无效采样值")
        clipped += np.count_nonzero(np.abs(block) >= 0.9999)
        samples += block.size
        block = block.astype(float)
        block -= block.mean(axis=0)
        energy += np.mean(block ** 2)
        mono = block.mean(axis=1)
        mono_energy += np.mean(mono ** 2)
        power += np.abs(np.fft.rfft(window * mono)) ** 2
        count += 1

    if not count or energy / count < 1e-10:
        raise InvalidRecording("录音静音或电平过低，请检查麦克风")
    if clipped / samples >= 0.001:
        raise InvalidRecording("录音存在明显削波，请降低录音增益")
    if mono_energy < 0.01 * energy:
        raise InvalidRecording("声道合并后信号相消，请检查极性或使用单声道录音")

    power *= 2 / (rate * np.dot(window, window) * count)
    frequencies = np.fft.rfftfreq(length, 1 / rate)
    keep = (frequencies >= 15) & (frequencies <= 22000)
    return frequencies[keep], 10 * np.log10(np.maximum(power[keep], 1e-30))


def smooth_difference(frequencies, spectrum, grid):
    # 先除以粉红噪声的 1/f 功率参考，在倍频程窗口内平均，避免平滑改变目标斜率。
    relative_power = frequencies * np.power(10.0, spectrum / 10)
    relative_power /= np.max(relative_power)
    widths = 2 ** (1 / (2 * np.select([grid < 100, grid < 400], [6, 5], default=4)))
    left = np.searchsorted(frequencies, grid / widths)
    right = np.searchsorted(frequencies, grid * widths, side="right")
    sums = np.r_[0, np.cumsum(relative_power)]
    mean = (sums[right] - sums[left]) / np.maximum(right - left, 1)
    result = 10 * np.log10(np.maximum(mean, 1e-20))
    return result - np.interp(1000, grid, result)


def measure_file(source, grid):
    try:
        with sf.SoundFile(source) as recording:
            rate = recording.samplerate
            if not 44100 <= rate <= 384000:
                raise InvalidRecording("请使用 44.1–384 kHz 的录音，推荐 48 kHz WAV")
            if len(recording) < rate:
                raise InvalidRecording("录音不足 1 秒，建议录制至少 10 秒粉红噪声")
            if recording.channels > 8:
                raise InvalidRecording("请使用不超过 8 声道的录音")
            # 在 48 kHz 下使用 65536 点，短录音保持至少一秒的时间窗。
            length = min(len(recording), round(65536 * rate / 48000))
            blocks = recording.blocks(blocksize=length, overlap=length // 2,
                                      dtype="float32", always_2d=True)
            f, db = welch_spectrum(blocks, rate, length)
            lossy = recording.format in ("MP3", "OGG")
    except InvalidRecording:
        raise
    except (RuntimeError, OSError, TypeError, ValueError) as exc:
        raise InvalidRecording("文件损坏或格式不支持，请换用 WAV 或 FLAC") from exc

    mid = db[(f >= 250) & (f <= 4000)]
    if np.max(db) - np.median(mid) > 65:
        raise InvalidRecording("有效宽带信号不足，请使用粉红噪声录音")
    diff = smooth_difference(f, db, grid)
    warnings = []
    if lossy:
        warnings.append("有损编码可能改变频响，建议使用无损录音")
    # 保守识别陡峭的编码/采集低通，排除跨过截止点的平滑窗口。
    edges = np.arange(6000, 20001, 250)
    levels = np.array([np.median(db[(f >= x) & (f < x + 250)]) for x in edges])
    cliff = np.flatnonzero((levels[2:] - levels[:-2] < -25) &
                           (levels[2:] < np.median(mid) - 38))
    ceiling = 20000
    if cliff.size:
        ceiling = int(edges[cliff[0]] / 2 ** (1 / 8))
        warnings.append(f"录音高频出现陡降，仅分析至 {ceiling} Hz")
    return diff, ceiling, warnings


def measure_recordings(sources, grid):
    spectra, warnings = [], []
    ceiling = 20000
    for name, source in sources:
        try:
            diff, limit, notes = measure_file(source, grid)
        except InvalidRecording as exc:
            warnings.append(f"{name} 已跳过，{exc}")
            continue
        ceiling = min(ceiling, limit)
        spectra.append(diff)
        warnings.extend(f"{name} 提示，{note}" for note in notes)
    if not spectra:
        raise InvalidRecording("；".join(warnings) or "没有可分析的录音")
    valid = grid <= ceiling
    return grid[valid], np.mean(spectra, axis=0)[valid], len(spectra), warnings
