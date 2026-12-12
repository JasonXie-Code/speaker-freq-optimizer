from io import BytesIO

import numpy as np
import soundfile as sf


def pink(rate=48000, peak=0, seconds=6, highpass=0):
    n = rate * seconds
    f = np.fft.rfftfreq(n, 1 / rate)
    f[0] = 1
    boost = peak * np.exp(-0.5 * (np.log2(f / 1250) / 0.18) ** 2)
    magnitude = 10 ** (boost / 20) / np.sqrt(f * (1 + (highpass/f)**4))
    magnitude[0] = 0
    phase = np.random.default_rng(9).uniform(0, 2 * np.pi, len(f))
    y = np.fft.irfft(magnitude * np.exp(1j * phase))
    return y / np.max(np.abs(y)) * 0.65


def wav(signal, rate=48000, fmt="WAV"):
    data = BytesIO()
    sf.write(data, signal, rate, format=fmt)
    return data.getvalue()
