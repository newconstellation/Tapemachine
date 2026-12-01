"""Measurement primitives (numpy only)."""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), EPS))


def rms_to_dbfs(rms):
    """dB re a full-scale sine (a full-scale sine has RMS 1/sqrt(2) -> 0 dBFS)."""
    return db(np.asarray(rms) * np.sqrt(2))


def sine(freq, dur, fs, dbfs=0.0, ramp=0.01, phase=0.0):
    n = int(round(dur * fs))
    t = np.arange(n) / fs
    x = 10 ** (dbfs / 20) * np.sin(2 * np.pi * freq * t + phase)
    return apply_ramp(x, fs, ramp)


def apply_ramp(x, fs, ramp=0.01):
    r = min(int(ramp * fs), len(x) // 2)
    if r > 0:
        w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, r))
        x[:r] *= w
        x[-r:] *= w[::-1]
    return x


def log_sweep(f1, f2, dur, fs, dbfs=0.0, ramp=0.02):
    n = int(round(dur * fs))
    t = np.arange(n) / fs
    k = np.log(f2 / f1)
    x = 10 ** (dbfs / 20) * np.sin(2 * np.pi * f1 * dur / k * (np.exp(t / dur * k) - 1))
    return apply_ramp(x, fs, ramp)


def bh_window(n):
    a0, a1, a2, a3 = 0.35875, 0.48829, 0.14128, 0.01168
    k = np.arange(n) / max(n - 1, 1)
    return a0 - a1 * np.cos(2 * np.pi * k) + a2 * np.cos(4 * np.pi * k) - a3 * np.cos(6 * np.pi * k)


class Spectrum:
    """Windowed one-sided spectrum of a 1-D or 2-D (samples x channels) block."""

    def __init__(self, x, fs):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        self.n = x.shape[0]
        self.fs = fs
        w = bh_window(self.n)
        self.wsum2 = np.sum(w ** 2)
        X = np.fft.rfft(x * w[:, None], axis=0)
        self.p = 2.0 * np.abs(X) ** 2 / (self.n * self.wsum2)  # power per bin (RMS^2)
        self.p[0] /= 2
        self.freqs = np.fft.rfftfreq(self.n, 1 / fs)
        self.df = fs / self.n

    def band_rms(self, f_lo, f_hi):
        m = (self.freqs >= f_lo) & (self.freqs <= f_hi)
        return np.sqrt(np.sum(self.p[m], axis=0))

    def tone_rms(self, f, rel_bw=0.03, min_bins=4):
        half = max(f * rel_bw, min_bins * self.df)
        return self.band_rms(f - half, f + half)

    def weighted_rms(self, weights_fn, f_lo=22.4, f_hi=22400):
        m = (self.freqs >= f_lo) & (self.freqs <= f_hi)
        w = weights_fn(self.freqs[m]) ** 2
        return np.sqrt(np.sum(self.p[m] * w[:, None], axis=0))

    def peak_freq(self, f_guess, rel_bw=0.05):
        """Interpolated peak frequency near f_guess for each channel."""
        half = max(f_guess * rel_bw, 6 * self.df)
        m = np.where((self.freqs >= f_guess - half) & (self.freqs <= f_guess + half))[0]
        out = []
        for c in range(self.p.shape[1]):
            seg = self.p[m, c]
            i = int(np.argmax(seg))
            k = m[i]
            if 0 < i < len(seg) - 1:
                a, b, g = (np.log(self.p[k - 1, c] + EPS), np.log(self.p[k, c] + EPS),
                           np.log(self.p[k + 1, c] + EPS))
                d = 0.5 * (a - g) / (a - 2 * b + g) if (a - 2 * b + g) != 0 else 0.0
            else:
                d = 0.0
            out.append((k + d) * self.df)
        return np.array(out)


def a_weighting(f):
    f = np.asarray(f, dtype=np.float64)
    f2 = f ** 2
    ra = (12194 ** 2 * f2 ** 2) / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2))
                                    * (f2 + 12194 ** 2))
    return ra * 10 ** (2.0 / 20)


def tone_phasor(x, fs, f):
    """Complex amplitude of frequency f (exact, not bin-limited) per channel, Hann windowed."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n = x.shape[0]
    t = np.arange(n) / fs
    w = np.hanning(n)
    ref = np.exp(-2j * np.pi * f * t) * w
    return 2 * (ref @ x) / np.sum(w)


def xcorr_delay(sig, ref, max_lag):
    """Delay (samples, fractional) and sign of ref inside sig using FFT cross-correlation.
    sig: (n, ch) array; ref: 1-D. Returns arrays (delay, peak_value_signed, quality)."""
    sig = np.asarray(sig, dtype=np.float64)
    if sig.ndim == 1:
        sig = sig[:, None]
    n = sig.shape[0] + len(ref)
    nfft = 1 << int(np.ceil(np.log2(n)))
    R = np.conj(np.fft.rfft(ref, nfft))
    S = np.fft.rfft(sig, nfft, axis=0)
    cc = np.fft.irfft(S * R[:, None], nfft, axis=0)[: max_lag + 1]
    delays, peaks, quality = [], [], []
    eref = np.sqrt(np.sum(ref ** 2))
    for c in range(sig.shape[1]):
        a = np.abs(cc[:, c])
        i = int(np.argmax(a))
        if 0 < i < len(a) - 1:
            y0, y1, y2 = a[i - 1], a[i], a[i + 1]
            den = y0 - 2 * y1 + y2
            d = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        else:
            d = 0.0
        delays.append(i + d)
        peaks.append(cc[i, c])
        seg = sig[i: i + len(ref), c]
        es = np.sqrt(np.sum(seg ** 2)) + EPS
        quality.append(abs(cc[i, c]) / (eref * es + EPS))
    return np.array(delays), np.array(peaks), np.array(quality)


def inst_freq(x, fs, f0, smooth_hz=200.0):
    """Instantaneous frequency of a tone near f0 (FFT Hilbert, band-limited)."""
    n = len(x)
    X = np.fft.fft(x)
    f = np.fft.fftfreq(n, 1 / fs)
    band = (f > f0 * 0.7) & (f < f0 * 1.3)
    H = np.zeros(n)
    H[band] = 2.0
    z = np.fft.ifft(X * H)
    ph = np.unwrap(np.angle(z))
    fi = np.diff(ph) * fs / (2 * np.pi)
    # moving average to ~smooth_hz bandwidth
    k = max(1, int(fs / smooth_hz))
    kern = np.ones(k) / k
    return np.convolve(fi, kern, mode="valid")


def flutter_weighting(f):
    """Approximation of the DIN 45507 / IEC 386 weighting curve (peak 0 dB at 4 Hz),
    built from 2nd order band-pass shapes. Approximate: good enough for diagnosis."""
    f = np.asarray(f, dtype=np.float64)
    f0 = 4.0
    q = 0.55
    s = 1j * f / f0
    h = (s / q) / (s ** 2 + s / q + 1)
    return np.abs(h)


def smooth_to_grid(freqs, power_lin, grid, frac=12):
    """Average linear power over 1/frac-octave bands centred on each grid frequency."""
    c = np.concatenate([[0.0], np.cumsum(power_lin)])
    lo = np.searchsorted(freqs, grid * 2 ** (-0.5 / frac))
    hi = np.searchsorted(freqs, grid * 2 ** (0.5 / frac))
    lo = np.minimum(lo, len(freqs) - 1)
    hi = np.minimum(np.maximum(hi, lo + 1), len(freqs))
    return 10 * np.log10((c[hi] - c[lo]) / (hi - lo) + EPS)
