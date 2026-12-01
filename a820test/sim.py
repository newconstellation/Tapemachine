"""A simulated A820 so the app can be tried (and tested) without the machine.

The simulated machine has deliberate faults on some tracks so the
diagnostics have something to find. Interface levels follow the settings,
so a simulated run exercises the same level math as the real one.
"""
from __future__ import annotations

import numpy as np

from . import dsp

DEFAULT_FAULTS = {
    "gain_db": {7: -1.8, 19: +1.1},          # track (1-based) -> record/repro level error
    "repro_gain_db": {19: +1.0},              # part of the error that is in repro (MRL shows it)
    "hf_corner_hz": {12: 9000.0},             # worn/dirty: early HF roll-off
    "underbias": {5: 3.5},                    # distortion multiplier and HF lift
    "polarity": [21],
    "dead": [9],
    "delay_scatter_us": {18: 22.0},
    "azimuth_tilt_us": 0.9,                   # per-track step, record+repro combined
    "repro_azimuth_tilt_us": 0.5,
    "xt_extra_db": {15: -33.0, 16: -33.0},    # bad crosstalk between 15 and 16
    "hum_db": {3: -52.0},
    "noise_db": -63.0,                         # broadband tape noise re op level (unweighted)
    "noisy": {22: 8.0},                        # +dB noise
    "flutter_pct": 0.025,
}


def _frac_delay(y, d):
    """y(t - d(t)) with d in samples (small, time varying), 16-tap windowed sinc."""
    n = len(y)
    pos = np.arange(n) - d
    i0 = np.floor(pos).astype(np.int64)
    frac = pos - i0
    out = np.zeros(n)
    taps = np.arange(-5, 7)
    win_half = 6.0
    for k in taps:
        idx = np.clip(i0 + k, 0, n - 1)
        x = frac - k
        w = np.sinc(x) * (0.5 + 0.5 * np.cos(np.pi * np.clip(x / win_half, -1, 1)))
        out += y[idx] * w
    return out


class SimA820:
    def __init__(self, cfg, faults=None, seed=1):
        self.cfg = cfg
        self.f = dict(DEFAULT_FAULTS if faults is None else faults)
        self.rng = np.random.default_rng(seed)
        n = cfg["tracks"]
        self.gain = 10 ** (self.rng.normal(0, 0.15, n) / 20)
        for t, g in self.f.get("gain_db", {}).items():
            self.gain[t - 1] *= 10 ** (g / 20)
        self.base_delay = 0.135 + 0.004  # record->repro head gap travel + interface
        self.op_flux = cfg["operating_flux"]

    # level conversion between interface dBFS and "relative to operating level"
    def _out_to_rel(self):
        return 10 ** ((self.cfg["out_dbu_at_0dbfs"] - self.cfg["line_level_dbu"]) / 20)

    def _rel_to_in(self):
        return 10 ** ((self.cfg["line_level_dbu"] - self.cfg["in_dbu_at_0dbfs"]) / 20)

    def track_delay_s(self, tr, repro_only=False):
        n = self.cfg["tracks"]
        tilt = self.f["repro_azimuth_tilt_us"] if repro_only else self.f["azimuth_tilt_us"]
        d = (tr - (n - 1) / 2) * tilt * 1e-6
        d += self.f.get("delay_scatter_us", {}).get(tr + 1, 0.0) * 1e-6 if not repro_only else 0.0
        return d

    def response(self, tr, freqs, repro_only=False):
        """Complex linear transfer per track (no bulk delay)."""
        f = np.asarray(freqs, dtype=np.float64)
        fc = self.f.get("hf_corner_hz", {}).get(tr + 1, 45000.0)
        h = 1 / np.sqrt(1 + (f / fc) ** 4)  # 2nd order magnitude roll-off
        # head bump around 70 Hz and LF roll-off below 30 Hz
        h = h * (1 + 0.12 * np.exp(-((np.log(np.maximum(f, 1) / 70.0)) ** 2) / 0.15))
        h = h * (f ** 2 / (f ** 2 + 14.0 ** 2))
        if (tr + 1) in self.f.get("underbias", {}):
            h = h * (1 + 0.25 * (f / 10000.0) ** 2) ** 0.5
        if repro_only:
            g = 10 ** (self.f.get("repro_gain_db", {}).get(tr + 1, 0.0) / 20)
        else:
            g = self.gain[tr]
        if (tr + 1) in self.f.get("polarity", []):
            g = -g
        if (tr + 1) in self.f.get("dead", []):
            g = 0.0
        return g * h * np.exp(-2j * np.pi * f * self.track_delay_s(tr, repro_only))

    def _thd_k(self, tr):
        a510 = 510.0 / self.op_flux
        k = 0.024 / a510 ** 2  # ~0.6 % H3 at 510 nWb/m
        return k * self.f.get("underbias", {}).get(tr + 1, 1.0)

    def process(self, out, fs, repro_only=False, bulk_delay=None):
        """out: interface output signal [n, tracks] (dBFS units). Returns interface input."""
        out = np.asarray(out, dtype=np.float64)
        n, n_tr = out.shape
        bulk = self.base_delay if bulk_delay is None else bulk_delay
        nb = int(round(bulk * fs))
        n_total = n + nb + int(0.3 * fs)
        rel = out * self._out_to_rel()
        y = np.zeros((n_total, n_tr))
        nfft = 1 << int(np.ceil(np.log2(n_total + 1024)))
        freqs = np.fft.rfftfreq(nfft, 1 / fs)
        t = np.arange(n_total) / fs
        fl = self.f.get("flutter_pct", 0.0) / 100.0
        # flutter: time-varying delay, 4 Hz plus some 0.7 Hz drift
        tau = fl / (2 * np.pi * 4.0) * np.sin(2 * np.pi * 4.0 * t) + \
            0.4 * fl / (2 * np.pi * 0.7) * np.sin(2 * np.pi * 0.7 * t + 1.0)
        for tr in range(n_tr):
            x = rel[:, tr]
            k = self._thd_k(tr)
            x = x - k * x ** 3
            X = np.fft.rfft(x, nfft)
            yt = np.fft.irfft(X * self.response(tr, freqs, repro_only), nfft)
            yt = np.concatenate([np.zeros(nb), yt])[:n_total]
            if fl > 0:
                yt = _frac_delay(yt, tau * fs)
            y[:, tr] = yt
        # crosstalk between adjacent tracks (base -50 dB, flat-ish)
        xt = y.copy()
        for tr in range(n_tr):
            for nb_tr in (tr - 1, tr + 1):
                if 0 <= nb_tr < n_tr:
                    lvl = -50.0
                    pair = self.f.get("xt_extra_db", {})
                    if (tr + 1) in pair and (nb_tr + 1) in pair:
                        lvl = pair[tr + 1]
                    xt[:, tr] += y[:, nb_tr] * 10 ** (lvl / 20)
        y = xt
        # noise and hum
        noise_lin = 10 ** (self.f.get("noise_db", -63.0) / 20)
        fz = np.fft.rfftfreq(nfft, 1 / fs)
        tilt = np.sqrt(np.clip(fz / 1000.0, 0.05, 4.0))
        for tr in range(n_tr):
            extra = self.f.get("noisy", {}).get(tr + 1, 0.0)
            # tape hiss, tilted towards HF a little
            nz = np.fft.irfft(np.fft.rfft(self.rng.normal(0, 1, nfft)) * tilt, nfft)[:n_total]
            nz *= noise_lin * 10 ** (extra / 20) / (np.std(nz) + 1e-12)
            if (tr + 1) in self.f.get("dead", []):
                nz *= 0.03
            y[:, tr] += nz
            h = self.f.get("hum_db", {}).get(tr + 1)
            if h is not None:
                amp = np.sqrt(2) * 10 ** (h / 20)
                y[:, tr] += amp * (np.sin(2 * np.pi * 60 * t) + 0.5 * np.sin(2 * np.pi * 180 * t + 0.3))
        return (y * self._rel_to_in()).astype(np.float32)

    # ---------------------------------------------------------- MRL tape
    def mrl_tape(self, fs, mrl_flux, speed_ips=15.0):
        """Simulated playback of a reference tape (repro head only).
        Returns input signal [n, tracks]."""
        lvl0 = 20 * np.log10(mrl_flux / self.op_flux)  # dB re op level
        prog = [(1000.0, 0.0, 12.0), (None, None, 1.5), (10000.0, -10.0, 10.0), (None, None, 1.5)]
        freqs = [1000, 31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 10000, 12500, 16000, 20000]
        for f in freqs:
            prog += [(float(f), -10.0, 4.0), (None, None, 0.8)]
        speed_err = 1.0012  # this machine plays 0.12 % fast
        parts = []
        for f, lv, d in prog:
            d = d / speed_err
            if f is None:
                parts.append(np.zeros(int(d * fs)))
            else:
                parts.append(dsp.sine(f * speed_err, d, fs, lv + lvl0, ramp=0.02))
        x = np.concatenate([np.zeros(fs)] + parts + [np.zeros(fs)])
        full = np.repeat(x[:, None], self.cfg["tracks"], axis=1)
        # feed through repro-only model; convert to "out" units first
        out_units = full / self._out_to_rel()
        save_noise = self.f.get("noise_db")
        y = self.process(out_units, fs, repro_only=True, bulk_delay=0.0)
        self.f["noise_db"] = save_noise
        return y

    # ---------------------------------------------------------- live meter
    def live_block(self, fs, n, t0, tone, mrl=False):
        """Synthesize an input block for the live meter. tone: dict(freq, level_re_op, tracks) or None."""
        n_tr = self.cfg["tracks"]
        t = t0 + np.arange(n) / fs
        y = self.rng.normal(0, 10 ** (self.f.get("noise_db", -63) / 20), (n, n_tr))
        if tone and tone.get("freq"):
            f = tone["freq"]
            a = 10 ** (tone["level"] / 20)
            drive = tone.get("tracks") or list(range(n_tr))
            for tr in range(n_tr):
                if tr not in drive:
                    continue
                k = self._thd_k(tr)
                h = self.response(tr, [f], repro_only=mrl)[0]
                ph = np.angle(h)
                y[:, tr] += a * abs(h) * np.sin(2 * np.pi * f * t + ph)
                y[:, tr] -= k * a ** 3 / 4 * abs(h) * np.sin(3 * (2 * np.pi * f * t + ph))
        return (y * self._rel_to_in()).astype(np.float32)
