"""The test sequence sent to all tracks at once.

Every segment is described in a schedule so that the analysis can find it
again later, either live (record/repro) or when the tape is played back in
REPRO or SYNC.
"""
from __future__ import annotations

import math

import numpy as np

from . import config as C
from . import dsp

MARKER_DUR = 0.5
MARKER_F = (300.0, 6000.0)
MARKER_LEVEL = -10.0  # re operating level


def marker(fs):
    return dsp.log_sweep(MARKER_F[0], MARKER_F[1], MARKER_DUR, fs, 0.0, ramp=0.03)


def build_schedule(cfg: dict, kind: str = "full"):
    """List of segment dicts: name, type, t0, dur, freq, level (dB re op), drive ('all'|'odd'|'even'|'none').
    kind: 'full' (record/repro test) or 'sync-crosstalk'."""
    seg = []
    t = 1.0  # pre-roll silence

    def add(name, typ, dur, freq=None, level=None, drive="all", **kw):
        nonlocal t
        d = dict(name=name, type=typ, t0=t, dur=dur, freq=freq, level=level, drive=drive)
        d.update(kw)
        seg.append(d)
        t += dur

    def gap(d):
        nonlocal t
        t += d

    add("marker", "marker", MARKER_DUR, level=MARKER_LEVEL)
    gap(1.0)
    if kind == "sync-crosstalk":
        for f in (1000.0, 10000.0):
            add(f"xt_odd_{f:g}", "crosstalk", 4.0, f, 0.0 if f < 5000 else -10.0, drive="odd")
            gap(0.3)
        gap(0.5)
        return seg, t + 1.0

    add("ref1k", "level", 8.0, 1000.0, 0.0)
    gap(0.3)
    lvl510 = 20 * math.log10(510.0 / cfg["operating_flux"])
    lvl510 = min(lvl510, C.headroom_db(cfg) - 1.0, 10.0)
    add("thd510", "thd", 4.0, 1000.0, round(lvl510, 2))
    gap(0.3)
    add("az10k", "phase", 5.0, 10000.0, -10.0)
    gap(0.3)
    add("flutter", "flutter", 6.0, 3150.0, -10.0)
    gap(0.3)
    sl = cfg["sweep_level_db"]
    for f in cfg["spot_freqs"]:
        add(f"spot_{f:g}", "spot", 1.5, float(f), sl)
    gap(0.3)
    add("sweep", "sweep", 8.0, None, sl, f1=20.0, f2=22000.0)
    gap(0.5)
    for f in cfg["crosstalk_freqs"]:
        lvl = 0.0 if f < 5000 else -10.0
        add(f"xt_odd_{f:g}", "crosstalk", 2.5, float(f), lvl, drive="odd")
        gap(0.2)
        add(f"xt_even_{f:g}", "crosstalk", 2.5, float(f), lvl, drive="even")
        gap(0.2)
    gap(0.5)
    add("noise", "noise", float(cfg["noise_seconds"]), None, None, drive="none")
    gap(0.3)
    add("end", "marker", MARKER_DUR, level=MARKER_LEVEL)
    return seg, t + 1.5


def render(cfg: dict, kind: str = "full"):
    """Return (signal[n, tracks] float32 in dBFS units, schedule, total_seconds)."""
    fs = cfg["samplerate"]
    n_tr = cfg["tracks"]
    schedule, total = build_schedule(cfg, kind)
    n = int(round(total * fs))
    out = np.zeros((n, n_tr), dtype=np.float64)
    trims = np.array([10 ** (-cfg["out_trim_db"][i] / 20) for i in range(n_tr)])
    base = 10 ** ((cfg["line_level_dbu"] - cfg["out_dbu_at_0dbfs"]) / 20)  # op level as amplitude
    for s in schedule:
        i0 = int(round(s["t0"] * fs))
        if s["type"] == "marker":
            x = marker(fs) * 10 ** (s["level"] / 20)
        elif s["type"] == "sweep":
            x = dsp.log_sweep(s["f1"], s["f2"], s["dur"], fs, s["level"])
        elif s["type"] == "noise":
            continue
        else:
            x = dsp.sine(s["freq"], s["dur"], fs, s["level"], ramp=0.02)
        x = x * base
        tracks = range(n_tr)
        if s["drive"] == "odd":
            tracks = range(0, n_tr, 2)      # tracks 1,3,5... (index 0,2,4)
        elif s["drive"] == "even":
            tracks = range(1, n_tr, 2)
        for tr in tracks:
            out[i0:i0 + len(x), tr] += x * trims[tr]
    peak = np.max(np.abs(out))
    if peak > 0.999:
        raise ValueError(
            f"Test signal would clip the interface output (peak {20*np.log10(peak):+.1f} dBFS). "
            "Check line level and the interface's 0 dBFS setting.")
    return out.astype(np.float32), schedule, total
