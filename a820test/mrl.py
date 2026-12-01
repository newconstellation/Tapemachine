"""Read back a reference (MRL) tape.

The tape is played while we record all tracks. Tone sections are found
automatically, so any MRL layout works: the first long tone near 1 kHz (or
700 Hz) is taken as the reference level section, long tones at 8 kHz and
above as azimuth sections, and the rest as the frequency series.
"""
from __future__ import annotations

import datetime as _dt
import math

import numpy as np

from . import config as C
from . import dsp
from . import standards as ST

BLOCK_S = 0.1
NOMINAL = [20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 700, 800,
           1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 14000, 16000,
           18000, 20000, 22000]


def find_tones(rec, fs, min_dur=0.8):
    """Return list of (start_sample, end_sample, freq_hz) tone sections."""
    n, n_tr = rec.shape
    bl = int(BLOCK_S * fs)
    nb = n // bl
    if nb < 3:
        return []
    energy = np.sqrt(np.mean(rec.astype(np.float64) ** 2, axis=0))
    refs = list(np.argsort(energy)[::-1][:3])
    w = np.hanning(bl)
    freqs = np.fft.rfftfreq(bl, 1 / fs)
    blocks = []
    for b in range(nb):
        seg = rec[b * bl:(b + 1) * bl, refs].astype(np.float64)
        X = np.abs(np.fft.rfft(seg * w[:, None], axis=0)) ** 2
        Xs = X.sum(axis=1)
        k = int(np.argmax(Xs[1:])) + 1
        tot = Xs[1:].sum() + 1e-30
        frac = Xs[max(k - 3, 1):k + 4].sum() / tot
        lvl = 10 * np.log10(tot / bl + 1e-30)
        blocks.append((freqs[k], frac, lvl))
    peak_lvl = max(b[2] for b in blocks)
    secs = []
    cur = None
    for i, (f, frac, lvl) in enumerate(blocks):
        tonal = frac > 0.6 and lvl > peak_lvl - 45 and f > 15
        if tonal and cur and abs(f - cur[2]) <= max(0.04 * cur[2], 2 * fs / bl):
            cur[1] = i
            cur[3].append(f)
        else:
            if cur and (cur[1] - cur[0] + 1) * BLOCK_S >= min_dur:
                secs.append(cur)
            cur = [i, i, f, [f]] if tonal else None
    if cur and (cur[1] - cur[0] + 1) * BLOCK_S >= min_dur:
        secs.append(cur)
    out = []
    for a, b, f, fl in secs:
        out.append(((a + 2) * bl, (b - 1) * bl, float(np.median(fl))))
    return [s for s in out if s[1] - s[0] > 0.4 * fs]


def nominal(f, speed_ratio=1.0):
    g = f / speed_ratio
    return min(NOMINAL, key=lambda x: abs(math.log(x / g)))


def analyze(rec, cfg, mrl_flux, fs=None, ref_freq=None, series_level_db=None):
    fs = fs or cfg["samplerate"]
    n_tr = cfg["tracks"]
    op = cfg["operating_flux"]
    expected = ST.db_between(mrl_flux, op)  # where the ref section should read, re op level
    tones = find_tones(rec, fs)
    if not tones:
        raise RuntimeError("No tone sections found. Check the routing and that the tape was playing in REPRO.")

    def to_op(dbfs):
        return np.array([C.in_db_re_op(cfg, float(v), i) for i, v in enumerate(dbfs)])

    # reference section: longest early tone between 600 and 1100 Hz
    cands = [t for t in tones if 600 <= t[2] <= 1100 and (t[1] - t[0]) > 2 * fs]
    if ref_freq:
        cands = [t for t in tones if abs(t[2] / ref_freq - 1) < 0.05] or cands
    if not cands:
        cands = [max(tones, key=lambda t: t[1] - t[0])]
    ref = cands[0]
    rf_nom = ref_freq or nominal(ref[2])
    speed_ratio = ref[2] / rf_nom
    sections = []
    for a, b, f in tones:
        x = rec[a:b].astype(np.float64)
        sp = dsp.Spectrum(x, fs)
        fpk = float(np.median(sp.peak_freq(f)))
        lv = to_op(dsp.rms_to_dbfs(sp.tone_rms(fpk, rel_bw=0.02)))
        sections.append(dict(start_s=a / fs, dur_s=(b - a) / fs, freq=fpk,
                             nominal=nominal(fpk, speed_ratio), level=lv.tolist(),
                             phasor=dsp.tone_phasor(x, fs, fpk)))
    ref_sec = next(s for s in sections if abs(s["start_s"] - ref[0] / fs) < 1e-6)
    speed_ratio = ref_sec["freq"] / rf_nom
    for s in sections:
        s["nominal"] = nominal(s["freq"], speed_ratio)
    ref_lv = np.array(ref_sec["level"])
    alive = ref_lv > expected - 30
    live = [i for i in range(n_tr) if alive[i]]
    tracks = [dict(track=i + 1, alive=bool(alive[i])) for i in range(n_tr)]
    checks = []
    g = cfg["guidelines"]

    def check(track, test, value, limit, status, unit="", note=""):
        checks.append(dict(track=track, test=test, value=value, limit=limit, status=status, unit=unit, note=note))

    ref_i = live[0] if live else 0
    pol = np.ones(n_tr)
    for i in live:
        # on tape no track can be 250 us away from the others at 1 kHz: a half-cycle means inverted polarity
        if abs(np.angle(ref_sec["phasor"][i] / ref_sec["phasor"][ref_i])) > np.pi / 2:
            pol[i] = -1
    if (pol[live] < 0).sum() > len(live) / 2:
        pol = -pol
    for i in range(n_tr):
        dev = float(ref_lv[i] - expected)
        tracks[i]["level_db"] = dev
        tracks[i]["polarity"] = int(pol[i])
        if alive[i] and pol[i] < 0:
            check(i + 1, "Polarity", -1, "+", "fail", "", "Inverted relative to the other tracks")
        if not alive[i]:
            check(i + 1, "Signal present", dev, "", "fail", "dB", "No signal from reference tape")
            continue
        st = "pass" if abs(dev) <= g["level_pass_db"] else ("warn" if abs(dev) <= g["level_warn_db"] else "fail")
        check(i + 1, "Repro level (ref. section)", dev, f"±{g['level_pass_db']} / ±{g['level_warn_db']}", st, "dB",
              f"expected {expected:+.1f} dB re op. level for a {mrl_flux:.0f} nWb/m tape")

    # azimuth: long HF sections after the reference
    glob = dict(mrl_flux=mrl_flux, expected_db=expected, speed_ratio=speed_ratio,
                speed_error_pct=(speed_ratio - 1) * 100, ref_freq=rf_nom,
                sections=[dict(freq=s["freq"], nominal=s["nominal"], start_s=s["start_s"], dur_s=s["dur_s"])
                          for s in sections])
    ref_i = next((i for i in live if pol[i] > 0), ref_i)
    med_dur = float(np.median([s["dur_s"] for s in sections]))
    az = [s for s in sections if s["nominal"] >= 8000 and s["dur_s"] >= max(2.5, 1.5 * med_dur)
          and s["start_s"] > ref_sec["start_s"]]
    if az and len(live) >= 3:
        s = max(az, key=lambda s: s["dur_s"])
        p1, ph = ref_sec["phasor"] * pol, s["phasor"] * pol
        t_us = np.full(n_tr, np.nan)
        for i in live:
            t1 = -np.angle(p1[i] / p1[ref_i]) / (2 * np.pi * ref_sec["freq"]) * 1e6
            th = -np.angle(ph[i] / ph[ref_i]) / (2 * np.pi * s["freq"]) * 1e6
            per = 1e6 / s["freq"]
            t_us[i] = th + round((t1 - th) / per) * per
        lv = np.array(live)
        pos = np.arange(n_tr)
        A = np.vstack([pos[lv] - pos[lv].mean(), np.ones(len(lv))]).T
        coef, *_ = np.linalg.lstsq(A, t_us[lv], rcond=None)
        res = t_us[lv] - A @ coef
        keep = np.abs(res) < max(3 * np.median(np.abs(res)) + 1.0, 2.0)
        if keep.sum() >= 3:
            coef, *_ = np.linalg.lstsq(A[keep], t_us[lv][keep], rcond=None)
        outer = coef[0] * (n_tr - 1)
        v = cfg["speed_ips"] * 25.4 / 1e6
        ang = math.degrees(math.atan(v * coef[0] / cfg["track_pitch_mm"])) * 60
        fit = (pos - pos[lv].mean()) * coef[0] + coef[1]
        glob.update(azimuth_outer_us=float(outer), azimuth_arcmin=float(ang), azimuth_freq=s["freq"],
                    timing_fit=[float(x - fit[ref_i]) for x in fit], f10=s["freq"], ref_track=ref_i + 1)
        st = "pass" if abs(outer) <= g["azimuth_pass_us"] else ("warn" if abs(outer) <= g["azimuth_warn_us"] else "fail")
        check(None, f"Repro azimuth (track 1 vs {n_tr})", float(outer),
              f"±{g['azimuth_pass_us']} / ±{g['azimuth_warn_us']}", st, "µs", f"{ang:+.2f} arcmin, at {s['nominal']:g} Hz")
        for i in live:
            tracks[i]["timing_us"] = float(t_us[i] - t_us[ref_i])
            tracks[i]["timing_residual_us"] = float(t_us[i] - t_us[ref_i] - (fit[i] - fit[ref_i]))
            r = tracks[i]["timing_residual_us"]
            check(i + 1, "Timing scatter (repro)", r, f"±{g['phase_pass_us']} / ±{g['phase_warn_us']}",
                  "pass" if abs(r) <= g["phase_pass_us"] else ("warn" if abs(r) <= g["phase_warn_us"] else "fail"), "µs")

    # frequency series: sections after the azimuth section(s), relative to the 1 kHz inside the series
    after = ref_sec["start_s"] + ref_sec["dur_s"]
    if az:
        after = max(s["start_s"] + s["dur_s"] for s in az)
    series = [s for s in sections if s["start_s"] >= after - 0.01]
    ref_in_series = next((s for s in series if s["nominal"] in (1000, 700)), None)
    if ref_in_series is not None:
        base = np.array(ref_in_series["level"])
    else:
        lvl = series_level_db if series_level_db is not None else -10.0
        base = ref_lv + lvl
    resp = {}
    for s in series:
        resp.setdefault(s["nominal"], np.array(s["level"]) - base)
    for i in range(n_tr):
        tracks[i]["response"] = {f"{f:g}": float(v[i]) for f, v in sorted(resp.items())}
    for i in live:
        worst = None
        for f, v in resp.items():
            tol = ST.freq_tolerance_at(f, cfg["speed_ips"], "repro")
            if tol is None:
                continue
            dev = float(v[i])
            if f < 200:
                continue  # fringing on full-track tapes: LF shown but not judged
            over = max(dev - tol[1], tol[0] - dev, 0)
            if worst is None or over > worst[0]:
                worst = (over, f, dev, tol)
        if worst:
            over, f, dev, tol = worst
            check(i + 1, "Frequency response (worst point)", dev, f"{tol[0]:+g}/{tol[1]:+g} dB at {f:g} Hz",
                  "pass" if over == 0 else ("warn" if over <= 0.5 else "fail"), "dB", f"at {f:g} Hz")

    sp_err = (speed_ratio - 1) * 100
    check(None, "Tape speed (vs. reference tape)", sp_err, f"±{ST.SPEED_DEVIATION_MAX_PCT}%",
          "pass" if abs(sp_err) <= ST.SPEED_DEVIATION_MAX_PCT else "fail", "%",
          "includes any speed error of the machine that recorded the reference tape")
    # flutter on the longest 3150 Hz section, else on the reference section
    fsec = [s for s in sections if s["nominal"] == 3150 and s["dur_s"] > 3] or [ref_sec]
    s = max(fsec, key=lambda s: s["dur_s"])
    from .analysis import flutter as _flutter
    a = int(s["start_s"] * fs)
    b = a + int(s["dur_s"] * fs)
    fl = _flutter(rec[a:b, ref_i].astype(np.float64), fs, s["freq"])
    glob["flutter"] = fl
    lim = ST.FLUTTER_MAX_PCT[cfg["speed_ips"]]
    check(None, "Wow & flutter (approx. DIN weighted peak)", fl["weighted_peak_pct"], f"≤{lim}%",
          "pass" if fl["weighted_peak_pct"] <= lim else ("warn" if fl["weighted_peak_pct"] <= 1.5 * lim else "fail"),
          "%", f"measured on {s['nominal']:g} Hz; approximate")

    return dict(
        meta=dict(created=_dt.datetime.now().isoformat(timespec="seconds"), mode="mrl",
                  mode_label="Reference tape (MRL) playback, repro head", speed_ips=cfg["speed_ips"],
                  eq=cfg["eq"], operating_flux=op, operating_label=ST.flux_label(op),
                  line_level_dbu=cfg["line_level_dbu"], tape=cfg["tape"], tracks=n_tr, samplerate=fs,
                  mrl_flux=mrl_flux, interface_calibrated=cfg.get("interface_calibrated", False),
                  simulated=bool(cfg.get("simulate")), nr_system=cfg.get("nr_system", "none"),
                  nr_in_circuit=False),
        tracks=tracks, globals=glob, checks=checks, guidelines=dict(cfg["guidelines"]))
