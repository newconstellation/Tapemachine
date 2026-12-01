"""Analysis of a recorded test sequence (live record/repro, tape playback in
REPRO or SYNC, interface loopback, or the A820's INPUT mode)."""
from __future__ import annotations

import datetime as _dt
import math

import numpy as np

from . import config as C
from . import dsp
from . import sequence as S
from . import standards as ST

MODES = {
    "repro": "Record / reproduce (live, repro head)",
    "playback": "Tape playback in REPRO (sequence recorded earlier)",
    "sync": "Tape playback in SYNC (sequence recorded earlier)",
    "input": "A820 INPUT mode (line amplifiers only)",
    "loopback": "Interface loopback (cable out to in, no A820)",
}

DEAD_DB = -30.0


def _status(value, pass_lim, warn_lim, higher_is_better=False):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "na"
    if higher_is_better:
        return "pass" if value >= pass_lim else ("warn" if value >= warn_lim else "fail")
    v = abs(value)
    return "pass" if v <= pass_lim else ("warn" if v <= warn_lim else "fail")


def locate(rec, fs, schedule, search_s=None):
    """Find start (and end) marker per track. Returns dict with offset samples per track,
    global offset, time scale, polarity."""
    mk = S.marker(fs)
    n, n_tr = rec.shape
    m_start = next(s for s in schedule if s["name"] == "marker")
    m_end = next((s for s in schedule if s["name"] == "end"), None)
    energy = np.sqrt(np.mean(rec.astype(np.float64) ** 2, axis=0))
    order = np.argsort(energy)[::-1][:3]
    lim = n - len(mk) - 1 if search_s is None else min(n - len(mk) - 1, int(search_s * fs))
    best = None
    for tr in order:
        d, p, q = dsp.xcorr_delay(rec[: lim + len(mk), tr], mk, lim)
        if best is None or q[0] > best[1]:
            best = (d[0], q[0])
    coarse = int(best[0])
    if best[1] < 0.3:
        raise RuntimeError("Could not find the start marker in the recording. "
                           "Check routing, that the tracks were recording, and the levels.")
    w = int(0.02 * fs)
    a = max(coarse - w, 0)
    seg = rec[a: coarse + len(mk) + w]
    d, p, q = dsp.xcorr_delay(seg, mk, min(2 * w, len(seg) - 1))
    per_track = a + d
    polarity = np.where(p < 0, -1, 1)
    alive = q > 0.3
    start = float(np.median(per_track[alive])) if alive.any() else float(coarse)
    scale = 1.0
    end_found = None
    if m_end is not None:
        exp_end = start + (m_end["t0"] - m_start["t0"]) * fs
        lo = int(max(exp_end - 0.05 * (exp_end - start) - 0.5 * fs, 0))
        hi = int(min(exp_end + 0.05 * (exp_end - start) + 0.5 * fs + len(mk), n))
        if hi - lo > len(mk) + 10:
            tr = int(order[0])
            d2, p2, q2 = dsp.xcorr_delay(rec[lo:hi, tr], mk, hi - lo - len(mk) - 1)
            if q2[0] > 0.3:
                end_found = lo + d2[0]
                scale = (end_found - start) / ((m_end["t0"] - m_start["t0"]) * fs)
    return dict(start=start, per_track=per_track, polarity=polarity, quality=q,
                alive_marker=alive, scale=scale, end=end_found, marker_t0=m_start["t0"])


def _slice(rec, loc, seg, fs, head=0.3, tail=0.2, track_offsets=None):
    t0 = (seg["t0"] - loc["marker_t0"]) * loc["scale"]
    a = int(round(loc["start"] + (t0 + head) * fs))
    b = int(round(loc["start"] + (t0 + seg["dur"] * loc["scale"] - tail) * fs))
    a = max(a, 0)
    b = min(b, rec.shape[0])
    if b - a < int(0.2 * fs):
        raise RuntimeError(f"Recording too short for segment {seg['name']}")
    return rec[a:b].astype(np.float64)


def analyze(rec, cfg, schedule, mode="repro", fs=None, meta=None, nr_in_circuit=False):
    """nr_in_circuit: tape was recorded and played with the NR encoding/decoding (an end-to-end
    check of the NR chain). Normal alignment runs are made with NR switched out."""
    fs = fs or cfg["samplerate"]
    n_tr = cfg["tracks"]
    rec = np.asarray(rec)
    loc = locate(rec, fs, schedule, search_s=None if mode in ("playback", "sync") else 5.0)
    segs = {s["name"]: s for s in schedule}
    g = cfg["guidelines"]
    speed = cfg["speed_ips"]
    op = cfg["operating_flux"]
    tmode = "sync" if mode == "sync" else "repro"
    tracks = [dict(track=i + 1) for i in range(n_tr)]
    checks = []

    def check(track, test, value, limit, status, unit="", note=""):
        checks.append(dict(track=track, test=test, value=value, limit=limit, status=status,
                           unit=unit, note=note))

    def to_op(dbfs_arr):
        return np.array([C.in_db_re_op(cfg, float(v), i) for i, v in enumerate(dbfs_arr)])

    # ---------------------------------------------------------------- level 1 kHz
    x = _slice(rec, loc, segs["ref1k"], fs)
    sp = dsp.Spectrum(x, fs)
    f1 = float(np.median(sp.peak_freq(1000.0)))
    lvl = to_op(dsp.rms_to_dbfs(sp.tone_rms(f1)))
    alive = lvl > DEAD_DB
    h3_op = sp.tone_rms(3 * f1, rel_bw=0.01) / np.maximum(sp.tone_rms(f1), 1e-15) * 100
    p1 = dsp.tone_phasor(x, fs, f1)
    lt = g["level_pass_db"], g["level_warn_db"]
    if mode == "input":
        lt = g["line_amp_pass_db"], g["level_pass_db"]
    for i in range(n_tr):
        tracks[i]["alive"] = bool(alive[i])
        tracks[i]["level_db"] = float(lvl[i])
        tracks[i]["polarity"] = int(loc["polarity"][i])
        tracks[i]["thd3_op_pct"] = float(h3_op[i])
        if not alive[i]:
            check(i + 1, "Signal present", float(lvl[i]), DEAD_DB, "fail", "dB",
                  "No signal (below -30 dB re operating level)")
            continue
        check(i + 1, "Level 1 kHz", float(lvl[i]), f"±{lt[0]} / ±{lt[1]}", _status(lvl[i], *lt), "dB")
        if loc["polarity"][i] < 0:
            check(i + 1, "Polarity", -1, "+", "fail", "", "Inverted polarity")

    live = [i for i in range(n_tr) if alive[i]]
    ref_i = next((i for i in live if loc["polarity"][i] > 0), live[0] if live else 0)

    # ---------------------------------------------------------------- THD at 510 nWb/m
    s510 = segs.get("thd510")
    if s510:
        x = _slice(rec, loc, s510, fs)
        sp = dsp.Spectrum(x, fs)
        fund = sp.tone_rms(f1)
        h2 = sp.tone_rms(2 * f1, rel_bw=0.01) / np.maximum(fund, 1e-15) * 100
        h3 = sp.tone_rms(3 * f1, rel_bw=0.01) / np.maximum(fund, 1e-15) * 100
        flux_used = op * 10 ** (s510["level"] / 20)
        capped = flux_used < 500
        for i in live:
            tracks[i]["thd3_510_pct"] = float(h3[i])
            tracks[i]["thd2_510_pct"] = float(h2[i])
            if mode in ("loopback",):
                continue
            st = "pass" if h3[i] <= ST.THD3_MAX_PCT else ("warn" if h3[i] <= 1.5 * ST.THD3_MAX_PCT else "fail")
            check(i + 1, "3rd harmonic 1 kHz", float(h3[i]), f"≤{ST.THD3_MAX_PCT}%", st, "%",
                  f"measured at {flux_used:.0f} nWb/m" + (" (interface headroom limited)" if capped else ""))

    # ---------------------------------------------------------------- timing / azimuth
    x10 = _slice(rec, loc, segs["az10k"], fs)
    sp10 = dsp.Spectrum(x10, fs)
    f10 = float(np.median(sp10.peak_freq(10000.0)[live])) if live else 10000.0
    p10 = dsp.tone_phasor(x10, fs, f10)
    pol = loc["polarity"].astype(float)
    t_us = np.full(n_tr, np.nan)
    for i in live:
        a1 = np.angle(p1[i] * pol[i] / (p1[ref_i] * pol[ref_i]))
        t1 = -a1 / (2 * np.pi * f1) * 1e6
        a10 = np.angle(p10[i] * pol[i] / (p10[ref_i] * pol[ref_i]))
        t10 = -a10 / (2 * np.pi * f10) * 1e6
        period = 1e6 / f10
        k = round((t1 - t10) / period)
        t_us[i] = t10 + k * period
    pos = np.arange(n_tr)
    glob = dict(f10=f10, ref_track=ref_i + 1)
    if len(live) >= 3:
        lv = np.array(live)
        tm = t_us[lv] - np.mean(t_us[lv])
        A = np.vstack([pos[lv] - np.mean(pos[lv]), np.ones(len(lv))]).T
        coef, *_ = np.linalg.lstsq(A, tm, rcond=None)
        # robust re-fit without the worst outliers
        res = tm - A @ coef
        keep = np.abs(res) < max(3 * np.median(np.abs(res)) + 1.0, 2.0)
        if keep.sum() >= 3:
            coef, *_ = np.linalg.lstsq(A[keep], tm[keep], rcond=None)
        slope = coef[0]  # us per track
        fit = (pos - np.mean(pos[lv])) * slope + coef[1] + np.mean(t_us[lv])
        outer = slope * (n_tr - 1)
        v_mm_us = speed * 25.4 / 1e6
        ang = math.degrees(math.atan(v_mm_us * slope / cfg["track_pitch_mm"])) * 60
        glob.update(azimuth_outer_us=float(outer), azimuth_arcmin=float(ang),
                    timing_slope_us=float(slope))
        if mode not in ("loopback", "input"):
            check(None, "Azimuth (track 1 vs %d timing)" % n_tr, float(outer),
                  f"±{g['azimuth_pass_us']} / ±{g['azimuth_warn_us']}",
                  _status(outer, g["azimuth_pass_us"], g["azimuth_warn_us"]), "µs",
                  f"{ang:+.2f} arcmin head tilt equivalent")
        for i in live:
            r = float(t_us[i] - fit[i])
            tracks[i]["timing_us"] = float(t_us[i] - t_us[ref_i])
            tracks[i]["timing_residual_us"] = r
            tracks[i]["phase10k_deg"] = float(((t_us[i] - t_us[ref_i]) * 1e-6 * f10 * 360 + 180) % 360 - 180)
            check(i + 1, "Timing scatter at 10 kHz", r, f"±{g['phase_pass_us']} / ±{g['phase_warn_us']}",
                  _status(r, g["phase_pass_us"], g["phase_warn_us"]), "µs")
        glob["timing_fit"] = [float(v) for v in (fit - fit[ref_i])]

    # ---------------------------------------------------------------- spot frequencies
    spot_lvls = {}
    for s in schedule:
        if s["type"] != "spot":
            continue
        x = _slice(rec, loc, s, fs, head=0.35, tail=0.15)
        f = s["freq"] / loc["scale"]
        sp = dsp.Spectrum(x, fs)
        spot_lvls[s["freq"]] = to_op(dsp.rms_to_dbfs(sp.tone_rms(f, rel_bw=0.03))) - s["level"]
    if 1000.0 in spot_lvls:
        ref_spot = spot_lvls[1000.0]
    else:
        ref_spot = lvl
    resp_mode = "sync" if mode == "sync" else "repro"
    for i in range(n_tr):
        tracks[i]["response"] = {f"{f:g}": float(v[i] - ref_spot[i]) for f, v in spot_lvls.items()}
    for i in live:
        worst = None
        for f, v in spot_lvls.items():
            dev = float(v[i] - ref_spot[i])
            if mode in ("loopback", "input"):
                tol = (-0.5, 0.5)
            else:
                tol = ST.freq_tolerance_at(f, speed, resp_mode, cfg["sync_bandwidth"])
            if tol is None:
                continue
            mn, pl = tol
            over = max(dev - pl, mn - dev, 0)
            stt = "pass" if over == 0 else ("warn" if over <= 0.5 else "fail")
            if worst is None or over > worst[0]:
                worst = (over, f, dev, tol, stt)
        if worst:
            over, f, dev, tol, stt = worst
            check(i + 1, "Frequency response (worst point)", dev, f"{tol[0]:+g}/{tol[1]:+g} dB at {f:g} Hz",
                  stt, "dB", f"at {f:g} Hz")

    # ---------------------------------------------------------------- sweep
    ssw = segs.get("sweep")
    if ssw:
        tmpl = dsp.log_sweep(ssw["f1"], ssw["f2"], ssw["dur"], fs, 0.0)
        a0 = int(round(loc["start"] + (ssw["t0"] - loc["marker_t0"]) * loc["scale"] * fs))
        n_s = len(tmpl) + int(0.05 * fs)
        nfft = 1 << int(np.ceil(np.log2(n_s * 2)))
        T = np.fft.rfft(tmpl, nfft)
        fr = np.fft.rfftfreq(nfft, 1 / fs)
        grid = np.geomspace(20, min(22000, fs / 2 * 0.95), 220)
        band = (fr > ssw["f1"] * 1.1) & (fr < ssw["f2"] * 0.95)
        for i in range(n_tr):
            if not alive[i]:
                tracks[i]["sweep"] = None
                continue
            off = int(round(loc["per_track"][i] - loc["start"]))
            y = rec[max(a0 + off - int(0.01 * fs), 0): a0 + off + n_s, i].astype(np.float64)
            Y = np.fft.rfft(y, nfft)
            H2 = np.abs(Y[band]) ** 2 / np.maximum(np.abs(T[band]) ** 2, 1e-18)
            curve = dsp.smooth_to_grid(fr[band], H2, grid, 12)
            ref = np.interp(np.log(1000.0), np.log(grid), curve)
            curve = curve - ref
            curve[(grid < ssw["f1"] * 1.2) | (grid > ssw["f2"] * 0.93)] = np.nan
            tracks[i]["sweep"] = [None if np.isnan(v) else round(float(v), 2) for v in curve]
        glob["sweep_freqs"] = [round(float(f), 1) for f in grid]

    # ---------------------------------------------------------------- crosstalk
    xt_spec = ST.CROSSTALK_SPEC
    xt_res = {}
    noise_seg = segs.get("noise")
    for s in schedule:
        if s["type"] != "crosstalk":
            continue
        x = _slice(rec, loc, s, fs)
        f = s["freq"] / loc["scale"]
        sp = dsp.Spectrum(x, fs)
        L = dsp.rms_to_dbfs(sp.tone_rms(f, rel_bw=0.01))
        driven = set(range(0, n_tr, 2) if s["drive"] == "odd" else range(1, n_tr, 2))
        for j in range(n_tr):
            if j in driven or not alive[j]:
                continue
            nbrs = [k for k in (j - 1, j + 1) if 0 <= k < n_tr and k in driven and alive[k]]
            if not nbrs:
                continue
            drive_db = 10 * np.log10(np.mean([10 ** (L[k] / 10) for k in nbrs]))
            rej = float(drive_db - L[j])
            xt_res.setdefault(j, {})[f"{s['freq']:g}"] = rej
    xt_floor = {}
    if noise_seg:
        xn = _slice(rec, loc, noise_seg, fs)
        spn = dsp.Spectrum(xn, fs)
        for f in cfg["crosstalk_freqs"]:
            xt_floor[f"{f:g}"] = dsp.rms_to_dbfs(spn.tone_rms(f, rel_bw=0.01))
    for j, d in xt_res.items():
        tracks[j]["crosstalk_db"] = d
        for fk, rej in d.items():
            f = float(fk)
            if mode == "loopback":
                lim, st = 80.0, ("pass" if rej >= 80 else ("warn" if rej >= 60 else "fail"))
            elif mode == "sync":
                lim = xt_spec["sync"].get(f)
                if lim is None:
                    continue
                st = "pass" if rej >= lim else ("warn" if rej >= lim - 3 else "fail")
            else:
                if not (xt_spec["repro"]["f_lo"] <= f <= xt_spec["repro"]["f_hi"]):
                    continue
                lim = xt_spec["repro"]["min_db"]
                st = "pass" if rej >= lim else ("warn" if rej >= lim - 3 else "fail")
            check(j + 1, f"Crosstalk rejection {f:g} Hz", rej, f"≥{lim:g} dB", st, "dB",
                  "from adjacent driven tracks")

    # ---------------------------------------------------------------- noise and hum
    if noise_seg:
        sp = spn
        unw = to_op(dsp.rms_to_dbfs(sp.band_rms(30, 20000)))
        aw = to_op(dsp.rms_to_dbfs(sp.weighted_rms(dsp.a_weighting)))
        # RMS of the noise compared with the RMS of the operating-level sine
        hum50 = np.sqrt(sum(sp.tone_rms(f, rel_bw=0.0, min_bins=3) ** 2 for f in (50, 100, 150)))
        hum60 = np.sqrt(sum(sp.tone_rms(f, rel_bw=0.0, min_bins=3) ** 2 for f in (60, 120, 180)))
        mains = np.where(hum60 >= hum50, 60, 50)
        hum = to_op(dsp.rms_to_dbfs(np.maximum(hum50, hum60)))
        specs = ST.SNR_SPECS.get(cfg["eq"].upper(), ST.SNR_SPECS["NAB"])
        snr_mode = "sync" if mode == "sync" else "repro"
        for i in range(n_tr):
            tracks[i]["noise_unw_db"] = float(unw[i])
            tracks[i]["noise_a_db"] = float(aw[i])
            tracks[i]["hum_db"] = float(hum[i])
            tracks[i]["hum_hz"] = int(mains[i])
        for i in live:
            for key, val in (("unweighted", unw[i]), ("a_weighted", aw[i])):
                spec = specs[key]
                ref_re_op = spec["ref_db_over_510"] + ST.db_between(510.0, op)
                snr = float(ref_re_op - val)
                tracks[i]["snr_" + key] = snr
                if mode in ("loopback", "input"):
                    continue
                lim = spec[snr_mode][speed]
                label = spec["label"]
                if nr_in_circuit:
                    gain = ST.NR_SNR_GAIN_DB.get(cfg.get("nr_system"), {}).get(key)
                    if gain:
                        lim = lim + gain
                        label += f", plus {gain:g} dB typical {cfg['nr_system']} improvement"
                st = "pass" if snr >= lim else ("warn" if snr >= lim - 3 else "fail")
                check(i + 1, "S/N " + ("unweighted" if key == "unweighted" else "A-weighted"), snr,
                      f"≥{lim:g} dB", st, "dB", label)
            if hum[i] > g["hum_warn_db"]:
                check(i + 1, "Hum", float(hum[i]), f"≤{g['hum_warn_db']} dB", "warn", "dB",
                      f"{mains[i]} Hz and harmonics")

    # ---------------------------------------------------------------- flutter
    sfl = segs.get("flutter")
    if sfl and live:
        x = _slice(rec, loc, sfl, fs, head=0.4, tail=0.3)
        lv_fl = sorted(live, key=lambda i: -np.std(x[:, i]))[:4]
        res_fl = []
        for i in lv_fl:
            res_fl.append(flutter(x[:, i], fs, sfl["freq"] / loc["scale"]))
        fl = min(res_fl, key=lambda r: r["weighted_peak_pct"])
        glob["flutter"] = fl
        if mode not in ("loopback", "input"):
            lim = ST.FLUTTER_MAX_PCT[speed]
            st = "pass" if fl["weighted_peak_pct"] <= lim else (
                "warn" if fl["weighted_peak_pct"] <= 1.5 * lim else "fail")
            check(None, "Wow & flutter (approx. DIN weighted peak)", fl["weighted_peak_pct"],
                  f"≤{lim}%", st, "%", "approximate weighting; confirm with a flutter meter if marginal")

    glob["locate"] = dict(start_s=loc["start"] / fs, scale=loc["scale"],
                          delay_ms=[float((d - loc["start"]) / fs * 1000) for d in loc["per_track"]])
    result = dict(
        meta=dict(created=_dt.datetime.now().isoformat(timespec="seconds"), mode=mode,
                  mode_label=MODES.get(mode, mode), speed_ips=speed, eq=cfg["eq"],
                  operating_flux=op, operating_label=ST.flux_label(op),
                  line_level_dbu=cfg["line_level_dbu"], tape=cfg["tape"], tracks=n_tr,
                  samplerate=fs, sync_bandwidth=cfg["sync_bandwidth"],
                  interface_calibrated=cfg.get("interface_calibrated", False),
                  simulated=bool(cfg.get("simulate")), nr_system=cfg.get("nr_system", "none"),
                  nr_in_circuit=bool(nr_in_circuit), **(meta or {})),
        tracks=tracks, globals=glob, checks=checks, guidelines=dict(cfg["guidelines"]))
    return result


def flutter(x, fs, f0):
    fi = dsp.inst_freq(x, fs, f0, smooth_hz=200.0)
    step = max(1, int(fs / 1000))
    fi = fi[::step]
    fsd = fs / step
    fi = fi[int(0.1 * fsd): len(fi) - int(0.1 * fsd)]
    mean = float(np.mean(fi))
    d = (fi - mean) / mean
    D = np.fft.rfft(d - np.mean(d))
    ff = np.fft.rfftfreq(len(d), 1 / fsd)
    dw = np.fft.irfft(D * dsp.flutter_weighting(ff), len(d))
    unw = np.fft.irfft(D * ((ff >= 0.5) & (ff <= 200)), len(d))
    trim = int(0.3 * fsd)
    dw, unw = dw[trim:-trim], unw[trim:-trim]
    return dict(mean_hz=mean, weighted_peak_pct=float(np.percentile(np.abs(dw), 99.5) * 100),
                weighted_rms_pct=float(np.std(dw) * 100),
                unweighted_peak_pct=float(np.percentile(np.abs(unw), 99.5) * 100),
                unweighted_rms_pct=float(np.std(unw) * 100))


def summary(result):
    c = result["checks"]
    return {s: sum(1 for x in c if x["status"] == s) for s in ("pass", "warn", "fail")}


def analyze_sync_crosstalk(rec, cfg, schedule, fs=None):
    """Odd tracks recording, even tracks in SYNC: how much of the record signal leaks into
    the neighbouring sync outputs (manual: >=20 dB at 1 kHz, >=10 dB at 10 kHz, 24 ch)."""
    fs = fs or cfg["samplerate"]
    n_tr = cfg["tracks"]
    loc = locate(rec, fs, schedule, search_s=10.0)
    checks, tracks = [], [dict(track=i + 1, alive=True, crosstalk_db={}) for i in range(n_tr)]
    for s in schedule:
        if s["type"] != "crosstalk":
            continue
        x = _slice(rec, loc, s, fs)
        sp = dsp.Spectrum(x, fs)
        L = np.array([C.in_db_re_op(cfg, float(v), i)
                      for i, v in enumerate(dsp.rms_to_dbfs(sp.tone_rms(s["freq"], rel_bw=0.01)))])
        lim = ST.CROSSTALK_SPEC["sync"].get(s["freq"])
        for j in range(1, n_tr, 2):
            rej = float(s["level"] - L[j])
            tracks[j]["crosstalk_db"][f"{s['freq']:g}"] = rej
            st = "pass" if rej >= lim else ("warn" if rej >= lim - 3 else "fail")
            checks.append(dict(track=j + 1, test=f"Crosstalk rejection {s['freq']:g} Hz", value=rej,
                               limit=f"≥{lim:g} dB", status=st, unit="dB",
                               note="record on odd tracks into sync on this track"))
    return dict(meta=dict(created=_dt.datetime.now().isoformat(timespec="seconds"), mode="sync",
                          mode_label="Record-to-sync crosstalk (odd tracks recording, even tracks in SYNC)",
                          speed_ips=cfg["speed_ips"], eq=cfg["eq"], operating_flux=cfg["operating_flux"],
                          operating_label=ST.flux_label(cfg["operating_flux"]), line_level_dbu=cfg["line_level_dbu"],
                          tape=cfg["tape"], tracks=n_tr, samplerate=fs, sync_bandwidth=cfg["sync_bandwidth"],
                          interface_calibrated=cfg.get("interface_calibrated", False),
                          simulated=bool(cfg.get("simulate"))),
                tracks=tracks, globals={}, checks=checks, guidelines=dict(cfg["guidelines"]))
