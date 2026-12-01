"""Self-contained HTML report (inline SVG, no external files)."""
from __future__ import annotations

import html
import json
import math
import os

from . import diagnose as D
from . import standards as ST

CSS = """
:root{--bg:#f6f5f2;--card:#fff;--ink:#1d1d1b;--mute:#6b6a66;--line:#e2e0da;
--pass:#2f8f4e;--warn:#c98a00;--fail:#c8362b;--info:#2d6cb5;--na:#9a9993;--accent:#1d1d1b;
--passbg:#e6f3ea;--warnbg:#fbf1d9;--failbg:#f9e1de;--infobg:#e3edf8}
@media (prefers-color-scheme: dark){:root{--bg:#141413;--card:#1e1e1c;--ink:#eceae4;--mute:#9b9a94;
--line:#33322f;--passbg:#183322;--warnbg:#3a2e10;--failbg:#3d1a17;--infobg:#172a40;--accent:#eceae4}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.45 -apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 10px}
.mute{color:var(--mute)}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin:10px 0}
.meta{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:8px 16px;font-size:13px}
.meta b{display:block;font-weight:600}
.pills{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}
.pill{padding:3px 10px;border-radius:99px;font-weight:600;font-size:13px}
.pass{color:var(--pass)}.warn{color:var(--warn)}.fail{color:var(--fail)}.info{color:var(--info)}.na{color:var(--na)}
.bg-pass{background:var(--passbg)}.bg-warn{background:var(--warnbg)}.bg-fail{background:var(--failbg)}.bg-info{background:var(--infobg)}
.finding{border-left:4px solid var(--line);padding:10px 12px;margin:8px 0;background:var(--card);border-radius:6px;border-top:1px solid var(--line);border-right:1px solid var(--line);border-bottom:1px solid var(--line)}
.finding.fail{border-left-color:var(--fail)}.finding.warn{border-left-color:var(--warn)}.finding.info{border-left-color:var(--info)}.finding.pass{border-left-color:var(--pass)}
.finding h3{margin:0 0 4px;font-size:15px;color:var(--ink)}.finding p{margin:4px 0;color:var(--ink)}
.ref{font-size:12px;color:var(--mute)}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:12.5px;font-variant-numeric:tabular-nums}
th,td{padding:4px 6px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{font-weight:600;color:var(--mute);position:sticky;top:0;background:var(--card)}
td:first-child,th:first-child{text-align:left}
td.c-pass{background:var(--passbg)}td.c-warn{background:var(--warnbg)}td.c-fail{background:var(--failbg)}
svg{width:100%;height:auto;display:block}svg text{fill:var(--mute);font-size:11px}
.legend{font-size:12px;color:var(--mute)}
details summary{cursor:pointer;color:var(--mute)}
.steps li{margin:6px 0}.vals{font-size:12px;color:var(--mute);font-variant-numeric:tabular-nums}
@media print{body{background:#fff}.card,.finding{break-inside:avoid}}
"""


def e(x):
    return html.escape(str(x))


def fmt(v, nd=1, unit=""):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if isinstance(v, (int, float)):
        return f"{v:+.{nd}f}{unit}" if unit in ("dB", "µs") else f"{v:.{nd}f}{unit}"
    return e(v)


def _status_map(result):
    m = {}
    for c in result["checks"]:
        if c["track"] is None:
            continue
        key = (c["track"], c["test"].split(" (")[0].split(" at ")[0])
        old = m.get(key)
        rank = {"fail": 3, "warn": 2, "pass": 1, "na": 0}
        if old is None or rank[c["status"]] > rank[old]:
            m[key] = c["status"]
    return m


def _worst(sm, track, prefix):
    rank = {"fail": 3, "warn": 2, "pass": 1, "na": 0}
    best = None
    for (t, name), st in sm.items():
        if t == track and name.startswith(prefix):
            if best is None or rank[st] > rank[best]:
                best = st
    return best or ""


# ------------------------------------------------------------------ charts

def response_svg(result):
    g = result["globals"]
    tracks = result["tracks"]
    m = result["meta"]
    W, H, L, R, T, B = 900, 330, 44, 12, 12, 30
    fmin, fmax, dmin, dmax = 20, 22000, -12, 6
    x = lambda f: L + (math.log10(f) - math.log10(fmin)) / (math.log10(fmax) - math.log10(fmin)) * (W - L - R)
    y = lambda d: T + (dmax - max(min(d, dmax), dmin)) / (dmax - dmin) * (H - T - B)
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Frequency response, all tracks">']
    mode = "sync" if m["mode"] == "sync" else "repro"
    if m["mode"] not in ("loopback", "input"):
        for lo, hi, mn, pl in reversed(ST.freq_response_bands(m["speed_ips"], mode, m.get("sync_bandwidth", "narrow"))):
            out.append(f'<rect x="{x(lo):.1f}" y="{y(pl):.1f}" width="{x(hi)-x(lo):.1f}" height="{y(mn)-y(pl):.1f}" '
                       f'fill="var(--pass)" opacity="0.08"/>')
    for d in range(dmin, dmax + 1, 3):
        out.append(f'<line x1="{L}" x2="{W-R}" y1="{y(d):.1f}" y2="{y(d):.1f}" stroke="var(--line)"/>'
                   f'<text x="{L-6}" y="{y(d)+4:.1f}" text-anchor="end">{d:+d}</text>')
    for f in (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000):
        lab = f"{f//1000}k" if f >= 1000 else str(f)
        out.append(f'<line x1="{x(f):.1f}" x2="{x(f):.1f}" y1="{T}" y2="{H-B}" stroke="var(--line)"/>'
                   f'<text x="{x(f):.1f}" y="{H-B+16}" text-anchor="middle">{lab}</text>')
    sm = _status_map(result)
    bad = {t["track"] for t in tracks if _worst(sm, t["track"], "Frequency response") in ("fail", "warn")}
    palette = ["#c8362b", "#2d6cb5", "#c98a00", "#7b4fb3", "#1f8a8a", "#b4467a"]
    freqs = g.get("sweep_freqs")
    order = sorted(tracks, key=lambda t: t["track"] in bad)
    ci = 0
    for t in order:
        if not t.get("alive"):
            continue
        hl = t["track"] in bad
        col = palette[ci % len(palette)] if hl else "var(--na)"
        if hl:
            ci += 1
        op = 1 if hl else 0.35
        if freqs and t.get("sweep"):
            pts = [(f, v) for f, v in zip(freqs, t["sweep"]) if v is not None]
            d = " ".join(f"{'M' if i == 0 else 'L'}{x(f):.1f},{y(v):.1f}" for i, (f, v) in enumerate(pts))
            out.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{1.6 if hl else 1}" opacity="{op}">'
                       f'<title>Track {t["track"]}</title></path>')
        resp = t.get("response") or {}
        for fk, v in resp.items():
            f = float(fk)
            if fmin <= f <= fmax:
                out.append(f'<circle cx="{x(f):.1f}" cy="{y(v):.1f}" r="{2.6 if hl else 1.6}" fill="{col}" opacity="{op}">'
                           f'<title>T{t["track"]} {f:g} Hz {v:+.2f} dB</title></circle>')
        if hl and resp:
            fk = max(resp, key=lambda k: float(k))
            out.append(f'<text x="{x(float(fk))+4:.1f}" y="{y(resp[fk])+4:.1f}" style="fill:{col}">T{t["track"]}</text>')
    out.append("</svg>")
    leg = ("Grey: tracks within tolerance. Coloured: tracks outside. Shaded: manual tolerance band(s). "
           "Curves are the sweep; dots are the spot tones, both relative to 1 kHz.")
    return "".join(out), leg


def bars_svg(result, key, unit, title, limit=None, fit_key=None, span=None):
    tracks = result["tracks"]
    vals = [(t["track"], t.get(key) if t.get("alive", True) else None) for t in tracks]
    vv = [abs(v) for _, v in vals if isinstance(v, (int, float)) and not math.isnan(v)]
    if not vv:
        return ""
    vmax = span or max(max(vv) * 1.15, (limit or 0) * 1.3, 1e-3)
    W, H, L, R, T, B = 900, 200, 44, 12, 10, 24
    n = len(tracks)
    bw = (W - L - R) / n
    y0 = T + (H - T - B) / 2
    sc = (H - T - B) / 2 / vmax
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{e(title)}">',
           f'<line x1="{L}" x2="{W-R}" y1="{y0}" y2="{y0}" stroke="var(--mute)"/>']
    for v in (vmax, vmax / 2, -vmax / 2, -vmax):
        out.append(f'<line x1="{L}" x2="{W-R}" y1="{y0 - v*sc:.1f}" y2="{y0 - v*sc:.1f}" stroke="var(--line)"/>'
                   f'<text x="{L-6}" y="{y0 - v*sc + 4:.1f}" text-anchor="end">{v:+.{1 if vmax < 20 else 0}f}</text>')
    if limit:
        for s in (1, -1):
            out.append(f'<line x1="{L}" x2="{W-R}" y1="{y0 - s*limit*sc:.1f}" y2="{y0 - s*limit*sc:.1f}" '
                       f'stroke="var(--warn)" stroke-dasharray="4 3"/>')
    for i, (tr, v) in enumerate(vals):
        cx = L + i * bw
        out.append(f'<text x="{cx + bw/2:.1f}" y="{H-6}" text-anchor="middle">{tr}</text>')
        if not isinstance(v, (int, float)) or math.isnan(v):
            out.append(f'<text x="{cx + bw/2:.1f}" y="{y0-4}" text-anchor="middle">×</text>')
            continue
        vc = max(min(v, vmax), -vmax)
        st = "pass" if limit is None or abs(v) <= limit else ("warn" if abs(v) <= 2 * limit else "fail")
        col = {"pass": "var(--pass)", "warn": "var(--warn)", "fail": "var(--fail)"}[st]
        yy = y0 - max(vc, 0) * sc
        out.append(f'<rect x="{cx + bw*0.18:.1f}" y="{yy:.1f}" width="{bw*0.64:.1f}" height="{max(abs(vc)*sc, 1):.1f}" '
                   f'fill="{col}" rx="2"><title>T{tr}: {v:+.2f} {unit}</title></rect>')
    if fit_key and result["globals"].get(fit_key):
        fit = result["globals"][fit_key]
        pts = " ".join(f"{L + (i + .5)*bw:.1f},{y0 - max(min(v, vmax), -vmax)*sc:.1f}" for i, v in enumerate(fit))
        out.append(f'<polyline points="{pts}" fill="none" stroke="var(--info)" stroke-width="1.5" stroke-dasharray="5 3"/>')
    out.append("</svg>")
    return "".join(out)


# ------------------------------------------------------------------ page

def render(result, path, json_name=None):
    result.setdefault("findings", D.findings(result))
    result.setdefault("plan", D.calibration_plan(result))
    m, g, tracks = result["meta"], result["globals"], result["tracks"]
    sm = _status_map(result)
    counts = {s: sum(1 for c in result["checks"] if c["status"] == s) for s in ("pass", "warn", "fail")}
    title = {"repro": "Record/Repro test", "playback": "Tape playback (REPRO)", "sync": "Tape playback (SYNC)",
             "mrl": "Reference tape readback", "input": "Line amplifier test (INPUT mode)",
             "loopback": "Interface loopback"}.get(m["mode"], "A820 test")
    h = [f"<!doctype html><html lang=en><head><meta charset=utf-8>"
         f"<meta name=viewport content='width=device-width,initial-scale=1'><title>A820 {e(title)}</title>"
         f"<style>{CSS}</style></head><body><main>"]
    h.append(f"<h1>Studer A820 · {e(title)}</h1><div class=mute>{e(m['created'].replace('T', ' '))}"
             + (" · <b class=warn>SIMULATED MACHINE</b>" if m.get("simulated") else "") + "</div>")
    meta = [("Mode", m["mode_label"]), ("Operating level", m["operating_label"]),
            ("Line level", f"{m['line_level_dbu']:+g} dBu"), ("Speed / EQ", f"{m['speed_ips']:g} ips · {m['eq']}"),
            ("Tape", m.get("tape", "")), ("Tracks", m["tracks"])]
    if m.get("mrl_flux"):
        meta.append(("Reference tape", f"{m['mrl_flux']:.0f} nWb/m"))
    if m.get("nr_system") and m["nr_system"] != "none":
        meta.append(("Noise reduction", f"{m['nr_system']}, " + ("in circuit (encode/decode check)"
                                                                 if m.get("nr_in_circuit") else "switched out")))
    meta.append(("Interface calibrated", "yes" if m.get("interface_calibrated") else "no (absolute levels approximate)"))
    h.append("<div class='card'><div class=meta>" + "".join(f"<div><b>{e(k)}</b>{e(v)}</div>" for k, v in meta)
             + "</div><div class=pills>" + "".join(
                 f"<span class='pill bg-{s} {s}'>{counts[s]} {s}</span>" for s in ("fail", "warn", "pass")) + "</div></div>")

    h.append("<h2>What to look at</h2>")
    for f in result["findings"]:
        trs = f" · tracks {e(f['tracks_label'])}" if f["tracks_label"] else ""
        h.append(f"<div class='finding {f['severity']}'><h3><span class={f['severity']}>{f['severity'].upper()}</span> "
                 f"{e(f['title'])}<span class=mute>{trs}</span></h3><p>{e(f['detail'])}</p>"
                 + (f"<p><b>Do:</b> {e(f['action'])}</p>" if f["action"] else "")
                 + (f"<div class=ref>Manual: {e(f['ref'])}</div>" if f.get("ref") else "") + "</div>")

    # per-track grid
    cols = [("Level 1k", "level_db", "Level", "dB", 2), ("Pol.", "polarity", "Polarity", "", 0),
            ("Timing", "timing_us", "Timing", "µs", 1), ("Off line", "timing_residual_us", "Timing scatter", "µs", 1),
            ("10 kHz", ("response", "10000"), "Frequency response", "dB", 1),
            ("XT 1k", ("crosstalk_db", "1000"), "Crosstalk rejection 1000", "dB", 0),
            ("XT 10k", ("crosstalk_db", "10000"), "Crosstalk rejection 10000", "dB", 0),
            ("S/N unw", "snr_unweighted", "S/N unweighted", "", 1), ("S/N A", "snr_a_weighted", "S/N A-weighted", "", 1),
            ("Hum", "hum_db", "Hum", "", 0), ("k3 @510", "thd3_510_pct", "3rd harmonic", "%", 2)]
    present = [c for c in cols if any((t.get(c[1][0], {}) or {}).get(c[1][1]) is not None if isinstance(c[1], tuple)
                                      else t.get(c[1]) is not None for t in tracks)]
    h.append("<h2>Per track</h2><div class='card scroll'><table><tr><th>Track</th>"
             + "".join(f"<th>{e(c[0])}</th>" for c in present) + "</tr>")
    for t in tracks:
        h.append(f"<tr><td><b>{t['track']}</b>{'' if t.get('alive') else ' <span class=fail>no signal</span>'}</td>")
        for lab, key, test, unit, nd in present:
            v = (t.get(key[0]) or {}).get(key[1]) if isinstance(key, tuple) else t.get(key)
            st = _worst(sm, t["track"], test)
            if key == "polarity":
                txt = "" if v is None else ("+" if v > 0 else "−")
            elif unit == "%":
                txt = "–" if v is None else f"{v:.2f}%"
            elif v is None:
                txt = "–"
            else:
                txt = f"{v:+.{nd}f}" if unit in ("dB", "µs") else f"{v:.{nd}f}"
            h.append(f"<td class='c-{st}'>{txt}</td>")
        h.append("</tr>")
    h.append("</table></div><div class=legend>Level and response in dB re operating level / re 1 kHz. Timing in µs "
             "relative to the reference track at 10 kHz. Crosstalk and S/N in dB (higher is better). Hum in dB re "
             "operating level.</div>")

    if any(t.get("sweep") or t.get("response") for t in tracks):
        svg, leg = response_svg(result)
        h.append(f"<h2>Frequency response</h2><div class=card>{svg}<div class=legend>{e(leg)}</div></div>")
    gl = result["guidelines"] if "guidelines" in result else ST.DEFAULT_GUIDELINES
    h.append("<h2>Level at 1 kHz</h2><div class=card>"
             + bars_svg(result, "level_db", "dB", "Level per track", gl["level_pass_db"], span=3.0)
             + "<div class=legend>dB re operating level"
             + (" (minus the expected offset of the reference tape)" if m["mode"] == "mrl" else "")
             + ". Dashed: pass limit.</div></div>")
    if any(t.get("timing_us") is not None for t in tracks):
        az = g.get("azimuth_outer_us")
        h.append("<h2>Timing between tracks (azimuth)</h2><div class=card>"
                 + bars_svg(result, "timing_us", "µs", "Timing per track", None, fit_key="timing_fit")
                 + f"<div class=legend>µs relative to track {g.get('ref_track', 1)} at {g.get('f10', 10000)/1000:.1f} kHz. "
                 f"Dashed line: best straight-line fit (the azimuth tilt). Track 1 to {m['tracks']}: "
                 f"{fmt(az, 1, 'µs')} ≈ {fmt(g.get('azimuth_arcmin'), 2)} arcmin. "
                 "A straight slope is head azimuth; a single track away from the line is that track.</div></div>")
    fl = g.get("flutter")
    if fl or g.get("speed_error_pct") is not None:
        h.append("<h2>Speed and flutter</h2><div class='card meta'>")
        if fl:
            h.append(f"<div><b>Weighted peak (approx.)</b>{fl['weighted_peak_pct']:.3f}%</div>"
                     f"<div><b>Weighted RMS</b>{fl['weighted_rms_pct']:.3f}%</div>"
                     f"<div><b>Unweighted peak</b>{fl['unweighted_peak_pct']:.3f}%</div>"
                     f"<div><b>Spec</b>≤{ST.FLUTTER_MAX_PCT[float(m['speed_ips'])]}% (DIN 45507)</div>")
        if g.get("speed_error_pct") is not None:
            h.append(f"<div><b>Speed vs. reference tape</b>{g['speed_error_pct']:+.2f}%</div>")
        h.append("</div>")

    h.append("<h2>Calibration plan</h2><div class=card><ol class=steps>")
    for s in result["plan"]:
        h.append(f"<li><b>{e(s['title'])}</b> <span class=ref>{e(s.get('ref', ''))}</span>"
                 + (f"<div>{e(s['text'])}</div>" if s.get("text") else ""))
        if s.get("values"):
            h.append("<div class=vals>" + " · ".join(f"T{k} {e(v)}" for k, v in s["values"].items()) + "</div>")
        h.append("</li>")
    h.append("</ol></div>")

    h.append("<h2>All checks</h2><details class=card><summary>Show every measurement and limit</summary>"
             "<div class=scroll><table><tr><th>Track</th><th>Test</th><th>Value</th><th>Limit</th><th>Result</th><th>Note</th></tr>")
    for c in result["checks"]:
        v = c["value"]
        vs = f"{v:.2f}" if isinstance(v, float) else e(v)
        h.append(f"<tr><td>{c['track'] or 'all'}</td><td style='text-align:left'>{e(c['test'])}</td><td>{vs} {e(c['unit'])}</td>"
                 f"<td>{e(c['limit'])}</td><td class='c-{c['status']}'>{c['status']}</td>"
                 f"<td style='text-align:left'>{e(c['note'])}</td></tr>")
    h.append("</table></div></details>")
    if json_name:
        h.append(f"<p class=mute>Raw data: <a href='{e(json_name)}'>{e(json_name)}</a></p>")
    h.append("<p class=mute>Tolerances from the Studer A820 MCH MkII manual, Vol. 1 (1991). Level, timing and hum "
             "limits are guidelines you can change in Settings. Flutter weighting is approximate.</p>")
    h.append("</main></body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(h))
    return path


def save(result, folder, stem):
    os.makedirs(folder, exist_ok=True)
    result.setdefault("findings", D.findings(result))
    result.setdefault("plan", D.calibration_plan(result))
    jp = os.path.join(folder, stem + ".json")
    with open(jp, "w") as f:
        json.dump(result, f, indent=1, default=lambda o: None)
    return render(result, os.path.join(folder, stem + ".html"), os.path.basename(jp))
