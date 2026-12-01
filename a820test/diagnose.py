"""Turn measurements into findings and a calibration plan.

Manual references are to the A820 MCH MkII Vol. 1 (1991), section 4.
"""
from __future__ import annotations

import numpy as np

from . import standards as ST

REF = {
    "repro_level": "4.2.2 Reproduce Level (E 4/14)",
    "repro_azimuth": "4.2.3 Azimuth, Reproduce Head (E 4/15)",
    "repro_eq": "4.2.4 Reproduce Frequency Response (E 4/16)",
    "rec_prealign": "4.3.2 Rec Level Prealignment (E 4/21)",
    "rec_azimuth": "4.3.3 Azimuth, Record Head (E 4/22)",
    "bias": "4.3.4 Bias (E 4/23)",
    "rec_level": "4.3.5 Record Level (E 4/25)",
    "rec_eq": "4.3.6 Record Frequency Response (E 4/26)",
    "sync": "4.4 Sync Reproduction (E 4/30)",
    "autocal": "4.5 Automatic Alignment (E 4/32)",
    "jumper": "4.8.2 Reproduce Amplifier jumpers (E 4/59)",
    "line": "4.1.6 Output level / LINE AMPLIFIER trimmer (E 4/8)",
    "nrs": "4.5.5 Dolby/Telcom Alignment (E 4/41-45)",
}


def _tr(lst):
    lst = sorted(set(lst))
    if not lst:
        return ""
    out, start, prev = [], lst[0], lst[0]
    for t in lst[1:] + [None]:
        if t is not None and t == prev + 1:
            prev = t
            continue
        out.append(f"{start}" if start == prev else f"{start}-{prev}")
        if t is not None:
            start = prev = t
    return ", ".join(out)


def findings(result):
    m = result["meta"]
    mode = "playback" if m["mode"] == "mrl" else m["mode"]
    tr = result["tracks"]
    g = result["globals"]
    checks = result["checks"]
    F = []

    def add(sev, title, tracks, detail, action, ref=None):
        F.append(dict(severity=sev, title=title, tracks=sorted(set(tracks)), tracks_label=_tr(tracks),
                      detail=detail, action=action, ref=REF.get(ref, ref)))

    def failing(test_prefix, statuses=("fail",)):
        return [c for c in checks if c["track"] and c["test"].startswith(test_prefix) and c["status"] in statuses]

    dead = [t["track"] for t in tr if not t["alive"]]
    if dead:
        if len(dead) == len(tr):
            add("fail", "No signal on any track", dead,
                "Nothing came back from the machine.",
                "Check the interface routing in Settings, that the A820 is in the right monitor mode "
                "(REPRO for this test), tracks are READY and the transport is in RECORD.")
        else:
            add("fail", "No signal", dead,
                "These tracks returned nothing (below -30 dB re operating level).",
                "Check the track is READY, the cable/patch for that channel, and whether autocal switched "
                "the channel off (it does that to channels that fail). Swap the record/repro cards with a "
                "neighbour to see if the fault follows the card.", "autocal")

    inv = [t["track"] for t in tr if t["alive"] and t.get("polarity", 1) < 0]
    if inv:
        add("fail", "Polarity inverted", inv,
            "These tracks come back upside down relative to the others.",
            "Usually wiring (pins 2/3 swapped in a patch lead or snake) rather than the machine. "
            "Check with the interface loopback test, then the A820 INPUT-mode test, to find which stage flips it.")

    lv = [t for t in tr if t["alive"] and "level_db" in t]
    lfail = [t for t in lv if abs(t["level_db"]) > result_guide(result, "level_warn_db")]
    lwarn = [t for t in lv if result_guide(result, "level_pass_db") < abs(t["level_db"]) <= result_guide(result, "level_warn_db")]
    if mode == "input":
        bad = [t for t in lv if abs(t["level_db"]) > result_guide(result, "line_amp_pass_db")]
        if bad:
            add("warn", "Line amplifier gain off", [t["track"] for t in bad],
                "In INPUT mode line in to line out should be unity. "
                + "; ".join(f"T{t['track']} {t['level_db']:+.2f} dB" for t in bad),
                "Trim with the trimmer on each LINE AMPLIFIER (front accessible). If many channels are off by the "
                "same amount, the interface calibration is more likely wrong than the machine.", "line")
    elif mode == "loopback":
        bad = [t for t in lv if abs(t["level_db"]) > 0.1]
        if bad:
            add("info", "Interface channels differ", [t["track"] for t in bad],
                "Loopback levels: " + "; ".join(f"T{t['track']} {t['level_db']:+.2f} dB" for t in bad),
                "Press 'Use as interface calibration' to store these as per-channel trims.")
    else:
        for group, sev in ((lfail, "fail"), (lwarn, "warn")):
            if group:
                where = ("REPRO LEVEL" if mode == "playback" else "SYNC level" if mode == "sync"
                         else "RECORD LEVEL (after checking REPRO LEVEL with the reference tape)")
                add(sev, "Level off at 1 kHz", [t["track"] for t in group],
                    "; ".join(f"T{t['track']} {t['level_db']:+.2f} dB" for t in group),
                    f"Adjust {where}. Use the live meter preset so you can watch all tracks while trimming.",
                    "rec_level" if mode == "repro" else ("sync" if mode == "sync" else "repro_level"))
        if len(lv) >= 6:
            med = float(np.median([t["level_db"] for t in lv]))
            if abs(med) > 1.0:
                add("warn", "All tracks off by the same amount", [t["track"] for t in lv],
                    f"The median level is {med:+.1f} dB re operating level.",
                    "When nearly every track is off by the same amount, suspect the settings first: the A820 line "
                    "level (function 009-012), the operating level standard selected here, or the interface's "
                    "0 dBFS figure. Run the INPUT-mode test to separate interface from tape path.")

    # Distortion
    thd = failing("3rd harmonic", ("fail", "warn"))
    if thd:
        hf_up = []
        for c in thd:
            r = tr[c["track"] - 1].get("response", {})
            if r.get("10000", 0) > 0.5:
                hf_up.append(c["track"])
        add("fail" if any(c["status"] == "fail" for c in thd) else "warn",
            "Distortion above 1% (3rd harmonic)", [c["track"] for c in thd],
            "; ".join(f"T{c['track']} {c['value']:.2f}%" for c in thd)
            + (f". Tracks {_tr(hf_up)} also have raised 10 kHz, the classic signature of under-bias." if hf_up else ""),
            "Under-bias (too little bias) raises both distortion and treble. Redo the bias adjustment with the "
            "overbias for your tape, then record level. Also clean and demagnetize the heads.", "bias")

    # Timing / azimuth
    if "azimuth_outer_us" in g and mode not in ("loopback", "input"):
        o = g["azimuth_outer_us"]
        if abs(o) > result_guide(result, "azimuth_pass_us"):
            head = "reproduce head" if mode == "playback" else (
                "record head (used as sync head)" if mode == "sync" else
                "record head (once the reproduce head is right on the reference tape)")
            add("fail" if abs(o) > result_guide(result, "azimuth_warn_us") else "warn",
                "Azimuth error", [],
                f"Track {len(tr)} is {o:+.1f} µs {'later' if o > 0 else 'earlier'} than track 1 at 10 kHz "
                f"({g.get('azimuth_arcmin', 0):+.2f} arcmin). A straight slope across all tracks means a tilted gap.",
                f"Adjust the azimuth of the {head}. Use the live meter's azimuth preset: aim for the "
                "slope to be flat, i.e. outer tracks in phase.",
                "repro_azimuth" if mode == "playback" else "rec_azimuth")
    scat = failing("Timing scatter", ("fail", "warn"))
    if scat:
        add("warn", "Track out of line with the others", [c["track"] for c in scat],
            "; ".join(f"T{c['track']} {c['value']:+.1f} µs off the line" for c in scat),
            "A single track off the azimuth line points at that head section (wear, gap damage) or a "
            "phase shift in that channel's electronics. Check the HF response on that track too.")

    # Frequency response
    fr = failing("Frequency response", ("fail", "warn"))
    if fr:
        hi = [c for c in fr if float(c["note"].split()[1]) >= 2000]
        lo = [c for c in fr if float(c["note"].split()[1]) < 2000]
        if hi:
            low_hf = [c for c in hi if c["value"] < 0]
            high_hf = [c for c in hi if c["value"] > 0]
            if low_hf:
                tip = ("REPRO TREBLE with the reference tape" if mode == "playback" else
                       "bias first (too much bias costs treble), then RECORD TREBLE" if mode == "repro" else
                       "SYNC treble")
                add("fail" if any(c["status"] == "fail" for c in low_hf) else "warn", "Treble low",
                    [c["track"] for c in low_hf],
                    "; ".join(f"T{c['track']} {c['value']:+.1f} dB {c['note']}" for c in low_hf),
                    f"Adjust {tip}. If one track is far lower than its neighbours, clean the head and check "
                    "head wear and tape contact on that track before turning trimmers.",
                    "rec_eq" if mode == "repro" else ("repro_eq" if mode == "playback" else "sync"))
            if high_hf:
                add("warn", "Treble high", [c["track"] for c in high_hf],
                    "; ".join(f"T{c['track']} {c['value']:+.1f} dB {c['note']}" for c in high_hf),
                    "Check bias (too little bias lifts treble and raises distortion), then RECORD TREBLE."
                    if mode == "repro" else ("Adjust REPRO TREBLE with the reference tape." if mode == "playback"
                                             else "Adjust SYNC treble."),
                    "bias" if mode == "repro" else ("repro_eq" if mode == "playback" else "sync"))
        if lo:
            add("warn", "Bass response out of tolerance", [c["track"] for c in lo],
                "; ".join(f"T{c['track']} {c['value']:+.1f} dB {c['note']}" for c in lo),
                "Adjust REPRO BASS. The manual recommends doing this in record mode, because full-track "
                "reference tapes give false low-frequency readings on a multitrack head (fringing).",
                "repro_eq")

    # Crosstalk
    xt = failing("Crosstalk", ("fail", "warn"))
    if xt:
        trs = [c["track"] for c in xt]
        flat = all(abs(c["value"] - xt[0]["value"]) < 3 for c in xt)
        add("fail", "Crosstalk too high", trs,
            "; ".join(f"T{c['track']} {c['value']:.0f} dB ({c['test'].split()[-2]} Hz)" for c in xt[:12]),
            ("The leak is about the same at every frequency, which points at wiring (snake, patchbay, interface) "
             "rather than the head. Run the loopback test to rule out the interface. " if flat else "")
            + ("Check the sync narrow/wide jumper on the reproduce amplifiers." if mode == "sync" else
               "Check the head and the reproduce preamp of these channels."),
            "jumper" if mode == "sync" else None)

    # Noise / hum
    hum = [c for c in checks if c["test"] == "Hum"]
    if hum:
        add("warn", "Hum", [c["track"] for c in hum],
            "; ".join(f"T{c['track']} {c['value']:.0f} dB re op. level" for c in hum),
            "Usually a ground loop or a hum-bucking problem in the cabling. Try the loopback and INPUT tests: "
            "if hum is there too it is not the tape path.")
    snr = failing("S/N", ("fail", "warn"))
    hum_tr = {c["track"] for c in hum}
    snr_nohum = [c for c in snr if c["track"] not in hum_tr]
    if snr_nohum:
        add("warn", "Noise higher than spec", [c["track"] for c in snr_nohum],
            "; ".join(f"T{c['track']} {c['test'][4:]} {c['value']:.1f} dB" for c in snr_nohum),
            "Demagnetize the heads and guides first. Then check erase (spot erase a recorded section and "
            "listen), the tape type, and that the reproduce preamp of that channel is not noisy. "
            "Note the spec assumes 510 nWb/m tape; lower operating levels give lower S/N by design.")

    fl = g.get("flutter")
    if fl and mode not in ("loopback", "input"):
        lim = ST.FLUTTER_MAX_PCT[float(m["speed_ips"])]
        if fl["weighted_peak_pct"] > lim:
            add("warn", "Wow and flutter high", [],
                f"About {fl['weighted_peak_pct']:.3f}% weighted peak (limit {lim}%).",
                "Clean the capstan and all guides, check tape tension and the spooling motors. This "
                "measurement is approximate; confirm with a flutter meter.")
    nr = m.get("nr_system", "none")
    if nr and nr != "none" and mode not in ("loopback",):
        if m.get("nr_in_circuit"):
            add("info", f"{nr} was in circuit (encode/decode check)", [],
                "This run checks the whole chain including the NR modules: the decoded result should match "
                "what went in. Level and response errors here, when the same tracks pass with NR switched out, "
                "point at the NRS interface level or the module itself.",
                "Align the NRS interface level (NRS ALIGN, MANUAL ALIGN, CAL MODE) to Dolby level, then recheck.",
                "nrs")
        else:
            add("info", f"{nr} must be switched out for these results to hold", [],
                "Alignment measurements are only valid with the NR processing switched out (NRS OFF, or NRS "
                "ALIGN / NRS TONE, which bypass it). With it in circuit, level, response and noise readings are "
                "changed by the encoder and decoder.",
                "If you are not sure NR was off for this run, switch it off and run again.", "nrs")
    if not [f for f in F if f["severity"] != "info"]:
        add("pass", "Everything within tolerance", [], "No problems found in this run.", "")
    order = {"fail": 0, "warn": 1, "info": 2, "pass": 3}
    F.sort(key=lambda f: order[f["severity"]])
    return F


def result_guide(result, key):
    return result.get("guidelines", ST.DEFAULT_GUIDELINES).get(key, ST.DEFAULT_GUIDELINES[key])


def calibration_plan(result):
    """Ordered steps following the manual's sequence, with per-track targets."""
    m = result["meta"]
    tr = result["tracks"]
    mode = "playback" if m["mode"] == "mrl" else m["mode"]
    steps = []
    alive = [t for t in tr if t["alive"]]

    def table(key, fn=lambda v: f"{v:+.1f}"):
        return {t["track"]: fn(t[key]) if key in t else "-" for t in alive}

    steps.append(dict(title="Prepare", ref="4.1.1 (E 4/1)",
                      text="Clean and demagnetize heads and guides. Check tape tension and guidance. "
                           "Set the A820 line level (function 009-012) to match Settings."))
    if mode == "playback":
        steps.append(dict(title="Reproduce level", ref=REF["repro_level"],
                          text="Correct each track by the opposite of the error shown.",
                          values=table("level_db")))
        steps.append(dict(title="Reproduce azimuth", ref=REF["repro_azimuth"],
                          text="Use the live meter (Azimuth preset) on the 10 kHz section."))
        steps.append(dict(title="Reproduce treble / bass", ref=REF["repro_eq"],
                          values={t["track"]: f"10k {t['response'].get('10000', float('nan')):+.1f}" for t in alive
                                  if t.get("response")}))
        return steps
    if mode == "sync":
        steps.append(dict(title="Sync level and response", ref=REF["sync"], values=table("level_db")))
        return steps
    if mode == "repro":
        steps.append(dict(title="1. Check reproduce side with a reference tape first",
                          ref=REF["repro_level"],
                          text="Record/repro errors are the sum of both sides. Play your MRL with the "
                               "'Reference tape' capture first and fix reproduce level, azimuth and EQ."))
        steps.append(dict(title="2. Record azimuth", ref=REF["rec_azimuth"],
                          text=f"Outer-track timing {result['globals'].get('azimuth_outer_us', 0):+.1f} µs. "
                               "Live meter > Record azimuth preset."))
        tape = m.get("tape")
        ob = ST.overbias_for(tape, m["speed_ips"])
        steps.append(dict(title="3. Bias", ref=REF["bias"],
                          text=(f"Overbias for {tape} at {m['speed_ips']:g} ips: {ob} dB drop past the 10 kHz peak. "
                                if ob else "") + "Live meter > Bias preset holds the peak per track."))
        steps.append(dict(title="4. Record level", ref=REF["rec_level"],
                          text="Correct by the opposite of the error.", values=table("level_db")))
        steps.append(dict(title="5. Record treble", ref=REF["rec_eq"],
                          values={t["track"]: f"{t['response'].get('10000', float('nan')):+.1f}" for t in alive
                                  if t.get("response")}))
        steps.append(dict(title="6. Store", ref="4.7 (E 4/53)",
                          text="Press STORE after each adjustment, then save the audio parameters externally."))
    return steps
