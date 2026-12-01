"""Live 24-track meter used while adjusting the machine.

Each preset follows a step of the manual's alignment procedure: it sets
the generator (or none, when a reference tape is playing) and the target.
"""
from __future__ import annotations

import threading
import time

import numpy as np

from . import config as C
from . import dsp
from . import standards as ST
from .audio import Ring, ToneGen

PRESETS = {
    "line": dict(label="Line amplifiers (A820 in ALL INPUT)", freq=1000.0, level=0.0, target=0.0,
                 ref="4.1.6 (E 4/8)", hint="Trim each LINE AMPLIFIER so every track reads 0.0."),
    "repro_level": dict(label="Repro level (reference tape, level section)", freq=None, level=None,
                        target="mrl", ref="4.2.2 (E 4/14)",
                        hint="Play the reference level section. Trim REPRO LEVEL until every track reads 0.0."),
    "repro_azimuth": dict(label="Repro azimuth (reference tape, 10/16 kHz)", freq=None, level=None,
                          target="mrl", offset=-10.0, phase=True, ref="4.2.3 (E 4/15)",
                          hint="Peak the level first, then turn the azimuth screw until the timing slope is flat."),
    "repro_hf": dict(label="Repro treble (reference tape, HF tone)", freq=None, level=None, target="rel_ref",
                     ref="4.2.4 (E 4/16)",
                     hint="Shows level relative to the level captured with 'Hold reference'. Trim REPRO TREBLE to 0.0."),
    "rec_level_pre": dict(label="Record level prealignment (1 kHz)", freq=1000.0, level=0.0, target=0.0,
                          ref="4.3.2 (E 4/21)", hint="Machine in REPRO, tracks READY, RECORD. Trim RECORD LEVEL to 0.0."),
    "rec_azimuth": dict(label="Record azimuth (10 kHz, -10 dB)", freq=10000.0, level=-10.0, target=-10.0,
                        phase=True, ref="4.3.3 (E 4/22)",
                        hint="Record. Peak level, then make the timing slope flat with the record head azimuth screw."),
    "bias": dict(label="Bias (10 kHz, -20 dB, peak hold)", freq=10000.0, level=-20.0, target="overbias",
                 peak=True, ref="4.3.4 (E 4/23)",
                 hint="Raise bias through the peak (Reset peak first), then keep raising until the drop equals the "
                      "overbias for your tape."),
    "rec_level": dict(label="Record level (1 kHz)", freq=1000.0, level=0.0, target=0.0, ref="4.3.5 (E 4/25)",
                      hint="Trim RECORD LEVEL to 0.0 on every track."),
    "rec_treble": dict(label="Record treble (10 kHz, -20 dB)", freq=10000.0, level=-20.0, target=-20.0,
                       ref="4.3.6 (E 4/26)", hint="Trim RECORD TREBLE until every track reads 0.0 (re -20 dB)."),
    "rec_bass": dict(label="Repro bass in record mode (63 Hz, -20 dB)", freq=63.0, level=-20.0, target=-20.0,
                     ref="4.2.4 note 2 (E 4/1)", hint="Trim REPRO BASS. Doing this in record avoids fringing errors."),
    "sync_level": dict(label="Sync level (play a recorded 1 kHz in SYNC)", freq=None, level=None, target=0.0,
                       ref="4.4 (E 4/30)", hint="Play a 1 kHz tone recorded at operating level, tracks in SYNC."),
    "dolby_tone": dict(label="Dolby level: Dolby A tone off tape (NRS ALIGN)", freq=None, level=None, target="dolby",
                       ref="4.5.5 (E 4/44)",
                       hint="NRS ALIGN on, play the Dolby tone (850 Hz warble). Every track should read the Dolby level "
                            "set in Settings. Adjust with PARAM up/down in MANUAL ALIGN (CAL MODE for the in-house "
                            "standard, UNCAL MODE per channel for an incoming tape), then STORE."),
    "dolby_noise": dict(label="Dolby level: Dolby SR noise off tape (NRS ALIGN)", freq=None, level=None, target="dolby",
                        noise=True, ref="4.5.5 (E 4/41, 4/44)",
                        hint="NRS ALIGN on, play the Dolby noise section. It is recorded 15 dB below Dolby level, so "
                             "15 dB is added here (broadband RMS, approximate). Adjust as for Dolby tone."),
    "free": dict(label="Free generator", freq=1000.0, level=0.0, target=0.0, ref="", hint=""),
}


class Meter:
    def __init__(self, cfg, backend):
        self.cfg = cfg
        self.be = backend
        self.fs = cfg["samplerate"]
        self.ring = Ring(int(self.fs * 2), cfg["tracks"])
        self.gen = ToneGen()
        self.running = False
        self.preset = "free"
        self.p = dict(PRESETS["free"])
        self.peak = None
        self.held_ref = None
        self.ref_track = 0
        self.lock = threading.Lock()
        self.last = None

    def configure(self, preset="free", freq=None, level=None, target=None, tracks=None, ref_track=None,
                  mrl_flux=None):
        p = dict(PRESETS.get(preset, PRESETS["free"]))
        if freq is not None and preset == "free":
            p["freq"] = float(freq) if freq else None
        if level is not None and preset == "free":
            p["level"] = float(level)
        if target is not None and preset == "free":
            p["target"] = float(target)
        p["mrl_flux"] = float(mrl_flux or self.cfg.get("mrl_flux", 250.0))
        with self.lock:
            self.preset, self.p = preset, p
            self.peak = None
            if ref_track is not None:
                self.ref_track = int(ref_track) - 1
        n_tr = self.cfg["tracks"]
        drive = set(range(n_tr)) if not tracks else {t - 1 for t in tracks}
        if p.get("freq"):
            amps = [10 ** (C.out_dbfs_for(self.cfg, p["level"], i) / 20) if i in drive else 0.0 for i in range(n_tr)]
            if max(amps) >= 1.0:
                raise ValueError("That level would clip the interface output.")
            self.gen.set(p["freq"], amps)
        else:
            self.gen.set(None, None)
        if hasattr(self.be, "mrl_tone"):
            # simulator: pretend a reference tape is playing
            flux = p["mrl_flux"]
            lvl = ST.db_between(flux, self.cfg["operating_flux"])
            if preset.startswith("dolby"):
                lvl = float(self.cfg.get("dolby_level_db", 0.0)) - (15.0 if p.get("noise") else 0.0)
            self.be.mrl_tone = None if p.get("freq") else dict(
                freq=10000.0 if preset in ("repro_azimuth", "repro_hf") else (850.0 if preset.startswith("dolby") else 1000.0),
                level=lvl - (10 if preset in ("repro_azimuth", "repro_hf") else 0))

    def start(self):
        if self.running:
            return
        self.be.stream_start(self.gen, self.ring)
        self.running = True

    def stop(self):
        if self.running:
            self.be.stream_stop()
        self.gen.set(None, None)
        self.running = False

    def reset_peak(self):
        with self.lock:
            self.peak = None

    def hold_reference(self):
        r = self.last
        if r:
            self.held_ref = [t["level"] for t in r["tracks"]]

    def read(self):
        n = 8192
        x = self.ring.latest(n).astype(np.float64)
        n_tr = self.cfg["tracks"]
        if len(x) < 2048:
            return dict(running=self.running, tracks=[])
        p = self.p
        sp = dsp.Spectrum(x, self.fs)
        total = sp.band_rms(20, 22000)
        f = p.get("freq")
        if not f:
            loud = int(np.argmax(total))
            f = float(sp.peak_freq(float(sp.freqs[np.argmax(sp.p[5:, loud]) + 5]), 0.02)[loud])
        tone = sp.tone_rms(f, rel_bw=0.02)
        lv = np.array([C.in_db_re_op(self.cfg, float(v), i) for i, v in enumerate(dsp.rms_to_dbfs(tone))])
        tot = np.array([C.in_db_re_op(self.cfg, float(v), i) for i, v in enumerate(dsp.rms_to_dbfs(total))])
        if p.get("noise"):
            lv = tot + 15.0
        ph = dsp.tone_phasor(x, self.fs, f)
        ref = self.ref_track if 0 <= self.ref_track < n_tr else 0
        rel = np.angle(ph / (ph[ref] + 1e-20))
        t_us = -rel / (2 * np.pi * f) * 1e6
        with self.lock:
            if p.get("peak"):
                self.peak = lv.copy() if self.peak is None else np.maximum(self.peak, lv)
        tgt = p.get("target")
        target_txt = ""
        if tgt == "mrl":
            tv = ST.db_between(p["mrl_flux"], self.cfg["operating_flux"]) + p.get("offset", 0.0)
            dev = lv - tv
            target_txt = f"reference tape {p['mrl_flux']:.0f} nWb/m reads {tv:+.1f} dB"
        elif tgt == "dolby":
            tv = float(self.cfg.get("dolby_level_db", 0.0))
            dev = lv - tv
            target_txt = f"Dolby level {tv:+.1f} dB re operating level ({self.cfg.get('nr_system', '')})"
        elif tgt == "rel_ref":
            base = np.array(self.held_ref) if self.held_ref else lv
            dev = lv - base
            target_txt = "relative to held reference"
        elif tgt == "overbias":
            ob = ST.overbias_for(self.cfg["tape"], self.cfg["speed_ips"])
            drop = (self.peak - lv) if self.peak is not None else np.zeros(n_tr)
            dev = drop - (ob or 0)
            target_txt = f"drop past peak should be {ob} dB ({self.cfg['tape']}, {self.cfg['speed_ips']:g} ips)"
        elif isinstance(tgt, (int, float)):
            dev = lv - tgt
            target_txt = f"{tgt:+.1f} dB re operating level"
        else:
            dev = None
        alive = tot > -40
        # timing slope for azimuth presets
        slope = None
        live = np.where(alive & (lv > -40))[0]
        if p.get("phase") and len(live) >= 3:
            coef = np.polyfit(live, t_us[live], 1)
            res = t_us[live] - np.polyval(coef, live)
            keep = np.abs(res) < max(3 * np.median(np.abs(res)) + 1.0, 3.0)
            if keep.sum() >= 3:
                coef = np.polyfit(live[keep], t_us[live][keep], 1)
            slope = float(coef[0] * (n_tr - 1))
        tracks = []
        for i in range(n_tr):
            tracks.append(dict(track=i + 1, level=round(float(lv[i]), 2), total=round(float(tot[i]), 1),
                               dev=None if dev is None else round(float(dev[i]), 2),
                               phase_deg=round(float(np.degrees(rel[i])), 1), time_us=round(float(t_us[i]), 1),
                               peak=None if self.peak is None else round(float(self.peak[i]), 2),
                               drop=None if self.peak is None else round(float(self.peak[i] - lv[i]), 2),
                               alive=bool(alive[i])))
        r = dict(running=self.running, preset=self.preset, label=p["label"], hint=p.get("hint", ""),
                 ref=p.get("ref", ""), freq=round(f, 2), gen=bool(p.get("freq")), target=target_txt,
                 slope_us=slope, phase=bool(p.get("phase")), peak_mode=bool(p.get("peak")), ref_track=ref + 1,
                 tracks=tracks, t=time.time())
        self.last = r
        return r
