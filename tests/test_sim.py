"""End-to-end checks against the simulated machine (8 tracks to keep it quick).
Run: python3 -m pytest tests  (or python3 tests/test_sim.py)"""
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from a820test import analysis as A, config as C, diagnose as D, mrl, sequence as S, sim, standards as ST  # noqa

FAULTS = {
    "gain_db": {3: -1.8}, "repro_gain_db": {}, "hf_corner_hz": {6: 9000.0}, "underbias": {}, "polarity": [5],
    "dead": [], "delay_scatter_us": {}, "azimuth_tilt_us": 2.0, "repro_azimuth_tilt_us": 1.0,
    "xt_extra_db": {}, "hum_db": {}, "noise_db": -63.0, "noisy": {}, "flutter_pct": 0.02,
}


def cfg8():
    c = copy.deepcopy(C.DEFAULTS)
    c["tracks"] = 8
    c["spot_freqs"] = [63, 1000, 10000, 16000]
    c["crosstalk_freqs"] = [1000]
    c["noise_seconds"] = 3.0
    return C.normalize(c)


def test_level_presets():
    assert abs(ST.flux_from_spec("+6") - 369.1) < 0.5
    assert abs(ST.flux_from_spec("+9") - 521.4) < 0.5
    assert ST.flux_from_spec("320") == 320.0
    assert abs(ST.flux_from_spec("+7.5") - 185 * 10 ** (7.5 / 20)) < 1e-6


def test_record_repro_finds_faults():
    cfg = cfg8()
    sig, sched, _ = S.render(cfg)
    m = sim.SimA820(cfg, faults=FAULTS)
    rec = m.process(sig, cfg["samplerate"])[: len(sig)]
    r = A.analyze(rec, cfg, sched, "repro")
    t = {x["track"]: x for x in r["tracks"]}
    assert abs(t[3]["level_db"] + 1.8) < 0.5
    assert t[5]["polarity"] == -1
    assert t[6]["response"]["10000"] < -3
    assert abs(r["globals"]["azimuth_outer_us"] - 14.0) < 1.0
    titles = {f["title"] for f in D.findings(r)}
    assert "Polarity inverted" in titles and "Treble low" in titles


def test_mrl_readback():
    cfg = cfg8()
    m = sim.SimA820(cfg, faults=FAULTS)
    rec = m.mrl_tape(cfg["samplerate"], 250.0)
    r = mrl.analyze(rec, cfg, 250.0)
    assert abs(r["globals"]["speed_error_pct"] - 0.12) < 0.02
    assert abs(r["globals"]["azimuth_outer_us"] - 7.0) < 1.0
    assert all(abs(x["level_db"]) < 0.5 for x in r["tracks"])



def test_nr_snr_limits_and_note():
    cfg = cfg8()
    sig, sched, _ = S.render(cfg)
    rec = sim.SimA820(cfg, faults=FAULTS).process(sig, cfg["samplerate"])[: len(sig)]
    off = A.analyze(rec, cfg, sched, "playback")
    on = A.analyze(rec, cfg, sched, "playback", nr_in_circuit=True)
    lim = lambda r: next(c["limit"] for c in r["checks"] if c["test"] == "S/N unweighted")
    assert lim(off) == "≥66 dB" and lim(on) == "≥81 dB"   # Dolby SR: +15 dB unweighted
    assert any("switched out" in f["title"] for f in D.findings(off))
    assert any("encode/decode" in f["title"] for f in D.findings(on))


if __name__ == "__main__":
    test_level_presets(); test_record_repro_finds_faults(); test_mrl_readback(); test_nr_snr_limits_and_note(); print("ok")
