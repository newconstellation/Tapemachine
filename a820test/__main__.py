"""A820 Test: python3 -m a820test [ui|devices|run|demo] ..."""
from __future__ import annotations

import argparse
import os
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="a820test", description="24-track test and calibration helper for the Studer A820")
    ap.add_argument("--simulate", action="store_true", help="use the built-in simulated A820 instead of an interface")
    ap.add_argument("--config", default=None, help="settings file (default ~/A820 Test/settings.json)")
    sub = ap.add_subparsers(dest="cmd")
    u = sub.add_parser("ui", help="open the control panel in the browser (default)")
    u.add_argument("--port", type=int, default=8820)
    u.add_argument("--no-browser", action="store_true")
    sub.add_parser("devices", help="list audio devices and their channel counts")
    r = sub.add_parser("run", help="run a test from the command line")
    r.add_argument("kind", choices=["repro", "loopback", "input", "sync-crosstalk"])
    d = sub.add_parser("demo", help="run the record/repro test and a reference tape readback on the simulator")
    d.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    from . import config as C
    cfg_path = a.config or C.CONFIG_PATH
    cmd = a.cmd or "ui"
    if cmd == "ui":
        from . import web
        web.serve(port=getattr(a, "port", 8820), open_browser=not getattr(a, "no_browser", False),
                  simulate=True if a.simulate else None, cfg_path=cfg_path)
        return 0
    if cmd == "devices":
        from .audio import RealAudio
        for dv in RealAudio.devices():
            print(f"[{dv['index']:>2}] {dv['name']:<40} in {dv['inputs']:>3}  out {dv['outputs']:>3}  "
                  f"{dv['samplerate']:.0f} Hz  ({dv['hostapi']})")
        return 0
    cfg = C.load(cfg_path)
    if a.simulate or cmd == "demo":
        cfg["simulate"] = True
    from . import analysis as A, audio, report, sequence as S
    if cmd == "run":
        be = audio.backend(cfg)
        kind = a.kind
        sig, sched, total = S.render(cfg, "sync-crosstalk" if kind == "sync-crosstalk" else "full")
        print(f"Playing and recording {total:.0f} s ...")
        rec = be.playrec(sig, progress=lambda p: print(f"\r{p*100:5.1f}%", end="", flush=True))
        print()
        res = A.analyze_sync_crosstalk(rec, cfg, sched) if kind == "sync-crosstalk" else A.analyze(rec, cfg, sched, kind)
        import datetime as dt
        path = report.save(res, C.RESULTS_DIR, dt.datetime.now().strftime("%Y%m%d-%H%M%S-") + kind)
        print(A.summary(res), "\nReport:", path)
        return 0
    if cmd == "demo":
        from . import mrl
        out = a.out or os.path.join(C.RESULTS_DIR, "demo")
        be = audio.SimAudio(cfg)
        sig, sched, total = S.render(cfg)
        print("Simulating record/repro test (takes a minute) ...")
        res = A.analyze(be.playrec(sig), cfg, sched, "repro")
        print("Record/repro:", A.summary(res), report.save(res, out, "demo-record-repro"))
        print("Simulating reference tape ...")
        res = mrl.analyze(be.m.mrl_tape(cfg["samplerate"], cfg["mrl_flux"]), cfg, cfg["mrl_flux"])
        print("Reference tape:", A.summary(res), report.save(res, out, "demo-reference-tape"))
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
