"""Local control panel: a small HTTP server on 127.0.0.1 that the browser talks to."""
from __future__ import annotations

import copy
import datetime as _dt
import json
import os
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

import numpy as np

from . import analysis as A
from . import audio
from . import config as C
from . import meter as M
from . import mrl
from . import report
from . import sequence as S
from . import standards as ST

HERE = os.path.dirname(os.path.abspath(__file__))


class App:
    def __init__(self, cfg_path=C.CONFIG_PATH, results_dir=C.RESULTS_DIR, simulate=None):
        self.cfg_path = cfg_path
        self.results_dir = results_dir
        self.cfg = C.load(cfg_path)
        if simulate is not None:
            self.cfg["simulate"] = simulate
        self.lock = threading.Lock()
        self.job = dict(state="idle", progress=0.0, message="", report=None, kind=None)
        self.meter = None
        self.be = None
        self.tap = None
        self.monitor_on = False      # user asked for input monitoring on the I/O page
        self._monitoring = False     # the monitor stream is actually open
        self.last_result = None
        self._new_backend()

    # -------------------------------------------------------------- helpers
    def _new_backend(self):
        if self.meter:
            self.meter.stop()
        self._pause_monitor()
        self.tap = audio.LevelTap(int(self.cfg["tracks"]))
        self.be = audio.backend(self.cfg, self.tap)
        self.meter = M.Meter(self.cfg, self.be)
        self._resume_monitor_quietly()

    # -------------------------------------------------------------- I/O meters
    def _pause_monitor(self):
        """Close the input-only monitor stream so a test or the live meter can open the interface."""
        if self._monitoring and self.be:
            self.be.monitor_stop()
        self._monitoring = False

    def _resume_monitor(self):
        if self.monitor_on and not self._monitoring and not self.busy() and not (self.meter and self.meter.running):
            try:
                self.be.monitor_start()
                self._monitoring = True
            except Exception:
                traceback.print_exc()
                self.monitor_on = False
                raise

    def monitor(self, on):
        self.monitor_on = bool(on)
        if on:
            self._resume_monitor()
        else:
            self._pause_monitor()

    def start_meter(self, **kw):
        if self.busy():
            raise RuntimeError("A test is running.")
        self._pause_monitor()
        self.meter.configure(**kw)
        self.meter.start()

    def stop_meter(self):
        self.meter.stop()
        self._resume_monitor_quietly()

    def _resume_monitor_quietly(self):
        try:
            self._resume_monitor()
        except Exception:
            pass

    def levels(self):
        """Send and return levels per track, in dBFS and dB re operating level."""
        cfg = self.cfg
        raw = self.tap.read()
        n = int(cfg["tracks"])
        line = cfg["line_level_dbu"]
        o0, i0 = cfg["out_dbu_at_0dbfs"], cfg["in_dbu_at_0dbfs"]
        if self.busy():
            src = {"running": "Test: playing the sequence and reading back", "capturing": "Recording from tape",
                   "analyzing": "Analysing"}[self.job["state"]]
        elif self.meter.running:
            src = "Live meter: " + self.meter.p.get("label", "")
        elif self._monitoring:
            src = "Monitoring inputs"
        else:
            src = ""
        tracks = []
        for i in range(n):
            ot, it = cfg["out_trim_db"][i], cfg["in_trim_db"][i]
            o_rms, i_rms = raw["out"]["rms_dbfs"][i], raw["in"]["rms_dbfs"][i]
            tracks.append(dict(
                track=i + 1,
                out_rms=o_rms, out_peak=raw["out"]["peak_dbfs"][i], out_clip=raw["out"]["clip"][i],
                out_re_op=round(o_rms - line + o0 + ot, 2), out_ref_dbfs=round(C.out_dbfs_for(cfg, 0.0, i), 2),
                in_rms=i_rms, in_peak=raw["in"]["peak_dbfs"][i], in_clip=raw["in"]["clip"][i],
                in_re_op=round(C.in_db_re_op(cfg, i_rms, i), 2), in_ref_dbfs=round(line - i0 - it, 2)))
        nr = cfg.get("nr_system") and cfg.get("nr_system") != "none"
        return dict(source=src, out_active=raw["out"]["active"], in_active=raw["in"]["active"],
                    monitor=self.monitor_on, line_level_dbu=line, out_dbu_at_0dbfs=o0, in_dbu_at_0dbfs=i0,
                    operating_level=cfg["operating_level"], operating_flux=round(cfg["operating_flux"], 1),
                    dolby_level_db=float(cfg.get("dolby_level_db", 0.0)) if nr else None,
                    meter_gen=bool(self.meter.running and self.meter.p.get("freq")), tracks=tracks)

    def _set(self, **kw):
        with self.lock:
            self.job.update(kw)

    def busy(self):
        return self.job["state"] in ("running", "capturing", "analyzing")

    def state(self):
        try:
            devs = self.be.devices()
            dev_err = None
        except Exception as exc:
            devs, dev_err = [], str(exc)
        cfg = {k: v for k, v in self.cfg.items()}
        return dict(config=cfg, job=dict(self.job), devices=devs, device_error=dev_err,
                    device_status=self.device_status(devs),
                    presets={k: v[0] for k, v in ST.LEVEL_PRESETS.items()},
                    tapes=list(ST.OVERBIAS_TABLE), meter_presets={k: v["label"] for k, v in M.PRESETS.items()},
                    reports=self.reports(), headroom_db=C.headroom_db(self.cfg), nr_systems=list(ST.NR_SYSTEMS),
                    overbias=ST.overbias_for(self.cfg["tape"], self.cfg["speed_ips"]),
                    capture_seconds=self.be.capture_seconds() if self.job["state"] == "capturing" else 0)

    def device_status(self, devs):
        """Which device each side is using right now, whether it is connected, and whether it has
        enough channels for the track routing."""
        out = {}
        sim = isinstance(self.be, audio.SimAudio)
        for side, key, chans, kind in (("in", "device_in", "in_channels", "inputs"),
                                       ("out", "device_out", "out_channels", "outputs")):
            want = self.cfg.get(key)
            need = max(self.cfg[chans])
            st = dict(setting=want, need=need, found=False, name=None, channels=0, problem=None)
            if sim:
                st.update(found=True, name="Simulated A820", channels=24)
            else:
                try:
                    idx = audio.RealAudio.resolve(want, "input" if side == "in" else "output")
                    if idx is None:
                        import sounddevice as sd
                        idx = sd.default.device[0 if side == "in" else 1]
                    d = next((d for d in devs if d["index"] == idx), None)
                    if d:
                        st.update(found=True, name=d["name"], channels=d[kind])
                except Exception as exc:
                    st["problem"] = str(exc)
                if st["found"] and st["channels"] < need:
                    st["problem"] = (f"{st['name']} has {st['channels']} {kind}; the track routing needs {need}. "
                                     f"Pick the interface or change the routing in Settings.")
                elif not st["found"] and not st["problem"]:
                    st["problem"] = "No device found."
            out[side] = st
        return out

    def rescan_devices(self):
        if self.busy():
            raise RuntimeError("A test is running.")
        self.meter.stop()
        self._pause_monitor()
        devs = self.be.devices(rescan=True)
        self._resume_monitor_quietly()
        return devs

    def select_device(self, name, which="both", profile=None):
        """Pick an interface by name for input, output or both (sides the device lacks are left alone).
        With profile, first switch to that interface profile (its 0 dBFS figures and trims)."""
        if profile and profile != self.cfg["interface_name"]:
            self.update_config(dict(interface_name=profile))
        devs = self.be.devices()
        d = next((d for d in devs if d["name"] == name), None) if name else None
        if name and not d:
            raise RuntimeError(f"'{name}' is not connected.")
        upd = {}
        if which in ("both", "in") and (d is None or d["inputs"] > 0):
            upd["device_in"] = name or None
        if which in ("both", "out") and (d is None or d["outputs"] > 0):
            upd["device_out"] = name or None
        if not upd:
            raise RuntimeError(f"'{name}' has no {'inputs' if which == 'in' else 'outputs'}.")
        self.update_config(upd)

    def reports(self):
        if not os.path.isdir(self.results_dir):
            return []
        out = []
        for f in sorted(os.listdir(self.results_dir), reverse=True):
            if f.endswith(".html"):
                js = os.path.join(self.results_dir, f[:-5] + ".json")
                s = {}
                try:
                    with open(js) as fh:
                        d = json.load(fh)
                    s = A.summary(d)
                    s["mode"] = d["meta"]["mode_label"]
                except Exception:
                    pass
                out.append(dict(name=f, **s))
        return out[:50]

    def update_config(self, data):
        if self.busy():
            raise RuntimeError("A test is running.")
        new = copy.deepcopy(self.cfg)
        if "interface_name" in data and data["interface_name"] != self.cfg["interface_name"]:
            new = C.use_profile(new, data.pop("interface_name"))
        for k, v in data.items():
            if k in C.DEFAULTS or k == "guidelines":
                new[k] = v
        new = C.normalize(new)
        self.cfg = new
        C.save(self.cfg, self.cfg_path)
        self._new_backend()

    def _stem(self, kind):
        return _dt.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + kind

    def _finish(self, result, kind):
        self.last_result = result
        path = report.save(result, self.results_dir, self._stem(kind))
        s = A.summary(result)
        self._set(state="done", progress=1.0, report=os.path.basename(path),
                  message=f"{s['fail']} fail · {s['warn']} warn · {s['pass']} pass")

    # -------------------------------------------------------------- jobs
    def run_sequence(self, kind):
        """kind: repro | loopback | input | sync-crosstalk"""
        if self.busy():
            raise RuntimeError("Already running.")
        self.meter.stop()
        self._pause_monitor()
        cfg = copy.deepcopy(self.cfg)
        seq_kind = "sync-crosstalk" if kind == "sync-crosstalk" else "full"
        sig, sched, total = S.render(cfg, seq_kind)
        self._set(state="running", progress=0.0, kind=kind, report=None,
                  message=f"Playing and recording {total:.0f} s on {cfg['tracks']} tracks")

        def work():
            try:
                rec = self.be.playrec(sig, progress=lambda p: self._set(progress=p * 0.9))
                self._set(state="analyzing", message="Analysing")
                if kind == "sync-crosstalk":
                    res = A.analyze_sync_crosstalk(rec, cfg, sched)
                else:
                    res = A.analyze(rec, cfg, sched, mode=kind)
                self._finish(res, kind)
            except Exception as exc:
                traceback.print_exc()
                self._set(state="error", message=str(exc))
            finally:
                self._resume_monitor_quietly()
        threading.Thread(target=work, daemon=True).start()

    def capture_start(self, purpose, mrl_flux=None):
        """purpose: playback | sync | mrl. Records until capture_stop()."""
        if self.busy():
            raise RuntimeError("Already running.")
        self.meter.stop()
        self._pause_monitor()
        cfg = copy.deepcopy(self.cfg)
        self._cap = dict(purpose=purpose, cfg=cfg, mrl_flux=float(mrl_flux or cfg["mrl_flux"]))
        if isinstance(self.be, audio.SimAudio):
            fs = cfg["samplerate"]
            if purpose == "mrl":
                self.be.capture_source = lambda: self.be.m.mrl_tape(fs, self._cap["mrl_flux"])
            else:
                sig, sched, total = S.render(cfg)
                self.be.capture_source = lambda: np.concatenate(
                    [np.zeros((fs * 2, cfg["tracks"]), np.float32), self.be.m.process(sig, fs)])
        self.be.capture_start()
        what = {"mrl": "Play the reference tape now (REPRO).",
                "playback": "Play back the recorded test sequence now (tracks in REPRO).",
                "sync": "Play back the recorded test sequence now (tracks in SYNC).",
                "playback-nr": "Play back the sequence that was recorded with NR on, NR on (decoding), tracks in REPRO."}[purpose]
        self._set(state="capturing", progress=0.0, kind=purpose, report=None,
                  message=what + " Press Stop & analyse when it has finished.")

    def capture_stop(self):
        if self.job["state"] != "capturing":
            raise RuntimeError("Not capturing.")
        rec = self.be.capture_stop()
        cap = self._cap
        self._set(state="analyzing", message="Analysing")

        def work():
            try:
                cfg = cap["cfg"]
                if len(rec) < cfg["samplerate"] * 3:
                    raise RuntimeError("Recording is too short.")
                if cap["purpose"] == "mrl":
                    res = mrl.analyze(rec, cfg, cap["mrl_flux"])
                else:
                    _, sched, _ = S.render(cfg)
                    nr = cap["purpose"] == "playback-nr"
                    res = A.analyze(rec, cfg, sched, mode="playback" if nr else cap["purpose"], nr_in_circuit=nr)
                self._finish(res, cap["purpose"])
            except Exception as exc:
                traceback.print_exc()
                self._set(state="error", message=str(exc))
            finally:
                self._resume_monitor_quietly()
        threading.Thread(target=work, daemon=True).start()

    # -------------------------------------------------------------- calibration
    def apply_loopback(self):
        r = self.last_result
        if not r or r["meta"]["mode"] != "loopback":
            raise RuntimeError("Run the interface loopback test first.")
        trims = list(self.cfg["in_trim_db"])
        for t in r["tracks"]:
            if t["alive"]:
                trims[t["track"] - 1] = round(trims[t["track"] - 1] - t["level_db"], 3)
        self.update_config(dict(in_trim_db=trims, interface_calibrated=True))
        return trims

    def apply_voltmeter(self, reading_dbu, which="out"):
        """While the meter's Free generator plays 0 dB (= line level), the user reads the
        interface output with a voltmeter. Shifts the output 0 dBFS figure to match."""
        err = float(reading_dbu) - self.cfg["line_level_dbu"]
        if which == "out":
            self.update_config(dict(out_dbu_at_0dbfs=round(self.cfg["out_dbu_at_0dbfs"] + err, 3)))
        return err


def _handler(app: App):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            b = body if isinstance(body, bytes) else body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, default=lambda o: None))

        def do_GET(self):
            p = urlparse(self.path).path
            try:
                if p in ("/", "/index.html"):
                    with open(os.path.join(HERE, "ui.html"), "rb") as f:
                        return self._send(200, f.read(), "text/html; charset=utf-8")
                if p == "/api/state":
                    return self._json(app.state())
                if p == "/api/levels":
                    return self._json(app.levels())
                if p == "/api/meter":
                    return self._json(app.meter.read() if app.meter.running else dict(running=False))
                if p.startswith("/reports/"):
                    name = os.path.basename(unquote(p[len("/reports/"):]))
                    fp = os.path.join(app.results_dir, name)
                    if os.path.isfile(fp):
                        ct = "text/html; charset=utf-8" if name.endswith(".html") else "application/json"
                        with open(fp, "rb") as f:
                            return self._send(200, f.read(), ct)
                return self._send(404, "not found", "text/plain")
            except Exception as exc:
                traceback.print_exc()
                return self._json(dict(error=str(exc)), 500)

        def do_POST(self):
            p = urlparse(self.path).path
            n = int(self.headers.get("Content-Length") or 0)
            try:
                data = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                data = {}
            try:
                if p == "/api/config":
                    app.update_config(data)
                elif p == "/api/run":
                    app.run_sequence(data.get("kind", "repro"))
                elif p == "/api/capture/start":
                    app.capture_start(data.get("purpose", "mrl"), data.get("mrl_flux"))
                elif p == "/api/capture/stop":
                    app.capture_stop()
                elif p == "/api/meter/start":
                    app.start_meter(**{k: v for k, v in data.items() if k in
                                       ("preset", "freq", "level", "target", "tracks", "ref_track", "mrl_flux")})
                elif p == "/api/meter/stop":
                    app.stop_meter()
                elif p == "/api/devices/rescan":
                    app.rescan_devices()
                elif p == "/api/devices/select":
                    app.select_device(data.get("name"), data.get("which", "both"), data.get("profile"))
                elif p == "/api/monitor":
                    app.monitor(bool(data.get("on")))
                elif p == "/api/levels/reset_clip":
                    app.tap.reset_clip()
                elif p == "/api/meter/reset_peak":
                    app.meter.reset_peak()
                elif p == "/api/meter/hold_ref":
                    app.meter.hold_reference()
                elif p == "/api/cal/loopback":
                    return self._json(dict(ok=True, trims=app.apply_loopback()))
                elif p == "/api/cal/voltmeter":
                    return self._json(dict(ok=True, error_db=app.apply_voltmeter(data["reading_dbu"])))
                elif p == "/api/job/clear":
                    if not app.busy():
                        app._set(state="idle", message="", progress=0.0)
                else:
                    return self._send(404, "not found", "text/plain")
                return self._json(dict(ok=True))
            except Exception as exc:
                traceback.print_exc()
                return self._json(dict(error=str(exc)), 400)
    return H


def serve(port=8820, open_browser=True, simulate=None, cfg_path=C.CONFIG_PATH, results_dir=C.RESULTS_DIR):
    app = App(cfg_path, results_dir, simulate)
    srv = ThreadingHTTPServer(("127.0.0.1", port), _handler(app))
    url = f"http://127.0.0.1:{port}/"
    print(f"A820 Test running at {url}  (Ctrl+C to quit)")
    print(f"Settings: {cfg_path}\nReports:  {results_dir}")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.meter.stop()
        app.monitor(False)
        srv.server_close()
    return app
