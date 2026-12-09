"""I/O meters: level tap math and the callback-based playrec used on real interfaces."""
import os
import sys
import threading
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from a820test import audio, config as C  # noqa


def test_level_tap_rms_peak_clip():
    tap = audio.LevelTap(3)
    fs = 48000
    t = np.arange(4800) / fs
    a = 10 ** (-14 / 20)  # sine at -14 dBFS
    x = np.stack([a * np.sin(2 * np.pi * 1000 * t), np.zeros_like(t), np.ones_like(t)], axis=1).astype(np.float32)
    for i in range(10):
        tap.push("out", x[i * 480:(i + 1) * 480], now=1.0 + i * 0.01)
    r = tap.read(now=1.1)["out"]
    assert abs(r["rms_dbfs"][0] + 14.0) < 0.05
    assert abs(r["peak_dbfs"][0] + 14.0) < 0.05
    assert r["rms_dbfs"][1] <= -100
    assert r["clip"] == [False, False, True]
    assert r["active"]
    assert not tap.read(now=1.1)["in"]["active"]
    assert tap.read(now=5.0)["out"]["rms_dbfs"][0] <= -100  # old blocks age out
    tap.reset_clip()
    assert not any(tap.read(now=1.1)["out"]["clip"])


class FakeStream:
    """Stands in for sounddevice.Stream: runs the callback in blocks, input = output delayed."""

    def __init__(self, device, channels, samplerate, dtype, callback, finished_callback, blocksize):
        self.cb, self.fin, self.ch = callback, finished_callback, channels
        self.bs = 256

    def __enter__(self):
        def run():
            n_in, n_out = self.ch
            prev = np.zeros((self.bs, n_out), np.float32)
            while True:
                out = np.zeros((self.bs, n_out), np.float32)
                indata = prev[:, :n_in].copy()
                try:
                    self.cb(indata, out, self.bs, None, None)
                except FakeSD.CallbackStop:
                    break
                prev = out
            self.fin()
        self.th = threading.Thread(target=run)
        self.th.start()
        return self

    def __exit__(self, *a):
        self.th.join()


class FakeSD(types.SimpleNamespace):
    class CallbackStop(Exception):
        pass


def test_real_playrec_maps_channels_and_feeds_tap(monkeypatch):
    cfg = C.normalize(dict(C.DEFAULTS, tracks=4, out_channels=[3, 4, 5, 6], in_channels=[3, 4, 5, 6]))
    sd = FakeSD(Stream=FakeStream)
    monkeypatch.setattr(audio, "_sd", lambda: sd)
    tap = audio.LevelTap(4)
    be = audio.RealAudio(cfg, tap)
    monkeypatch.setattr(be, "check", lambda: ("in", "out"))
    sig = (np.random.default_rng(1).normal(0, 0.1, (5000, 4))).astype(np.float32)
    rec = be.playrec(sig)
    assert rec.shape == (5000, 4)
    # one block of loopback latency
    assert np.allclose(rec[256:], sig[:-256])
    r = tap.read()
    assert r["out"]["active"] and r["in"]["active"]


def test_device_saved_by_name_survives_renumbering(monkeypatch):
    devs = [dict(name="MacBook Pro Speakers", max_input_channels=0, max_output_channels=2),
            dict(name="ULN-8", max_input_channels=24, max_output_channels=24)]
    sd = types.SimpleNamespace(query_devices=lambda: list(devs))
    monkeypatch.setattr(audio, "_sd", lambda: sd)
    R = audio.RealAudio
    assert R.resolve("ULN-8", "input") == 1
    devs.insert(0, dict(name="Orion32HD", max_input_channels=32, max_output_channels=32))
    assert R.resolve("ULN-8", "output") == 2
    assert R.resolve("orion", "input") == 0
    assert R.resolve(None, "input") is None
    try:
        R.resolve("MacBook Pro Speakers", "input")  # no inputs
        assert False
    except RuntimeError as exc:
        assert "not connected" in str(exc)
