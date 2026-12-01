"""Audio I/O. `RealAudio` uses PortAudio (python-sounddevice, Core Audio on macOS);
`SimAudio` drives the simulated A820 so everything can be tried without hardware."""
from __future__ import annotations

import threading
import time

import numpy as np


def _sd():
    try:
        import sounddevice as sd  # noqa
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("python-sounddevice / PortAudio is not available: " + str(exc))
    return sd


class Ring:
    """Thread-safe ring buffer of the most recent input samples (n, tracks)."""

    def __init__(self, n, ch):
        self.buf = np.zeros((n, ch), dtype=np.float32)
        self.pos = 0
        self.total = 0
        self.lock = threading.Lock()

    def push(self, x):
        with self.lock:
            n = len(x)
            N = len(self.buf)
            if n >= N:
                self.buf[:] = x[-N:]
                self.pos = 0
            else:
                end = self.pos + n
                if end <= N:
                    self.buf[self.pos:end] = x
                else:
                    k = N - self.pos
                    self.buf[self.pos:] = x[:k]
                    self.buf[: n - k] = x[k:]
                self.pos = end % N
            self.total += n

    def latest(self, n):
        with self.lock:
            N = len(self.buf)
            n = min(n, N, self.total)
            idx = (np.arange(self.pos - n, self.pos)) % N
            return self.buf[idx].copy()


class ToneGen:
    """Continuous-phase sine for the live meter; amplitude per track in dBFS."""

    def __init__(self):
        self.freq = None
        self.amps = None
        self.phase = 0.0
        self.lock = threading.Lock()

    def set(self, freq, amps):
        with self.lock:
            self.freq = freq
            self.amps = None if amps is None else np.asarray(amps, dtype=np.float32)

    def block(self, n, fs, ch):
        with self.lock:
            if not self.freq or self.amps is None:
                return np.zeros((n, ch), dtype=np.float32)
            w = 2 * np.pi * self.freq / fs
            ph = self.phase + w * np.arange(n)
            self.phase = float((self.phase + w * n) % (2 * np.pi))
            return (np.sin(ph)[:, None] * self.amps[None, :]).astype(np.float32)


class RealAudio:
    name = "interface"

    def __init__(self, cfg):
        self.cfg = cfg
        self._stream = None
        self._cap = None

    @staticmethod
    def devices():
        sd = _sd()
        out = []
        for i, d in enumerate(sd.query_devices()):
            out.append(dict(index=i, name=d["name"], inputs=d["max_input_channels"],
                            outputs=d["max_output_channels"], samplerate=d["default_samplerate"],
                            hostapi=sd.query_hostapis(d["hostapi"])["name"]))
        return out

    def _dev(self):
        return (self.cfg["device_in"], self.cfg["device_out"])

    def check(self):
        sd = _sd()
        din, dout = self._dev()
        need_in, need_out = max(self.cfg["in_channels"]), max(self.cfg["out_channels"])
        di = sd.query_devices(din, "input")
        do = sd.query_devices(dout, "output")
        problems = []
        if di["max_input_channels"] < need_in:
            problems.append(f"Input device '{di['name']}' has {di['max_input_channels']} inputs, routing needs {need_in}.")
        if do["max_output_channels"] < need_out:
            problems.append(f"Output device '{do['name']}' has {do['max_output_channels']} outputs, routing needs {need_out}.")
        if problems:
            raise RuntimeError(" ".join(problems))
        return di["name"], do["name"]

    def playrec(self, signal, progress=None):
        """Play signal [n, tracks] to the mapped outputs while recording the mapped inputs."""
        sd = _sd()
        self.check()
        fs = self.cfg["samplerate"]
        rec = sd.playrec(signal, samplerate=fs, input_mapping=self.cfg["in_channels"],
                         output_mapping=self.cfg["out_channels"], device=self._dev(), dtype="float32",
                         blocking=False)
        dur = len(signal) / fs
        t0 = time.time()
        while True:
            st = sd.get_stream()
            if not st.active:
                break
            if progress:
                progress(min((time.time() - t0) / dur, 1.0))
            time.sleep(0.2)
        sd.wait()
        return np.asarray(rec)

    # ----- capture (tape playback / reference tape): record until stop()
    def capture_start(self, max_seconds=1800):
        sd = _sd()
        self.check()
        fs = self.cfg["samplerate"]
        idx = [c - 1 for c in self.cfg["in_channels"]]
        n_in = max(self.cfg["in_channels"])
        self._chunks = []
        self._cap_n = 0
        self._cap_max = int(max_seconds * fs)

        def cb(indata, frames, t, status):
            if self._cap_n < self._cap_max:
                self._chunks.append(indata[:, idx].copy())
                self._cap_n += frames
        self._cap = sd.InputStream(device=self.cfg["device_in"], channels=n_in, samplerate=fs,
                                   dtype="float32", callback=cb)
        self._cap.start()

    def capture_seconds(self):
        return self._cap_n / self.cfg["samplerate"] if self._cap else 0.0

    def capture_stop(self):
        if self._cap:
            self._cap.stop()
            self._cap.close()
            self._cap = None
        if not self._chunks:
            return np.zeros((0, self.cfg["tracks"]), dtype=np.float32)
        return np.concatenate(self._chunks)

    # ----- live meter stream
    def stream_start(self, gen: ToneGen, ring: Ring):
        sd = _sd()
        self.check()
        fs = self.cfg["samplerate"]
        n_in, n_out = max(self.cfg["in_channels"]), max(self.cfg["out_channels"])
        iidx = [c - 1 for c in self.cfg["in_channels"]]
        oidx = [c - 1 for c in self.cfg["out_channels"]]
        n_tr = self.cfg["tracks"]

        def cb(indata, outdata, frames, t, status):
            outdata[:] = 0
            outdata[:, oidx] = gen.block(frames, fs, n_tr)
            ring.push(indata[:, iidx])
        self._stream = sd.Stream(device=self._dev(), channels=(n_in, n_out), samplerate=fs,
                                 dtype="float32", callback=cb, blocksize=self.cfg.get("blocksize") or 0)
        self._stream.start()

    def stream_stop(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None


class SimAudio:
    """Same interface as RealAudio, backed by the simulated machine."""
    name = "simulator"

    def __init__(self, cfg):
        from .sim import SimA820
        self.cfg = cfg
        self.m = SimA820(cfg)
        self._thread = None
        self._stop = threading.Event()
        self.capture_source = None  # set to a callable returning the "tape" signal

    @staticmethod
    def devices():
        return [dict(index=0, name="Simulated A820 (24 tracks)", inputs=24, outputs=24, samplerate=48000,
                     hostapi="simulator")]

    def check(self):
        return "Simulated A820", "Simulated A820"

    def playrec(self, signal, progress=None):
        fs = self.cfg["samplerate"]
        if progress:
            progress(0.05)
        y = self.m.process(signal, fs)[: len(signal)]
        if progress:
            progress(1.0)
        return y

    def capture_start(self, max_seconds=1800):
        self._cap_t0 = time.time()
        self._cap_active = True

    def capture_seconds(self):
        return time.time() - self._cap_t0 if getattr(self, "_cap_active", False) else 0.0

    def capture_stop(self):
        self._cap_active = False
        if self.capture_source is None:
            raise RuntimeError("Simulator: nothing to play back.")
        return self.capture_source()

    def stream_start(self, gen: ToneGen, ring: Ring, mrl_tone=None):
        fs = self.cfg["samplerate"]
        n = 2048
        self._stop.clear()
        base = 10 ** ((self.cfg["line_level_dbu"] - self.cfg["out_dbu_at_0dbfs"]) / 20)

        def run():
            t = 0.0
            nxt = time.time()
            while not self._stop.is_set():
                tone = None
                if gen.freq and gen.amps is not None:
                    a = float(np.max(gen.amps))
                    lvl = 20 * np.log10(max(a / base, 1e-9))
                    tone = dict(freq=gen.freq, level=lvl,
                                tracks=[i for i, v in enumerate(gen.amps) if v > 0])
                elif self.mrl_tone:
                    tone = dict(self.mrl_tone)
                ring.push(self.m.live_block(fs, n, t, tone, mrl=tone is not None and not gen.freq))
                t += n / fs
                nxt += n / fs
                time.sleep(max(0, nxt - time.time()))
        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()

    mrl_tone = None

    def stream_stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
            self._thread = None


def backend(cfg):
    return SimAudio(cfg) if cfg.get("simulate") else RealAudio(cfg)
