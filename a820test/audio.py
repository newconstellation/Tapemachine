"""Audio I/O. `RealAudio` uses PortAudio (python-sounddevice, Core Audio on macOS);
`SimAudio` drives the simulated A820 so everything can be tried without hardware."""
from __future__ import annotations

import collections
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


class LevelTap:
    """Per-channel send and return levels for the I/O meters.

    Audio callbacks push every block they send (`out`) and receive (`in`). Each block
    is reduced to a peak and a sum of squares and kept for a few seconds, so readers
    can ask for RMS over a VU-like window and sample peak without touching audio.
    """

    KEEP_S = 3.0

    def __init__(self, ch):
        self.ch = ch
        self.lock = threading.Lock()
        self.blocks = {"out": collections.deque(), "in": collections.deque()}
        self.clip = {"out": np.zeros(ch, bool), "in": np.zeros(ch, bool)}
        self.source = None
        self.last_t = {"out": 0.0, "in": 0.0}

    def push(self, side, x, now=None):
        x = np.asarray(x)
        if x.ndim != 2 or not len(x):
            return
        now = time.monotonic() if now is None else now
        a = np.abs(x)
        pk = a.max(axis=0)
        ss = np.einsum("ij,ij->j", x, x, dtype=np.float64)
        n = x.shape[1]
        if n < self.ch:
            pk = np.pad(pk, (0, self.ch - n))
            ss = np.pad(ss, (0, self.ch - n))
        with self.lock:
            b = self.blocks[side]
            b.append((now, pk[: self.ch], ss[: self.ch], len(x)))
            while b and now - b[0][0] > self.KEEP_S:
                b.popleft()
            self.clip[side] |= pk[: self.ch] >= 0.999
            self.last_t[side] = now

    def reset_clip(self):
        with self.lock:
            for k in self.clip:
                self.clip[k][:] = False

    def read(self, rms_window=0.3, peak_window=0.1, now=None):
        """Per side: RMS (dB re full-scale sine) over rms_window, sample peak (dBFS) over
        peak_window, clip latch, and whether the side has had any data recently."""
        now = time.monotonic() if now is None else now
        out = {}
        with self.lock:
            for side, b in self.blocks.items():
                ss = np.zeros(self.ch)
                n = 0
                pk = np.zeros(self.ch)
                for t, p, s, k in reversed(b):
                    age = now - t
                    if age > max(rms_window, peak_window):
                        break
                    if age <= rms_window:
                        ss += s
                        n += k
                    if age <= peak_window:
                        pk = np.maximum(pk, p)
                active = now - self.last_t[side] < 0.5
                rms = np.sqrt(ss / n) if n else np.zeros(self.ch)
                out[side] = dict(active=active,
                                 rms_dbfs=[round(float(v), 2) for v in 20 * np.log10(np.maximum(rms * np.sqrt(2), 1e-6))],
                                 peak_dbfs=[round(float(v), 2) for v in 20 * np.log10(np.maximum(pk, 1e-6))],
                                 clip=[bool(v) for v in self.clip[side]])
        return out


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

    def __init__(self, cfg, tap=None):
        self.cfg = cfg
        self.tap = tap
        self._stream = None
        self._cap = None
        self._mon = None

    @staticmethod
    def devices(rescan=False):
        sd = _sd()
        if rescan:
            # PortAudio only lists the devices present when it started; restart it to see a
            # ULN or Orion that was plugged in or switched on later. No stream may be open.
            sd._terminate()
            sd._initialize()
        out = []
        for i, d in enumerate(sd.query_devices()):
            out.append(dict(index=i, name=d["name"], inputs=d["max_input_channels"],
                            outputs=d["max_output_channels"], samplerate=d["default_samplerate"],
                            hostapi=sd.query_hostapis(d["hostapi"])["name"]))
        return out

    @staticmethod
    def resolve(dev, kind):
        """Settings store a device by name, because Core Audio's numbering changes when devices
        come and go. Returns the current PortAudio index (None = system default)."""
        if dev is None or dev == "":
            return None
        if isinstance(dev, int):
            return dev
        sd = _sd()
        key = "max_input_channels" if kind == "input" else "max_output_channels"
        devs = list(enumerate(sd.query_devices()))
        for i, d in devs:
            if d["name"] == dev and d[key] > 0:
                return i
        for i, d in devs:
            if dev.lower() in d["name"].lower() and d[key] > 0:
                return i
        raise RuntimeError(f"The {kind} device '{dev}' is not connected. Switch it on, press Rescan on the "
                           f"I/O meters page, or pick another device.")

    def _dev(self):
        return (self.resolve(self.cfg["device_in"], "input"), self.resolve(self.cfg["device_out"], "output"))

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
        """Play signal [n, tracks] to the mapped outputs while recording the mapped inputs.
        Runs as a callback stream so the I/O meters can follow the test."""
        sd = _sd()
        self.check()
        fs = self.cfg["samplerate"]
        signal = np.ascontiguousarray(signal, dtype=np.float32)
        total = len(signal)
        n_in, n_out = max(self.cfg["in_channels"]), max(self.cfg["out_channels"])
        iidx = [c - 1 for c in self.cfg["in_channels"]]
        oidx = [c - 1 for c in self.cfg["out_channels"]]
        rec = np.zeros((total, len(iidx)), dtype=np.float32)
        pos = {"o": 0, "i": 0}
        done = threading.Event()
        tap = self.tap

        def cb(indata, outdata, frames, t, status):
            o = pos["o"]
            k = max(0, min(frames, total - o))
            outdata[:] = 0
            if k:
                outdata[:k, oidx] = signal[o:o + k]
                if tap:
                    tap.push("out", signal[o:o + k])
            pos["o"] = o + frames
            i = pos["i"]
            k = max(0, min(frames, total - i))
            x = indata[:, iidx]
            if k:
                rec[i:i + k] = x[:k]
            if tap:
                tap.push("in", x)
            pos["i"] = i + frames
            if pos["i"] >= total:
                raise sd.CallbackStop

        st = sd.Stream(device=self._dev(), channels=(n_in, n_out), samplerate=fs, dtype="float32",
                       callback=cb, finished_callback=done.set, blocksize=self.cfg.get("blocksize") or 0)
        with st:
            while not done.wait(0.2):
                if progress:
                    progress(min(pos["i"] / total, 1.0))
        if progress:
            progress(1.0)
        return rec

    # ----- input-only monitoring for the I/O meters (no generator)
    def monitor_start(self):
        sd = _sd()
        din = self.resolve(self.cfg["device_in"], "input")
        n_in = max(self.cfg["in_channels"])
        di = sd.query_devices(din, "input")
        if di["max_input_channels"] < n_in:
            raise RuntimeError(f"Input device '{di['name']}' has {di['max_input_channels']} inputs, routing needs {n_in}.")
        idx = [c - 1 for c in self.cfg["in_channels"]]
        tap = self.tap

        def cb(indata, frames, t, status):
            if tap:
                tap.push("in", indata[:, idx])
        self._mon = sd.InputStream(device=din, channels=n_in, samplerate=self.cfg["samplerate"],
                                   dtype="float32", callback=cb, blocksize=self.cfg.get("blocksize") or 0)
        self._mon.start()

    def monitor_stop(self):
        if self._mon:
            self._mon.stop()
            self._mon.close()
            self._mon = None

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

        tap = self.tap

        def cb(indata, frames, t, status):
            x = indata[:, idx]
            if self._cap_n < self._cap_max:
                self._chunks.append(x.copy())
                self._cap_n += frames
            if tap:
                tap.push("in", x)
        self._cap = sd.InputStream(device=self.resolve(self.cfg["device_in"], "input"), channels=n_in, samplerate=fs,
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

        tap = self.tap

        def cb(indata, outdata, frames, t, status):
            outdata[:] = 0
            blk = gen.block(frames, fs, n_tr)
            outdata[:, oidx] = blk
            x = indata[:, iidx]
            ring.push(x)
            if tap:
                tap.push("out", blk)
                tap.push("in", x)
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

    def __init__(self, cfg, tap=None):
        from .sim import SimA820
        self.cfg = cfg
        self.tap = tap
        self._mon_stop = threading.Event()
        self._mon = None
        self.m = SimA820(cfg)
        self._thread = None
        self._stop = threading.Event()
        self.capture_source = None  # set to a callable returning the "tape" signal

    @staticmethod
    def devices(rescan=False):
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

        n_tr = self.cfg["tracks"]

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
                x = self.m.live_block(fs, n, t, tone, mrl=tone is not None and not gen.freq)
                ring.push(x)
                if self.tap:
                    self.tap.push("out", gen.block(n, fs, n_tr))
                    self.tap.push("in", x)
                t += n / fs
                nxt += n / fs
                time.sleep(max(0, nxt - time.time()))
        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()

    mrl_tone = None

    def monitor_start(self):
        """Input-only monitoring: the simulated machine plays a reference-tape tone if one is set, else hiss."""
        fs = self.cfg["samplerate"]
        n = 2048
        self._mon_stop.clear()

        def run():
            t = 0.0
            nxt = time.time()
            while not self._mon_stop.is_set():
                tone = dict(self.mrl_tone) if self.mrl_tone else None
                x = self.m.live_block(fs, n, t, tone, mrl=tone is not None)
                if self.tap:
                    self.tap.push("in", x)
                t += n / fs
                nxt += n / fs
                time.sleep(max(0, nxt - time.time()))
        self._mon = threading.Thread(target=run, daemon=True)
        self._mon.start()

    def monitor_stop(self):
        self._mon_stop.set()
        if self._mon:
            self._mon.join(timeout=1)
            self._mon = None

    def stream_stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
            self._thread = None


def backend(cfg, tap=None):
    return SimAudio(cfg, tap) if cfg.get("simulate") else RealAudio(cfg, tap)
