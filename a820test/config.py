"""Settings: machine, level standard, interface routing and calibration."""
from __future__ import annotations

import copy
import json
import os

from . import standards

APP_DIR = os.path.join(os.path.expanduser("~"), "A820 Test")
CONFIG_PATH = os.path.join(APP_DIR, "settings.json")
RESULTS_DIR = os.path.join(APP_DIR, "results")

DEFAULTS = {
    "tracks": 24,
    # Machine
    "speed_ips": 15.0,
    "eq": "NAB",                  # NAB, CCIR or AES (30 ips); picks the S/N spec table
    "line_level_dbu": 4.0,        # level at the A820 line in/out that equals operating flux
    "operating_level": "+3",      # preset key or custom ('+7.5', '400')
    "tape": "Ampex 456 Grand Master",
    "sync_bandwidth": "narrow",
    "track_pitch_mm": standards.TRACK_PITCH_MM[24],
    # Interface (the active one; named copies live in "interface_profiles")
    "interface_name": "Metric Halo ULN",
    "device_in": None,            # sounddevice index or name; None = system default
    "device_out": None,
    "samplerate": 48000,
    "blocksize": 0,
    "out_dbu_at_0dbfs": 18.0,     # interface output: dBu for a full-scale sine
    "in_dbu_at_0dbfs": 18.0,      # interface input: dBu that reads full scale
    "out_channels": list(range(1, 25)),   # track n -> interface output channel (1-based)
    "in_channels": list(range(1, 25)),    # track n -> interface input channel (1-based)
    "in_trim_db": [0.0] * 24,     # per-input correction from loopback calibration
    "out_trim_db": [0.0] * 24,    # per-output correction (applied to generator)
    "interface_calibrated": False,
    # Test sequence
    "sweep_level_db": -20.0,      # spot frequencies / sweep re operating level
    "spot_freqs": [31.5, 40, 63, 125, 250, 500, 1000, 2000, 4000, 6300, 8000,
                   10000, 12500, 16000, 18000, 20000],
    "crosstalk_freqs": [125, 1000, 10000],
    "noise_seconds": 6.0,
    # Guidelines (not in the manual)
    "guidelines": dict(standards.DEFAULT_GUIDELINES),
    # Reference tape (MRL) defaults
    "mrl_flux": 355.0,
    # Noise reduction fitted in the A820 (NRS interface). Tests assume it is switched out
    # (NRS OFF or NRS ALIGN) unless a run is marked as an encode/decode check.
    "nr_system": "Dolby SR",      # none, Dolby A, Dolby SR, Dolby A/SR, Telcom c4
    "dolby_level_db": 0.0,        # Dolby level re operating level (A820 default 0 VU)
    "simulate": False,
    "interface_profiles": {
        # 0 dBFS figures are placeholders: set them to match how the unit is
        # configured, then confirm with the loopback + voltmeter calibration.
        "Metric Halo ULN": {"out_dbu_at_0dbfs": 18.0, "in_dbu_at_0dbfs": 18.0},
        "Antelope Orion 32HD": {"out_dbu_at_0dbfs": 18.0, "in_dbu_at_0dbfs": 18.0},
    },
}

INTERFACE_KEYS = ("device_in", "device_out", "samplerate", "blocksize", "out_dbu_at_0dbfs",
                  "in_dbu_at_0dbfs", "out_channels", "in_channels", "in_trim_db", "out_trim_db",
                  "interface_calibrated")


def store_profile(cfg: dict, name: str | None = None) -> None:
    """Copy the active interface settings into the named profile."""
    name = name or cfg["interface_name"]
    cfg.setdefault("interface_profiles", {})[name] = {k: copy.deepcopy(cfg[k]) for k in INTERFACE_KEYS}
    cfg["interface_name"] = name


def use_profile(cfg: dict, name: str) -> dict:
    """Make a stored interface profile the active one (keeps the current values of keys it lacks)."""
    store_profile(cfg)  # keep the outgoing one
    prof = cfg["interface_profiles"].get(name, {})
    for k in INTERFACE_KEYS:
        if k in prof:
            cfg[k] = copy.deepcopy(prof[k])
    if not prof.get("interface_calibrated"):
        cfg["interface_calibrated"] = False
        cfg["in_trim_db"] = [0.0] * int(cfg["tracks"])
        cfg["out_trim_db"] = [0.0] * int(cfg["tracks"])
    cfg["interface_name"] = name
    return normalize(cfg)


def load(path: str = CONFIG_PATH) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if os.path.exists(path):
        with open(path) as f:
            user = json.load(f)
        g = cfg["guidelines"]
        g.update(user.pop("guidelines", {}) or {})
        cfg.update(user)
        cfg["guidelines"] = g
    return normalize(cfg)


def normalize(cfg: dict) -> dict:
    n = int(cfg["tracks"])
    for key, default in (("out_channels", None), ("in_channels", None),
                         ("in_trim_db", 0.0), ("out_trim_db", 0.0)):
        lst = list(cfg.get(key) or [])
        if default is None:
            while len(lst) < n:
                lst.append(len(lst) + 1)
        else:
            lst += [default] * (n - len(lst))
        cfg[key] = lst[:n]
    cfg["speed_ips"] = float(cfg["speed_ips"])
    if cfg["speed_ips"] not in standards.SPEEDS_IPS:
        raise ValueError("speed_ips must be 7.5, 15 or 30")
    cfg["operating_flux"] = standards.flux_from_spec(cfg["operating_level"])
    return cfg


def save(cfg: dict, path: str = CONFIG_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    store_profile(cfg)
    data = {k: v for k, v in cfg.items() if k not in ("operating_flux", "simulate")}
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


# ---------------------------------------------------------------- level math

def out_dbfs_for(cfg: dict, db_re_op: float, track: int = 0) -> float:
    """Generator level in dBFS (sine RMS re full-scale sine) for a level re operating level."""
    return cfg["line_level_dbu"] + db_re_op - cfg["out_dbu_at_0dbfs"] - cfg["out_trim_db"][track]


def in_db_re_op(cfg: dict, dbfs: float, track: int = 0) -> float:
    """Convert an input reading in dBFS to dB re operating level (line level)."""
    return dbfs + cfg["in_dbu_at_0dbfs"] + cfg["in_trim_db"][track] - cfg["line_level_dbu"]


def headroom_db(cfg: dict) -> float:
    """How far above operating level the generator can go before clipping."""
    return cfg["out_dbu_at_0dbfs"] - cfg["line_level_dbu"] + min(cfg["out_trim_db"])
