"""Operating level standards and A820 MCH tolerances.

Tolerances are taken from the Studer A820 MCH MkII Operating & Service
manual, Vol. 1 (edition 6 May 1991), section 1 "Technical data"
(pages E 1/14 .. E 1/18) and section 4 "Audio alignment".
Values marked GUIDELINE are not in the manual and are only defaults
that you can change in the settings.
"""
from __future__ import annotations

import math

REF_FLUX = 185.0  # nWb/m, the "0 dB" of the +3/+6/+9 convention

# key -> (label, flux nWb/m)
LEVEL_PRESETS = {
    "185": ("185 nWb/m (0 dB, old Ampex 0 VU)", 185.0),
    "200": ("200 nWb/m (NAB standard tape)", 200.0),
    "250": ("250 nWb/m (Studer NAB factory, '+3' in common use)", 250.0),
    "+3": ("+3 dB re 185 = 261 nWb/m (often called 260)", REF_FLUX * 10 ** (3 / 20)),
    "320": ("320 nWb/m (DIN / IEC reference)", 320.0),
    "355": ("355 nWb/m (+5.6, MRL '+6' tapes are often 355)", 355.0),
    "+6": ("+6 dB re 185 = 369 nWb/m (often called 370)", REF_FLUX * 10 ** (6 / 20)),
    "+7": ("+7 dB re 185 = 415 nWb/m", REF_FLUX * 10 ** (7 / 20)),
    "510": ("510 nWb/m (Studer CCIR factory)", 510.0),
    "+9": ("+9 dB re 185 = 521 nWb/m (often called 520)", REF_FLUX * 10 ** (9 / 20)),
}

# A820 line level settings (service functions 009..012). The first number
# is the NAB "operating level" (0 VU), the second the CCIR "Bezugspegel".
LINE_LEVEL_FUNCTIONS = {
    "009": (0.0, 6.0),
    "010": (4.0, 10.0),
    "011": (8.0, 14.0),
    "012": (10.0, 16.0),
}

SPEEDS_IPS = (7.5, 15.0, 30.0)

# Bias "delta U" (overbias, dB drop at 10 kHz past the peak), manual E 4/24.
# tape -> (7.5 ips, 15 ips, 30 ips)
OVERBIAS_TABLE = {
    "Agfa PEM 468": (6.0, 3.5, 1.5),
    "Agfa PEM 469": (7.0, 5.0, 2.0),
    "Agfa PER 525": (6.0, 3.0, 1.0),
    "Agfa PER 528": (6.0, 3.5, 1.5),
    "Ampex 406": (5.0, 3.0, 1.5),
    "Ampex 456 Grand Master": (6.5, 3.5, 1.5),
    "BASF LGR 30P": (6.0, 4.0, 1.5),
    "BASF LGR 50P": (6.0, 4.0, 1.5),
    "BASF SPR 50LH/50LHL": (5.5, 3.5, 1.5),
    "BASF Studio Master 910": (6.0, 4.5, 1.5),
    "BASF Studio Master 911": (6.5, 4.5, 3.0),
    "EMI 816/817": (6.5, 4.0, 1.5),
    "Pyral CJ90": (6.5, 3.5, 1.5),
    "Scotch (3M) 206": (5.5, 3.0, 1.5),
    "Scotch (3M) 226": (6.0, 3.5, 1.5),
    "Scotch (3M) 250": (6.0, 3.5, 1.0),
    "Scotch (3M) 256": (6.5, 3.5, 1.0),
    "Scotch (3M) 263": (6.0, 3.0, 1.0),
}


def flux_from_spec(spec) -> float:
    """Accepts a preset key ('+6', '320'), '+7.5', '+6dB', '400nWb' or a number."""
    if isinstance(spec, (int, float)):
        return float(spec)
    s = str(spec).strip().lower().replace(" ", "")
    if s in LEVEL_PRESETS:
        return LEVEL_PRESETS[s][1]
    if s.startswith("+") or s.startswith("-") or s.endswith("db"):
        db = float(s.replace("db", ""))
        return REF_FLUX * 10 ** (db / 20)
    return float(s.replace("nwb/m", "").replace("nwb", ""))


def flux_label(flux: float) -> str:
    db = 20 * math.log10(flux / REF_FLUX)
    return f"{flux:.0f} nWb/m ({db:+.1f} dB re 185)"


def db_between(flux_a: float, flux_b: float) -> float:
    return 20 * math.log10(flux_a / flux_b)


def overbias_for(tape: str, speed_ips: float):
    row = OVERBIAS_TABLE.get(tape)
    if not row:
        return None
    idx = {7.5: 0, 15.0: 1, 30.0: 2}.get(float(speed_ips))
    return None if idx is None else row[idx]


# --------------------------------------------------------------------------
# Tolerances (24 channel head block)
# --------------------------------------------------------------------------

def freq_response_bands(speed_ips: float, mode: str = "repro", sync_bw: str = "narrow"):
    """Return list of (f_lo, f_hi, minus_db, plus_db) bands, tightest first.
    Deviation is relative to the 1 kHz level. Manual E 1/15-16.
    """
    s = float(speed_ips)
    if mode == "sync":
        if sync_bw == "wide":
            return [{30.0: (50, 20000), 15.0: (30, 18000), 7.5: (30, 10000)}[s] + (-2.0, 2.0)]
        return [{30.0: (50, 12000), 15.0: (30, 12000), 7.5: (30, 8000)}[s] + (-2.0, 2.0)]
    if s == 30.0:
        return [(60, 20000, -1.0, 1.0), (50, 20000, -2.0, 2.0)]
    if s == 15.0:
        return [(60, 18000, -1.0, 1.0), (30, 20000, -2.0, 2.0)]
    return [(60, 12000, -1.0, 1.0), (30, 15000, -3.0, 2.0)]


def freq_tolerance_at(f: float, speed_ips: float, mode="repro", sync_bw="narrow"):
    """(minus, plus) tolerance in dB at frequency f, or None if outside spec range."""
    for lo, hi, mn, pl in freq_response_bands(speed_ips, mode, sync_bw):
        if lo <= f <= hi:
            return (mn, pl)
    return None


# S/N for the 24 channel version, manual E 1/16-17. All measured at an
# operating level of 510 nWb/m. "ref_db_over_510" says what the S/N figure is
# referred to: +6 dB above operating level (=1020 nWb/m) or the operating level.
SNR_SPECS = {
    "NAB": {
        "unweighted": {"ref_db_over_510": 6.0, "repro": {30.0: 70, 15.0: 66, 7.5: 67},
                        "sync": {30.0: 68, 15.0: 66, 7.5: 67},
                        "label": "NAB unweighted, re 6 dB above 510 nWb/m"},
        "a_weighted": {"ref_db_over_510": 6.0, "repro": {30.0: 73, 15.0: 70, 7.5: 71},
                        "sync": {30.0: 73, 15.0: 70, 7.5: 71},
                        "label": "NAB ASA-A weighted, re 6 dB above 510 nWb/m"},
    },
    "CCIR": {
        "unweighted": {"ref_db_over_510": 0.0, "repro": {30.0: 63, 15.0: 61, 7.5: 59},
                        "sync": {30.0: 61, 15.0: 60, 7.5: 58},
                        "label": "CCIR linear RMS 30 Hz-20 kHz, re 510 nWb/m"},
        "a_weighted": {"ref_db_over_510": 6.0, "repro": {30.0: 67, 15.0: 65, 7.5: 63},
                        "sync": {30.0: 65, 15.0: 64, 7.5: 62},
                        "label": "CCIR ASA-A weighted, re 6 dB above 510 nWb/m"},
    },
}

SNR_SPECS["AES"] = SNR_SPECS["NAB"]  # AES 30 ips EQ: the manual lists 30 ips under NAB

# Crosstalk rejection between adjacent tracks, 24 channel, 15 ips, jumper narrow.
CROSSTALK_SPEC = {
    "repro": {"min_db": 40.0, "f_lo": 100.0, "f_hi": 12000.0},
    "sync": {1000.0: 20.0, 10000.0: 10.0},
}

# Typical S/N improvement with NR in circuit, manual E 1/18 (Dolby SR / Telcom c4E).
NR_SNR_GAIN_DB = {
    "Dolby SR": {"unweighted": 15.0, "a_weighted": 20.0},
    "Telcom c4": {"unweighted": 20.0, "a_weighted": 20.0},
}
NR_SYSTEMS = ("none", "Dolby A", "Dolby SR", "Dolby A/SR", "Telcom c4")

THD3_MAX_PCT = 1.0          # 3rd harmonic at 1 kHz, 510 nWb/m, all speeds
FLUTTER_MAX_PCT = {30.0: 0.03, 15.0: 0.04, 7.5: 0.06}  # peak weighted DIN 45507
SPEED_DEVIATION_MAX_PCT = 0.2
ERASE_MIN_DB = 75.0

# GUIDELINES (not from the manual; editable in settings)
DEFAULT_GUIDELINES = {
    "level_pass_db": 0.5,        # level within +/- this is a pass
    "level_warn_db": 1.0,        # beyond this is a fail
    "phase_pass_us": 5.0,        # per-track timing scatter after removing azimuth tilt
    "phase_warn_us": 12.5,       # 45 degrees at 10 kHz
    "azimuth_pass_us": 5.0,      # outer-track (1 vs 24) timing difference
    "azimuth_warn_us": 15.0,
    "line_amp_pass_db": 0.2,
    "hum_warn_db": -60.0,        # hum component re operating level
}

# 24 track on 2" : track pitch in mm (centre to centre). Editable.
TRACK_PITCH_MM = {24: 50.8 / 24, 16: 50.8 / 16, 8: 25.4 / 8}  # approx. pitch = tape width / tracks
