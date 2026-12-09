# A820 Test

A 24-track test and calibration helper for the **Studer A820 MCH** (written for a MkII
24-track on 2"). It drives a multichannel audio interface, sends a test sequence to every
track at once, reads the machine back and tells you, per track, what is in or out of
tolerance and what to adjust. Tolerances come from the A820 MCH MkII Operating & Service
manual, Vol. 1 (1991).

![Live meter, record azimuth preset](docs/live-meter.png)

Example reports, made with the built-in simulated machine (which has deliberate faults):
[record/repro](docs/example-record-repro-report.html) ·
[reference tape](docs/example-reference-tape-report.html) (download and open in a browser).

## What it does

| Test | What you do on the A820 | What you get |
|---|---|---|
| **Reference tape (MRL)** | Tracks in REPRO, play the tape | Repro level per track (against the tape's flux), repro azimuth, repro frequency response, tape speed, wow & flutter, polarity. Tone sections are found automatically, so any MRL layout works. |
| **Record / repro** | ALL REPRO, ALL READY, RECORD | About 85 s on all tracks: 1 kHz level, 3rd harmonic at 510 nWb/m, 10 kHz timing between tracks (azimuth, in µs and arcmin), 16 spot frequencies plus a log sweep, adjacent-track crosstalk (125 Hz, 1 kHz, 10 kHz), noise (unweighted and A-weighted S/N), hum, flutter. |
| **Playback in REPRO or SYNC** | Play the sequence recorded above | Same analysis with the REPRO or SYNC tolerances (sync narrow/wide jumper). |
| **Record-to-sync crosstalk** | Odd tracks recording, even tracks in SYNC | Leak into the sync outputs (spec ≥20 dB at 1 kHz, ≥10 dB at 10 kHz). |
| **Interface loopback** | No machine; outputs patched to inputs | Per-channel input trims so all 24 channels read the same. |
| **INPUT mode** | ALL INPUT | Line in to line out per track, which separates cabling and interface from the tape path. |
| **I/O meters** | Anything: a test, the live meter, a tone, or just monitoring | Send and return meters for all 24 tracks side by side, so you can watch what goes to the machine and what comes back in real time. See below. |
| **Live meter** | Adjusting trimmers | All 24 tracks at once against the target for each manual step: line amps, repro level, repro/record azimuth (timing slope across the head), bias (peak hold and overbias drop for your tape and speed), record level, record treble, repro bass in record mode, sync level. |

Each report lists findings in plain language with the manual section to use
(for example *4.3.4 Bias, E 4/23*), a per-track table, frequency-response plot, level and
timing charts, and a calibration plan in the manual's order (reproduce first with the
reference tape, then record azimuth, bias, record level, record treble).

## Levels

* **Operating level** (flux at line level): presets 185, 200, 250, **+3** (261), 320, 355,
  **+6** (369), +7, 510, **+9** (521) nWb/m, or a custom value typed as `+7.5`
  (dB re 185 nWb/m) or `400` (nWb/m).
* **Line level**: what the A820 is set to with service functions 009 to 012 (+4 dBu here).
* **Interface 0 dBFS**: stored per interface profile (Metric Halo ULN, Antelope Orion 32HD,
  or your own). The generator puts operating level out at exactly the line level, and the
  inputs are read back in dB relative to operating level.
* **Calibration**: set the profile's 0 dBFS figures, run the loopback (stores per-channel
  input trims), and optionally read one output with an AC millivoltmeter while the app
  plays 1 kHz at line level. The app corrects the output figure from your reading.

## I/O meters

![I/O meters, 1 kHz at operating level on the simulator](docs/io-meters.png)

**Audio interface** at the top picks the device for both inputs and outputs (Settings has separate input and
output pickers). The app remembers the device by name, so it still finds it when macOS renumbers devices. Press
**Rescan** if the ULN or Orion was switched on after the app started. The status next to it says whether the device
is connected and has enough channels for the 24-track routing. Picking a ULN or Orion (a Metric Halo on MHLink shows as "MHLink [...]") also switches to that
interface's level settings (0 dBFS figures and trims).

A meter bridge with two bars per track: **S** (send, interface output to the A820 line in) and **R** (return, A820
line out to the interface input). Bars are RMS over 300 ms on a dBFS scale, with a peak-hold line, a mark at
operating level for each side, and a clip latch. Under each track: the return, the send, and **Δ = return − send**,
the gain through the machine (green within ±0.25 dB, amber to ±0.75 dB). The readout can be dB re operating level,
dBFS or dBu. Above the bridge: how many returns are live, their mean and spread, and the highest and lowest track.

The meters follow whatever is using the interface: the record/repro and loopback tests (so you can watch the 85 s
sequence go through), tape captures, and the live meter. With nothing running, **Monitor inputs** watches the
returns only (reference tape, or a DAW playing into the machine), and **Send tone** puts a tone on all tracks or a
list such as `1-8,17`. Send meters show what this app sends; another program's output shows up only in the returns.

## Dolby SR / noise reduction

If the machine has NRS modules (set **Noise reduction fitted** in Settings, default Dolby SR), every alignment test
must be run with NR switched out (NRS OFF, or NRS ALIGN which bypasses it). The Tests page shows this reminder and
each report says whether NR was in or out. On top of that:

* **NR decoding playback check**: record the sequence with NR on and play it back with NR on. The decoded result should
  match the input. S/N limits are raised by the manual's typical NR gain (Dolby SR: +15 dB unweighted, +20 dB A-weighted).
* **Dolby level presets** in the live meter: Dolby A tone (850 Hz) and Dolby SR noise (recorded 15 dB below Dolby level,
  so 15 dB is added) read against the Dolby level in Settings (A820 default: operating level, 0 VU). Manual 4.5.5.

## Install and run (macOS)

1. Download or clone this repository.
2. Double-click **`A820 Test.command`**. The first run creates a private Python environment
   and installs `numpy` and `sounddevice` (needs internet once). If macOS blocks it, right-click,
   choose Open, then Open again.
3. The control panel opens in your browser at `http://127.0.0.1:8820`. Allow microphone
   access for Terminal if macOS asks, because that is how Core Audio inputs are granted.

From a terminal:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python3 -m a820test                 # control panel
.venv/bin/python3 -m a820test --simulate      # try it with the simulated A820
.venv/bin/python3 -m a820test devices         # list interfaces and channel counts
.venv/bin/python3 -m a820test run repro       # run a test without the browser
.venv/bin/python3 -m a820test demo            # simulator: write two example reports
```

Settings live in `~/A820 Test/settings.json`, and reports (HTML and raw JSON) go in
`~/A820 Test/results/`.

### First session checklist

1. **Settings**: pick the interface's input/output device (for example the ULN-8 or Orion 32HD in
   Core Audio), the channel routing (track → output, track → input, e.g. `1-24` or `9-32`),
   speed, EQ (NAB, CCIR, or AES at 30 ips), tape type and operating level.
2. **Interface calibration**: enter 0 dBFS in dBu for that interface as it is set up, run the loopback,
   then press *Use last loopback as calibration*. Then do the voltmeter step if you have a meter.
3. **INPUT-mode test** on the A820 to confirm the line amps and wiring.
4. **Reference tape**, then the **record/repro test**, and use the live meter for each adjustment the
   report asks for. Re-run the test to confirm.

## Notes and limits

* Tolerances from the manual: frequency response (E 1/15), sync response (E 1/15-16), S/N for the 24
  channel head (E 1/16-17, all specified at 510 nWb/m, so a lower operating level reads lower S/N by
  design), crosstalk (E 1/18), 3rd harmonic ≤1% at 510 nWb/m, wow & flutter (technical data, section 1), overbias table
  (E 4/24). Level, timing and hum limits are guidelines and can be changed in Settings.
* Flutter uses an approximation of the DIN 45507 weighting curve: good for spotting a problem, not a
  replacement for a flutter meter.
* Track timing is measured at 10 kHz with the 1 kHz phase used to resolve whole cycles. The arcmin
  figure assumes a track pitch of 50.8 mm / 24.
* Crosstalk includes whatever the snake, patchbay and interface add, so run the loopback test to see
  that part on its own.
* The A820's own autocal only reports "failed" and switches channels off. The per-track numbers here
  are meant to show *why*.

## Tests

```bash
python3 tests/test_sim.py   # or: python3 -m pytest tests
```

The tests run the full analysis against the simulated machine with known faults (level error,
polarity, HF loss, azimuth tilt, speed error) and check that each one is found.
