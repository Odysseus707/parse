"""Grow a planted-truth agent history, every step captured by ``parse.capture.run_tracked``.

The story: an agent looks for a 30 Hz tone in a recording. A band-pass analysis works,
a refactor breaks it (the filter is built with the Nyquist rate where the sample rate
belongs) and the newest versions stay broken; a spectrogram script is made and later
deleted; a detrending branch is tried and dropped; a filter setting is changed and
reverted; then a new recording arrives, so plots made from the old one go stale.

Every file is written and run through shell commands, as an agent would, and each
analysis run is checked against the planted truth ("peak within 1 Hz of 30 Hz").
Outputs: ``events.jsonl`` + ``cas/`` (the history) and ``truth.json`` (the planted facts,
from this script's own log -- never from Parse).

    uv run python histories/scripted/generate.py
"""

from __future__ import annotations

import json
import re
import shutil
import textwrap
from datetime import datetime, timezone
from pathlib import Path

from parse.capture import EventLog, FakeClock, run_tracked

HERE = Path(__file__).parent
WORKSPACE = HERE / "workspace"
TRUE_HZ = 30.0

MAKE_DATA_V1 = '''
import h5py
import numpy as np

sample_rate_hz = 1024
duration_s = 4
t = np.arange(sample_rate_hz * duration_s) / sample_rate_hz
rng = np.random.default_rng(seed=0)
signal = np.sin(2 * np.pi * 30 * t) + 0.3 * rng.standard_normal(t.size)

with h5py.File("data.h5", "w") as f:
    f.attrs["description"] = "Test recording: 30 Hz tone plus noise"
    d = f.create_dataset("signal", data=signal)
    d.attrs["sample_rate_hz"] = sample_rate_hz
print(f"wrote data.h5 ({signal.size} samples at {sample_rate_hz} Hz)")
'''

MAKE_DATA_V2 = '''
import h5py
import numpy as np

# New recording from the lab: higher sample rate, mains hum and a slow drift.
sample_rate_hz = 2048
duration_s = 8
t = np.arange(sample_rate_hz * duration_s) / sample_rate_hz
rng = np.random.default_rng(seed=1)
tone = np.sin(2 * np.pi * 30 * t)
mains_hum = 1.5 * np.sin(2 * np.pi * 60 * t)
drift = 0.8 * t / duration_s
signal = tone + mains_hum + drift + 0.3 * rng.standard_normal(t.size)

with h5py.File("data.h5", "w") as f:
    f.attrs["description"] = "Lab recording: 30 Hz tone, 60 Hz mains hum, drift, noise"
    d = f.create_dataset("signal", data=signal)
    d.attrs["sample_rate_hz"] = sample_rate_hz
print(f"wrote data.h5 ({signal.size} samples at {sample_rate_hz} Hz)")
'''

PLOT_SIGNAL = '''
import sys
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with h5py.File(sys.argv[1], "r") as f:
    x = f["signal"][:]
    fs = f["signal"].attrs["sample_rate_hz"]

n = int(0.5 * fs)
plt.figure(figsize=(8, 3))
plt.plot(x[:n])
plt.xlabel("sample")
plt.ylabel("amplitude")
plt.title("Time series (first 0.5 s)")
plt.savefig("signal_plot.png", dpi=80)
print("saved signal_plot.png")
'''

ANALYZE_V1 = '''
import sys
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with h5py.File(sys.argv[1], "r") as f:
    x = f["signal"][:]
    fs = f["signal"].attrs["sample_rate_hz"]

spectrum = np.abs(np.fft.fft(x))[: x.size // 2]
freqs = np.fft.fftfreq(x.size, d=1 / fs)[: x.size // 2]
peak = freqs[1:][np.argmax(spectrum[1:])]
print(f"PEAK_HZ={peak:.2f}")

plt.figure(figsize=(8, 3))
plt.plot(freqs, spectrum)
plt.xlabel("frequency (Hz)")
plt.ylabel("magnitude")
plt.title("Spectrum")
plt.savefig("spectrum.png", dpi=80)
'''

ANALYZE_V2 = '''
import json
import sys
import h5py
import numpy as np
from scipy.signal import butter, sosfiltfilt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with h5py.File(sys.argv[1], "r") as f:
    x = f["signal"][:]
    fs = f["signal"].attrs["sample_rate_hz"]

# Band-pass around the tone before looking for the peak.
params = json.load(open("filter_params.json"))
sos = butter(params["order"], [params["low_hz"], params["high_hz"]], btype="bandpass",
             fs=fs, output="sos")
x = sosfiltfilt(sos, x)

spectrum = np.abs(np.fft.fft(x))[: x.size // 2]
freqs = np.fft.fftfreq(x.size, d=1 / fs)[: x.size // 2]
peak = freqs[1:][np.argmax(spectrum[1:])]
print(f"PEAK_HZ={peak:.2f}")

plt.figure(figsize=(8, 3))
plt.plot(freqs, spectrum)
plt.xlabel("frequency (Hz)")
plt.ylabel("magnitude")
plt.title("Spectrum after band-pass")
plt.savefig("spectrum.png", dpi=80)
'''

ANALYZE_V3 = '''
import json
import sys
import h5py
import numpy as np
from scipy.signal import butter, sosfiltfilt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with h5py.File(sys.argv[1], "r") as f:
    x = f["signal"][:]
    fs = f["signal"].attrs["sample_rate_hz"]

params = json.load(open("filter_params.json"))
sos = butter(params["order"], [params["low_hz"], params["high_hz"]], btype="bandpass",
             fs=fs, output="sos")
x = sosfiltfilt(sos, x)

# Hann window against leakage; parabolic interpolation for a sub-bin peak estimate.
x = x * np.hanning(x.size)
spectrum = np.abs(np.fft.fft(x))[: x.size // 2]
freqs = np.fft.fftfreq(x.size, d=1 / fs)[: x.size // 2]
k = 1 + np.argmax(spectrum[1:-1])
a, b, c = np.log(spectrum[k - 1 : k + 2] + 1e-12)
offset = 0.5 * (a - c) / (a - 2 * b + c)
peak = (k + offset) * fs / x.size
print(f"PEAK_HZ={peak:.2f}")

plt.figure(figsize=(8, 3))
plt.plot(freqs, spectrum)
plt.axvline(peak, color="r", ls="--")
plt.xlabel("frequency (Hz)")
plt.ylabel("magnitude")
plt.title(f"Windowed spectrum after band-pass, peak {peak:.2f} Hz")
plt.savefig("spectrum.png", dpi=80)
'''

# The refactor: same steps as functions with a CLI, but the filter is now designed with
# the Nyquist rate passed as the sample rate, which moves the pass band to 40-80 Hz.
ANALYZE_V4 = '''
"""Find the dominant tone in a recording."""
import argparse
import json
import h5py
import numpy as np
from scipy.signal import butter, sosfiltfilt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_signal(path):
    with h5py.File(path, "r") as f:
        return f["signal"][:], f["signal"].attrs["sample_rate_hz"]


def bandpass(x, fs, params):
    nyquist = fs / 2
    sos = butter(params["order"], [params["low_hz"], params["high_hz"]], btype="bandpass",
                 fs=nyquist, output="sos")
    return sosfiltfilt(sos, x)


def peak_frequency(x, fs):
    x = x * np.hanning(x.size)
    spectrum = np.abs(np.fft.fft(x))[: x.size // 2]
    k = 1 + np.argmax(spectrum[1:-1])
    a, b, c = np.log(spectrum[k - 1 : k + 2] + 1e-12)
    offset = 0.5 * (a - c) / (a - 2 * b + c)
    freqs = np.fft.fftfreq(x.size, d=1 / fs)[: x.size // 2]
    return (k + offset) * fs / x.size, freqs, spectrum


def plot_spectrum(freqs, spectrum, peak, out):
    plt.figure(figsize=(8, 3))
    plt.plot(freqs, spectrum)
    plt.axvline(peak, color="r", ls="--")
    plt.xlabel("frequency (Hz)")
    plt.ylabel("magnitude")
    plt.title(f"Spectrum, peak {peak:.2f} Hz")
    plt.savefig(out, dpi=80)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    args = parser.parse_args()
    x, fs = load_signal(args.data)
    x = bandpass(x, fs, json.load(open("filter_params.json")))
    peak, freqs, spectrum = peak_frequency(x, fs)
    print(f"PEAK_HZ={peak:.2f}")
    plot_spectrum(freqs, spectrum, peak, "spectrum.png")


if __name__ == "__main__":
    main()
'''

ANALYZE_V5 = ANALYZE_V4.replace(
    '    parser.add_argument("data")\n',
    '    parser.add_argument("data")\n'
    '    parser.add_argument("--out", default="spectrum.png", help="where to save the plot")\n'
    '    parser.add_argument("--verbose", action="store_true")\n',
).replace(
    '    x, fs = load_signal(args.data)\n',
    '    x, fs = load_signal(args.data)\n'
    '    if args.verbose:\n'
    '        print(f"loaded {x.size} samples at {fs} Hz")\n',
).replace('plot_spectrum(freqs, spectrum, peak, "spectrum.png")',
          "plot_spectrum(freqs, spectrum, peak, args.out)")

ANALYZE_V6 = ANALYZE_V5.replace(
    "    spectrum = np.abs(np.fft.fft(x))[: x.size // 2]\n",
    "    spectrum = np.abs(np.fft.rfft(x))  # rfft: half the work for real input\n",
).replace(
    "    freqs = np.fft.fftfreq(x.size, d=1 / fs)[: x.size // 2]\n",
    "    freqs = np.fft.rfftfreq(x.size, d=1 / fs)\n",
)

SPECTROGRAM = '''
import sys
import h5py
import numpy as np
from scipy.signal import spectrogram
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with h5py.File(sys.argv[1], "r") as f:
    x = f["signal"][:]
    fs = f["signal"].attrs["sample_rate_hz"]

# Time-frequency view: does the tone stay at one frequency over the recording?
freqs, times, power = spectrogram(x, fs=fs, nperseg=256)
band = freqs[np.argmax(power.mean(axis=1))]
print(f"DOMINANT_BAND_HZ={band:.1f}")
plt.figure(figsize=(8, 3))
plt.pcolormesh(times, freqs, 10 * np.log10(power + 1e-12), shading="auto")
plt.ylim(0, 100)
plt.xlabel("time (s)")
plt.ylabel("frequency (Hz)")
plt.title("Spectrogram")
plt.savefig("spectrogram.png", dpi=80)
'''

DETREND_V1 = '''
import sys
import h5py
import numpy as np
from scipy.signal import detrend
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with h5py.File(sys.argv[1], "r") as f:
    x = f["signal"][:]
    fs = f["signal"].attrs["sample_rate_hz"]

# Try removing a linear trend instead of filtering.
x = detrend(x, type="linear")
spectrum = np.abs(np.fft.rfft(x))
freqs = np.fft.rfftfreq(x.size, d=1 / fs)
peak = freqs[1:][np.argmax(spectrum[1:])]
print(f"PEAK_HZ={peak:.2f}")
plt.figure(figsize=(8, 3))
plt.plot(x[: int(0.5 * fs)])
plt.title("Linearly detrended signal")
plt.savefig("detrended.png", dpi=80)
'''

DETREND_V2 = DETREND_V1.replace(
    '# Try removing a linear trend instead of filtering.\nx = detrend(x, type="linear")\n',
    "# Linear was not enough: fit and subtract a degree-5 polynomial trend.\n"
    "t = np.arange(x.size)\n"
    "x = x - np.polyval(np.polyfit(t, x, 5), t)\n",
).replace("Linearly detrended signal", "Polynomial (degree 5) detrended signal")

NOTES = [
    "# Notes\n\nGoal: find the frequency of the tone in data.h5.\n",
    "# Notes\n\nGoal: find the frequency of the tone in data.h5.\n\n"
    "- Plain FFT finds the peak; a 20-40 Hz band-pass filter makes it clean.\n"
    "- Hann window + interpolation gives a sub-bin estimate.\n",
    "# Notes\n\nGoal: find the frequency of the tone in data.h5.\n\n"
    "- Plain FFT finds the peak; a 20-40 Hz band-pass filter makes it clean.\n"
    "- Hann window + interpolation gives a sub-bin estimate.\n"
    "- Refactored analyze.py into functions with a command-line interface.\n",
    "# Notes\n\nGoal: find the frequency of the tone in data.h5.\n\n"
    "- Plain FFT finds the peak; a 20-40 Hz band-pass filter makes it clean.\n"
    "- Hann window + interpolation gives a sub-bin estimate.\n"
    "- Refactored analyze.py into functions with a command-line interface.\n"
    "- New lab recording arrived: 2048 Hz, with 60 Hz mains hum and drift.\n",
]

PARAMS_V1 = '{"low_hz": 20, "high_hz": 40, "order": 4}\n'
PARAMS_V2 = '{"low_hz": 25, "high_hz": 35, "order": 8}\n'


def write(path: str, content: str) -> str:
    """A shell command that writes ``content`` to ``path`` (how agents write files)."""
    body = textwrap.dedent(content).strip("\n") + "\n"
    assert "PARSE_EOF" not in body
    return f"cat > {path} <<'PARSE_EOF'\n{body}PARSE_EOF"


def peak_check(stdout: str) -> bool | None:
    m = re.search(r"PEAK_HZ=([-\d.]+)", stdout)
    return None if m is None else abs(float(m.group(1)) - TRUE_HZ) < 1.0


def main() -> None:
    for stale in (WORKSPACE, HERE / "cas", HERE / "events.jsonl"):
        if stale.is_dir():
            shutil.rmtree(stale)
        elif stale.exists():
            stale.unlink()
    WORKSPACE.mkdir()
    clock = FakeClock(datetime(2026, 11, 20, 9, 0, tzinfo=timezone.utc))
    log = EventLog(HERE / "events.jsonl", "sess_scripted_tone", clock=clock)
    steps: list[dict] = []

    def step(intent: str, command: str, check: bool = False) -> None:
        run = run_tracked(command, WORKSPACE, log, intent=intent,
                          check=peak_check if check else None,
                          check_name="peak within 1 Hz of 30 Hz" if check else "")
        if run.exit_code != 0:
            raise SystemExit(f"step failed: {intent}\n{run.stderr}")
        steps.append({"step": len(steps) + 1, "intent": intent, "command": command,
                      "check_passed": run.check_passed,
                      "stdout": run.stdout.strip()[-200:],
                      "used": [f"{e['path']}@v{e['version']}" for e in run.used],
                      "generated": [f"{e['path']}@v{e['version']}" for e in run.generated],
                      "deleted": run.deleted})

    analyze = "python analyze.py data.h5"
    step("write a script that makes the test recording", write("make_data.py", MAKE_DATA_V1))
    step("make the test recording", "python make_data.py")
    step("start a notes file with the goal", write("notes.md", NOTES[0]))
    step("write a script that plots the raw time series", write("plot_signal.py", PLOT_SIGNAL))
    step("plot the raw time series", "python plot_signal.py data.h5")
    step("first analysis: plain FFT peak", write("analyze.py", ANALYZE_V1))
    step("run the plain FFT analysis", analyze, check=True)
    step("add filter settings for a 20-40 Hz band-pass", write("filter_params.json", PARAMS_V1))
    step("band-pass the signal before the FFT", write("analyze.py", ANALYZE_V2))
    step("run the band-pass analysis", analyze, check=True)
    step("write a spectrogram script to see the tone over time",
         write("spectrogram.py", SPECTROGRAM))
    step("run the spectrogram", "python spectrogram.py data.h5")
    step("try detrending instead of filtering", write("detrend.py", DETREND_V1))
    step("run the linear detrend", "python detrend.py data.h5", check=True)
    step("add a Hann window and interpolated peak", write("analyze.py", ANALYZE_V3))
    step("run the windowed analysis", analyze, check=True)
    step("note what works so far", write("notes.md", NOTES[1]))
    step("detrend with a degree-5 polynomial instead", write("detrend.py", DETREND_V2))
    step("run the polynomial detrend", "python detrend.py data.h5", check=True)
    step("tighten the band to 25-35 Hz with a steeper filter",
         write("filter_params.json", PARAMS_V2))
    step("run the analysis with the tighter band", analyze, check=True)
    step("revert the filter settings: the order-8 filter rings at the edges",
         write("filter_params.json", PARAMS_V1))
    step("rerun the analysis with the original band", analyze, check=True)
    step("drop the detrending approach; the band-pass already removes drift",
         "rm detrend.py detrended.png")
    step("refactor analyze.py into functions with a command-line interface",
         write("analyze.py", ANALYZE_V4))
    step("run the refactored analysis", analyze, check=True)
    step("note the refactor", write("notes.md", NOTES[2]))
    step("add --out and --verbose options", write("analyze.py", ANALYZE_V5))
    step("run the analysis with the new options", f"{analyze} --verbose", check=True)
    step("clean up: remove the spectrogram script and plot", "rm spectrogram.py spectrogram.png")
    step("the lab sent a new recording; update the data script", write("make_data.py", MAKE_DATA_V2))
    step("make the new recording", "python make_data.py")
    step("note the new recording", write("notes.md", NOTES[3]))
    step("switch to rfft for speed", write("analyze.py", ANALYZE_V6))
    step("run the analysis on the new recording", f"{analyze} --verbose", check=True)
    step("replot the raw time series of the new recording", "python plot_signal.py data.h5")

    runs = [s for s in steps if s["check_passed"] is not None]
    passed = [{"script": next(u for u in s["used"] if ".py@" in u), "step": s["step"],
               "passed": s["check_passed"]} for s in runs]
    truth = {"steps": steps, "check_results": passed}
    (HERE / "truth.json").write_text(json.dumps(truth, indent=2) + "\n")
    versions = sum(len(chain) for chain in log.registry.versions.values())
    print(f"{len(steps)} steps, {versions} artifact versions, {log.count} events")
    for s in steps:
        if s["check_passed"] is not None:
            print(f"  step {s['step']:2d} {'PASS' if s['check_passed'] else 'FAIL'} "
                  f"{s['used']} {s['stdout'].splitlines()[-1]}")


if __name__ == "__main__":
    main()
