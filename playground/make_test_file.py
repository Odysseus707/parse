from pathlib import Path

import h5py
import numpy as np

sample_rate_hz = 1024
duration_s = 4
t = np.arange(sample_rate_hz * duration_s) / sample_rate_hz

rng = np.random.default_rng(seed=0)
signal = np.sin(2 * np.pi * 30 * t) + 0.3 * rng.standard_normal(t.size)

out_path = Path(__file__).parent / "test_signal.h5"
with h5py.File(out_path, "w") as f:
    f.attrs["description"] = "Fake test signal: 30 Hz sine wave plus random noise"
    dataset = f.create_dataset("signal", data=signal)
    dataset.attrs["units"] = "arbitrary"
    dataset.attrs["sample_rate_hz"] = sample_rate_hz
    dataset.attrs["start_time_s"] = 0.0

print(f"wrote {out_path} ({signal.size} samples)")
