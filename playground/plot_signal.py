import os
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "test_signal.h5")
OUT = os.path.join(HERE, "signal_plot.png")


def first_dataset(group, prefix=""):
    found = []
    for key, item in group.items():
        path = prefix + "/" + key
        if isinstance(item, h5py.Dataset):
            found.append((path, item))
        elif isinstance(item, h5py.Group):
            found.extend(first_dataset(item, path))
    return found


with h5py.File(SRC, "r") as f:
    datasets = first_dataset(f)
    print("Datasets:", [(p, d.shape) for p, d in datasets])
    numeric = [(p, d) for p, d in datasets if np.issubdtype(d.dtype, np.number)]
    if not numeric:
        raise SystemExit("No numeric datasets found")
    # Keep only the first 0.5 seconds of each dataset.
    arrays = {p: d[: int(0.5 * d.attrs["sample_rate_hz"])] for p, d in numeric}

fig, ax = plt.subplots(figsize=(10, 4))
names = list(arrays)
if len(names) >= 2 and arrays[names[0]].ndim == 1 and arrays[names[1]].ndim == 1 \
        and arrays[names[0]].shape == arrays[names[1]].shape and len(names) == 2:
    ax.plot(arrays[names[0]], arrays[names[1]])
    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1])
else:
    for p in names:
        ax.plot(np.ravel(arrays[p]), label=p)
    ax.set_xlabel("sample")
    ax.set_ylabel("amplitude")
    ax.legend()
ax.set_title("Signal from test_signal.h5 (first 0.5 s)")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(OUT, dpi=150)
print("Saved", OUT)
