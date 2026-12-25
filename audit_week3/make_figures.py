#!/usr/bin/env python3
"""Draws the two report figures. Run: python3 make_figures.py  (needs matplotlib)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Figure 1: class-1 fraction at syndrome 0x4, by hardware epoch (seed 6000 trace)
epochs = list(range(1, 9))
single = [1.0] * 8
pair = [1.0] + [0.0] * 7
fig, ax = plt.subplots(figsize=(6.5, 2.8))
ax.plot(epochs, single, "o--", color="0.5", label="Single case")
ax.plot(epochs, pair, "o-", color="black", label="Pair case")
ax.set(xlabel="Hardware epoch (1 = boot weights)", ylabel="Class-1 fraction at 0x4", ylim=(-0.08, 1.15))
ax.legend(loc="center right")
fig.tight_layout()
fig.savefig("fig_trace_0x4.pdf")

# Figure 2: Task 17 Z logical error rate (%), recorded run and matched-label rerun
groups = ["Test", "Held-out", "Stationary", "Hot pair", "Drift", "Abrupt"]
series = [
    ("Uncalibrated", [3.88, 6.44, 2.38, 5.22, 4.81, 3.11], "0.7"),
    ("Original labels", [5.72, 10.86, 2.37, 9.63, 6.41, 4.48], "black"),
    ("Matched labels", [3.87, 5.49, 2.34, 4.47, 4.73, 3.92], "white"),
]
fig, ax = plt.subplots(figsize=(6.5, 3.2))
w = 0.26
for i, (name, values, color) in enumerate(series):
    ax.bar([x + (i - 1) * w for x in range(len(groups))], values, w, label=name, color=color, edgecolor="black")
ax.set_xticks(range(len(groups)), groups)
ax.set_ylabel("Z logical error rate (%)")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("fig_task17.pdf")
print("wrote fig_trace_0x4.pdf and fig_task17.pdf")
