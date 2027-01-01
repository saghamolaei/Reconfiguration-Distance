#!/usr/bin/env python3
"""Learn an empirical exponential upper bound:

    steps <= A * path_length * c^cutwidth

The base c is determined by the maximum observed growth
between consecutive cutwidth maxima.

The constant A is determined using all observations.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if len(sys.argv) != 2:
    print(f"Usage: python {sys.argv[0]} <input_file>")
    sys.exit(1)

input_file = sys.argv[1]

try:
    df = pd.read_csv(input_file, sep=None, engine="python")
except Exception as e:
    print(f"ERROR: could not read {input_file}: {e}")
    sys.exit(1)

# Required columns.
required = [
    "timed_out",
    "k_reconfiguration",
    "dfs_nodes_expanded",
    "initial_vertices"
]

missing = [c for c in required if c not in df.columns]
if missing:
    print(f"ERROR: missing columns: {missing}")
    sys.exit(1)

# Convert numeric columns.
numeric_columns = [
    "k_reconfiguration",
    "dfs_nodes_expanded",
    "initial_vertices",
    "cutwidth_max_search",
    "cutwidth_target",
    "cutwidth_bound"
]

for c in numeric_columns:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

# Parse timeout values.
df["timed_out"] = (
    df["timed_out"].astype(str).str.strip().str.lower()
    .isin(["true", "1", "yes"])
)

# Remove timeouts and invalid instances.
df = df[~df["timed_out"]]
df = df[df["k_reconfiguration"] >= 1]
df = df[df["dfs_nodes_expanded"] > 0]
df = df[df["initial_vertices"] > 0]

if df.empty:
    print("ERROR: no valid observations.")
    sys.exit(1)

# Select the cutwidth column.
CW_COL = None

for candidate in [
    "cutwidth_max_search",
    "cutwidth_target",
    "cutwidth_bound"
]:
    if candidate in df.columns and df[candidate].nunique() > 1:
        CW_COL = candidate
        break

if CW_COL is None:
    print("ERROR: no varying cutwidth column found.")
    sys.exit(1)

df = df[df[CW_COL] >= 0].copy()

if df[CW_COL].nunique() < 2:
    print("ERROR: at least two distinct cutwidth values are required.")
    sys.exit(1)

# Normalize by path length, not grid size.
df["steps_per_vertex"] = (
    df["dfs_nodes_expanded"] / df["initial_vertices"]
)

# --------------------------------------------------------------- #
# Maximum observations for each cutwidth.
# --------------------------------------------------------------- #
maxima = (
    df.groupby(CW_COL)["steps_per_vertex"]
    .max()
    .sort_index()
)

cw = maxima.index.to_numpy(dtype=float)
max_steps = maxima.to_numpy(dtype=float)

# --------------------------------------------------------------- #
# Learn the exponential base from consecutive maximum points.
# --------------------------------------------------------------- #
log_growth = np.diff(np.log(max_steps)) / np.diff(cw)

slope = max(0.0, float(np.max(log_growth)))
base = float(np.exp(slope))

# --------------------------------------------------------------- #
# Find A using ALL observations.
# This shifts the exponential curve upward until it covers
# every observed point.
# --------------------------------------------------------------- #
x = df[CW_COL].to_numpy(dtype=float)
y = df["steps_per_vertex"].to_numpy(dtype=float)

log_A = float(np.max(np.log(y) - slope * x))
A = float(np.exp(log_A))

# --------------------------------------------------------------- #
# Verify the upper bound.
# --------------------------------------------------------------- #
predicted = A * base ** x
covered = np.all(y <= predicted * (1 + 1e-10))

print(f"Input file: {input_file}")
print(f"Cutwidth column: {CW_COL}")
print(f"Rows used: {len(df)}")
print(f"Distinct path lengths: {df['initial_vertices'].nunique()}")
print(f"Path length range: {df['initial_vertices'].min():.0f}"
      f" .. {df['initial_vertices'].max():.0f}")
print(f"Distinct cutwidths: {len(maxima)}")
print()

print("Learned empirical upper bound:")
print(f"  steps <= {A:.6g} * path_length * {base:.6g}^cutwidth")
print(f"  A                 = {A:.6g}")
print(f"  c                 = {base:.6f}")
print(f"  log(c)            = {slope:.6f}")
print(f"  maximum growth    = {np.max(log_growth):.6f}")
print(f"  covers all points = {covered}")
print()

print("Maximum observations per cutwidth:")
print(f"{'Cutwidth':>12} | {'Max steps/vertex':>18}")
print("-" * 34)

for k, value in zip(cw, max_steps):
    print(f"{k:12.0f} | {value:18.6g}")

print()

# --------------------------------------------------------------- #
# Plot.
# --------------------------------------------------------------- #
fig, ax = plt.subplots(figsize=(10, 6))

# All observations, colored by path length.
scatter = ax.scatter(
    df[CW_COL],
    df["steps_per_vertex"],
    c=df["initial_vertices"],
    cmap="viridis",
    s=12,
    alpha=0.45,
    label="Observations"
)

cbar = fig.colorbar(scatter, ax=ax)
cbar.set_label("Number of vertices in path")

# Connect the maximum observations per cutwidth.
ax.plot(
    cw,
    max_steps,
    "o-",
    markersize=5,
    linewidth=1.5,
    label="Maximum per cutwidth"
)

# Learned exponential upper bound.
cw_grid = np.linspace(cw.min(), cw.max(), 200)
upper_bound = A * base ** cw_grid

ax.plot(
    cw_grid,
    upper_bound,
    "-",
    color="black",
    linewidth=2,
    label=f"Upper bound: {A:.3g} × {base:.4f}^cutwidth"
)

ax.set_yscale("log")
ax.set_xlabel(f"Cutwidth")
ax.set_ylabel("DFS expansions per path vertex (log scale)")
ax.set_title(f"Learned empirical upper bound (c = {base:.4f})")

ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=9, loc="best")

fig.tight_layout()
fig.savefig("empirical_upper_bound.png", dpi=150)
plt.close(fig)

print("Wrote empirical_upper_bound.png")
