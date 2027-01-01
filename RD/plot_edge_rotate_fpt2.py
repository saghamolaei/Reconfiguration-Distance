#!/usr/bin/env python3
"""Plot measured edge-rotate search output against the move bound k.

For each k, the plotted summary is the MAXIMUM over trials, not the median.
The exponential envelope is fitted to these upper observations using the
same rule as the earlier plot2.py:

    beta = max(0, max_j (log M[j+1] - log M[j])/(k[j+1] - k[j]))
    c = exp(beta)
    A = exp(max_j(log M[j] - beta*k[j]))

so that M(k) <= A*c**k for every observed k.  For elapsed time, M(k) is the
maximum measured wall-clock time.  For DFS expansions, one is added to the
observations before fitting and plotting, so the zero-expansion case remains
visible on the logarithmic axis.

The measured maxima are shown as points and the fitted exponential envelope
A*c^k is drawn on a logarithmic y-axis, where it appears as a straight line.
For DFS expansions, the plotted quantity is expansions + 1 so zero values
remain visible on the logarithmic axis; subtract one to recover the original
quantity and its corresponding upper bound.

Input: benchmark_results.csv produced by benchmark_edge_rotate_fpt.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def read_rows(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    required = {"k", "elapsed_seconds", "expanded_dfs_nodes"}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"CSV is missing required column(s): {', '.join(sorted(missing))}"
            )
        for line_no, raw in enumerate(reader, start=2):
            try:
                k = int(raw["k"])
                elapsed = float(raw["elapsed_seconds"])
                nodes = int(raw["expanded_dfs_nodes"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid numeric value on CSV line {line_no}") from exc
            if k < 0 or elapsed < 0 or nodes < 0:
                raise ValueError(f"negative value on CSV line {line_no}")
            rows.append({**raw, "k": k, "elapsed_seconds": elapsed,
                         "expanded_dfs_nodes": nodes})
    if not rows:
        raise ValueError("CSV contains no benchmark observations")
    return rows


def upper_maxima(rows: list[dict[str, object]],
                 metric: str) -> tuple[list[int], list[float]]:
    """Return max metric value over trials at each k."""
    grouped: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        value = float(row[metric])
        grouped[int(row["k"])].append(value)
    ks = sorted(grouped)
    maxima = [max(grouped[k]) for k in ks]
    return ks, maxima


def fit_upper_exponential(ks: list[int], maxima: list[float]) -> tuple[float, float, float]:
    """Fit A*c^k above all max-per-k observations using max log-slope.

    Returns (A, c, beta), where beta=log(c).  This is the upper-envelope
    construction used in the earlier experiment plotting code.
    """
    if len(ks) != len(maxima) or not ks:
        raise ValueError("ks and maxima must be nonempty and have equal length")
    if any(y <= 0 or not math.isfinite(y) for y in maxima):
        raise ValueError("upper-envelope values must be finite and positive")
    if any(b <= a for a, b in zip(ks, ks[1:])):
        raise ValueError("k values must be strictly increasing")

    log_values = [math.log(y) for y in maxima]
    slopes = [
        (log_values[i + 1] - log_values[i]) / (ks[i + 1] - ks[i])
        for i in range(len(ks) - 1)
    ]
    beta = max([0.0, *slopes])
    log_a = max(log_y - beta * k for k, log_y in zip(ks, log_values))
    return math.exp(log_a), math.exp(beta), beta


def envelope_points(ks: list[int], A: float, beta: float,
                    samples_per_interval: int = 20) -> tuple[list[float], list[float]]:
    if len(ks) == 1:
        x = [float(ks[0])]
    else:
        count = (len(ks) - 1) * samples_per_interval + 1
        lo, hi = float(ks[0]), float(ks[-1])
        x = [lo + (hi - lo) * i / (count - 1) for i in range(count)]
    y = [A * math.exp(beta * k) for k in x]
    return x, y


def plot_upper_envelope(
    rows: list[dict[str, object]],
    metric: str,
    output: Path,
    title: str,
    ylabel: str,
    *,
    plot_offset: float = 0.0,
) -> dict[str, object]:
    # Summary points are maxima over trials at each k, never medians or means.
    # A positive offset keeps zero-valued counts representable on a log axis.
    ks, maxima = upper_maxima(rows, metric)
    plotted_maxima = [m + plot_offset for m in maxima]
    if any(value <= 0 for value in plotted_maxima):
        raise ValueError(
            f"{metric} has a zero maximum for at least one k; a logarithmic "
            "y-axis requires positive values."
        )
    A, c, beta = fit_upper_exponential(ks, plotted_maxima)
    xline, yline = envelope_points(ks, A, beta)

    fig, ax = plt.subplots(figsize=(7.4, 4.7))
    first_individual = True
    zero_individuals_omitted = 0
    for row in rows:
        value = float(row[metric]) + plot_offset
        if value <= 0:
            # Log axes cannot display zero; the max-at-k point is still shown.
            zero_individuals_omitted += 1
            continue
        ax.scatter(
            int(row["k"]), value, s=22, alpha=0.35,
            label="Individual trials" if first_individual else None,
        )
        first_individual = False

    ax.plot(ks, plotted_maxima,
            linestyle="None", marker="o", markersize=6,
            label="Maximum over trials at each $k$")
    ax.plot(xline, yline, linewidth=2.0,
            label=rf"Upper exponential envelope: $A c^k$ ($c={c:.4g}$)")
    ax.set_xlabel("Move bound $k$")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_yscale("log")
    ax.grid(True, which="both", linewidth=0.5, alpha=0.5)
    ax.legend()
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    pdf = output.with_suffix(".pdf")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    return {
        "metric": metric,
        "maxima_by_k": [
            {
                "k": k,
                "maximum_observed": m,
                "maximum_plotted": m + plot_offset,
                "fitted_upper_envelope": max(0.0, A * math.exp(beta * k) - plot_offset),
                "fitted_upper_envelope_plotted": A * math.exp(beta * k),
            }
            for k, m in zip(ks, maxima)
        ],
        "A_for_fitted_metric": A,
        "c": c,
        "log_c": beta,
        "plot_offset": plot_offset,
        "zero_individual_observations_omitted_from_log_plot": zero_individuals_omitted,
        "fit_description": "maximum consecutive log-slope of the max-over-trials observations after adding plot_offset; intercept is chosen to cover every observed maximum",
        "png": str(output),
        "pdf": str(pdf),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot maximum measured runtime and DFS work versus move bound k"
    )
    parser.add_argument("csv", type=Path,
                        help="benchmark_results.csv from benchmark_edge_rotate_fpt.py")
    parser.add_argument("--outdir", type=Path, default=Path("edge_rotate_plots"))
    parser.add_argument(
        "--linear-time", action="store_true",
        help="accepted for compatibility; plots now always use logarithmic y-axes",
    )
    args = parser.parse_args()

    rows = read_rows(args.csv)
    args.outdir.mkdir(parents=True, exist_ok=True)

    runtime_fit = plot_upper_envelope(
        rows, "elapsed_seconds", args.outdir / "runtime_vs_k.png",
        "Measured edge-rotate DFS runtime vs move bound",
        "Measured wall-clock time (seconds)",
    )

    # Add one to DFS expansions before fitting and plotting. This keeps the
    # zero-expansion case visible while preserving a logarithmic y-axis.
    nodes_fit = plot_upper_envelope(
        rows, "expanded_dfs_nodes", args.outdir / "dfs_nodes_vs_k.png",
        "Maximum expanded DFS nodes vs move bound",
        "DFS expansions + 1",
        plot_offset=1.0,
    )

    summary = {"runtime": runtime_fit, "dfs_nodes": nodes_fit}
    summary_path = args.outdir / "upper_envelope_fits.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Runtime plot (maximum envelope): {runtime_fit['png']}")
    print(f"DFS-node plot (maximum envelope): {nodes_fit['png']}")
    print(f"Upper-envelope fit parameters: {summary_path}")
    print("Logarithmic y-axes are used; the DFS plot shows expansions + 1.")
    print("No medians or averages are used.")


if __name__ == "__main__":
    main()
