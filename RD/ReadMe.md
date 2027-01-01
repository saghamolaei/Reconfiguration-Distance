# Empirical runtime diagram for the move-bound edge-rotate code

This is the diagram the code produces from actual measured executions.

## Files

- `edge_rotate_fpt.py`: the depth-limited edge-rotate DFS used in the paper.
- `generate_edge_rotate_instance.py`: produces a rectangular-grid Hamiltonian-path pair by applying legal rotations to a serpentine path.
- `benchmark_edge_rotate_fpt.py`: runs the decision search separately for each `k` and records measured time and DFS counters.
- `plot_edge_rotate_fpt.py`: reads the benchmark CSV and creates the diagrams.

## Run it locally

Put all four Python files in the same directory. Requires Python 3.10+ and matplotlib for plotting.

First run the benchmark, for example on a 4-by-5 grid with ten generated pairs and thresholds 0 through 8:

```bash
python3 benchmark_edge_rotate_fpt.py --rows 4 --cols 5 --max-k 8 --trials 10 --seed 1 --outdir results_4x5
```

This creates `results_4x5/benchmark_results.csv`, a metadata JSON file, and one JSON instance per trial. Each CSV row contains the actual elapsed time, expanded DFS nodes, DFS calls, and generated successors for one run at one threshold `k`.

Then create the diagrams:

```bash
python3 plot_edge_rotate_fpt.py results_4x5/benchmark_results.csv --outdir results_4x5/plots
```

The output includes:

- `runtime_vs_k.png` and `.pdf`: measured wall-clock time against `k`, with individual trials, median, and observed range;
- `dfs_nodes_vs_k.png` and `.pdf`: measured DFS expansions against `k`.

The runtime plot uses a logarithmic y-axis by default so exponential-looking growth can be inspected. Use `--linear-time` to produce a linear y-axis.

## Important interpretation

The horizontal axis is the decision threshold `k` used in `d_rot(P,Q) <= k`. The generator scrambles a path by up to `max-k` legal rotations, so its accepted scramble length is a **known upper bound** on the true distance, not necessarily the exact distance. The CSV records that value for each trial. The solver is run separately for each threshold from 0 to `max-k`; a YES result can therefore occur before the generator's scramble length.

The plotted time is measured wall-clock runtime on your machine. The DFS-node plot helps separate algorithmic search work from machine-dependent timing noise. These are empirical measurements, not theoretical bounds. For a meaningful comparison, keep the grid dimensions fixed while varying `k`; then repeat on other grid sizes separately.

## Suggested first run

Start with `--rows 3 --cols 4 --max-k 6 --trials 5`. Increase `max-k` only after checking the output, since the search tree can grow rapidly.

## Insert the measured diagram into LaTeX

After running the benchmark and plotter, copy `results_4x5/plots/runtime_vs_k.pdf`
beside the manuscript. Then paste `edge_rotate_runtime_figure_snippet.tex` at
the desired location in the experimental section. The figure has no forced
placement option.
