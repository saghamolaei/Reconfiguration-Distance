# Reconfiguration Distance

This repository provides code and reproducibility instructions for the
experiments on **bounded-cutwidth edge-rotate reconfiguration of Hamiltonian
paths** in the paper *Reconfiguration Distances for Hamiltonian Paths and
Cycles in Grid Graphs*. The experimental instances form an H-shaped family of
grid graphs. The repository contains three executable scripts and the shared
library module `reconfig_lib.py`.

- `reconfig_lib.py` provides the shared routines for path-order cutwidth,
  legal edge rotations, canonicalising a path up to reversal, and
  cutwidth-constrained distance search. It is a library module and is not
  run directly.
- `phase1_three_grid_dataset.py` constructs the H-shaped instances, an initial
  Hamiltonian path, and a random non-repeating edge-rotate trajectory subject
  to a path-order cutwidth cap.
- `compute_distance.py` reads the Phase 1 manifest and computes the
  cutwidth-constrained edge-rotate distance from the initial path to selected
  trajectory prefixes. It appends results to a resumable CSV.
- `plot2.py` analyses completed Phase 2 searches, constructs the empirical
  cutwidth envelope, and writes `empirical_upper_bound.png`.

## Instance family

For an interface width \(r\), the instance is the union of three
vertex-disjoint rectangular grid subgraphs placed in a 16-column ambient
grid:

| Component | Rows | Columns | Position |
|---|---:|---:|---|
| \(G_L\) (left) | \(r+2\) | 6 | columns 0--5 |
| \(G_M\) (middle) | \(r\) | 4 | columns 6--9, shifted down by one row |
| \(G_R\) (right) | \(r+2\) | 6 | columns 10--15 |

The middle rectangle is one row shorter at both its top and bottom and two
columns narrower than either outer rectangle. The union therefore has an
H-shaped silhouette. At each join there are exactly \(r\) aligned grid edges
between the neighbouring rectangles; this interface edge separator has size
\(r\). The parameter \(r\) is the interface width. It is not the move
(distance) parameter used in the paper's fixed-parameter theorem.

The construction satisfies the following invariants:

\[
|V| = 2\bigl(6(r+2)\bigr)+4r = 16r+24,
\]

and, since the graph is connected and planar,

\[
F_{\mathrm{bounded}} = |E|-|V|+1 = 15r+5.
\]

Here \(F_{\mathrm{bounded}}\) is the number of bounded faces of the embedded
grid graph (called *holes* in the experiment's data files). The generator
checks these structural quantities for each constructed instance.

The four interface widths used for the paper's experiments are:

| Interface width \(r\) | Outer rectangles | Middle rectangle | Vertices \(|V|\) | Bounded faces | Trajectories |
|---:|---:|---:|---:|---:|---:|
| 3 | \(5\times6\) | \(3\times4\) | 72 | 50 | 10 |
| 4 | \(6\times6\) | \(4\times4\) | 88 | 65 | 10 |
| 5 | \(7\times6\) | \(5\times4\) | 104 | 80 | 10 |
| 6 | \(8\times6\) | \(6\times4\) | 120 | 95 | 10 |

## Requirements

- Python 3.10 or later.
- `numpy`, `pandas`, and `matplotlib` are required only by `plot2.py`.
- The generator, shared library, and distance solver use the Python standard
  library; no GPU is required.

Install the plotting dependencies with:

```bash
python3 -m pip install numpy pandas matplotlib
```

## Running the experiment

### Phase 1 -- generate the instances and trajectories

Run the generator with the settings used for the paper:

```bash
python3 phase1_three_grid_dataset.py \
    --interface-widths 3 4 5 6 \
    --outer-cols 6 --middle-cols 4 \
    --seeds 1 2 3 4 5 6 7 8 9 10 \
    --max-k 1000 --cut-bound 20 --max-restarts 500 \
    --outdir dataset
```

For each interface width and seed, Phase 1 builds one H-shaped instance and
an initial Hamiltonian path \(P_0\). It then generates up to 1,000 legal
edge rotations. The graph and its vertex set remain fixed throughout a
trajectory; only the Hamiltonian-path ordering changes. A move is accepted
only if it stays in the fixed graph, keeps the path-order cutwidth at most
\(B=20\), and produces a configuration not seen earlier in that trajectory
(a path and its reversal are treated as the same configuration).

The command generates 40 trajectories in total. Each trajectory contains
\(P_0,\ldots,P_{1000}\), hence 1,001 prefix targets including the initial
state. Across all trajectories this gives 40,040 target prefixes. The
manifest records the instance metadata and references the per-instance data
files used by Phase 2.

### Phase 2 -- compute cutwidth-constrained distances

The distance solver reads the manifest produced in `dataset/` and processes
the requested trajectory prefixes. For a prefix target \(P_K\), it computes

\[
d_{\mathrm{rot}}^{\leq B}(P_0,P_K),
\]

the shortest edge-rotate sequence from \(P_0\) to \(P_K\) for which every
intermediate Hamiltonian path has path-order cutwidth at most \(B=20\).
This is a distance in the subgraph induced by cutwidth-admissible
configurations. It can exceed the unrestricted edge-rotate distance and can
be infinite even when the unrestricted distance is finite. It must therefore
not be reported as the unrestricted distance without the cutwidth qualifier.

The solver uses iterative-deepening depth-first search, increasing its depth
limit up to the known trajectory length \(K\). It identifies a path with its
reversal and prunes a state when it has already been reached at an equal or
smaller depth. Results are appended to a resumable CSV so an interrupted run
can continue without discarding completed records.

To check the command-line options for the checked-out solver version, run:

```bash
python3 compute_distance.py --help
```

Pass the Phase 1 manifest and the desired results-CSV path using the options
reported by that command. The per-prefix search time budget is a Phase 2
setting; it is distinct from the Phase 1 trajectory length (`--max-k`) and
the Phase 1 cutwidth cap (`--cut-bound`). Record the selected time budget
when reporting or reproducing a run. Prefixes that time out are incomplete
searches, not evidence that the target is unreachable, and are excluded from
the empirical fit.

### Phase 3 -- analyse the completed searches

Pass the Phase 2 results CSV as the input-file argument to `plot2.py`:

```bash
python3 plot2.py <path-to-phase2-results.csv>
```

The analysis uses completed searches only. For each completed prefix \(i\), it records:

- \(s_i\): the number of DFS nodes expanded;
- \(N_i=|V(G_i)|\): the number of vertices in the fixed instance (also the
  number of vertices in each Hamiltonian path);
- \(w_i\): the maximum path-order cutwidth encountered during that search.

For each observed value \(w\), the analysis takes the maximum of
\(s_i/N_i\) among completed observations with \(w_i=w\). It chooses the
exponential base \(c\) from the largest pairwise log-slope between these
per-cutwidth maxima, then chooses the smallest prefactor \(A\) that makes

\[
s_i \leq A\,N_i\,c^{w_i}
\]

hold for every completed observation used in the fit. The script writes the
plot `empirical_upper_bound.png` and reports the fitted parameters and
coverage check.

For the reported dataset, the fitted values are

\[
A=3.47979\times10^4,\qquad c=4.215568.
\]

These values describe a finite sample of completed searches on the stated
H-shaped family, under the imposed cutwidth cap and the Phase 2 time budget.
They are not a proven upper bound for arbitrary instances, are not a proved
cutwidth-parameterized running-time guarantee, and do not replace the paper's
theoretical \(O(6^k|V|)\) bound parameterized by the allowed number \(k\) of
edge rotations. In particular, the experiment's observed maximum search
cutwidth \(w_i\), the H-instance interface width \(r\), the imposed cap \(B\), and
the move bound \(k\) are different quantities and should not be conflated.

## Reproducibility notes

- Use the Phase 1 settings above to reproduce the instance family and
  trajectory count reported in the paper.
- Preserve the Phase 1 manifest, its referenced instance files, the Phase 2
  results CSV, and the exact solver time budget. These are needed to reproduce
  the analysis.
- The 40,040 figure counts generated prefix targets. It does not imply that
  all 40,040 searches completed; timed-out targets are excluded from the fit.
- The reported \(A\) and \(c\) apply to the completed observations used to
  produce the reported plot. They should be recomputed if the input data,
  completed-run set, or analysis procedure changes.
