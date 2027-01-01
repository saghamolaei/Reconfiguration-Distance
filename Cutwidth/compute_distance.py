#!/usr/bin/env python3
"""Phase 2: read a generated dataset and compute prefix distances.

Walks the manifest produced by `generate_dataset.py`.  For each walk, loads
the trajectory pickle and computes the bounded-rotate distance for every
requested prefix.  Each result row is flushed to CSV immediately, and the
script resumes by skipping any (walk_id, k) pair already in the results.
"""
from __future__ import annotations

import argparse
import csv
import pickle
import sys
import time
from pathlib import Path

from reconfig_lib import (
    compute_distance,
    induced_adjacency,
    truncate_partial_last_line,
)

RESULT_FIELDS = [
    "n",
    "walk_id",
    "seed",
    "k_reconfiguration",
    "k_algorithm_moves",
    "holes",
    "cutwidth_bound",
    "cutwidth_initial",
    "cutwidth_target",
    "cutwidth_max_trajectory",
    "cutwidth_max_search",
    "initial_vertices",
    "target_vertices",
    "route_found",
    "timed_out",
    "route_states",
    "search_states",
    "dfs_nodes_expanded",
    "search_seconds",
    "walk_search_total_seconds",
    "experiment_elapsed_seconds",
]


def load_done_prefixes(results_path: Path):
    """Return (set of (walk_id, k), dict walk_id -> cumulative search seconds)."""
    done = set()
    walk_sum = {}
    if not results_path.exists():
        return done, walk_sum
    with open(results_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                wid = int(row["walk_id"])
                k = int(row["k_reconfiguration"])
                secs = float(row["search_seconds"])
            except (KeyError, TypeError, ValueError):
                continue
            done.add((wid, k))
            walk_sum[wid] = walk_sum.get(wid, 0.0) + secs
    return done, walk_sum


def read_manifest(manifest_path: Path):
    with open(manifest_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=str, required=True,
                   help="manifest.csv produced by generate_dataset.py")
    p.add_argument("--out", type=str, default="results.csv",
                   help="output CSV (appended on resume)")
    p.add_argument("--max-k", type=int, default=None,
                   help="largest prefix to compute; default = all in dataset")
    p.add_argument("--k", type=int, default=None,
                   help="compute only this single prefix (overrides --max-k)")
    p.add_argument("--time-per-prefix", type=float, default=5.0)
    p.add_argument("--show-path", action="store_true")
    args = p.parse_args(argv)

    if args.time_per_prefix <= 0:
        p.error("--time-per-prefix must be positive")
    if args.max_k is not None and args.max_k < 0:
        p.error("--max-k must be nonnegative")
    if args.k is not None and args.k < 0:
        p.error("--k must be nonnegative")

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        p.error(f"manifest not found: {manifest_path}")
    dataset_dir = manifest_path.parent

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    truncate_partial_last_line(out_path)
    done_prefixes, walk_sum = load_done_prefixes(out_path)
    is_new = not out_path.exists()

    results_f = open(out_path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(results_f, fieldnames=RESULT_FIELDS)
    if is_new:
        writer.writeheader()
        results_f.flush()

    manifest_rows = read_manifest(manifest_path)
    process_start = time.perf_counter()

    print(f"Manifest: {manifest_path.resolve()}", flush=True)
    print(f"Results:  {out_path.resolve()}", flush=True)
    print(f"Walks in manifest: {len(manifest_rows)}", flush=True)
    print(f"Already-computed (walk_id, k) pairs: {len(done_prefixes)}", flush=True)
    print(f"Time per prefix: {args.time_per_prefix}s", flush=True)

    try:
        for mrow in manifest_rows:
            try:
                walk_id = int(mrow["walk_id"])
                n = int(mrow["n"])
                seed = int(mrow["seed"])
                holes = int(mrow["holes"])
                cut_bound = int(mrow["cutwidth_bound"])
            except (KeyError, TypeError, ValueError):
                print(f"[skip] malformed manifest row: {mrow}",
                      file=sys.stderr, flush=True)
                continue

            pickle_path = dataset_dir / mrow["pickle_file"]
            if not pickle_path.exists():
                print(f"[skip] walk_id={walk_id} pickle missing: {pickle_path}",
                      file=sys.stderr, flush=True)
                continue

            with open(pickle_path, "rb") as pf:
                payload = pickle.load(pf)

            trajectory = payload["trajectory"]
            widths = payload["widths"]
            size = int(payload["size"])
            cut_bound_p = int(payload["cut_bound"])

            start = trajectory[0]
            adjacency = induced_adjacency(start, size)
            n_vertices = len(start)
            initial_cw = widths[0]
            max_k_available = len(trajectory) - 1

            if args.k is not None:
                prefixes = [args.k]
            elif args.max_k is not None:
                prefixes = list(range(0, min(args.max_k, max_k_available) + 1))
            else:
                prefixes = list(range(0, max_k_available + 1))

            walk_cum = walk_sum.get(walk_id, 0.0)

            print(f"[walk] walk_id={walk_id} n={size} seed={seed} "
                  f"V={n_vertices} holes={holes} states={len(trajectory)} "
                  f"prefixes_to_try={len(prefixes)}", flush=True)

            for k in prefixes:
                if k < 0 or k > max_k_available:
                    continue
                if (walk_id, k) in done_prefixes:
                    continue

                target = trajectory[k]
                target_cw = widths[k]
                traj_max_cw = max(widths[: k + 1])

                (distance, timed_out, expanded, states,
                 search_max_cw, elapsed) = compute_distance(
                    start=start,
                    target=target,
                    adjacency=adjacency,
                    cut_bound=cut_bound_p,
                    max_depth=k,
                    time_limit=args.time_per_prefix,
                )
                found = distance is not None
                walk_cum += elapsed
                exp_elapsed = time.perf_counter() - process_start

                row = {
                    "n": size,
                    "walk_id": walk_id,
                    "seed": seed,
                    "k_reconfiguration": k,
                    "k_algorithm_moves": distance if found else "",
                    "holes": holes,
                    "cutwidth_bound": cut_bound_p,
                    "cutwidth_initial": initial_cw,
                    "cutwidth_target": target_cw,
                    "cutwidth_max_trajectory": traj_max_cw,
                    "cutwidth_max_search": search_max_cw,
                    "initial_vertices": n_vertices,
                    "target_vertices": len(target),
                    "route_found": found,
                    "timed_out": timed_out,
                    "route_states": distance + 1 if found else "",
                    "search_states": states,
                    "dfs_nodes_expanded": expanded,
                    "search_seconds": f"{elapsed:.6f}",
                    "walk_search_total_seconds": f"{walk_cum:.6f}",
                    "experiment_elapsed_seconds": f"{exp_elapsed:.6f}",
                }
                writer.writerow(row)
                results_f.flush()  # durable per prefix

                status = ("timeout" if timed_out
                          else ("found" if found else "not-found"))
                dist_text = str(distance) if found else "-"
                print(f"  k={k:5d} dist={dist_text:>5} "
                      f"cw_t={target_cw} cw_traj={traj_max_cw} "
                      f"status={status} t={elapsed:.3f}s",
                      flush=True)

                if args.show_path:
                    print(f"    start:  {start}", flush=True)
                    print(f"    target: {target}", flush=True)

            print(f"[walk-end] walk_id={walk_id} "
                  f"search_total={walk_cum:.3f}s", flush=True)

    except KeyboardInterrupt:
        print("\nInterrupted. Completed prefixes are safely on disk.",
              file=sys.stderr, flush=True)
    finally:
        results_f.close()

    total_elapsed = time.perf_counter() - process_start
    print(f"\nResults: {out_path.resolve()}", flush=True)
    print(f"Elapsed this run: {total_elapsed:.3f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
