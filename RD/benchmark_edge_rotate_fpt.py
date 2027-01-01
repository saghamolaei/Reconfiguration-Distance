#!/usr/bin/env python3
"""Measure actual runtime and DFS work versus move bound k.

This is a benchmark harness, not a theoretical-bound plotter. For each trial,
it generates one reachable target path and invokes the decision DFS separately
for k=0,...,max_k. All measured rows are written to CSV.
"""
from __future__ import annotations
import argparse, csv, json, random, statistics, time, sys
from pathlib import Path

from edge_rotate_fpt import grid_adjacency, depth_limited_dfs, SearchStats, validate_path
from generate_edge_rotate_instance import generate


def to_ids(path_xy, cols):
    return tuple(r * cols + c for r, c in path_xy)


def main():
    ap = argparse.ArgumentParser(description='Benchmark edge-rotate FPT search: measured time vs k')
    ap.add_argument('--rows', type=int, default=4)
    ap.add_argument('--cols', type=int, default=5)
    ap.add_argument('--max-k', type=int, default=8)
    ap.add_argument('--trials', type=int, default=10)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--outdir', type=Path, default=Path('edge_rotate_benchmark'))
    a = ap.parse_args()
    if a.rows < 1 or a.cols < 1 or a.max_k < 0 or a.trials < 1:
        ap.error('rows/cols/trials must be positive and max-k nonnegative')
    if a.max_k > 900:
        ap.error('max-k above 900 is not supported by the recursive implementation')

    a.outdir.mkdir(parents=True, exist_ok=True)
    (a.outdir / 'instances').mkdir(exist_ok=True)
    adj = grid_adjacency(a.rows, a.cols)
    n = a.rows * a.cols
    rows = []
    used = 0
    for trial in range(a.trials):
        seed = a.seed + trial
        # Retry a few deterministic seeds so each trial uses a nontrivial pair.
        inst = None
        for attempt in range(100):
            candidate_seed = seed + attempt * a.trials
            candidate = generate(a.rows, a.cols, a.max_k, candidate_seed)
            start_try = to_ids(candidate['start_path'], a.cols)
            target_try = to_ids(candidate['target_path'], a.cols)
            if candidate['accepted_scramble_moves'] > 0 and target_try not in (start_try, tuple(reversed(start_try))):
                inst = candidate
                seed = candidate_seed
                break
        if inst is None:
            raise RuntimeError('could not generate a nontrivial target; use a larger grid or increase max-k')
        # The accepted scramble length is a known upper bound, not necessarily
        # the true distance.
        start = to_ids(inst['start_path'], a.cols)
        target = to_ids(inst['target_path'], a.cols)
        validate_path(start, a.rows, a.cols, adj, 'start_path')
        validate_path(target, a.rows, a.cols, adj, 'target_path')
        pair_kind = 'scrambled'
        ipath = a.outdir / 'instances' / f'grid_{a.rows}x{a.cols}_seed{seed}.json'
        ipath.write_text(json.dumps(inst, indent=2) + '\n', encoding='utf-8')
        used += 1
        sys.setrecursionlimit(max(sys.getrecursionlimit(), a.max_k + 100))
        for k in range(a.max_k + 1):
            stats = SearchStats()
            t0 = time.perf_counter()
            witness = depth_limited_dfs(start, target, adj, k, stats)
            elapsed = time.perf_counter() - t0
            rows.append({
                'trial': trial + 1,
                'seed': seed,
                'rows': a.rows,
                'cols': a.cols,
                'n_vertices': n,
                'k': k,
                'generator_scramble_moves': inst['accepted_scramble_moves'],
                'generator_distance_upper_bound': inst['known_distance_upper_bound'],
                'pair_kind': pair_kind,
                'reachable_within_k': bool(witness is not None),
                'witness_moves': '' if witness is None else len(witness) - 1,
                'elapsed_seconds': f'{elapsed:.10g}',
                'dfs_calls': stats.dfs_calls,
                'expanded_dfs_nodes': stats.expanded_nodes,
                'generated_successors': stats.generated_successors,
                'instance_file': str(ipath.relative_to(a.outdir)),
            })
            print(f"trial={trial+1}/{a.trials} k={k}: time={elapsed:.6g}s dfs_nodes={stats.expanded_nodes} reachable={witness is not None}")

    csv_path = a.outdir / 'benchmark_results.csv'
    fields = list(rows[0]) if rows else []
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    meta = {
        'rows': a.rows, 'cols': a.cols, 'n_vertices': n,
        'max_k': a.max_k, 'trials': a.trials, 'generated_pairs': used,
        'records': len(rows), 'seed_start': a.seed,
        'note': 'Measured runtime and DFS counters from the code. Generator scramble length is only an upper bound on the true distance.'
    }
    (a.outdir / 'benchmark_metadata.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print(f'\nCSV: {csv_path}')
    print(f'Metadata: {a.outdir / "benchmark_metadata.json"}')

if __name__ == '__main__': main()
