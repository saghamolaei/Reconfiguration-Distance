#!/usr/bin/env python3
"""Generate a rectangular-grid Hamiltonian-path pair by legal rotations."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
from edge_rotate_fpt import grid_adjacency, legal_successors


def serpentine(rows: int, cols: int) -> tuple[int, ...]:
    out = []
    for r in range(rows):
        cs = range(cols) if r % 2 == 0 else range(cols - 1, -1, -1)
        out.extend(r * cols + c for c in cs)
    return tuple(out)


def canonical(path):
    rev = tuple(reversed(path))
    return min(path, rev)


def generate(rows: int, cols: int, moves: int, seed: int):
    rng = random.Random(seed)
    adj = grid_adjacency(rows, cols)
    start = serpentine(rows, cols)
    cur = start
    seen = {canonical(cur)}
    accepted = 0
    for _ in range(moves):
        choices = [p for p in legal_successors(cur, adj) if canonical(p) not in seen]
        if not choices:
            break
        cur = rng.choice(choices)
        seen.add(canonical(cur))
        accepted += 1
    def coords(p):
        return [[v // cols, v % cols] for v in p]
    return {
        "rows": rows, "cols": cols,
        "start_path": coords(start), "target_path": coords(cur),
        "seed": seed, "requested_scramble_moves": moves,
        "accepted_scramble_moves": accepted,
        "known_distance_upper_bound": accepted,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rows', type=int, required=True)
    p.add_argument('--cols', type=int, required=True)
    p.add_argument('--moves', type=int, default=8)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('-o', '--output', type=Path, default=Path('edge_rotate_instance.json'))
    a = p.parse_args()
    if a.rows < 1 or a.cols < 1 or a.moves < 0:
        p.error('rows/cols must be positive and moves nonnegative')
    data = generate(a.rows, a.cols, a.moves, a.seed)
    a.output.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    print(f"wrote {a.output}; accepted generator moves={data['accepted_scramble_moves']}; known distance upper bound={data['known_distance_upper_bound']}")

if __name__ == '__main__': main()
