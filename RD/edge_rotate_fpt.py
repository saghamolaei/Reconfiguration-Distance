#!/usr/bin/env python3
"""Move-bound edge-rotate reachability for full rectangular grid graphs."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

PathState = tuple[int, ...]

@dataclass
class SearchStats:
    dfs_calls: int = 0
    expanded_nodes: int = 0
    generated_successors: int = 0


def grid_adjacency(rows: int, cols: int) -> list[set[int]]:
    adj = [set() for _ in range(rows * cols)]
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if r: adj[u].add((r - 1) * cols + c)
            if r + 1 < rows: adj[u].add((r + 1) * cols + c)
            if c: adj[u].add(r * cols + c - 1)
            if c + 1 < cols: adj[u].add(r * cols + c + 1)
    return adj


def legal_successors(path: PathState, adj: list[set[int]]) -> Iterator[PathState]:
    """Generate legal endpoint rotations; at most 3 at each endpoint."""
    n = len(path)
    seen: set[PathState] = set()
    left = path[0]
    for j in range(2, n):
        if path[j] in adj[left]:
            nxt = tuple(reversed(path[:j])) + path[j:]
            if nxt not in seen:
                seen.add(nxt)
                yield nxt
    right = path[-1]
    for j in range(0, n - 2):
        if path[j] in adj[right]:
            nxt = path[:j + 1] + tuple(reversed(path[j + 1:]))
            if nxt not in seen:
                seen.add(nxt)
                yield nxt


def depth_limited_dfs(start: PathState, target: PathState,
                      adj: list[set[int]], limit: int,
                      stats: SearchStats | None = None) -> list[PathState] | None:
    """Return a witness with at most limit rotations, if one is found."""
    if stats is None:
        stats = SearchStats()
    route = [start]
    target_rev = tuple(reversed(target))

    def dfs(state: PathState, depth: int) -> bool:
        stats.dfs_calls += 1
        if state == target or state == target_rev:
            return True
        if depth == limit:
            return False
        stats.expanded_nodes += 1
        for nxt in legal_successors(state, adj):
            stats.generated_successors += 1
            route.append(nxt)
            if dfs(nxt, depth + 1):
                return True
            route.pop()
        return False

    return route.copy() if dfs(start, 0) else None


def validate_path(path: PathState, rows: int, cols: int, adj: list[set[int]], name: str) -> None:
    n = rows * cols
    if len(path) != n or set(path) != set(range(n)):
        raise ValueError(f"{name} must visit every one of the {n} grid vertices exactly once")
    if any(v not in adj[u] for u, v in zip(path, path[1:])):
        raise ValueError(f"{name} contains consecutive nonadjacent vertices")

# Standalone command-line interface (the benchmark imports the same functions).
if __name__ == '__main__':
    import argparse
    import json
    import sys
    from pathlib import Path

    def _path_from_coords(raw, rows, cols, field):
        if not isinstance(raw, list):
            raise ValueError(f'{field} must be a list of [row,column] pairs')
        out = []
        for i, pair in enumerate(raw):
            if not (isinstance(pair, list) and len(pair) == 2):
                raise ValueError(f'{field}[{i}] must be [row,column]')
            r, c = pair
            if not isinstance(r, int) or not isinstance(c, int) or not (0 <= r < rows and 0 <= c < cols):
                raise ValueError(f'{field}[{i}] has an invalid grid coordinate')
            out.append(r * cols + c)
        return tuple(out)

    parser = argparse.ArgumentParser(description='Bounded edge-rotate reachability on a full rectangular grid')
    parser.add_argument('instance', help='JSON instance with rows, cols, start_path and target_path')
    parser.add_argument('-k', type=int, required=True, help='maximum number of edge rotations')
    parser.add_argument('-o', '--output', default='edge_rotate_result.json')
    args = parser.parse_args()
    if args.k < 0:
        parser.error('-k must be nonnegative')
    try:
        data = json.loads(Path(args.instance).read_text(encoding='utf-8'))
        rows, cols = int(data['rows']), int(data['cols'])
        if rows < 1 or cols < 1:
            raise ValueError('rows and cols must be positive')
        adj = grid_adjacency(rows, cols)
        start = _path_from_coords(data['start_path'], rows, cols, 'start_path')
        target = _path_from_coords(data['target_path'], rows, cols, 'target_path')
        validate_path(start, rows, cols, adj, 'start_path')
        validate_path(target, rows, cols, adj, 'target_path')
        sys.setrecursionlimit(max(sys.getrecursionlimit(), args.k + 100))
        stats = SearchStats()
        route = depth_limited_dfs(start, target, adj, args.k, stats)
        result = {
            'reachable_within_k': route is not None,
            'k': args.k,
            'rows': rows,
            'cols': cols,
            'witness_length': None if route is None else len(route) - 1,
            'dfs_calls': stats.dfs_calls,
            'expanded_dfs_nodes': stats.expanded_nodes,
            'generated_successors': stats.generated_successors,
        }
        Path(args.output).write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(result, indent=2))
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
