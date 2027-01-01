#!/usr/bin/env python3
"""Shared algorithms for the cutwidth-bounded edge-rotate experiment.

Contains pure functions only; no I/O, so both the dataset generator and
the distance solver can import it without coupling.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

Vertex = Tuple[int, int]
Path = Tuple[Vertex, ...]
Adjacency = Dict[Vertex, Tuple[Vertex, ...]]

# Fixed direction order so that seeded runs are reproducible.
DIRECTIONS: Tuple[Vertex, ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))


# --------------------------------------------------------------------------- #
# Grid / induced-graph helpers
# --------------------------------------------------------------------------- #
def grid_neighbours(v: Vertex, size: int) -> Iterable[Vertex]:
    r, c = v
    for dr, dc in DIRECTIONS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < size and 0 <= nc < size:
            yield (nr, nc)


def induced_adjacency(vertices: Sequence[Vertex], size: int) -> Adjacency:
    """All square-grid edges whose two endpoints are in `vertices`."""
    vertex_set = set(vertices)
    return {
        v: tuple(u for u in grid_neighbours(v, size) if u in vertex_set)
        for v in vertex_set
    }


def path_cutwidth(path: Sequence[Vertex], adjacency: Adjacency) -> int:
    """Cutwidth of the ordering `path` in its fixed induced graph."""
    n = len(path)
    if n <= 1:
        return 0
    position = {v: i for i, v in enumerate(path)}
    diff = [0] * (n + 1)
    for i, v in enumerate(path):
        for u in adjacency[v]:
            j = position[u]
            if i < j:
                diff[i + 1] += 1
                diff[j + 1] -= 1
    cur = 0
    mx = 0
    for cut in range(1, n):
        cur += diff[cut]
        if cur > mx:
            mx = cur
    return mx


def cutwidth_for_partial_walk(path: Sequence[Vertex], size: int) -> int:
    return path_cutwidth(path, induced_adjacency(path, size))


def count_bounded_faces(adjacency: Adjacency) -> int:
    """Number of holes (bounded faces) of the induced subgraph.

    Euler: V - E + F = 1 + C, where F includes the unbounded face.
    So bounded faces = E - V + C.
    """
    vertices = list(adjacency.keys())
    if not vertices:
        return 0
    seen: Set[Vertex] = set()
    components = 0
    for v in vertices:
        if v in seen:
            continue
        components += 1
        stack = [v]
        seen.add(v)
        while stack:
            cur = stack.pop()
            for nb in adjacency[cur]:
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
    edges = sum(len(nbrs) for nbrs in adjacency.values()) // 2
    return edges - len(vertices) + components


def canonical_path_key(path: Sequence[Vertex]) -> Path:
    """Path and its reversal are the same undirected configuration."""
    fwd = tuple(path)
    return min(fwd, fwd[::-1])


# --------------------------------------------------------------------------- #
# Random walk + trajectory construction with cutwidth cap
# --------------------------------------------------------------------------- #
def random_self_avoiding_walk(
    size: int,
    rng,
    cut_bound: int,
    max_restarts: int = 500,
) -> Path:
    """Random SAW whose induced-path cutwidth never exceeds `cut_bound`."""
    if size < 2:
        raise ValueError("grid size must be at least 2")
    if cut_bound < 1:
        raise ValueError("cut-bound must be at least 1")

    for _attempt in range(max_restarts):
        start = (rng.randrange(size), rng.randrange(size))
        path: List[Vertex] = [start]
        visited: Set[Vertex] = {start}
        direction: Vertex = rng.choice(DIRECTIONS)

        while True:
            candidates = []
            for dr, dc in DIRECTIONS:
                nxt = (path[-1][0] + dr, path[-1][1] + dc)
                if not (0 <= nxt[0] < size and 0 <= nxt[1] < size):
                    continue
                if nxt in visited:
                    continue
                cand_path = path + [nxt]
                cand_width = cutwidth_for_partial_walk(cand_path, size)
                if cand_width <= cut_bound:
                    candidates.append((nxt, (dr, dc), cand_width))

            if not candidates:
                break

            best_width = min(item[2] for item in candidates)
            best = [item for item in candidates if item[2] == best_width]
            straight = next((it for it in best if it[1] == direction), None)
            chosen = straight if straight is not None else rng.choice(best)
            nxt, direction, _ = chosen
            path.append(nxt)
            visited.add(nxt)

        if len(path) >= 4 and cutwidth_for_partial_walk(path, size) <= cut_bound:
            return tuple(path)

    raise RuntimeError(
        f"Could not generate a walk with >= 4 vertices and cutwidth <= "
        f"{cut_bound} after {max_restarts} restarts."
    )


def legal_moves(path: Sequence[Vertex], adjacency: Adjacency) -> List[Path]:
    """All endpoint edge-rotations inside the fixed induced graph."""
    n = len(path)
    if n < 3:
        return []
    p = tuple(path)
    moves: List[Path] = []
    seen: Set[Path] = set()

    left_nbrs = set(adjacency[p[0]])
    for j in range(2, n):
        if p[j] in left_nbrs:
            cand = tuple(reversed(p[:j])) + p[j:]
            key = canonical_path_key(cand)
            if key not in seen:
                seen.add(key)
                moves.append(cand)

    right_nbrs = set(adjacency[p[-1]])
    for i in range(0, n - 2):
        if p[i] in right_nbrs:
            cand = p[: i + 1] + (p[-1],) + tuple(reversed(p[i + 1 : -1]))
            key = canonical_path_key(cand)
            if key not in seen:
                seen.add(key)
                moves.append(cand)

    return moves


def generate_trajectory(
    size: int,
    max_moves: int,
    rng,
    cut_bound: int,
    max_restarts: int = 500,
) -> Tuple[Path, Adjacency, List[Path], List[int]]:
    """Start path + length-`max_moves` trajectory staying under the cap."""
    if max_moves < 0:
        raise ValueError("max-moves must be nonnegative")

    for _attempt in range(max_restarts):
        start = random_self_avoiding_walk(size, rng, cut_bound, max_restarts)
        adj = induced_adjacency(start, size)
        start_w = path_cutwidth(start, adj)
        if start_w > cut_bound:
            continue

        traj: List[Path] = [start]
        widths: List[int] = [start_w]
        cur = start

        for _ in range(max_moves):
            safe = []
            for cand in legal_moves(cur, adj):
                w = path_cutwidth(cand, adj)
                if w <= cut_bound:
                    safe.append((cand, w))
            if not safe:
                break
            cur, cur_w = rng.choice(safe)
            traj.append(cur)
            widths.append(cur_w)

        if len(traj) == max_moves + 1:
            return start, adj, traj, widths

    raise RuntimeError(
        f"Could not generate {max_moves} cutwidth-bounded rotations after "
        f"{max_restarts} restarts."
    )


# --------------------------------------------------------------------------- #
# Bounded-distance search
# --------------------------------------------------------------------------- #
def depth_limited_dfs(
    start: Path,
    target_key: Path,
    adjacency: Adjacency,
    cut_bound: int,
    depth_limit: int,
    deadline: float,
) -> Tuple[Optional[bool], int, int, int]:
    start_key = canonical_path_key(start)
    if start_key == target_key:
        return True, 0, 1, path_cutwidth(start, adjacency)

    stack: List[Tuple[Path, int]] = [(start, 0)]
    best_depth: Dict[Path, int] = {start_key: 0}
    expanded = 0
    visited_states = 1
    max_w = path_cutwidth(start, adjacency)

    while stack:
        if time.perf_counter() >= deadline:
            return None, expanded, visited_states, max_w
        cur, depth = stack.pop()
        if depth >= depth_limit:
            continue
        expanded += 1
        for cand in legal_moves(cur, adjacency):
            w = path_cutwidth(cand, adjacency)
            if w > cut_bound:
                continue
            key = canonical_path_key(cand)
            nd = depth + 1
            prev = best_depth.get(key)
            if prev is not None and prev <= nd:
                continue
            if time.perf_counter() >= deadline:
                return None, expanded, visited_states, max_w
            best_depth[key] = nd
            stack.append((cand, nd))
            visited_states += 1
            if w > max_w:
                max_w = w
            if key == target_key:
                return True, expanded, visited_states, max_w

    return False, expanded, visited_states, max_w


def compute_distance(
    start: Path,
    target: Path,
    adjacency: Adjacency,
    cut_bound: int,
    max_depth: int,
    time_limit: float,
) -> Tuple[Optional[int], bool, int, int, int, float]:
    """Return (distance, timed_out, expanded, states, max_cw_seen, elapsed)."""
    t0 = time.perf_counter()
    deadline = t0 + time_limit
    target_key = canonical_path_key(target)
    total_exp = 0
    total_states = 0
    max_w = path_cutwidth(start, adjacency)

    for depth in range(max_depth + 1):
        found, exp, states, w = depth_limited_dfs(
            start=start,
            target_key=target_key,
            adjacency=adjacency,
            cut_bound=cut_bound,
            depth_limit=depth,
            deadline=deadline,
        )
        total_exp += exp
        total_states += states
        max_w = max(max_w, w)
        if found is None:
            return None, True, total_exp, total_states, max_w, time.perf_counter() - t0
        if found:
            return depth, False, total_exp, total_states, max_w, time.perf_counter() - t0

    return None, False, total_exp, total_states, max_w, time.perf_counter() - t0


# --------------------------------------------------------------------------- #
# Crash-safe append helper
# --------------------------------------------------------------------------- #
def truncate_partial_last_line(path: Path) -> None:
    """If the file does not end with a newline, drop the trailing partial line.

    Called before opening a CSV for append so that a crashed previous run
    can never cause the next run to write onto a half-finished row.
    """
    if not path.exists():
        return
    with open(path, "rb+") as f:
        f.seek(0, 2)
        size = f.tell()
        if size == 0:
            return
        f.seek(size - 1)
        if f.read(1) == b"\n":
            return
        pos = size - 1
        while pos > 0:
            f.seek(pos - 1)
            if f.read(1) == b"\n":
                f.seek(pos)
                f.truncate()
                return
            pos -= 1
        f.seek(0)
        f.truncate()
