#!/usr/bin/env python3
"""Phase 1 dataset generator: three connected Hamiltonian rectangular grids.

The construction is a chain G_left -- G_middle -- G_right.

* Each outer grid has (k+2) rows and outer_cols columns.
* The middle grid has k rows and middle_cols columns.
* The middle grid is therefore strictly smaller in both dimensions.
* Each interface has k aligned boundary vertices on each side, joined by
  k grid edges.  The interface cutwidth recorded in the dataset is k.
* Every component has a verified Hamiltonian cycle.
* The initial global Hamiltonian path is obtained by joining Hamiltonian
  paths of the three components across one edge at each interface.
* A random, non-repeating edge-rotate trajectory is then generated in the
  fixed induced grid graph.  The Phase 2 manifest/pickle fields are retained.

The ambient square-grid side length stored for Phase 2 is the total width of
this rectangular union.  Only the listed union vertices belong to the graph.

Example:
  python3 phase1_three_grid_dataset.py \\
      --interface-widths 3 4 5 6 \\
      --outer-cols 20 --middle-cols 10 \\
      --seeds 1 2 3 4 5 6 7 8 9 10 \\
      --max-k 1000 --cut-bound 100 --max-restarts 500 \\
      --outdir dataset_three_grids

For interface width k=3, the three components are 5x20, 3x10, and 5x20.
"""
from __future__ import annotations

import argparse
import csv
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from reconfig_lib import (
    Adjacency,
    Path as GridPath,
    Vertex,
    canonical_path_key,
    count_bounded_faces,
    induced_adjacency,
    legal_moves,
    path_cutwidth,
    truncate_partial_last_line,
)

MANIFEST_FIELDS = [
    # Phase 2 compatibility fields.
    "n",
    "walk_id",
    "seed",
    "holes",
    "n_vertices",
    "cutwidth_bound",
    "initial_cutwidth",
    "max_trajectory_cutwidth",
    "generation_seconds",
    "pickle_file",
    # Construction metadata.
    "interface_cutwidth",
    "outer_rows",
    "outer_cols",
    "middle_rows",
    "middle_cols",
    "interface_edges_each",
    "max_moves",
    "trajectory_states",
]


def hamiltonian_cycle(rows: int, cols: int, row_offset: int, col_offset: int) -> List[Vertex]:
    """A Hamiltonian cycle of a rectangle when at least one dimension is even."""
    if rows < 2 or cols < 2 or (rows % 2 and cols % 2):
        raise ValueError("A rectangular grid needs at least one even dimension for a Hamiltonian cycle")

    def even_row_cycle(height: int, width: int) -> List[Tuple[int, int]]:
        # Serpentine traversal, reserving column zero to close the cycle.
        cycle: List[Tuple[int, int]] = [(0, c) for c in range(width)]
        for r in range(1, height):
            column_order = range(width - 1, 0, -1) if r % 2 else range(1, width)
            cycle.extend((r, c) for c in column_order)
        cycle.append((height - 1, 0))
        cycle.extend((r, 0) for r in range(height - 2, 0, -1))
        return cycle

    if rows % 2 == 0:
        cycle = even_row_cycle(rows, cols)
    else:
        # Transpose: cols is even, so use it as the even height.
        cycle = [(c, r) for r, c in even_row_cycle(cols, rows)]

    result = [(r + row_offset, c + col_offset) for r, c in cycle]
    if len(result) != rows * cols or len(set(result)) != rows * cols:
        raise RuntimeError("Hamiltonian-cycle construction did not cover the rectangle exactly once")
    for i, v in enumerate(result):
        u = result[(i + 1) % len(result)]
        if abs(v[0] - u[0]) + abs(v[1] - u[1]) != 1:
            raise RuntimeError(f"Invalid Hamiltonian-cycle edge: {v} -- {u}")
    return result


def break_cycle_at_endpoint(
    cycle: Sequence[Vertex], endpoint: Vertex, endpoint_at_end: bool, rng: random.Random
) -> GridPath:
    """Delete one of the two cycle edges incident to endpoint, giving a HP."""
    i = cycle.index(endpoint)
    forward = list(cycle)
    if rng.randrange(2):
        forward.reverse()
        i = forward.index(endpoint)

    if endpoint_at_end:
        path = tuple(forward[i + 1 :] + forward[: i + 1])
    else:
        path = tuple(forward[i:] + forward[:i])

    if len(path) != len(cycle) or len(set(path)) != len(cycle):
        raise RuntimeError("Breaking the Hamiltonian cycle produced an invalid path")
    return path


def middle_hamiltonian_path(
    rows: int, cols: int, row_offset: int, col_offset: int, enter_at_bottom: bool
) -> GridPath:
    """Column snake with endpoints on the left and right boundaries."""
    if rows < 2 or cols < 2 or cols % 2:
        raise ValueError("Middle rectangle dimensions must be >=2 and cols must be even")
    result: List[Vertex] = []
    for c in range(cols):
        if (c % 2 == 0) == (not enter_at_bottom):
            row_order = range(rows)
        else:
            row_order = range(rows - 1, -1, -1)
        result.extend((row_offset + r, col_offset + c) for r in row_order)

    expected_start_row = row_offset + (rows - 1 if enter_at_bottom else 0)
    expected_end_row = expected_start_row
    if result[0] != (expected_start_row, col_offset):
        raise RuntimeError("Middle path has an unexpected left endpoint")
    if result[-1] != (expected_end_row, col_offset + cols - 1):
        raise RuntimeError("Middle path has an unexpected right endpoint")
    return tuple(result)


def connected_components(adjacency: Adjacency) -> int:
    seen = set()
    components = 0
    for vertex in adjacency:
        if vertex in seen:
            continue
        components += 1
        stack = [vertex]
        seen.add(vertex)
        while stack:
            current = stack.pop()
            for neighbour in adjacency[current]:
                if neighbour not in seen:
                    seen.add(neighbour)
                    stack.append(neighbour)
    return components


def validate_initial_instance(
    path: Sequence[Vertex],
    adjacency: Adjacency,
    left_cycle: Sequence[Vertex],
    middle_cycle: Sequence[Vertex],
    right_cycle: Sequence[Vertex],
    interface_width: int,
    outer_rows: int,
    outer_cols: int,
    middle_cols: int,
) -> None:
    """Check Hamiltonicity of components, the global path, and interfaces."""
    if len(path) != len(set(path)) or set(path) != set(adjacency):
        raise RuntimeError("Initial path is not a Hamiltonian ordering of the union graph")
    if any(path[i + 1] not in adjacency[path[i]] for i in range(len(path) - 1)):
        raise RuntimeError("Initial ordering contains a non-edge")
    if connected_components(adjacency) != 1:
        raise RuntimeError("The union of the three grid graphs is disconnected")

    left_boundary = [(r, outer_cols - 1) for r in range(1, interface_width + 1)]
    middle_left = [(r, outer_cols) for r in range(1, interface_width + 1)]
    middle_right_col = outer_cols + middle_cols - 1
    right_start_col = outer_cols + middle_cols
    middle_right = [(r, middle_right_col) for r in range(1, interface_width + 1)]
    right_boundary = [(r, right_start_col) for r in range(1, interface_width + 1)]

    if not all(b in adjacency[a] for a, b in zip(left_boundary, middle_left)):
        raise RuntimeError("Left-middle interface does not contain the specified joining edges")
    if not all(b in adjacency[a] for a, b in zip(middle_right, right_boundary)):
        raise RuntimeError("Middle-right interface does not contain the specified joining edges")
    if len(left_boundary) != interface_width or len(right_boundary) != interface_width:
        raise RuntimeError("Interface cardinality differs from the requested width")

    for cycle in (left_cycle, middle_cycle, right_cycle):
        if len(cycle) != len(set(cycle)):
            raise RuntimeError("A component cycle repeats a vertex")


def build_three_grid_path(
    interface_width: int,
    outer_cols: int,
    middle_cols: int,
    rng: random.Random,
) -> Tuple[GridPath, Adjacency, dict]:
    """Build 3 component grids and one Hamiltonian path of their connected union."""
    k = interface_width
    outer_rows = k + 2
    middle_rows = k
    row_offset = 1
    total_cols = 2 * outer_cols + middle_cols
    ambient_size = total_cols  # all row/column coordinates fit the Phase 2 square bound

    # Vertex-disjoint rectangles positioned side by side.  Their facing
    # boundaries have k corresponding vertices joined by k lattice edges.
    left_vertices = [(r, c) for r in range(outer_rows) for c in range(outer_cols)]
    middle_vertices = [
        (row_offset + r, outer_cols + c)
        for r in range(middle_rows)
        for c in range(middle_cols)
    ]
    right_col_offset = outer_cols + middle_cols
    right_vertices = [
        (r, right_col_offset + c)
        for r in range(outer_rows)
        for c in range(outer_cols)
    ]

    left_cycle = hamiltonian_cycle(outer_rows, outer_cols, 0, 0)
    middle_cycle = hamiltonian_cycle(middle_rows, middle_cols, row_offset, outer_cols)
    right_cycle = hamiltonian_cycle(outer_rows, outer_cols, 0, right_col_offset)

    # Select either the top or bottom row of the middle component for the
    # one edge used by the global Hamiltonian path at each interface.
    enter_at_bottom = bool(rng.randrange(2))
    interface_row = k if enter_at_bottom else 1

    left_endpoint = (interface_row, outer_cols - 1)
    middle_left_endpoint = (interface_row, outer_cols)
    middle_right_endpoint = (interface_row, outer_cols + middle_cols - 1)
    right_endpoint = (interface_row, right_col_offset)

    left_path = break_cycle_at_endpoint(left_cycle, left_endpoint, True, rng)
    middle_path = middle_hamiltonian_path(
        middle_rows, middle_cols, row_offset, outer_cols, enter_at_bottom
    )
    right_path = break_cycle_at_endpoint(right_cycle, right_endpoint, False, rng)

    if middle_path[0] != middle_left_endpoint or middle_path[-1] != middle_right_endpoint:
        raise RuntimeError("Middle Hamiltonian path endpoints do not match the interfaces")

    start = tuple(left_path) + tuple(middle_path) + tuple(right_path)
    adjacency = induced_adjacency(start, ambient_size)

    if set(start) != set(left_vertices) | set(middle_vertices) | set(right_vertices):
        raise RuntimeError("The three component paths do not cover the intended union")

    validate_initial_instance(
        start, adjacency, left_cycle, middle_cycle, right_cycle,
        interface_width, outer_rows, outer_cols, middle_cols,
    )

    construction = {
        "type": "three_connected_hamiltonian_rectangles",
        "interface_cutwidth": k,
        "outer_rows": outer_rows,
        "outer_cols": outer_cols,
        "middle_rows": middle_rows,
        "middle_cols": middle_cols,
        "right_col_offset": right_col_offset,
        "interface_edges_each": k,
        "interface_boundary_vertices_each_side": k,
        "total_vertices": len(start),
        "ambient_size_for_phase2": ambient_size,
        "middle_entry_at_bottom": enter_at_bottom,
    }
    return start, adjacency, construction


def generate_nonrepeating_trajectory(
    start: GridPath,
    adjacency: Adjacency,
    max_moves: int,
    rng: random.Random,
    path_cut_bound: int,
    max_restarts: int,
) -> Tuple[List[GridPath], List[int]]:
    """Generate an exact-length random trajectory without repeated configurations."""
    if max_moves < 0:
        raise ValueError("max_moves must be nonnegative")

    start_width = path_cutwidth(start, adjacency)
    if start_width > path_cut_bound:
        raise RuntimeError(
            f"Constructed start path cutwidth {start_width} exceeds --cut-bound={path_cut_bound}"
        )

    # The start graph and start ordering are fixed for this construction.
    # Restart only the random trajectory choices; no state may repeat.
    for _attempt in range(max_restarts):
        trajectory: List[GridPath] = [tuple(start)]
        widths = [start_width]
        seen = {canonical_path_key(start)}
        current = tuple(start)

        for _ in range(max_moves):
            safe = []
            for candidate in legal_moves(current, adjacency):
                key = canonical_path_key(candidate)
                if key in seen:
                    continue
                width = path_cutwidth(candidate, adjacency)
                if width <= path_cut_bound:
                    safe.append((candidate, width, key))

            if not safe:
                break

            candidate, width, key = rng.choice(safe)
            current = tuple(candidate)
            seen.add(key)
            trajectory.append(current)
            widths.append(width)

        if len(trajectory) == max_moves + 1:
            if len({canonical_path_key(p) for p in trajectory}) != len(trajectory):
                raise RuntimeError("Non-repeating trajectory validation failed")
            return trajectory, widths

    raise RuntimeError(
        f"Could not generate {max_moves} distinct consecutive edge-rotate moves "
        f"without revisiting a configuration, under path cutwidth cap {path_cut_bound}, "
        f"after {max_restarts} random restarts."
    )


def truncate_partial_last_line(path: Path) -> None:
    if not path.exists():
        return
    with open(path, "rb+") as stream:
        stream.seek(0, 2)
        size = stream.tell()
        if size == 0:
            return
        stream.seek(size - 1)
        if stream.read(1) == b"\n":
            return
        position = size - 1
        while position > 0:
            stream.seek(position - 1)
            if stream.read(1) == b"\n":
                stream.seek(position)
                stream.truncate()
                return
            position -= 1
        stream.seek(0)
        stream.truncate()


def read_completed(manifest_path: Path) -> Tuple[set, int]:
    done = set()
    max_id = 0
    if not manifest_path.exists():
        return done, max_id
    with manifest_path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            try:
                key = (
                    int(row["interface_cutwidth"]),
                    int(row["outer_cols"]),
                    int(row["middle_cols"]),
                    int(row["seed"]),
                    int(row["max_moves"]),
                    int(row["cutwidth_bound"]),
                )
                done.add(key)
                max_id = max(max_id, int(row["walk_id"]))
            except (KeyError, TypeError, ValueError):
                continue
    return done, max_id


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface-widths", type=int, nargs="+", default=[3],
                        help="number k of boundary vertices at each interface; default 3")
    parser.add_argument("--outer-cols", type=int, default=20,
                        help="number of columns in each outer rectangle; must be even")
    parser.add_argument("--middle-cols", type=int, default=10,
                        help="number of columns in the smaller middle rectangle; even and < outer-cols")
    parser.add_argument("--seeds", type=int, nargs="+", required=True,
                        help="random seeds; one dataset per interface width and seed")
    parser.add_argument("--max-k", type=int, default=1000,
                        help="number of random non-repeating edge-rotate moves")
    parser.add_argument("--cut-bound", type=int, default=100,
                        help="maximum path-order cutwidth allowed along the random trajectory")
    parser.add_argument("--max-restarts", type=int, default=500,
                        help="trajectory restarts per constructed instance")
    parser.add_argument("--outdir", type=Path, default=Path("dataset_three_grids"))
    args = parser.parse_args(argv)

    if args.outer_cols < 4 or args.outer_cols % 2:
        parser.error("--outer-cols must be an even integer >= 4")
    if args.middle_cols < 2 or args.middle_cols % 2:
        parser.error("--middle-cols must be an even integer >= 2")
    if args.middle_cols >= args.outer_cols:
        parser.error("--middle-cols must be strictly smaller than --outer-cols")
    if any(k < 2 for k in args.interface_widths):
        parser.error("all interface widths must be at least 2")
    if args.max_k < 0:
        parser.error("--max-k must be nonnegative")
    if args.cut_bound < 1:
        parser.error("--cut-bound must be at least 1")
    if args.max_restarts < 1:
        parser.error("--max-restarts must be at least 1")

    args.outdir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.outdir / "manifest.csv"
    truncate_partial_last_line(manifest_path)
    done, max_id = read_completed(manifest_path)

    if manifest_path.exists() and manifest_path.stat().st_size > 0:
        with manifest_path.open("r", newline="", encoding="utf-8") as stream:
            existing_fields = next(csv.reader(stream), [])
        if existing_fields != MANIFEST_FIELDS:
            parser.error(
                f"{manifest_path} has a different manifest schema. Use a new --outdir "
                "for this three-grid dataset."
            )

    next_id = max_id + 1
    is_new = not manifest_path.exists() or manifest_path.stat().st_size == 0
    manifest_stream = manifest_path.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(manifest_stream, fieldnames=MANIFEST_FIELDS)
    if is_new:
        writer.writeheader()
        manifest_stream.flush()

    total_instances = 0
    try:
        for interface_width in args.interface_widths:
            outer_rows = interface_width + 2
            middle_rows = interface_width
            for seed in args.seeds:
                key = (
                    interface_width, args.outer_cols, args.middle_cols,
                    seed, args.max_k, args.cut_bound,
                )
                if key in done:
                    print(
                        f"[skip] interface_width={interface_width} seed={seed} "
                        "already in manifest",
                        flush=True,
                    )
                    continue

                walk_id = next_id
                next_id += 1
                mixed_seed = (seed * 1_000_003 + interface_width * 97_409
                              + args.outer_cols * 389 + args.middle_cols * 997)
                rng = random.Random(mixed_seed)
                t0 = time.perf_counter()
                print(
                    f"[start] walk_id={walk_id} interface_width={interface_width} "
                    f"components=({outer_rows}x{args.outer_cols}, "
                    f"{middle_rows}x{args.middle_cols}, "
                    f"{outer_rows}x{args.outer_cols}) seed={seed}",
                    flush=True,
                )

                try:
                    # Constructing the three rectangles may be randomized only
                    # by choosing top/bottom interface row and cycle direction.
                    instance_rng = random.Random(mixed_seed ^ 0x5A17)
                    start, adjacency, construction = build_three_grid_path(
                        interface_width, args.outer_cols, args.middle_cols, instance_rng
                    )
                    trajectory, widths = generate_nonrepeating_trajectory(
                        start, adjacency, args.max_k, rng,
                        args.cut_bound, args.max_restarts,
                    )
                except (RuntimeError, ValueError) as exc:
                    generation_seconds = time.perf_counter() - t0
                    print(
                        f"[fail] walk_id={walk_id} interface_width={interface_width} "
                        f"seed={seed}: {exc} ({generation_seconds:.3f}s)",
                        file=sys.stderr, flush=True,
                    )
                    continue

                generation_seconds = time.perf_counter() - t0
                ambient_size = construction["ambient_size_for_phase2"]
                holes = count_bounded_faces(adjacency)
                initial_cutwidth = widths[0]
                maximum_trajectory_cutwidth = max(widths)
                n_vertices = len(start)

                # Required Phase 2 payload keys are preserved. The extra
                # construction block records the structural interface width.
                pickle_name = f"walk_{walk_id:05d}.pkl"
                pickle_path = args.outdir / pickle_name
                payload = {
                    "size": ambient_size,
                    "cut_bound": args.cut_bound,
                    "walk_id": walk_id,
                    "seed": seed,
                    "trajectory": trajectory,
                    "widths": widths,
                    "construction": construction,
                }
                with pickle_path.open("wb") as stream:
                    pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
                    stream.flush()

                row = {
                    "n": ambient_size,
                    "walk_id": walk_id,
                    "seed": seed,
                    "holes": holes,
                    "n_vertices": n_vertices,
                    "cutwidth_bound": args.cut_bound,
                    "initial_cutwidth": initial_cutwidth,
                    "max_trajectory_cutwidth": maximum_trajectory_cutwidth,
                    "generation_seconds": f"{generation_seconds:.6f}",
                    "pickle_file": pickle_name,
                    "interface_cutwidth": interface_width,
                    "outer_rows": outer_rows,
                    "outer_cols": args.outer_cols,
                    "middle_rows": middle_rows,
                    "middle_cols": args.middle_cols,
                    "interface_edges_each": interface_width,
                    "max_moves": args.max_k,
                    "trajectory_states": len(trajectory),
                }
                writer.writerow(row)
                manifest_stream.flush()
                done.add(key)
                total_instances += 1

                print(
                    f"[done] walk_id={walk_id} vertices={n_vertices} holes={holes} "
                    f"interface_width={interface_width} path_cw0={initial_cutwidth} "
                    f"path_cwmax={maximum_trajectory_cutwidth} "
                    f"distinct_moves={len(trajectory)-1} generation={generation_seconds:.3f}s",
                    flush=True,
                )
    except KeyboardInterrupt:
        print("\nInterrupted. Completed datasets are safely on disk.", flush=True)
    finally:
        manifest_stream.close()

    print(f"\nManifest: {manifest_path.resolve()}", flush=True)
    print(f"New datasets generated: {total_instances}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
