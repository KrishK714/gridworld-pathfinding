"""Part 6: implement landmark and custom heuristics. YOU EDIT THIS FILE.

Both heuristics must be admissible and consistent on the map being searched.
Use the provided bfs_from(problem, landmark) to build distance tables.

Available fields: problem.goal, problem.w, problem.h, problem.cache, and
problem.version. problem.passable(x, y) checks the believed map. The cache
persists across replans; the version increases when blockages are discovered.
Precomputation probes and runtime are measured for you.
"""
from __future__ import annotations

from gridworld.hlib import bfs_from, corners, h_manhattan, h_zero


def h_differential(state, problem) -> float:
    """A landmark (differential) heuristic.

    TODO (Part 6a).

    Pick a few landmarks. For each landmark ``l``, one call to ``bfs_from``
    gives ``d(l, v)`` for every cell ``v``. Then

        ``h(s) = max over landmarks l of  | d(l, s) - d(l, goal) |``

    Requirements:

      * Cache the tables in ``problem.cache`` -- the same dict reaches every
        replan of one agent. Do **not** bake the goal into a table; the goal
        moves between replans. Key on the landmarks and the version the tables
        were built at.
      * Tables built at an older belief version stay admissible, so rebuilding
        is a performance decision, not a correctness one. Rebuild when
        ``problem.version - built_at > REBUILD_EVERY``.
      * Skip any landmark whose distance to ``s`` or to ``goal`` is unknown.

    Choose and justify the number and placement of landmarks. ``corners``
    returns candidate locations, which may be blocked.
    """
    cache_key = "differential_farthest"
    cached = problem.cache.get(cache_key)

    needs_rebuild = (
        cached is None
        or problem.version - cached["version"] > REBUILD_EVERY
    )

    if needs_rebuild:
        first = None

        for y in range(problem.h):
            for x in range(problem.w):
                if problem.passable(x, y):
                    first = (x, y)
                    break
            if first is not None:
                break
        if first is None:
            return 0.0
        
        landmarks = [first]
        tables = {first: bfs_from(problem, first)}

        num_landmarks = 12

        for _ in range(num_landmarks - 1):
            best_cell = None
            best_distance = -1

            for y in range(problem.h):
                for x in range(problem.w):
                    cell = (x, y)

                    if not problem.passable(x, y):
                        continue
                    
                    if cell in landmarks:
                        continue
                    
                    distances = [
                        table[cell]
                        for table in tables.values()
                        if cell in table
                    ]

                    if not distances:
                        continue
                    
                    nearest = min(distances)

                    if nearest > best_distance:
                        best_distance = nearest
                        best_cell = cell
            
            if best_cell is None:
                break
            
            landmarks.append(best_cell)
            tables[best_cell] = bfs_from(problem, best_cell)

        cached = {
            "version": problem.version,
            "landmarks": tuple(landmarks),
            "tables": tables
        }

        problem.cache[cache_key] = cached

    best = 0.0

    for distances in cached["tables"].values():
        state_dist = distances.get(state)
        goal_dist = distances.get(problem.goal)

        if state_dist is None or goal_dist is None:
            continue
        
        estimate = abs(state_dist - goal_dist)
        best = max(best, estimate)

    return best

def h_custom(state, problem) -> float:
    """Your best admissible heuristic.

    TODO (Part 6d). Combine heuristics while preserving admissibility and
    consistency. Evaluate both search savings and precomputation cost.
    """
    manhattan = h_manhattan(state, problem)
    differential = h_differential(state, problem)

    return max(manhattan, differential)


#: How many belief versions a landmark table may be stale before you rebuild
#: it. Part 6(c) sweeps this; the report plots the sweep.
REBUILD_EVERY = 16

#: Registry the autograder and the report iterate over.
HEURISTICS = {
    "zero": h_zero,
    "manhattan": h_manhattan,
    "differential": h_differential,
    "custom": h_custom,
}
