"""Parts 2, 4, and 5: implement the replanning agents. YOU EDIT THIS FILE.

Use the freespace assumption: unobserved cells are presumed traversable.
The base class provides sensing, movement, and measurement:

    self.sense()                  update belief at the current position
    self.make_search(start, goal) create and register a search problem
    self.move_to(cell)            move one step AND sense automatically

It also provides self.pos, self.goal, self.belief, self.h, self.tie_break,
self.weight, and self.solved. See README.md for the complete API summary.
"""
from __future__ import annotations

from gridworld.agentbase import IllegalMove, ReplanningAgent
from gridworld.hlib import h_manhattan
from gridworld.search import astar


class RepeatedForwardAStar(ReplanningAgent):
    """Plan over the belief and replan when the next cell is blocked."""

    label = "Repeated Forward A*"

    def plan(self):
        """Search from the agent to the target. Return (path, g)."""
        problem= self.make_search(self.pos, self.goal)
        path, g= astar(problem, self.h, tie_break=self.tie_break,
                        weight=self.weight)
        problem.stop_clock()
        return path,g

    def run(self, max_steps: int = 200_000) -> bool:
        """Follow and replan paths for at most max_steps moves."""
        self.sense()
        steps= 0
        self.solved = self.pos == self.goal

        while not self.solved and steps <max_steps:
            path,g = self.plan()
            if path is None:
                return False

            for cell in path[1:]:
                if steps>= max_steps:
                    break
                if not self.belief.is_known_free(*cell):
                    break
                self.move_to(cell)
                steps+= 1
                if self.pos == self.goal:
                    self.solved = True
                    break

        return self.solved


class RepeatedBackwardAStar(RepeatedForwardAStar):
    """Part 4: the same loop, searching from the target instead.

    Two things to be careful about, and they are the point of the part: the
    search now runs from ``self.goal`` to ``self.pos``, so the heuristic
    measures distance to the *agent*; and A* hands the path back in the
    direction it searched, while the agent walks the other way.
    """

    label = "Repeated Backward A*"

    def plan(self):
        """TODO (Part 4a). Search target-to-agent, then reverse the path."""
        problem= self.make_search(self.goal, self.pos)
        path, g= astar(problem, self.h, tie_break=self.tie_break,weight=self.weight)
        problem.stop_clock()
        if path is not None:
            path = path[::-1]
        return path, g


class AdaptiveAStar(RepeatedForwardAStar):
    """Part 5: make each replan cheaper by keeping what the last one proved.

    Use weight 1 for Adaptive A*. For every state ``s`` a successful
    unweighted search expanded,
    ``h_new(s) = g(goal) - g(s)`` is a legal h-value, never smaller than the
    one you started with, and costs a subtraction.
    """

    label = "Adaptive A*"

    def __init__(self, world, h=h_manhattan, *, tie_break="large_g",
                 weight=1.0):
        super().__init__(world, h, tie_break=tie_break, weight=weight)
        #: state -> the best h-value any past search has proved for it
        self.learned_h: dict = {}

    def plan(self):
        """TODO (Part 5a).

        As Part 2c, but pass ``learned_h=self.learned_h`` to ``astar`` and
        afterwards call ``self.learn(problem, path, g)``.
        """
        problem = self.make_search(self.pos, self.goal)

        path, g = astar(
            problem,
            self.h,
            tie_break=self.tie_break,
            weight=1.0,
            learned_h=self.learned_h
        )

        problem.stop_clock()
        self.learn(problem, path, g)

        return path, g

    def learn(self, problem, path, g) -> None:
        """Record ``h_new(s) = g(goal) - g(s)`` for every expanded state.

        TODO (Part 5b).

        Only learn from a search that actually reached the target.
        ``problem.closed`` is the set of states it expanded. Keep the largest
        value you have ever learned for a state, never a smaller one.
        """
        if path is None:
            return

        goal_cost = g[path[-1]]

        for state in problem.closed:
            new_h = goal_cost - g[state]
            self.learned_h[state] = max(
                self.learned_h.get(state, 0),
                new_h
            )


#: Registry the autograder and the report iterate over.
AGENTS = {
    "forward": RepeatedForwardAStar,
    "backward": RepeatedBackwardAStar,
    "adaptive": AdaptiveAStar,
}
