from __future__ import annotations

import cvxpy as cp
import numpy as np
from scipy.sparse import coo_matrix

from ai_alignment_linear_model_extension.models.election import Election, Alternative
from ai_alignment_linear_model_extension.preference_graph.preference_graph import (
    PreferenceGraph, PreferenceEdgeType
)
from ai_alignment_linear_model_extension.optimization.lp_result import (
    LPResult,
)


class LinearModelSolver:
    """
    Solves the linear preference learning LP.
    """

    def __init__(
        self,
        eta: float = 1e-6,
        solver: str = cp.HIGHS,
    ) -> None:
        """Constructor method of the LinearModelSolver class

        Args:
            eta (float, optional): Margin for the preference constraints. Defaults to 1e-6.
            solver (str, optional): The optimization solver to use. Defaults to "HIGHS".
        """
        self._eta = eta
        self._solver = solver

    def solve(
        self,
        graph: PreferenceGraph,
        election: Election | None = None,
        alternatives: tuple[Alternative, ...] | None = None,
        dimension: int | None = None
    ) -> LPResult:

        if election is None and alternatives is None and dimension is None:
            raise ValueError("At least one of Election or Alternatives (along with dimension must be given)")
        
        if election is not None:
            d = election.dimension
            alternatives = election.alternatives
        else:
            d = dimension

        edges = list(graph.edges)
        alternative_ids = [alt.id for alt in alternatives]

        m = len(alternative_ids)
        E = len(edges)

        id_to_idx = {
            alt_id: i for i, alt_id in enumerate(alternative_ids)
        }

        X = np.vstack([
            alt.features for alt in alternatives
        ])

        source = np.array([
            id_to_idx[edge.source] for edge in edges
        ])

        target = np.array([
            id_to_idx[edge.target] for edge in edges
        ])


        # Pairwise feature differences: (E, d)
        X_diff = X[source] - X[target]

        # Sparse incidence matrix: (E, m)
        rows = np.repeat(np.arange(E), 2)
        cols = np.column_stack((source, target)).ravel()
        data = np.tile([1.0, -1.0], E)

        D = coo_matrix(
            (data, (rows, cols)),
            shape=(E, m),
        ).tocsr()

        theta = cp.Variable(d)
        epsilon = cp.Variable(m)
        t = cp.Variable(m, nonneg=True)
        # z = cp.Variable(E, nonneg=True)

        constraints = [
            X_diff @ theta + D @ epsilon >= self._eta,
            # z >= self._eta - X_diff @ theta,
            epsilon <= t,
            -epsilon <= t,
            theta <= 1,
            theta >= -1,
        ]

        objective = cp.Minimize(cp.sum(t))
        problem = cp.Problem(
            objective,
            constraints,
        )
        
        # Solve
        problem.solve(
            solver=self._solver,
            highs_options={
                "solver": "ipm"
            },
        )
        
        epsilon_dict = {
            alt_id: float(epsilon.value[i])
            for i, alt_id in enumerate(alternative_ids)
        }

        t_dict = {
            alt_id: float(t.value[i])
            for i, alt_id in enumerate(alternative_ids)
        }

        # z_dict = {
        #     (edge.source, edge.target): float(z.value[i])
        #     for i, edge in enumerate(edges)
        # }
        print(f"LP compilation time: {problem.compilation_time}, status: {problem.status}, objective value: {problem.value}, LP time: {problem.solver_stats}")

        return LPResult(
            theta=np.asarray(theta.value).copy(),
            epsilon=epsilon_dict,
            objective_value=float(problem.value),
            status=str(problem.status),
        )
