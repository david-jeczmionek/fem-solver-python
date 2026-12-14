"""Sparse assembly and the constrained linear solve shared by all element families."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


class SingularStiffnessError(RuntimeError):
    """Raised when the reduced stiffness is singular: the supports do not stop a mechanism."""


def assemble_matrix(n_dofs: int, dofs: np.ndarray, ke: np.ndarray) -> sp.csr_matrix:
    """Scatter element matrices ``ke[e]`` (k x k) onto global ``dofs[e]`` (k,).

    COO triplets with repeated indices are summed on conversion, which is the
    whole assembly step; no Python loop over elements.
    """
    dofs = np.asarray(dofs, dtype=np.int64)
    m, k = dofs.shape
    rows = np.broadcast_to(dofs[:, :, None], (m, k, k)).ravel()
    cols = np.broadcast_to(dofs[:, None, :], (m, k, k)).ravel()
    K = sp.coo_matrix((np.asarray(ke).ravel(), (rows, cols)), shape=(n_dofs, n_dofs))
    return K.tocsr()


def assemble_vector(n_dofs: int, dofs: np.ndarray, fe: np.ndarray) -> np.ndarray:
    f = np.zeros(n_dofs)
    np.add.at(f, np.asarray(dofs, dtype=np.int64).ravel(), np.asarray(fe).ravel())
    return f


class Dirichlet:
    """Collects prescribed displacement values dof by dof.

    Re-prescribing a dof is allowed only with the same value, so that two
    boundary conditions that meet at a corner cannot silently disagree.
    """

    def __init__(self) -> None:
        self._values: dict[int, float] = {}

    def add(self, dofs: np.ndarray | int, values: np.ndarray | float = 0.0) -> "Dirichlet":
        dofs = np.atleast_1d(np.asarray(dofs, dtype=np.int64))
        values = np.broadcast_to(np.asarray(values, dtype=float), dofs.shape)
        for d, v in zip(dofs.tolist(), values.tolist()):
            old = self._values.get(d)
            if old is not None and not np.isclose(old, v, rtol=1e-12, atol=1e-14):
                raise ValueError(f"dof {d} prescribed twice with different values ({old}, {v})")
            self._values[d] = v
        return self

    @property
    def dofs(self) -> np.ndarray:
        return np.fromiter(self._values.keys(), dtype=np.int64, count=len(self._values))

    @property
    def values(self) -> np.ndarray:
        return np.fromiter(self._values.values(), dtype=float, count=len(self._values))

    def __len__(self) -> int:
        return len(self._values)


def solve_linear(
    K: sp.spmatrix, f: np.ndarray, bc: Dirichlet
) -> tuple[np.ndarray, np.ndarray]:
    """Solve K u = f with prescribed dofs by partitioning into free (f) and constrained (c).

        K_ff u_f = f_f - K_fc u_c,    r = K u - f   (non-zero only on constrained dofs)

    Partitioning keeps K_ff symmetric positive definite and returns reactions
    directly, which a penalty or row-replacement approach would not.
    """
    n = K.shape[0]
    K = sp.csr_matrix(K)
    fixed = bc.dofs
    if fixed.size and (fixed.min() < 0 or fixed.max() >= n):
        raise IndexError("prescribed dof out of range")
    u = np.zeros(n)
    u[fixed] = bc.values
    free = np.setdiff1d(np.arange(n), fixed, assume_unique=False)
    if free.size:
        Kff = K[free][:, free].tocsc()
        rhs = f[free] - K[free][:, fixed] @ u[fixed]
        msg = "stiffness matrix is singular: the structure is a mechanism or under-supported"
        try:
            lu = splu(Kff)
            uf = lu.solve(rhs)
        except RuntimeError as exc:  # exactly singular factorisation
            raise SingularStiffnessError(msg) from exc
        if not np.all(np.isfinite(uf)):
            raise SingularStiffnessError(msg)
        # A near-singular K_ff (e.g. a hinged 4-bar truss) can factorise without
        # an error but give a residual far above round-off.
        res = Kff @ uf - rhs
        scale = max(np.linalg.norm(rhs), 1e-300)
        if np.linalg.norm(res) > 1e-6 * scale:
            raise SingularStiffnessError(
                "stiffness matrix is numerically singular (large solve residual)"
            )
        # A load that does not excite a rigid-body mode gives a consistent
        # right-hand side, so the residual above cannot see the mode. Solving
        # with a random vector r as the exact solution (rhs = K r) can: for a
        # non-singular K_ff the solve returns r, for a singular one it does not.
        r = np.random.default_rng(0).standard_normal(Kff.shape[0])
        if np.linalg.norm(lu.solve(Kff @ r) - r) > 1e-6 * np.linalg.norm(r):
            raise SingularStiffnessError(
                "stiffness matrix is singular: a rigid-body mode is not restrained"
            )
        u[free] = uf
    reactions = K @ u - f
    reactions[free] = 0.0
    return u, reactions
