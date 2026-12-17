"""Sparse assembly and the constrained linear solve shared by all element families."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, onenormest, splu

EPS = np.finfo(float).eps
# A reduced stiffness whose estimated 1-norm condition number exceeds MAX_CONDITION is
# singular to working precision (reciprocal condition number below 10 EPS): its solution
# keeps no reliable digit. The mechanisms and free bodies of the tests give estimates of 6e16 to
# 5e17 (14 to 110 / EPS); plane strain at nu = 0.4999999, Q8, gives about 3e13 (0.008 / EPS).
MAX_CONDITION = 0.1 / EPS
# SuperLU with partial pivoting is backward stable: the normwise backward error of its solution
# is a small multiple of EPS. A much larger one means the factorisation broke down.
MAX_BACKWARD_ERROR = 1e-10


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

    def add(self, dofs: np.ndarray | int, values: np.ndarray | float = 0.0) -> Dirichlet:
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


def condition_estimate(K: sp.spmatrix, lu) -> float:
    """Estimate of the 1-norm condition number ``||K||_1 ||K^-1||_1`` from LU factors of K.

    ``||K^-1||_1`` comes from Hager's estimator (``onenormest`` with one column, which makes it
    deterministic) applied to solves with the factors; it is a lower bound, in practice within
    a small factor of the true value.
    """
    n = K.shape[0]
    inverse = LinearOperator(
        (n, n), matvec=lu.solve, rmatvec=lambda x: lu.solve(x, trans="T"), dtype=float
    )
    return float(abs(K).sum(axis=0).max() * onenormest(inverse, t=1))


def backward_error(K: sp.spmatrix, u: np.ndarray, b: np.ndarray) -> float:
    """Normwise backward error ``||K u - b|| / (||K|| ||u|| + ||b||)`` (infinity norms)."""
    denominator = abs(K).sum(axis=1).max() * np.abs(u).max(initial=0.0) + np.abs(b).max(initial=0.0)
    residual = np.abs(K @ u - b).max(initial=0.0)
    return float(residual / denominator) if denominator > 0 else float(residual)


def solve_linear(K: sp.spmatrix, f: np.ndarray, bc: Dirichlet) -> tuple[np.ndarray, np.ndarray]:
    """Solve K u = f with prescribed dofs by partitioning into free (f) and constrained (c).

        K_ff u_f = f_f - K_fc u_c,    r = K u - f   (non-zero only on constrained dofs)

    Partitioning keeps K_ff symmetric positive definite and returns reactions
    directly, which a penalty or row-replacement approach would not.

    A singular K_ff raises ``SingularStiffnessError``. The test is structural, not on the
    load: an exactly zero pivot, or a condition number estimate above ``MAX_CONDITION``, so a
    rigid-body mode or mechanism that the load does not excite is found too. The residual is
    judged as a normwise backward error, which stays at round-off for ill-conditioned but
    well-posed systems such as plane strain close to nu = 0.5; a residual relative to the
    right-hand side alone would grow with the condition number and reject them.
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
        # A mechanism whose zero pivot is lost to round-off factorises without an error;
        # its condition number is then of order 1 / EPS, far above any well-posed model.
        kappa = condition_estimate(Kff, lu)
        if not kappa <= MAX_CONDITION:  # also catches a non-finite estimate
            raise SingularStiffnessError(
                f"stiffness matrix is singular to working precision (condition number estimate "
                f"{kappa:.1e}): the structure is a mechanism or under-supported"
            )
        eta = backward_error(Kff, uf, rhs)
        if eta > MAX_BACKWARD_ERROR:
            raise SingularStiffnessError(
                f"the solve is not backward stable (backward error {eta:.1e}): the stiffness "
                "matrix is numerically singular"
            )
        u[free] = uf
    reactions = K @ u - f
    reactions[free] = 0.0
    return u, reactions
