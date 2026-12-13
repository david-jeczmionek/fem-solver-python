"""Isotropic linear-elastic constitutive law for 2D continuum elements."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Plane = Literal["stress", "strain"]


@dataclass(frozen=True)
class Elastic2D:
    """Isotropic material in plane stress or plane strain.

    Stress and strain use Voigt order (xx, yy, xy) with engineering shear strain
    gamma_xy = 2 * eps_xy, so that ``sigma = D @ eps`` and the strain energy
    density is ``0.5 * eps @ D @ eps``.

    ``thickness`` multiplies every area integral. For plane strain it is usually
    left at 1 (results per unit depth).
    """

    E: float
    nu: float
    plane: Plane = "stress"
    thickness: float = 1.0

    def __post_init__(self) -> None:
        if self.E <= 0:
            raise ValueError("Young's modulus must be positive")
        if not -1.0 < self.nu < 0.5:
            raise ValueError("Poisson's ratio must lie in (-1, 0.5)")
        if self.plane not in ("stress", "strain"):
            raise ValueError("plane must be 'stress' or 'strain'")
        if self.thickness <= 0:
            raise ValueError("thickness must be positive")

    @property
    def D(self) -> np.ndarray:
        E, nu = self.E, self.nu
        if self.plane == "stress":
            c = E / (1.0 - nu**2)
            return c * np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 0.5 * (1.0 - nu)]])
        c = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return c * np.array(
            [[1.0 - nu, nu, 0.0], [nu, 1.0 - nu, 0.0], [0.0, 0.0, 0.5 * (1.0 - 2.0 * nu)]]
        )

    @property
    def compliance(self) -> np.ndarray:
        """In-plane compliance C = D^-1 (for plane strain this already accounts for eps_zz = 0)."""
        return np.linalg.inv(self.D)

    @property
    def shear_modulus(self) -> float:
        return self.E / (2.0 * (1.0 + self.nu))

    @property
    def kolosov(self) -> float:
        """Kolosov constant kappa used by the classical elasticity solutions."""
        if self.plane == "stress":
            return (3.0 - self.nu) / (1.0 + self.nu)
        return 3.0 - 4.0 * self.nu

    def sigma_zz(self, stress: np.ndarray) -> np.ndarray:
        """Out-of-plane normal stress: zero in plane stress, nu*(sxx+syy) in plane strain."""
        stress = np.asarray(stress)
        if self.plane == "stress":
            return np.zeros(stress.shape[:-1])
        return self.nu * (stress[..., 0] + stress[..., 1])

    def von_mises(self, stress: np.ndarray) -> np.ndarray:
        """Von Mises equivalent stress; includes sigma_zz for plane strain."""
        stress = np.asarray(stress)
        sx, sy, txy = stress[..., 0], stress[..., 1], stress[..., 2]
        sz = self.sigma_zz(stress)
        return np.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2) + 3.0 * txy**2)


def plane_stress(E: float, nu: float, thickness: float = 1.0) -> Elastic2D:
    return Elastic2D(E, nu, "stress", thickness)


def plane_strain(E: float, nu: float) -> Elastic2D:
    return Elastic2D(E, nu, "strain", 1.0)
