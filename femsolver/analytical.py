"""Closed-form elasticity solutions used as references.

All fields take points ``x`` of shape (k, 2) and return displacements (k, 2)
or Voigt stresses (k, 3) = (sxx, syy, sxy).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .materials import Elastic2D


def polar_to_cartesian_stress(
    srr: np.ndarray, stt: np.ndarray, srt: np.ndarray, theta: np.ndarray
) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    sxx = srr * c**2 + stt * s**2 - 2 * srt * s * c
    syy = srr * s**2 + stt * c**2 + 2 * srt * s * c
    sxy = (srr - stt) * s * c + srt * (c**2 - s**2)
    return np.column_stack([sxx, syy, sxy])


@dataclass(frozen=True)
class TimoshenkoCantilever:
    """Cantilever 0 <= x <= L, -D/2 <= y <= D/2 (unit thickness), clamped at x = 0,
    loaded at x = L by a parabolic shear traction with resultant P in +y.

    Timoshenko & Goodier (1970), Theory of Elasticity, as used for finite
    element benchmarks by Augarde & Deeks (2008). The displacement field fixes
    rigid-body motion by u = v = 0 at (0, 0) and u = 0 at (0, +-D/2). The centre
    line then has a non-zero slope P (4 + 5 nu) D^2 / (24 E I) at the root,
    which is the shear term in the tip deflection. Finite element benchmarks
    prescribe this exact field on the whole edge x = 0.
    """

    P: float
    L: float
    D: float
    material: Elastic2D

    @property
    def I(self) -> float:
        return self.D**3 / 12.0

    def _E_nu(self) -> tuple[float, float]:
        E, nu = self.material.E, self.material.nu
        if self.material.plane == "strain":
            return E / (1 - nu**2), nu / (1 - nu)
        return E, nu

    def displacement(self, x: np.ndarray) -> np.ndarray:
        E, nu = self._E_nu()
        P, L, D, I = self.P, self.L, self.D, self.I
        X, Y = x[:, 0], x[:, 1]
        ux = -P * Y / (6 * E * I) * ((6 * L - 3 * X) * X + (2 + nu) * (Y**2 - D**2 / 4))
        uy = (
            P
            / (6 * E * I)
            * (3 * nu * Y**2 * (L - X) + (4 + 5 * nu) * D**2 * X / 4 + (3 * L - X) * X**2)
        )
        return np.column_stack([ux, uy])

    def stress(self, x: np.ndarray) -> np.ndarray:
        P, L, D, I = self.P, self.L, self.D, self.I
        X, Y = x[:, 0], x[:, 1]
        sxx = -P * (L - X) * Y / I
        sxy = P / (2 * I) * (D**2 / 4 - Y**2)
        return np.column_stack([sxx, np.zeros_like(X), sxy])

    def tip_deflection(self) -> float:
        """u_y at (L, 0): PL^3/(3EI) plus the shear contribution."""
        return float(self.displacement(np.array([[self.L, 0.0]]))[0, 1])


@dataclass(frozen=True)
class Kirsch:
    """Infinite plate with a circular hole of radius a under remote uniaxial stress s0 along x.

    Kirsch (1898). Stresses are independent of the elastic constants; the
    displacement field (e.g. Barber, Elasticity, 3rd ed.) uses the
    Kolosov constant of the material's plane condition.
    """

    s0: float
    a: float
    material: Elastic2D

    def polar_stress(self, r: np.ndarray, th: np.ndarray):
        s0, q = self.s0, (self.a / r) ** 2
        c2, s2 = np.cos(2 * th), np.sin(2 * th)
        srr = 0.5 * s0 * (1 - q) + 0.5 * s0 * (1 - 4 * q + 3 * q**2) * c2
        stt = 0.5 * s0 * (1 + q) - 0.5 * s0 * (1 + 3 * q**2) * c2
        srt = -0.5 * s0 * (1 + 2 * q - 3 * q**2) * s2
        return srr, stt, srt

    def stress(self, x: np.ndarray) -> np.ndarray:
        r = np.hypot(x[:, 0], x[:, 1])
        th = np.arctan2(x[:, 1], x[:, 0])
        return polar_to_cartesian_stress(*self.polar_stress(r, th), th)

    def displacement(self, x: np.ndarray) -> np.ndarray:
        a, k, mu = self.a, self.material.kolosov, self.material.shear_modulus
        r = np.hypot(x[:, 0], x[:, 1])
        th = np.arctan2(x[:, 1], x[:, 0])
        c = self.s0 * a / (8 * mu)
        ux = c * (
            r / a * (k + 1) * np.cos(th)
            + 2 * a / r * ((1 + k) * np.cos(th) + np.cos(3 * th))
            - 2 * a**3 / r**3 * np.cos(3 * th)
        )
        uy = c * (
            r / a * (k - 3) * np.sin(th)
            + 2 * a / r * ((1 - k) * np.sin(th) + np.sin(3 * th))
            - 2 * a**3 / r**3 * np.sin(3 * th)
        )
        return np.column_stack([ux, uy])


@dataclass(frozen=True)
class Lame:
    """Thick-walled cylinder a <= r <= b under internal pressure p (Lame, 1852)."""

    p: float
    a: float
    b: float
    material: Elastic2D

    @property
    def _A(self) -> float:
        return self.p * self.a**2 / (self.b**2 - self.a**2)

    def radial_stress(self, r: np.ndarray) -> np.ndarray:
        return self._A * (1 - self.b**2 / np.asarray(r) ** 2)

    def hoop_stress(self, r: np.ndarray) -> np.ndarray:
        return self._A * (1 + self.b**2 / np.asarray(r) ** 2)

    def radial_displacement(self, r: np.ndarray) -> np.ndarray:
        E, nu = self.material.E, self.material.nu
        r = np.asarray(r, dtype=float)
        if self.material.plane == "strain":
            return (1 + nu) * self._A / E * ((1 - 2 * nu) * r + self.b**2 / r)
        return self._A / E * ((1 - nu) * r + (1 + nu) * self.b**2 / r)

    def stress(self, x: np.ndarray) -> np.ndarray:
        r = np.hypot(x[:, 0], x[:, 1])
        th = np.arctan2(x[:, 1], x[:, 0])
        return polar_to_cartesian_stress(
            self.radial_stress(r), self.hoop_stress(r), np.zeros_like(r), th
        )

    def displacement(self, x: np.ndarray) -> np.ndarray:
        r = np.hypot(x[:, 0], x[:, 1])
        ur = self.radial_displacement(r)
        return np.column_stack([ur * x[:, 0] / r, ur * x[:, 1] / r])


def heywood_kt_gross(d_over_w: float) -> float:
    """Approximate Kt (gross section) for a central hole in a finite-width strip.

    Heywood's fit Kt_net = 2 + (1 - d/W)^3, converted to gross-section stress.
    Used only to explain the small finite-width offset from Kirsch's value of 3.
    """
    return (2.0 + (1.0 - d_over_w) ** 3) / (1.0 - d_over_w)
