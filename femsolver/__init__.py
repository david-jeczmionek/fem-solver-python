"""Small linear-static finite element solver: trusses, 2D frames and 2D elasticity."""

from . import analytical, mesh, quadrature
from .elements import ELEMENTS, Q4, Q8, Q9, QM6, T3, T6, ElementType, get_element
from .elements.frame import DistributedLoad, Frame2D, FrameResult, PointLoad
from .elements.truss import Truss, TrussResult
from .materials import Elastic2D, plane_strain, plane_stress
from .mesh import Mesh
from .solid2d import Solid2D, Solution
from .solver import Dirichlet, SingularStiffnessError, assemble_matrix, solve_linear

__version__ = "0.1.0"

__all__ = [
    "ELEMENTS",
    "Dirichlet",
    "DistributedLoad",
    "Elastic2D",
    "ElementType",
    "Frame2D",
    "FrameResult",
    "Mesh",
    "PointLoad",
    "Q4",
    "Q8",
    "Q9",
    "QM6",
    "SingularStiffnessError",
    "Solid2D",
    "Solution",
    "T3",
    "T6",
    "Truss",
    "TrussResult",
    "analytical",
    "assemble_matrix",
    "get_element",
    "mesh",
    "plane_strain",
    "plane_stress",
    "quadrature",
    "solve_linear",
]
