"""
metodo_matricial
================
Implementación del método matricial de rigidez para pórticos planos 2D.



Uso rápido
----------
>>> from Método import (
...     Elemento2D, Portico2D,
...     CargaDistribuidaUniforme,
...     CargaPuntualTransversal,
... )
"""

from .elemento import Elemento2D
from .portico   import Portico2D
from .cargas    import (
    CargaPuntualTransversal,
    CargaPuntualAxial,
    CargaDistribuidaUniforme,
    CargaDistribuidaTrapezoidal,
)

__all__ = [
    "Elemento2D",
    "Portico2D",
    "CargaPuntualTransversal",
    "CargaPuntualAxial",
    "CargaDistribuidaUniforme",
    "CargaDistribuidaTrapezoidal",
]
