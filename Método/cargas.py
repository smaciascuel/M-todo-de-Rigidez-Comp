"""
Clases que representan los tipos de carga aplicables sobre un elemento.

Tipos disponibles
-----------------
CargaPuntualTransversal     → carga puntual perpendicular al eje del elemento
CargaPuntualAxial           → carga puntual en dirección del eje del elemento
CargaDistribuidaUniforme    → carga distribuida uniforme transversal
CargaDistribuidaTrapezoidal → carga distribuida trapezoidal transversal
"""

from dataclasses import dataclass


@dataclass
class CargaPuntualTransversal:
    """
    Carga puntual perpendicular al eje local del elemento (dirección y').

    Parámetros
    ----------
    magnitud : float
        Valor de la carga [kN]. Positivo en sentido positivo del eje y local.
    posicion : float
        Posición relativa desde el nodo i ∈ [0, 1].
        0 → nodo i, 1 → nodo j, 0.5 → centro de luz.

    Ejemplo
    -------
    >>> CargaPuntualTransversal(magnitud=50, posicion=0.5)  # 50 kN al centro
    """
    magnitud: float
    posicion: float
    

    def __post_init__(self):
        if not 0 <= self.posicion <= 1:
            raise ValueError(
                f"posicion debe estar entre 0 y 1, se recibió {self.posicion}"
            )


@dataclass
class CargaPuntualAxial:
    """
    Carga puntual en dirección del eje local del elemento (dirección x').

    Parámetros
    ----------
    magnitud : float
        Valor de la carga [kN]. Positivo en sentido positivo del eje x local
        (de nodo i hacia nodo j).
    posicion : float
        Posición relativa desde el nodo i ∈ [0, 1].

    Ejemplo
    -------
    >>> CargaPuntualAxial(magnitud=20, posicion=0.3)  # 20 kN a 30% de la longitud
    """
    magnitud: float
    posicion: float

    def __post_init__(self):
        if not 0 <= self.posicion <= 1:
            raise ValueError(
                f"posicion debe estar entre 0 y 1, se recibió {self.posicion}"
            )




@dataclass
class CargaDistribuidaTransversal:
    """
    Carga distribuida trapezoidal transversal sobre toda la longitud del elemento.
    La intensidad varía linealmente entre magnitud_i y magnitud_j.

    Parámetros
    ----------
    magnitud_i : float
        Intensidad en el nodo i [kN/m].
    magnitud_j : float
        Intensidad en el nodo j [kN/m].

    Nota
    ----
    Si magnitud_i == magnitud_j equivale a una carga distribuida uniforme.

    Ejemplo
    -------
    >>> CargaDistribuidaTrapezoidal(magnitud_i=10, magnitud_j=0)  # triangular
    """
    magnitud_i: float
    magnitud_j: float
    
    
@dataclass
class CargaDistribuidaAxial:
    """
    Carga distribuida trapezoidal axial sobre toda la longitud del elemento.
    La intensidad varía linealmente entre magnitud_i y magnitud_j.

    Parámetros
    ----------
    magnitud_i : float
        Intensidad en el nodo i [kN/m]. Positivo en dirección de nodo i a j.
    magnitud_j : float
        Intensidad en el nodo j [kN/m].

    Nota
    ----
    Si magnitud_i == magnitud_j equivale a una carga distribuida uniforme.

    Ejemplo
    -------
    >>> CargaDistribuidaAxial(magnitud_i=5, magnitud_j=5)  # uniforme de 5 kN/m
    """
    magnitud_i: float
    magnitud_j: float
    

# Tupla con todos los tipos válidos de carga — usada para validación
TIPOS_CARGA = (
    CargaPuntualTransversal,
    CargaPuntualAxial,
    CargaDistribuidaTransversal,
    CargaDistribuidaAxial,
)