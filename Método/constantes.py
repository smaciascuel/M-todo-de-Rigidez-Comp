"""
Constantes del método matricial de rigidez.

"""

# ---------------------------------------------------------------------------
# Coeficientes de rigidez según tipo de elemento
# ---------------------------------------------------------------------------
# alpha → coeficiente de rigidez a cortante   (12 o 3 o 0)
# beta  → coeficiente de rigidez a flexión     (4  o 3 o 0)
# gamma → coeficiente de rigidez mixto????         (6  o 3 o 0)
#
# Tipo 1 → empotrado - empotrado
# Tipo 2 → pasador   - empotrado
# Tipo 3 → empotrado - pasador
# Tipo 4 → pasador   - pasador (biarticulado)

COEFS_TIPO: dict[int, tuple[int, int, int]] = {
    1: (12, 4, 6),
    2: (3,  3, 3),
    3: (3,  3, 3),
    4: (0,  0, 0),
}

# ---------------------------------------------------------------------------
# GDL que se anulan según el tipo de elemento
# ---------------------------------------------------------------------------
# Tipo 2 → fila y columna 3 (índice 2) en ceros  → sin momento en nodo i
# Tipo 3 → fila y columna 6 (índice 5) en ceros  → sin momento en nodo j
# Tipo 4 → ambas

GDL_LIBERAR: dict[int, list[int]] = {
    2: [2],
    3: [5],
    4: [2, 5],
}

# ---------------------------------------------------------------------------
# Tipos de extremo según tipo de elemento
# ---------------------------------------------------------------------------
# Usado para el cálculo de las FEF resolviendo la ecuación diferencial

EXTREMOS_TIPO: dict[int, tuple[str, str]] = {
    1: ('empotrado', 'empotrado'),
    2: ('pasador',   'empotrado'),
    3: ('empotrado', 'pasador'),
    4: ('pasador',   'pasador'),
}