"""
Elemento de pórtico plano 2D para el método matricial de rigidez.

Referencias
-----------
Reyes, J.C. (2024). Análisis de sistemas estructurales. Cap. 4.
"""

import numpy as np

from cargas import (
    CargaPuntualTransversal,
    CargaPuntualAxial,
    CargaDistribuidaTransversal,
    CargaDistribuidaAxial,
    TIPOS_CARGA,
)
from constantes import COEFS_TIPO, GDL_LIBERAR


class Elemento2D:
    """
    Elemento de pórtico plano con 6 GDL (3 por nodo).

    Convención de GDL locales
    -------------------------
    [p1, p2, p3, p4, p5, p6] = [Nx_i, Vy_i, Mz_i, Nx_j, Vy_j, Mz_j]

    Tipos de elemento
    -----------------
    1 → empotrado - empotrado
    2 → pasador   - empotrado  (Mz_i = 0)
    3 → empotrado - pasador    (Mz_j = 0)
    4 → pasador   - pasador    (barra / biarticulado)

    Parámetros
    ----------
    coordenadas : list[tuple]
        [(xi, yi), (xj, yj)] en metros.
    A : float
        Área de la sección transversal [m²]. Debe ser > 0.
    E : float
        Módulo de elasticidad [kN/m²]. Debe ser > 0.
    I : float
        Momento de inercia [m⁴]. Debe ser > 0.
    tipo : int
        Tipo de elemento (1-4).
    cargas : list, opcional
        Lista de objetos de carga definidos en cargas.py.

    Notas
    -----
    fef_local y fef_global son propiedades calculadas al vuelo.
    Esto garantiza que siempre reflejan el estado actual de self.cargas,
    incluso si se añaden o quitan cargas después de crear el elemento.
    """

    def __init__(
        self,
        coordenadas: list[tuple],
        A: float,
        E: float,
        I: float,
        tipo: int,
        cargas: list | None = None,
    ):
        # --- Geometría -------------------------------------------------------
        (self.xi, self.yi), (self.xj, self.yj) = coordenadas
        self.coordenadas = coordenadas

        dx = self.xj - self.xi
        dy = self.yj - self.yi
        L  = np.hypot(dx, dy)

        # CORRECCIÓN 2: validar L > 0 antes de dividir
        if L == 0.0:
            raise ValueError(
                f"Los nodos i={coordenadas[0]} y j={coordenadas[1]} tienen "
                f"las mismas coordenadas — la longitud del elemento es 0."
            )

        self.L     = L
        self.theta = np.arctan2(dy, dx)
        self.c     = dx / L
        self.s     = dy / L

        # --- Material --------------------------------------------------------
        # CORRECCIÓN 9: validar que A, E, I sean positivos
        if A <= 0:
            raise ValueError(f"El área A debe ser > 0. Se recibió A={A}.")
        if E <= 0:
            raise ValueError(f"El módulo E debe ser > 0. Se recibió E={E}.")
        if I <= 0:
            raise ValueError(f"El momento de inercia I debe ser > 0. Se recibió I={I}.")

        self.A = A
        self.E = E
        self.I = I

        # --- Tipo ------------------------------------------------------------
        if tipo not in COEFS_TIPO:
            raise ValueError(f"tipo debe ser 1, 2, 3 o 4. Se recibió {tipo}.")
        self.tipo = tipo
        self.alpha, self.beta, self.gamma = COEFS_TIPO[tipo]

        # --- Transformación λ ------------------------------------------------
        c, s = self.c, self.s
        self.lmbda = np.array([
            [ c,  s,  0,  0,  0,  0],
            [-s,  c,  0,  0,  0,  0],
            [ 0,  0,  1,  0,  0,  0],
            [ 0,  0,  0,  c,  s,  0],
            [ 0,  0,  0, -s,  c,  0],
            [ 0,  0,  0,  0,  0,  1],
        ], dtype=float)

        # --- Cargas ----------------------------------------------------------
        cargas = cargas or []
        for carga in cargas:
            if not isinstance(carga, TIPOS_CARGA):
                raise TypeError(
                    f"Carga inválida: {type(carga).__name__}. "
                    f"Se esperaba uno de: {[cls.__name__ for cls in TIPOS_CARGA]}"
                )
        self.cargas = list(cargas)

        # --- Matriz de rigidez -----------------------------------------------
        self.ke = self._construir_ke()

        # --- GDL (asignado externamente por Portico2D) -----------------------
        self.gdl = np.zeros(6, dtype=int)

        # Nota: fef_local y fef_global son @property — NO se almacenan aquí.
        # Se calculan al vuelo cada vez que se acceden, garantizando que
        # siempre reflejan el estado actual de self.cargas. (Corrección 4/5/8)

    # =========================================================================
    # Matriz de rigidez
    # =========================================================================

    def _construir_ke(self) -> np.ndarray:
        """
        Construye [Ke] en coordenadas globales.
        Ecuación 4.2.19 (Reyes 2024).
        """
        E, A, I, L = self.E, self.A, self.I, self.L
        c, s       = self.c, self.s
        α, β, γ    = self.alpha, self.beta, self.gamma

        k1 = E*A/L * c**2 + α * E*I/L**3 * s**2
        k2 = E*A/L * s**2 + α * E*I/L**3 * c**2
        k3 = β * E*I / L
        k4 = s * c * (E*A/L - α * E*I/L**3)
        k5 = γ * E*I/L**2 * c
        k6 = γ * E*I/L**2 * s

        ke = np.array([
            [ k1,  k4, -k6, -k1, -k4, -k6],
            [ k4,  k2,  k5, -k4, -k2,  k5],
            [-k6,  k5,  k3,  k6, -k5,  0.5*k3],
            [-k1, -k4,  k6,  k1,  k4,  k6],
            [-k4, -k2, -k5,  k4,  k2, -k5],
            [-k6,  k5,  0.5*k3,  k6, -k5,  k3],
        ], dtype=float)

        # Anular filas y columnas de GDL con articulación interna
        idx = GDL_LIBERAR.get(self.tipo, [])
        if idx:
            ke[idx, :] = 0
            ke[:, idx] = 0

        return ke

    # =========================================================================
    # Fixed-End Forces (FEF) — propiedades calculadas al vuelo
    # =========================================================================

    @property
    def fef_local(self) -> np.ndarray:
        """
        {p0} en coordenadas locales — calculado al vuelo desde self.cargas.

        Al ser @property (no atributo fijo), siempre refleja el estado
        actual de self.cargas. Si el usuario añade o quita cargas después
        de crear el elemento, este valor es automáticamente correcto.

        Convención de signos
        --------------------
        Las FEF son reacciones de empotramiento opuestas a la carga,
        consistente con la Figura 4.30 (Reyes 2024).

        Retorna
        -------
        np.ndarray (6,) → [Nx_i, Vy_i, Mz_i, Nx_j, Vy_j, Mz_j]
        """
        return self._vector_fef_local()

    @property
    def fef_global(self) -> np.ndarray:
        """
        {P0} en coordenadas globales — calculado al vuelo.

        P0 = λᵀ · p0

        Al ser @property, siempre es consistente con fef_local y self.cargas.
        """
        return self.lmbda.T @ self.fef_local

    def _vector_fef_local(self) -> np.ndarray:
        """
        Calcula {p0} en coordenadas locales sumando la contribución
        de cada carga en self.cargas.
        """
        _despacho = {
            CargaPuntualTransversal:     self._fef_puntual_transversal,
            CargaPuntualAxial:           self._fef_puntual_axial,
            CargaDistribuidaTransversal: self._fef_distribuida_transversal,
            CargaDistribuidaAxial:       self._fef_distribuida_axial,
        }
        p0 = np.zeros(6, dtype=float)
        for carga in self.cargas:
            p0 += _despacho[type(carga)](carga)
        return p0

    # -------------------------------------------------------------------------

    def _fef_puntual_transversal(self, carga: CargaPuntualTransversal) -> np.ndarray:
        """
        FEF para carga puntual transversal f en posición x desde nodo i.
        Figura 4.30, columna 'Puntual f @x' (Reyes 2024).

        Parámetros
        ----------
        carga.posicion : float en [0, 1]
            Posición normalizada desde i. 0 = en i, 1 = en j.
        carga.magnitud : float
            Magnitud de la carga. Positivo = hacia arriba en eje local y.
        """
        # CORRECCIÓN 3: validar posicion en [0, 1]
        if not (0.0 <= carga.posicion <= 1.0):
            raise ValueError(
                f"posicion={carga.posicion} fuera de rango. "
                f"Debe estar en [0, 1] (0=nodo i, 1=nodo j)."
            )

        p0 = np.zeros(6, dtype=float)
        f  = carga.magnitud
        x  = carga.posicion * self.L
        b  = self.L - x
        L  = self.L

        if self.tipo == 1:
            p0[1] = -f * b**2 * (L + 2*x)   / L**3    # Vy_i
            p0[2] = -f * x * b**2            / L**2    # Mz_i
            p0[4] = -f * x**2 * (3*L - 2*x) / L**3    # Vy_j
            p0[5] =  f * x**2 * b            / L**2    # Mz_j

        elif self.tipo == 2:    # pasador en i → Mz_i = 0
            p0[1] = -f * b**2 * (2*L + x)    / (2*L**3)   # Vy_i
            p0[4] = -f * x * (3*L**2 - x**2) / (2*L**3)   # Vy_j
            p0[5] =  f * x * (L**2 - x**2)   / (2*L**2)   # Mz_j

        elif self.tipo == 3:    # pasador en j → Mz_j = 0
            p0[1] = -f * b * (2*L**2 + 2*L*x - x**2) / (2*L**3)   # Vy_i
            p0[2] = -f * x * b * (2*L - x)            / (2*L**2)   # Mz_i
            p0[4] = -f * x**2 * (3*L - x)             / (2*L**3)   # Vy_j

        elif self.tipo == 4:    # biarticulado → Mz_i = Mz_j = 0
            p0[1] = -f * b / L   # Vy_i
            p0[4] = -f * x / L   # Vy_j

        return p0

    # -------------------------------------------------------------------------

    def _fef_puntual_axial(self, carga: CargaPuntualAxial) -> np.ndarray:
        """
        FEF para carga puntual axial. Distribución lineal.
        Negativas por convención — reacciones de empotramiento.
        """
        # CORRECCIÓN 3: validar posicion en [0, 1]
        if not (0.0 <= carga.posicion <= 1.0):
            raise ValueError(
                f"posicion={carga.posicion} fuera de rango. "
                f"Debe estar en [0, 1] (0=nodo i, 1=nodo j)."
            )

        p0 = np.zeros(6, dtype=float)
        x  = carga.posicion * self.L
        b  = self.L - x

        p0[0] = -carga.magnitud * b / self.L   # Nx_i
        p0[3] = -carga.magnitud * x / self.L   # Nx_j

        return p0

    # -------------------------------------------------------------------------

    def _fef_distribuida_transversal(self, carga: CargaDistribuidaTransversal) -> np.ndarray:
        """
        FEF para carga distribuida trapezoidal transversal.

        Estrategia de descomposición en dos triángulos
        -----------------------------------------------
        Cualquier trapecio (wi, wj) se descompone siempre como:

            q(x) = wi·(1 - x/L)  +  wj·(x/L)
                   ─────────────    ──────────
                   triángulo i      triángulo j
                   (pico en i)      (pico en j)

        Cada triángulo lleva el signo de su magnitud (wi o wj) directamente,
        lo que permite sin lógica adicional:
          - wi/wj positivos → carga hacia arriba  ↑
          - wi/wj negativos → carga hacia abajo   ↓
          - signos mixtos   → carga cambia de dirección a lo largo del elemento

        Simetría Tipo 2 ↔ Tipo 3
        -------------------------
        El Tipo 2 (art-emp) es el espejo del Tipo 3 (emp-art).
        Sus coeficientes se obtienen de Tipo 3 intercambiando i ↔ j,
        evitando duplicar derivaciones.

        Tabla de coeficientes (magnitud unitaria w=1, verificados con sympy)
        ---------------------------------------------------------------------
        Triángulo pico en i (wi=1, wj=0):
          Tipo 1 emp-emp : Vi=7L/20   Mi=L²/20    Vj=3L/20   Mj=L²/30
          Tipo 3 emp-art : Vi=2L/5    Mi=L²/15    Vj=L/10    Mj=0
          Tipo 2 art-emp : Vi=11L/40  Mi=0        Vj=9L/40   Mj=7L²/120 ← espejo Tipo3(pico_j)
          Tipo 4 art-art : Vi=L/3     Mi=0        Vj=L/6     Mj=0

        Triángulo pico en j (wi=0, wj=1):
          Tipo 1 emp-emp : Vi=3L/20   Mi=L²/30    Vj=7L/20   Mj=L²/20
          Tipo 3 emp-art : Vi=9L/40   Mi=7L²/120  Vj=11L/40  Mj=0
          Tipo 2 art-emp : Vi=L/10    Mi=0        Vj=2L/5    Mj=L²/15   ← espejo Tipo3(pico_i)
          Tipo 4 art-art : Vi=L/6     Mi=0        Vj=L/3     Mj=0

        Regla: el momento de empotramiento es mayor donde la carga es mayor.
        Coincide con libro (Reyes 2024, Fig 4.30): FEM_AB=wL²/20, FEM_BA=wL²/30.

        Convención de signos en p0
        --------------------------
        p0[1], p0[4] → Vy_i, Vy_j : el signo lo aporta wi/wj directamente
        p0[2]        → Mz_i        : ídem
        p0[5]        → Mz_j        : positivo por convenio del método matricial
                                     (Figura 4.30, Reyes 2024)

        Retorna
        -------
        np.ndarray (6,) → [0, Vy_i, Mz_i, 0, Vy_j, Mz_j]
        """
        L  = self.L
        wi = carga.magnitud_i
        wj = carga.magnitud_j

        p0 = np.zeros(6, dtype=float)

        # ── Funciones de coeficientes ─────────────────────────────────────────
        #
        # NOTA sobre recursión cruzada (Corrección 6):
        # _coef_pico_i(tipo=2) llama a _coef_pico_j(tipo=3)  — termina ✓
        # _coef_pico_j(tipo=2) llama a _coef_pico_i(tipo=3)  — termina ✓
        # Nunca se llama _coef_pico_i(2) desde _coef_pico_j(2) ni viceversa.
        # Si se refactoriza esta lógica, asegurarse de mantener tipo=3
        # en las llamadas internas para evitar recursión infinita.

        def _coef_pico_i(tipo: int):
            """
            Coeficientes FEF para triángulo con pico en i, magnitud unitaria.
            q(x) = 1*(1 - x/L)  →  resultante = L/2 a L/3 de i.
            Derivación: método de la elástica. Verificado con sympy.
            Formato: (Vi, Mi, Vj, Mj).
            """
            if tipo == 1:
                # Doble empotrado — θ(0)=θ(L)=y(0)=y(L)=0
                # Mi=L²/20 > Mj=L²/30: mayor donde la carga es mayor ✓
                # Coincide con libro: FEM_AB=wL²/20, FEM_BA=wL²/30
                return (7*L/20,  L**2/20,    3*L/20,  L**2/30)

            elif tipo == 3:
                # Empotrado i, articulado j — θ(0)=y(0)=y(L)=M(L)=0
                # Mj=0 siempre (articulado no resiste momento)
                return (2*L/5,   L**2/15,    L/10,    0.0)

            elif tipo == 2:
                # Articulado i, empotrado j — Mi=0 siempre.
                # Simetría: Tipo2(pico_i) = espejo de Tipo3(pico_j)
                # Llamada interna con tipo=3 (nunca tipo=2) para evitar recursión.
                Vi_t3, Mi_t3, Vj_t3, _ = _coef_pico_j(3)
                return (Vj_t3,   0.0,        Vi_t3,   Mi_t3)

            elif tipo == 4:
                # Biarticulado — sin momentos, equilibrio estático puro.
                # Resultante L/2 a L/3 de i → Vi = (L/2)×(2/3) = L/3
                return (L/3,     0.0,        L/6,     0.0)

            else:
                raise ValueError(f"Tipo no soportado: {tipo}")

        def _coef_pico_j(tipo: int):
            """
            Coeficientes FEF para triángulo con pico en j, magnitud unitaria.
            q(x) = 1*(x/L)  →  resultante = L/2 a 2L/3 de i.
            Formato: (Vi, Mi, Vj, Mj).
            """
            if tipo == 1:
                # Espejo de pico_i: Vi↔Vj, Mi↔Mj
                # Mi=L²/30 < Mj=L²/20: mayor donde la carga es mayor ✓
                return (3*L/20,  L**2/30,    7*L/20,  L**2/20)

            elif tipo == 3:
                # Empotrado i, articulado j — derivado directamente.
                # Carga mayor en j (articulado) → Mi=7L²/120, menor que pico_i
                # porque el empotrado trabaja menos cuando la carga está lejos.
                return (9*L/40,  7*L**2/120, 11*L/40, 0.0)

            elif tipo == 2:
                # Simetría: Tipo2(pico_j) = espejo de Tipo3(pico_i)
                # Llamada interna con tipo=3 (nunca tipo=2) para evitar recursión.
                Vi_t3, Mi_t3, Vj_t3, _ = _coef_pico_i(3)
                return (Vj_t3,   0.0,        Vi_t3,   Mi_t3)

            elif tipo == 4:
                # Resultante L/2 a 2L/3 de i → Vi = (L/2)×(1/3) = L/6
                return (L/6,     0.0,        L/3,     0.0)

            else:
                raise ValueError(f"Tipo no soportado: {tipo}")

        # ── Ensamble de p0 ───────────────────────────────────────────────────
        #
        # q(x) = wi·(1-x/L)  +  wj·(x/L)
        #
        # p0 = -(wi × coef_pico_i + wj × coef_pico_j)
        #
        # wi/wj llevan su propio signo:
        #   positivos → carga ↑ → p0 negativo → reacción ↓  ✓
        #   negativos → carga ↓ → p0 positivo → reacción ↑  ✓
        #   mixtos    → carga cambia dirección → cada triángulo lo maneja ✓
        #
        # Mz_j (p0[5]) entra con += en lugar de -= por el convenio del
        # método matricial (Figura 4.30, Reyes 2024).

        Vi_i, Mi_i, Vj_i, Mj_i = _coef_pico_i(self.tipo)
        Vi_j, Mi_j, Vj_j, Mj_j = _coef_pico_j(self.tipo)

        p0[1] -= wi * Vi_i + wj * Vi_j   # Vy_i
        p0[2] -= wi * Mi_i + wj * Mi_j   # Mz_i
        p0[4] -= wi * Vj_i + wj * Vj_j   # Vy_j
        p0[5] += wi * Mj_i + wj * Mj_j   # Mz_j (convenio invertido)

        return p0

    # -------------------------------------------------------------------------

    def _fef_distribuida_axial(self, carga: CargaDistribuidaAxial) -> np.ndarray:
        """
        FEF para carga distribuida axial trapezoidal.
        Derivada de EA·u'' = q(x) con q(x) = wi + (wj-wi)·x/L.

            Nx_i = -(wi·L/2 + dw·L/6)
            Nx_j = -(wi·L/2 + dw·L/3)

        Negativas por convención — reacciones de empotramiento.
        """
        p0 = np.zeros(6, dtype=float)
        wi = carga.magnitud_i
        dw = carga.magnitud_j - carga.magnitud_i
        L  = self.L

        p0[0] = -(wi * L / 2 + dw * L / 6)   # Nx_i
        p0[3] = -(wi * L / 2 + dw * L / 3)   # Nx_j

        return p0

    
    # =========================================================================
    # Repr
    # =========================================================================

    def __repr__(self) -> str:
        return (
            f"Elemento2D("
            f"i={self.coordenadas[0]}, j={self.coordenadas[1]}, "
            f"L={self.L:.3f}m, θ={np.degrees(self.theta):.1f}°, "
            f"tipo={self.tipo}, cargas={len(self.cargas)})"
        )
        
        
elem = Elemento2D(coordenadas=[(0, 6), (3, 6)], A=0.135, E=200000000, I=0.0023, tipo=2, cargas=[CargaDistribuidaTransversal(5, 2)])
print(elem.ke)
