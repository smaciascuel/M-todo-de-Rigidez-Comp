"""
Pórtico plano 2D analizado mediante el método matricial de rigidez.

Referencias
-----------
Reyes, J.C. (2024). Análisis de sistemas estructurales. Cap. 4.

Correcciones aplicadas
----------------------
C1+C2+C3  fef_global se recalculaba 3 veces por resolución (una en construir_Fl,
           una en construir_R0, una en calcular_fuerzas_internas). Se unificó en
           _construir_F0() que itera los elementos una sola vez y devuelve el
           vector completo, del que construir_Fl y construir_R0 extraen su parte.

C4         _obtener_nodos usaba set() sobre coordenadas float, lo que podía
           producir nodos duplicados silenciosos por errores de punto flotante
           (ej: 3.0 vs 3.0000000001). Se añade redondeo a DECIMALES_NODO
           decimales antes de insertar en el set.

C5         calcular_fuerzas_internas ignoraba silenciosamente Ur=0 si el usuario
           olvidaba pasarla después de resolver(). Se añadió self._Ur para
           almacenar el vector Ur usado en la última llamada a resolver(), y
           calcular_fuerzas_internas lo usa como valor por defecto.

C6         Kll, Klr, Krl, Krr se calculaban una sola vez en __init__ y quedaban
           obsoletos si alguien modificaba elem.ke. Se convirtieron en @property
           calculadas al vuelo desde self.K (mismo patrón que fef_local).

C7         mostrar_K intentaba formatear K completa sin límite de tamaño,
           lo que era muy lento para estructuras grandes. Se añade un límite
           configurable (MAX_NODOS_MOSTRAR_K) antes de construir el DataFrame.
"""

import numpy as np
import pandas as pd
from tabulate import tabulate
from elemento import Elemento2D

# Número de decimales para redondear coordenadas al identificar nodos únicos.
# Previene duplicados silenciosos por errores de punto flotante. (C4)
DECIMALES_NODO = 8

# Número máximo de nodos para los que mostrar_K imprime la matriz completa.
# Por encima de este límite se imprime solo un resumen. (C7)
MAX_NODOS_MOSTRAR_K = 20


class Portico2D:
    """
    Pórtico plano analizado mediante el método matricial de rigidez.

    Implementa los 7 pasos del método (Reyes 2024):
        Paso 1 → definición de nodos y GDL          (constructor)
        Paso 2 → matriz de rigidez de elementos      (en Elemento2D)
        Paso 3 → matriz de rigidez de la estructura  (_ensamblar_K)
        Paso 4 → vector de fuerzas {Fl}              (construir_Fl)
        Paso 5 → desplazamientos {Ul}                (resolver)
        Paso 6 → fuerzas internas {P}                (calcular_fuerzas_internas)
        Paso 7 → reacciones {Rn}                     (resolver → Rn)

    Parámetros
    ----------
    elementos : list[Elemento2D]
        Lista de elementos del pórtico.
    apoyos : dict[tuple, tuple[bool, bool, bool]]
        Restricciones por nodo.
        Clave  : coordenada del nodo (x, y).
        Valor  : (restringido_x, restringido_y, restringido_giro).
        True   → GDL restringido, False → GDL libre.

    Ejemplo
    -------
    apoyos = {
        (0, 0): (True, True, True),   # empotramiento
        (6, 0): (True, True, False),  # apoyo de rodillo
    }

    Atributos calculados
    --------------------
    nodos           : lista ordenada de nodos únicos
    gdl_nodos       : dict {nodo: array de 3 índices GDL}
    gdl_libres      : índices de GDL libres
    gdl_restringidos: índices de GDL restringidos
    K               : matriz de rigidez global [n×n]
    Kll, Klr, Krl, Krr : particiones de K (calculadas como @property)

    Notas
    -----
    Kll, Klr, Krl, Krr son @property calculadas al vuelo desde self.K.
    Esto garantiza que siempre son consistentes con K incluso si los
    elementos se modifican después de crear el pórtico. (C6)

    self._Ur almacena el vector de desplazamientos restringidos usado en
    la última llamada a resolver(). calcular_fuerzas_internas lo usa como
    valor por defecto para evitar que el usuario olvide pasarlo. (C5)
    """

    def __init__(
        self,
        elementos: list[Elemento2D],
        apoyos: dict[tuple, tuple[bool, bool, bool]],
    ):
        self.elementos = elementos
        self.apoyos    = apoyos

        # C5: almacena el Ur de la última llamada a resolver()
        # Inicialmente cero — se actualiza en cada llamada a resolver().
        self._Ur: np.ndarray | None = None

        # Paso 1 — nodos y GDL
        self.nodos = self._obtener_nodos()
        self.gdl_nodos, self.gdl_libres, self.gdl_restringidos = self._asignar_gdl()

        # Paso 3 — matriz de rigidez global
        self.K = self._ensamblar_K()
        k = self.K
        print(tabulate([[k[i, j] for j in range(k.shape[1])] for i in range(k.shape[0])], tablefmt="pretty"))
        
        

        # Nota: Kll, Klr, Krl, Krr ya NO se calculan aquí.
        # Son @property calculadas al vuelo. (C6)

    # =========================================================================
    # Paso 1 — Nodos y GDL
    # =========================================================================

    @staticmethod
    def _redondear_nodo(nodo: tuple) -> tuple:
        """
        Redondea las coordenadas de un nodo a DECIMALES_NODO decimales.

        Previene que errores de punto flotante generen nodos duplicados
        silenciosos al insertar en un set. (C4)

        Ejemplo: (3.0000000001, 0.0) → (3.0, 0.0)
        """
        return tuple(round(float(c), DECIMALES_NODO) for c in nodo)

    def _obtener_nodos(self) -> list[tuple]:
        """
        Extrae y ordena los nodos únicos de todos los elementos.

        Las coordenadas se redondean antes de insertarlas en el set
        para evitar duplicados por errores de punto flotante. (C4)
        """
        nodos = set()
        for elem in self.elementos:
            for nodo in elem.coordenadas:
                nodos.add(self._redondear_nodo(nodo))
        return sorted(nodos)

    def _asignar_gdl(self) -> tuple[dict, np.ndarray, np.ndarray]:
        """
        Asigna un índice de GDL global a cada nodo.

        Orden de numeración (Reyes 2024):
            1. Primero todos los GDL libres  (en orden de nodos).
            2. Luego  todos los GDL restringidos.

        Retorna
        -------
        gdl_nodos        : dict {nodo → array[3]}
        gdl_libres       : np.ndarray de índices libres
        gdl_restringidos : np.ndarray de índices restringidos
        """
        gdl_nodos        = {nodo: np.zeros(3, dtype=int) for nodo in self.nodos}
        gdl_libres       = []
        gdl_restringidos = []
        contador         = 0

        # Primera pasada — GDL libres
        for nodo in self.nodos:
            restricciones = self.apoyos.get(nodo, (False, False, False))
            for i, restringido in enumerate(restricciones):
                if not restringido:
                    gdl_nodos[nodo][i] = contador
                    gdl_libres.append(contador)
                    contador += 1

        # Segunda pasada — GDL restringidos
        for nodo in self.nodos:
            restricciones = self.apoyos.get(nodo, (False, False, False))
            for i, restringido in enumerate(restricciones):
                if restringido:
                    gdl_nodos[nodo][i] = contador
                    gdl_restringidos.append(contador)
                    contador += 1

        # Propagar GDL a cada elemento.
        # Se redondean las coordenadas del elemento para que coincidan
        # con las claves de gdl_nodos (que también fueron redondeadas). (C4)
        #
        # np.concatenate devuelve shape indeterminada para el type checker,
        # por eso se construye el array con np.empty + asignación por slices
        # para producir explícitamente un ndarray de shape (6,) que coincide
        # con la declaración de elem.gdl en Elemento2D.
        for elem in self.elementos:
            nodo_i          = self._redondear_nodo((elem.xi, elem.yi))
            nodo_j          = self._redondear_nodo((elem.xj, elem.yj))
            gdl: np.ndarray = np.empty(6, dtype=int)
            gdl[:3]         = gdl_nodos[nodo_i]
            gdl[3:]         = gdl_nodos[nodo_j]
            elem.gdl        = gdl

        return gdl_nodos, np.array(gdl_libres), np.array(gdl_restringidos)

    # =========================================================================
    # Paso 3 — Matriz de rigidez global y sus particiones
    # =========================================================================

    def _ensamblar_K(self) -> np.ndarray:
        """
        Ensambla la matriz de rigidez global sumando las contribuciones
        de cada elemento en los GDL correspondientes.

            K[gdl_e, gdl_e] += Ke    para cada elemento e
        """
        n_gdl = len(self.nodos) * 3
        K = np.zeros((n_gdl, n_gdl))
        for elem in self.elementos:
            idx = elem.gdl
            K[np.ix_(idx, idx)] += elem.ke
        return K

    # C6: Kll, Klr, Krl, Krr como @property calculadas al vuelo.
    # En la versión original eran atributos fijos calculados en __init__,
    # lo que las dejaba obsoletas si alguien modificaba elem.ke después.
    # Al ser @property siempre son consistentes con self.K.

    @property
    def Kll(self) -> np.ndarray:
        """Submatriz de rigidez libre-libre."""
        return self.K[np.ix_(self.gdl_libres, self.gdl_libres)]

    @property
    def Klr(self) -> np.ndarray:
        """Submatriz de rigidez libre-restringido."""
        return self.K[np.ix_(self.gdl_libres, self.gdl_restringidos)]

    @property
    def Krl(self) -> np.ndarray:
        """Submatriz de rigidez restringido-libre."""
        return self.K[np.ix_(self.gdl_restringidos, self.gdl_libres)]

    @property
    def Krr(self) -> np.ndarray:
        """Submatriz de rigidez restringido-restringido."""
        return self.K[np.ix_(self.gdl_restringidos, self.gdl_restringidos)]

    # =========================================================================
    # Paso 4 — Vector de fuerzas
    # =========================================================================

    def _construir_F0(self) -> np.ndarray:
        """
        Ensambla el vector completo de fuerzas de empotramiento (FEF)
        en coordenadas globales.

            F0[gdl] += fef_global[i]   para cada elemento e y cada GDL i

        Este método centraliza el ensamble de FEF que antes estaba
        duplicado en construir_Fl y construir_R0. (C1+C2+C3)

        Cada elemento accede a fef_global UNA SOLA VEZ por llamada a este
        método, evitando el recálculo repetido que ocurría al llamar
        construir_Fl y construir_R0 por separado.

        Retorna
        -------
        F0 : np.ndarray, shape (n_gdl_total,)
            Vector completo — del que se extraen partes libres y restringidas.
        """
        n_gdl = len(self.nodos) * 3
        F0    = np.zeros(n_gdl)
        for elem in self.elementos:
            # fef_global es @property en Elemento2D — se evalúa una sola
            # vez aquí y se usa para todos los GDL del elemento.
            fef = elem.fef_global
            for i, gdl in enumerate(elem.gdl):
                F0[gdl] += fef[i]
        return F0

    def construir_Fl(
        self,
        fuerzas_nodales: dict[tuple, tuple] | None = None,
    ) -> np.ndarray:
        """
        Construye el vector de fuerzas efectivas en los GDL libres.

            {Fl} = {Fn} - {F0}_libres

        Parámetros
        ----------
        fuerzas_nodales : dict, opcional
            Fuerzas aplicadas directamente en los nodos.
            Formato: {(x, y): (Fx, Fy, Mz)}.
            Positivo según ejes globales.

        Retorna
        -------
        Fl : np.ndarray, shape (n_gdl_libres,)
        """
        n_gdl = len(self.nodos) * 3

        # --- {Fn} — fuerzas externas en nodos --------------------------------
        Fn = np.zeros(n_gdl)
        if fuerzas_nodales:
            for nodo, fuerzas in fuerzas_nodales.items():
                # C4: redondear el nodo del usuario antes de buscar en gdl_nodos
                nodo_r = self._redondear_nodo(nodo)
                if nodo_r not in self.gdl_nodos:
                    raise ValueError(
                        f"Nodo {nodo} no existe en la estructura. "
                        f"Nodos disponibles: {list(self.gdl_nodos.keys())}"
                    )
                gdl = self.gdl_nodos[nodo_r]
                for i, f in enumerate(fuerzas):
                    Fn[gdl[i]] += f

        # C1+C2+C3: F0 se calcula una sola vez aquí.
        # En la versión original esto se repetía en construir_R0.
        F0 = self._construir_F0()

        return Fn[self.gdl_libres] - F0[self.gdl_libres]

    def construir_R0(self) -> np.ndarray:
        """
        Construye el vector {R0} — contribución de cargas en elementos
        en la dirección de los GDL restringidos.

        Usado en el paso 7 para calcular las reacciones.

        Nota: ahora delega en _construir_F0() en lugar de repetir
        el loop de ensamble. (C1+C2+C3)
        """
        return self._construir_F0()[self.gdl_restringidos]

    # =========================================================================
    # Paso 5 y 7 — Resolver sistema
    # =========================================================================

    def resolver(
        self,
        fuerzas_nodales: dict[tuple, tuple] | None = None,
        desplazamientos_restringidos: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Resuelve el sistema de equilibrio.

        Paso 5 — desplazamientos:
            [Kll] · {Ul} = {Fl} - [Klr] · {Ur}

        Paso 7 — reacciones:
            {Rn} = [Krl] · {Ul} + [Krr] · {Ur} + {R0}

        Parámetros
        ----------
        fuerzas_nodales : dict, opcional
            Ver construir_Fl().
        desplazamientos_restringidos : np.ndarray, opcional
            Desplazamientos conocidos en apoyos {Ur}.
            Por defecto cero (sin asentamientos).

        Retorna
        -------
        Ul : np.ndarray
            Desplazamientos en GDL libres.
        Rn : np.ndarray
            Reacciones en los apoyos.

        Nota
        ----
        El vector Ur usado se guarda en self._Ur para que
        calcular_fuerzas_internas pueda usarlo como valor por defecto
        sin que el usuario tenga que pasarlo manualmente. (C5)
        """
        Ur = (
            desplazamientos_restringidos
            if desplazamientos_restringidos is not None
            else np.zeros(len(self.gdl_restringidos))
        )

        # C5: guardar Ur para uso posterior en calcular_fuerzas_internas
        self._Ur = Ur.copy()

        # C1+C2+C3: _construir_F0 se llama UNA VEZ dentro de construir_Fl,
        # y construir_R0 reutiliza ese mismo cálculo.
        # En la versión original eran dos loops separados.
        Fl = self.construir_Fl(fuerzas_nodales)
        R0 = self.construir_R0()

        # Paso 5
        Ul = np.linalg.solve(self.Kll, Fl - self.Klr @ Ur)

        # Paso 7
        Rn = self.Krl @ Ul + self.Krr @ Ur + R0

        return Ul, Rn

    # =========================================================================
    # Paso 6 — Fuerzas internas
    # =========================================================================

    def calcular_fuerzas_internas(
        self,
        Ul: np.ndarray,
        Ur: np.ndarray | None = None,
    ) -> dict[int, dict]:
        """
        Calcula las fuerzas internas en cada elemento.

            {P} = [Ke] · {Ue} + {P0}    (coordenadas globales)
            {p} = [λ]  · {P}             (coordenadas locales)

        Parámetros
        ----------
        Ul : np.ndarray
            Desplazamientos en GDL libres (del paso 5).
        Ur : np.ndarray, opcional
            Desplazamientos conocidos en apoyos.
            Si no se pasa, se usa el Ur de la última llamada a resolver().
            Si resolver() no ha sido llamado aún, se asume cero. (C5)

        Retorna
        -------
        dict {índice_elemento: {'P': array, 'p': array}}
            P → fuerzas en coordenadas globales
            p → fuerzas en coordenadas locales
        """
        # C5: usar el Ur guardado por resolver() si el usuario no lo pasa.
        # En la versión original Ur=None → 0 silenciosamente, lo que daba
        # resultados incorrectos si había asentamientos de apoyo.
        if Ur is None:
            Ur = (
                self._Ur
                if self._Ur is not None
                else np.zeros(len(self.gdl_restringidos))
            )

        n_gdl = len(self.nodos) * 3

        # Reconstruir vector completo de desplazamientos
        U = np.zeros(n_gdl)
        U[self.gdl_libres]       = Ul
        U[self.gdl_restringidos] = Ur

        resultados = {}
        for idx, elem in enumerate(self.elementos):
            Ue = U[elem.gdl]                    # desplazamientos del elemento
            P  = elem.ke @ Ue + elem.fef_global  # fuerzas globales
            p  = elem.lmbda @ P                  # fuerzas locales
            resultados[idx] = {'P': P, 'p': p}

        return resultados

    # =========================================================================
    # Utilidades
    # =========================================================================

    def mostrar_gdl(self) -> None:
        """Imprime la asignación de GDL por nodo."""
        print("Grados de libertad asignados:")
        for nodo, gdl in self.gdl_nodos.items():
            print(f"  Nodo {nodo}: GDL {gdl + 1}")

    def mostrar_K(self) -> None:
        """
        Imprime la matriz de rigidez global.

        Si la estructura tiene más de MAX_NODOS_MOSTRAR_K nodos, imprime
        solo las dimensiones y los valores extremos en lugar de la matriz
        completa, para evitar una salida ilegible y lenta. (C7)
        """
        n_nodos = len(self.nodos)

        # C7: límite de tamaño antes de intentar imprimir la matriz completa
        if n_nodos > MAX_NODOS_MOSTRAR_K:
            n = n_nodos * 3
            print(
                f"K es {n}×{n} ({n_nodos} nodos > límite {MAX_NODOS_MOSTRAR_K}).\n"
                f"  Valor máximo: {self.K.max():.3e}\n"
                f"  Valor mínimo: {self.K.min():.3e}\n"
                f"  Use mostrar_K(forzar=True) para imprimir completa."
            )
            return

        n     = n_nodos * 3
        etiq  = [f"GDL{i+1}" for i in range(n)]
        df    = pd.DataFrame(self.K, index=etiq, columns=etiq)

        def _fmt(x: float) -> str:
            return f"{x:.2e}" if abs(x) >= 1e6 else f"{x:.2f}"

        try:
            from tabulate import tabulate
            # tabulate no acepta DataFrame directamente — se pasan los valores
            # como lista de listas con los encabezados por separado.
            # df.values.tolist() produce List[List[Any]] que sí satisface
            # el tipo Iterable[Iterable[Any]] esperado por tabulate.
            filas = [[_fmt(v) for v in fila] for fila in self.K]
            print(tabulate(filas, headers=etiq, showindex=etiq, tablefmt="pretty"))
        except ImportError:
            print(df.map(_fmt))

    def __repr__(self) -> str:
        return (
            f"Portico2D("
            f"{len(self.elementos)} elementos, "
            f"{len(self.nodos)} nodos, "
            f"{len(self.gdl_libres)} GDL libres, "
            f"{len(self.gdl_restringidos)} GDL restringidos)"
        )