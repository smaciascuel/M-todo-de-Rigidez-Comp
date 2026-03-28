"""
Ejemplo — Pórtico de dos aguas con cargas distribuidas y asentamiento.
Verificado contra Excel hoja F-U, p, R.

Estructura
----------
    a (7.5, 7.2096)
   / \
  b   c       (0, 5.2) y (15, 5.2)
  |   |
  d   e       (0, 0)   y (15, 0)

Elementos
---------
  1: b → a   viga,    tipo 1 (emp-emp),  θ = +15°
  2: a → c   viga,    tipo 1 (emp-emp),  θ = −15°
  3: d → b   columna, tipo 2 (art-emp),  θ = +90°
  4: e → c   columna, tipo 2 (art-emp),  θ = +90°

Carga distribuida
-----------------
  w = 10 kN/m VERTICAL (flechas hacia abajo en la figura).
  En coordenadas locales de cada viga se descompone en:
    transversal: wt = w·cos(15°) = 9.659 kN/m
    axial:       wa = w·sin(15°) = 2.588 kN/m

  Viga 1 (b→a, θ=+15°):
    CargaDistribuidaTransversal(+wt, +wt) → Vy_fef = +wt·L/2 ✓
    CargaDistribuidaAxial(−wa, −wa)       → Nx_fef = +wa·L/2 ✓  (Excel p=+10.048)

  Viga 2 (a→c, θ=−15°):
    CargaDistribuidaTransversal(+wt, +wt) → Vy_fef = +wt·L/2 ✓
    CargaDistribuidaAxial(+wa, +wa)       → Nx_fef = −wa·L/2 ✓  (Excel p=−10.048)

  Al transformar a global: Fx≈0, Fy=38.822857 kN ✓ (Excel col P)

Propiedades
-----------
  E = 200 GPa = 200 000 kN/m²
  Vigas:    A = 0.01599997 m²,  I = 0.001186256 m⁴
  Columnas: A = 0.0129032  m²,  I = 0.00061602  m⁴
"""

import numpy as np
from elemento import Elemento2D
from portico import Portico2D
from cargas import CargaDistribuidaTransversal, CargaDistribuidaAxial

# ── Geometría ─────────────────────────────────────────────────────────────────
ang = 15 * np.pi / 180
ya  = 5.2 + 7.5 * np.tan(ang)   # y del nodo a ≈ 7.2096 m

d = (0.0,  0.0)
e = (15.0, 0.0)
b = (0.0,  5.2)
c = (15.0, 5.2)
a = (7.5,  ya)

# ── Propiedades ───────────────────────────────────────────────────────────────
E   = 200e6          # kN/m²
A_v = 0.01599997     # m²  vigas
I_v = 0.001186256    # m⁴  vigas
A_c = 0.0129032      # m²  columnas
I_c = 0.00061602     # m⁴  columnas

# ── Descomposición de la carga vertical ───────────────────────────────────────
w  = 10.0                  # kN/m vertical hacia abajo
wt = w * np.cos(ang)       # componente transversal = 9.659258 kN/m
wa = w * np.sin(ang)       # componente axial       = 2.588190 kN/m

# ── Elementos ─────────────────────────────────────────────────────────────────
elem1 = Elemento2D([b, a], A_v, E, I_v, tipo=1, cargas=[
    CargaDistribuidaTransversal( wt,  wt),   # transversal
    CargaDistribuidaAxial(      -wa, -wa),   # axial viga 1 (θ=+15°)
])

elem2 = Elemento2D([a, c], A_v, E, I_v, tipo=1, cargas=[
    CargaDistribuidaTransversal( wt,  wt),   # transversal
    CargaDistribuidaAxial(      +wa, +wa),   # axial viga 2 (θ=−15°)
])

elem3 = Elemento2D([d, b], A_c, E, I_c, tipo=2)
elem4 = Elemento2D([e, c], A_c, E, I_c, tipo=2)

# ── Apoyos ────────────────────────────────────────────────────────────────────
apoyos = {
    d: (True, True, True),
    e: (True, True, True),
}

# ── Pórtico ───────────────────────────────────────────────────────────────────
portico = Portico2D([elem1, elem2, elem3, elem4], apoyos)

# ── Asentamiento en e: −0.04 m en Y ──────────────────────────────────────────
gdl_e = portico.gdl_nodos[(15.0, 0.0)]
Ur    = np.zeros(len(portico.gdl_restringidos))
pos   = np.where(portico.gdl_restringidos == gdl_e[1])[0]
Ur[pos[0]] = -0.04

# ── Fuerzas nodales ───────────────────────────────────────────────────────────
fuerzas_nodales = {
    a: ( 25.0, 0.0, 0.0),
    b: ( 50.0, 0.0, 0.0),
    c: (50.0, 0.0, 0.0),
}

# ── Resolver ──────────────────────────────────────────────────────────────────
Ul, Rn = portico.resolver(
    fuerzas_nodales=fuerzas_nodales,
    desplazamientos_restringidos=Ur,
)

# ── Nombres de GDL ────────────────────────────────────────────────────────────
etiq_map = {d: 'd', e: 'e', b: 'b', c: 'c', a: 'a'}
nombres  = {}
for nodo, gdl in portico.gdl_nodos.items():
    et = etiq_map.get(nodo, '?')
    for i, dr in enumerate(['X', 'Y', 'R']):
        nombres[gdl[i]] = f"{et}_{dr}"

# ── Resultados ────────────────────────────────────────────────────────────────
print("=" * 55)
print("DESPLAZAMIENTOS")
print("=" * 55)
print("  (esperados del Excel: a_X=0.0616  a_Y=-0.030062)")
for i, g in enumerate(portico.gdl_libres):
    print(f"  U[{g+1:2d}] {nombres.get(g,'?'):5s} = {Ul[i]:+.6f} m / rad")

print("\n" + "=" * 55)
print("REACCIONES")
print("=" * 55)
print("  (esperados: d_X=-37.71  d_Y=30.96  e_X=-87.29  e_Y=124.33)")
for i, g in enumerate(portico.gdl_restringidos):
    print(f"  R[{g+1:2d}] {nombres.get(g,'?'):5s} = {Rn[i]:+.4f} kN / kN·m")

print("\n" + "=" * 55)
print("FUERZAS INTERNAS (coordenadas locales)")
print("=" * 55)
print("  (esperado elem 2 a→c: pi=[48.099,-35.441,-112.465])")
print("  (esperado elem 3 d→b: pi=[30.963, 37.713,   0.000])")
fi = portico.calcular_fuerzas_internas(Ul)
nombres_elem = {0:'b→a (viga1)', 1:'a→c (viga2)', 2:'d→b (col1)', 3:'e→c (col2)'}
for idx, res in fi.items():
    p = res['p']
    print(f"\n  Elemento {idx+1} — {nombres_elem.get(idx,'?')}")
    print(f"    Nodo i:  Nx={p[0]:+.3f} kN   Vy={p[1]:+.3f} kN   Mz={p[2]:+.3f} kN·m")
    print(f"    Nodo j:  Nx={p[3]:+.3f} kN   Vy={p[4]:+.3f} kN   Mz={p[5]:+.3f} kN·m")