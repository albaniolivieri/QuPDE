import sympy as sp
from sympy import Derivative as D
from qupde.polynomialization import polynomialize, polynomialize_and_quadratize

t, zetav = sp.symbols("t zeta")
u = sp.Function("u")(t, zetav)
v = sp.Function("v")(t, zetav)
A = sp.symbols("A", constant=True)
gammac = sp.symbols("gammac", constant=True)

# Isentropic gas dynamics in Lagrangian coordinates:
#   u_t = v_zeta,  v_t = -(A u^gamma)_zeta = -gamma A u^(gamma-1) u_zeta
u_t = D(v, zetav)
v_t = -gammac * A * u ** (gammac - 1) * D(u, zetav)

# we run QuPDE for the isentropic gas dynamics equations
if __name__ == "__main__":
    new_pde, new_vars = polynomialize(
        [(u, u_t), (v, v_t)], second_indep=zetav, is_rat=True, printing="pprint"
    )

    new_quad_pde = polynomialize_and_quadratize(
        [(u, u_t), (v, v_t)], second_indep=zetav, diff_ord=2, printing="pprint"
    )
