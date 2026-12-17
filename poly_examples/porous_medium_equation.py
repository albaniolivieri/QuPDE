import sympy as sp
from sympy import Derivative as D
from qupde.polynomialization import polynomialize, polynomialize_and_quadratize

t, x = sp.symbols("t x")
u = sp.Function("u")(t, x)
m = sp.symbols("m", constant=True)

# Porous medium equation in 1D: u_t = (u^m)_xx, m > 1
# expanded as u_t = m (m - 1) u^(m-2) u_x^2 + m u^(m-1) u_xx
u_t = m * (m - 1) * u ** (m - 2) * D(u, x) ** 2 + m * u ** (m - 1) * D(u, x, 2)

# we run QuPDE for the porous medium equation
if __name__ == "__main__":
    new_pde, new_vars = polynomialize([(u, u_t)], is_rat=False, printing="pprint")

    new_quad_pde = polynomialize_and_quadratize(
        [(u, u_t)], diff_ord=3, printing="pprint"
    )
