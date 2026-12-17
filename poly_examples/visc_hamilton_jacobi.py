import sympy as sp
from sympy import Derivative as D
from qupde.polynomialization import polynomialize, polynomialize_and_quadratize

t, x = sp.symbols("t x")
u = sp.Function("u")(t, x)
a = sp.symbols("a", constant=True)
p = sp.symbols("p", constant=True)

# Viscous Hamilton-Jacobi equation in 1D: u_t = u_xx + a |u_x|^p
# u_t = D(u, x, 2) + a * (D(u, x) ** 2) ** (p / 2)
u_t = D(u, x, 2) + a * (D(u, x)) ** (p)


# we run QuPDE for the viscous Hamilton-Jacobi equation
if __name__ == "__main__":
    new_pde, new_vars = polynomialize([(u, u_t)], is_rat=False, printing="pprint")

    new_quad_pde = polynomialize_and_quadratize(
        [(u, u_t)], diff_ord=3, printing="pprint"
    )
