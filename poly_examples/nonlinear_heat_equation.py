import sympy as sp
from sympy import Derivative as D
from qupde.polynomialization import polynomialize, polynomialize_and_quadratize

t, x = sp.symbols("t x")
u = sp.Function("u")(t, x)

# Nonlinear heat equation in 1D: u_t = u_xx + u^p, p > 1
# One of the most widely studied models, with a rich mathematical structure for
# studying "blow-up" functions.
# Reference: Bandle, C., & Brunner, H. (1998). Blowup in diffusion equations: A survey.
#   Journal of Computational and Applied Mathematics, 97(1-2), 3-22.
#   https://doi.org/10.1016/S0377-0427(98)00100-9
p = 1 + 2 / 3
u_t = D(u, x, 2) + u**p

# we run QuPDE for the nonlinear heat equation
if __name__ == "__main__":
    new_pde, new_vars = polynomialize([(u, u_t)], is_rat=False, printing="pprint")

    new_quad_pde = polynomialize_and_quadratize(
        [(u, u_t)], diff_ord=3, printing="pprint"
    )
