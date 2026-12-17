import sympy as sp
from sympy import Derivative as D
from qupde.polynomialization import polynomialize, polynomialize_and_quadratize

t, x = sp.symbols("t x")
u = sp.Function("u")(t, x)
v = sp.Function("v")(t, x)

# Sine-Gordon equation in 1D: u_tt = u_xx - sin(u)
# written as a first-order system in time: u_t = v, v_t = u_xx - sin(u)
u_t = v
v_t = D(u, x, 2) - sp.sin(u)

# we run QuPDE for the sine-Gordon equation
if __name__ == "__main__":
    new_pde, new_vars = polynomialize(
        [(u, u_t), (v, v_t)], is_rat=False, printing="pprint"
    )

    new_quad_pde = polynomialize_and_quadratize([(u, u_t), (v, v_t)], printing="pprint")
