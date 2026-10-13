import sympy as sp
from sympy import Derivative as D
from qupde.polynomialization import polynomialize_and_quadratize, polynomialize

t, x = sp.symbols("t x")
u = sp.Function("u")(t, x)
v = sp.Function("v")(t, x)


u_t = v
v_t = D(u, x, 2) - sp.sin(u)

new_quad_pde = polynomialize_and_quadratize([(u, u_t), (v, v_t)], printing="latex")
