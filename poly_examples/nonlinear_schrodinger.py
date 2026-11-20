import sympy as sp
from sympy import Derivative as D
from qupde.polynomialization import polynomialize, polynomialize_and_quadratize

t, x = sp.symbols("t x")
v = sp.Function("v")(t, x)
w = sp.Function("w")(t, x)
alpha = sp.symbols("alpha", constant=True)
lam = sp.symbols("lambda", constant=True)

# Nonlinear Schrodinger equation in 1D: i u_t = -u_xx - lambda |u|^(alpha-1) u
# u is complex, so we write u = v + i w with v, w real and |u|^2 = v^2 + w^2:
#   v_t = -w_xx - lambda (v^2 + w^2)^((alpha-1)/2) w
#   w_t =  v_xx + lambda (v^2 + w^2)^((alpha-1)/2) v
abs_u_pow = (v**2 + w**2) ** ((alpha - 1) / 2)
v_t = -D(w, x, 2) - lam * abs_u_pow * w
w_t = D(v, x, 2) + lam * abs_u_pow * v

# we run QuPDE for the nonlinear Schrodinger equation
if __name__ == "__main__":
    new_pde, new_vars = polynomialize(
        [(v, v_t), (w, w_t)], is_rat=False, printing="pprint"
    )

    new_quad_pde = polynomialize_and_quadratize(
        [(v, v_t), (w, w_t)], diff_ord=4, printing="pprint"
    )
