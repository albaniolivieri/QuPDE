import sympy as sp
from sympy import Derivative as D
from qupde.polynomialization import polynomialize#, polynomialize_and_quadratize

t, x = sp.symbols("t x")
v = sp.Function("v")(t, x)
y = sp.Function("y")(t, x)
alpha = sp.symbols("alpha", constant=True)
lam = sp.symbols("lambda", constant=True)

# Nonlinear Schrodinger equation in 1D: i u_t = -u_xx - lambda |u|^(alpha-1) u
# u is complex, so we write u = v + i y with v, y real and |u|^2 = v^2 + y^2:
#   v_t = -y_xx - lambda (v^2 + y^2)^((alpha-1)/2) y
#   y_t =  v_xx + lambda (v^2 + y^2)^((alpha-1)/2) v
abs_u_pow = (v**2 + y**2) ** ((alpha - 1) / 2)
v_t = -D(y, x, 2) - lam * abs_u_pow * y
y_t = D(v, x, 2) + lam * abs_u_pow * v

# we run QuPDE for the nonlinear Schrodinger equation
if __name__ == "__main__":
    new_pde, new_vars = polynomialize(
        [(v, v_t), (y, y_t)], is_rat=True, printing="pprint"
    )

    # new_quad_pde = polynomialize_and_quadratize(
    #     [(v, v_t), (y, y_t)], diff_ord=4, printing="pprint", nvars_bound=9, verbose=True
    # )
