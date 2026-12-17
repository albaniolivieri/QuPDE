import sympy as sp
from qupde.polynomialization import polynomialize, polynomialize_and_quadratize

t, x = sp.symbols("t x")
u = sp.Function("u")(t, x)
v = sp.Function("v")(t, x)
z = sp.Function("z")(t, x)
k_1, k_2, k_3, k_4, k_5, k_6 = sp.symbols("k_1 k_2 k_3 k_4 k_5 k_6", constant=True)
s_1, s_2, s_3 = sp.symbols("s_1 s_2 s_3", constant=True)
n_1, n_2 = sp.symbols("n_1 n_2", constant=True)
K_1, K_2 = sp.symbols("K_1 K_2", constant=True)
alpha = sp.symbols("alpha", constant=True)

# MAPK cascade with Hill-type feedback:
#   u_t = k_1 (s_1 - u) K_1^n_1 / (K_1^n_1 + z^n_1) - k_2 u
#   v_t = k_3 (s_2 - v) u (1 + alpha z^n_2 / (K_2^n_2 + z^n_2)) - k_4 v
#   z_t = k_5 (s_3 - z) v - k_6 z
u_t = k_1 * (s_1 - u) * (K_1**n_1 / (K_1**n_1 + z**n_1)) - k_2 * u
v_t = k_3 * (s_2 - v) * u * (1 + (alpha * z**n_2) / (K_2**n_2 + z**n_2)) - k_4 * v
z_t = k_5 * (s_3 - z) * v - k_6 * z

# we run QuPDE for the MAPK cascade
if __name__ == "__main__":
    new_pde, new_vars = polynomialize(
        [(u, u_t), (v, v_t), (z, z_t)], is_rat=False, printing="pprint"
    )

    new_quad_pde = polynomialize_and_quadratize(
        [(u, u_t), (v, v_t), (z, z_t)], diff_ord=0, nvars_bound=9, printing="pprint"
    )
