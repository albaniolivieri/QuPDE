import sympy as sp
from qupde.polynomialization import polynomialize, polynomialize_and_quadratize

t, x = sp.symbols("t x")
u = sp.Function("u")(t, x)
a = sp.symbols("a", constant=True)
b = sp.symbols("b", constant=True)

# Perceptron with sigmoid activation: u_t = 1 / (1 + exp(-a u - b))
u_t = 1 / (1 + sp.exp(-a * u - b))

# we run QuPDE for the sigmoid perceptron
if __name__ == "__main__":
    new_pde, new_vars = polynomialize([(u, u_t)], is_rat=True, printing="pprint")

    new_quad_pde = polynomialize_and_quadratize(
        [(u, u_t)], diff_ord=0, printing="pprint"
    )
