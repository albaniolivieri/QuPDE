import pytest
from sympy import (
    symbols,
    simplify,
    powsimp,
    expand,
    nsimplify,
    Function,
    Rational,
    exp,
    sin,
    log,
    sinh,
    cosh,
)
from sympy import Derivative as D

from qupde.polynomialization import polynomialize, rat_gcd


class PDECase:
    def __init__(self, func_eq, is_polynomial=False) -> None:
        self.func_eq = func_eq
        self.is_polynomial = is_polynomial


class PolynomializationHelpers:
    def rewrite_new_vars(self, aux_vars):
        refac = []
        new_vars = []
        for aux_var in aux_vars:
            refac.append((aux_var[1], aux_var[0]))
            aux_var_re = aux_var[0].subs(refac)
            new_vars.append((aux_var[1], aux_var_re))
        return new_vars

    def differentiate_t(self, funcs_eqs, aux_vars):
        """
        Differentiate the new variables with respect to t.
        """
        deriv_t = []
        refac = [(D(eq[0], symbols("t")), eq[1]) for eq in funcs_eqs]
        for i in range(len(aux_vars)):
            pt = D(aux_vars[i][1], symbols("t")).doit().subs(refac)
            deriv_t.append((symbols(f"{aux_vars[i][1]}_t"), pt.doit()))
        return deriv_t

    def rewrite_expr(self, test_case, new_vars, frac_vars):
        """
        Rewrite the expressions with the new variables definitions.
        """
        refac = []
        for fun, _ in test_case.func_eq:
            refac += [(symbols(fun.name), fun)]

        quad_prop = [expr.subs(refac) for expr in new_vars]
        frac_vars = [(q, 1 / expr.subs(refac)) for q, expr in frac_vars]
        new_vars = [expr.subs(frac_vars) for expr in quad_prop]
        return new_vars, frac_vars, refac

    def convert_to_rational(self, expr):
        """
        Convert an expression coefficients to rational numbers.
        """
        result = nsimplify(expr, rational=True, tolerance=0.0001)
        return result


@pytest.fixture(scope="module")
def test_data():
    t, x = symbols("t x")
    u = Function("u")(t, x)
    v = Function("v")(t, x)
    z = Function("z")(t, x)
    omega = symbols("omega", constant=True)
    alpha = symbols("alpha", constant=True)

    helpers = PolynomializationHelpers()

    test_cases_pol = [
        # u_t = (1 - u) / (1 + v^\omega) - u
        # v_t = (1 - v) * u - v
        PDECase(
            [
                (u, (1 - u) / (1 + v**omega) - u),
                (v, (1 - v) * u - v),
            ]
        ),
        # u_t = k_1 * (s_1 - u) * (K_1**n_1 / (K_1**n_1 + z**n_1)) - k_2 * u
        # v_t = k_3 * (s_2 - v) * u * (1 + (alpha * z**n_2) / (K_2**n_2 + z**n_2)) - k_4 * v
        # z_t = k_5 * (s_3 - z) * v - k_6 * z
        PDECase(
            [
                (u, (1 - u) * omega / (1 + z**omega) - u),
                (v, (1 - v) * u * (1 + 2 * z**alpha) / (1 + z**alpha) - v),
                (z, (1 - z) * v - alpha * z),
            ]
        ),
        # u_t = u_xx - sin(u)
        PDECase([(u, D(u, x, 2) - sin(u))]),
        # u_t = exp(u) * sin(u) * u_xx
        PDECase([(u, exp(u) * sin(u) * D(u, x))]),
        # u_t = exp(u)
        PDECase([(u, exp(sin(u)))]),
        # u_t = sin(u)^3
        PDECase([(u, sin(u) ** 3)]),
        # u_t = exp(\omega) * u
        PDECase([(u, exp(omega) * u)], is_polynomial=True),
        # u_t = exp(2 * u)
        PDECase([(u, exp(2**u))]),
        # u_t = -omega * u^0.2 * v^1.3
        # v_t = 2 * (-omega) * u^0.2 * v^1.3
        PDECase(
            [
                (u, -omega * u**0.2 * v**1.3),
                (v, 2 * (-omega) * u**0.2 * v**1.3),
            ]
        ),
        # u_t = u_x^1.3 * u^1.5
        PDECase([(u, D(u, x) ** 1.3 * u**1.5)]),
        # u_t = exp(u_x)
        PDECase([(u, exp(D(u, x)))]),
        # u_t = u_xx + log(u)
        PDECase([(u, D(u, x, 2) + log(u))]),
        # u_t = log(1 + u^2)
        PDECase([(u, log(1 + u**2))]),
        # u_t = sinh(u)
        PDECase([(u, sinh(u))]),
        # u_t = u_xx - cosh(u)
        PDECase([(u, D(u, x, 2) - cosh(u))]),
        # u_t = sinh(u) * cosh(u) * u_x
        PDECase([(u, sinh(u) * cosh(u) * D(u, x))]),
        # u_t = cosh(sinh(u))
        PDECase([(u, cosh(sinh(u)))]),
        # u_t = log(v)
        # v_t = sinh(u) - v
        PDECase(
            [
                (u, log(v)),
                (v, sinh(u) - v),
            ]
        ),
        # u_t = omega * sinh(omega * u)
        PDECase([(u, omega * sinh(omega * u))]),
        # u_t = cosh(u_x)
        PDECase([(u, cosh(D(u, x)))]),
        # u_t = log(omega) * u
        PDECase([(u, log(omega) * u)], is_polynomial=True),
        PDECase([(u, u ** (-0.57))]),
        # u_t = u^(1/2) + u^(3/2)
        PDECase([(u, u ** (1 / 2) + u ** (3 / 2))]),
        # u_t = u^(2/3) u_xx: u^(2/3)
        PDECase([(u, u ** (2 / 3) * D(u, x, 2))]),
        # u_t = u^(1/2) + v^(1/3)
        # v_t = (u v)^(1/9) - (u v)^(1/6)
        PDECase(
            [
                (u, u ** Rational(1, 2) + v ** Rational(1, 3)),
                (v, (u * v) ** Rational(1, 9) - (u * v) ** Rational(1, 6)),
            ]
        ),
        # u_t = u^(1/2) + u^(1/3)
        PDECase([(u, u ** Rational(1, 2) + u ** Rational(1, 3))]),
        # u_t = u^(-1/2) + u^(-1/3)
        PDECase([(u, u ** Rational(-1, 2) + u ** Rational(-1, 3))]),
        # porous medium: u_t = omega (omega - 1) u^(omega-2) u_x^2 + omega u^(omega-1) u_xx
        PDECase(
            [
                (
                    u,
                    omega * (omega - 1) * u ** (omega - 2) * D(u, x) ** 2
                    + omega * u ** (omega - 1) * D(u, x, 2),
                )
            ]
        ),
        # u_t = u^(alpha + 1/2) + u^(alpha - 1/3)
        PDECase([(u, u ** (alpha + Rational(1, 2)) + u ** (alpha - Rational(1, 3)))]),
        # u_t = u^alpha + u^(1/2) + u^(1/3)
        PDECase([(u, u**alpha + u ** Rational(1, 2) + u ** Rational(1, 3))]),
    ]

    test_cases_rat = [
        # u_t = 1 / u^2
        PDECase([(u, 1 / u**2)], is_polynomial=True),
        # u_t = 1 / exp(omega * u - 1)
        PDECase([(u, 1 / (1 + exp(omega * u - 1)))]),
        # u_t = (1 - u) * omega / (1 + z^omega) - u
        # v_t = (1 - v) * u * (1 + 2 * z^alpha) / (1 + z^alpha) - v
        # z_t = (1 - z) * v - alpha * z^alpha
        PDECase(
            [
                (u, (1 - u) * omega / (1 + z**omega) - u),
                (v, (1 - v) * u * (1 + 2 * z**alpha) / (1 + z**alpha) - v),
                (z, (1 - z) * v - alpha * z**alpha),
            ]
        ),
        # u_t = log(u)
        PDECase([(u, log(u))]),
        # u_t = 1 / (1 + cosh(u))
        PDECase([(u, 1 / (1 + cosh(u)))]),
        # u_t = sinh(u) / u
        PDECase([(u, sinh(u) / u)]),
        # u_t = u^(1/2) + v^(1/3)
        # v_t = (u v)^(1/9) - (u v)^(1/6)
        PDECase(
            [
                (u, u ** Rational(1, 2) + v ** Rational(1, 3)),
                (v, (u * v) ** Rational(1, 9) - (u * v) ** Rational(1, 6)),
            ]
        ),
        # u_t = u^(1/2) + u^(1/3)
        PDECase([(u, u ** Rational(1, 2) + u ** Rational(1, 3))]),
        # u_t = u^(-1/2) + u^(-1/3)
        PDECase([(u, u ** Rational(-1, 2) + u ** Rational(-1, 3))]),
        # porous medium: u_t = omega (omega - 1) u^(omega-2) u_x^2 + omega u^(omega-1) u_xx
        PDECase(
            [
                (
                    u,
                    omega * (omega - 1) * u ** (omega - 2) * D(u, x) ** 2
                    + omega * u ** (omega - 1) * D(u, x, 2),
                )
            ]
        ),
        # u_t = u^(alpha + 1/2) + u^(alpha - 1/3)
        PDECase([(u, u ** (alpha + Rational(1, 2)) + u ** (alpha - Rational(1, 3)))]),
        # u_t = u^alpha + u^(1/2) + u^(1/3)
        PDECase([(u, u**alpha + u ** Rational(1, 2) + u ** Rational(1, 3))]),
    ]

    return {
        "t": t,
        "x": x,
        "helpers": helpers,
        "poly": test_cases_pol,
        "rat": test_cases_rat,
    }


def polynomialization_test(test_cases, data, is_rat):
    """
    Main method to test the polynomialization algorithm.
    """
    helpers = data["helpers"]
    for test in test_cases:
        print("\nTest case: ")
        [print(f"Derivative({eq[0]}, t)", "=", eq[1]) for eq in test.func_eq]
        poly_syst, aux_vars = polynomialize(test.func_eq, is_rat=is_rat)
        if test.is_polynomial:
            assert len(aux_vars) == 0, (
                f"Expected no new variables for polynomial system, got {aux_vars}"
            )
            continue
        assert len(aux_vars) != 0, f"Polynomialization not found for {test.func_eq}"
        print(f"Polynomialization: {aux_vars}")

        poly_vars = helpers.rewrite_new_vars(aux_vars)
        exprs_orig = test.func_eq
        exprs_orig += helpers.differentiate_t(test.func_eq, poly_vars)

        results = [(eq[0], eq[1].subs(poly_vars)) for eq in poly_syst]

        for i in range(len(exprs_orig)):
            result = results[i][1]
            diff = helpers.convert_to_rational(
                exprs_orig[i][1]
            ) - helpers.convert_to_rational(result)
            assert expand(powsimp(expand(diff))) == 0 or simplify(diff) == 0, (
                f"Test failed: expressions are not equal for {exprs_orig[i]} \n"
                + f"Equation: {results[i][1]} \n"
                + f"Original expression: {expand(helpers.convert_to_rational(exprs_orig[i][1]))} \n"
                + f"Algorithm expression: {helpers.convert_to_rational(result)} \n"
                + f"Substraction: {simplify(helpers.convert_to_rational(exprs_orig[i][1]) - helpers.convert_to_rational(result))}"
            )


def test_to_polynomial(test_data):
    """
    Test the transformation to polynomials.
    """
    polynomialization_test(test_data["poly"], test_data, is_rat=False)


def test_to_rational(test_data):
    """
    Test the transformation to rational functions.
    """
    polynomialization_test(test_data["rat"], test_data, is_rat=True)


def test_rat_gcd():
    """
    Test the gcd of rational exponents used to merge fractional powers.
    """
    assert rat_gcd([Rational(1, 6), Rational(1, 9)]) == Rational(1, 18)
    assert rat_gcd([Rational(2, 3), Rational(1, 2)]) == Rational(1, 6)
    assert rat_gcd([Rational(-1, 2), Rational(-1, 3)]) == Rational(-1, 6)
    assert rat_gcd([Rational(1, 3)]) == Rational(1, 3)
