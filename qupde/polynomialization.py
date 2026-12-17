from typing import Optional, Union
import sympy as sp
from .pde_sys import PDESys
from .quadratization import quadratize, print_quad
from .utils import get_sys_order, der_name
from itertools import product
from collections import defaultdict

non_pol_funcs = [sp.exp, sp.sin, sp.cos, sp.Pow, sp.log, sp.sinh, sp.cosh]


def polynomialize(
    func_eq: list[tuple[sp.Function, sp.Expr]],
    first_indep: sp.Symbol = sp.symbols("t"),
    second_indep: sp.Symbol = sp.symbols("x"),
    is_rat: bool = False,
    printing: Optional[str] = "",  #'pprint' or 'latex'
) -> tuple[list[tuple[sp.Function, sp.Expr]], list[tuple[sp.Expr, sp.Expr]]]:
    """Transforms a system of nonlinear and non-polynomial equations into a polynomial
    system by introducing auxiliary variables.

    Parameters
    ----------
    func_eq
        Tuples with the unknown functions and corresponding equations of the PDE
    first_indep : optional
        The first independent variable of the PDE
    second_indep : optional
        The second independent variable of the PDE
    is_rat : optional
        If True, negative integer powers are considered polynomial and are not
        replaced by auxiliary variables to obtain a rational system
    printing : optional
        If 'pprint', prints the polynomialization in a human-readable format
        If 'latex', prints the polynomialization in LaTeX format

    Returns
    -------
    tuple[list[tuple], list[tuple]]
        a tuple with the polynomialized system of equations and the list of
        substitutions (original expression, new auxiliary function) introduced
    """
    if printing and printing not in ["pprint", "latex"]:
        raise ValueError(f"Unknown printing style: {printing}")
    count = 0
    j = 0
    new_vars = []
    func_syms = [first_indep, second_indep]
    poly_func_eq = [
        (func, split_sym_powers(sp.nsimplify(rhs), func_syms)) for func, rhs in func_eq
    ]
    pow_subs = {}
    powers = defaultdict(list)
    removed_vars = set()

    while j < len(poly_func_eq):
        while True:
            # Stage 1: find the innermost non-polynomial subterm in the rhs of equation j
            new_eqs = []
            new_var = get_non_pol_var(
                poly_func_eq[j][1], is_rat=is_rat, func_syms=func_syms
            )
            if not new_var:
                break
            # Stage 2: handle auxiliary variables with nonpolynomial powers
            if (
                new_var.func == sp.Pow
                and new_var.args[1].is_number
                and (not new_var.args[1].is_integer or new_var.args[1] < 0 
                     or new_var.args[0] in powers)
            ):
                base = new_var.args[0]
                power_list = powers[base]
                new_pow = sp.Rational(new_var.args[1])
                is_new_var, ans_list = is_new_pow_var(
                    new_pow, [sp.Integer(1)] + power_list, noneg=not is_rat
                )
                # Stage 2.a: decide whether the auxiliary variable can be rewritten using
                # previously defined ones
                if is_new_var:
                    same_sign = [pw for pw in power_list if (pw > 0) == (new_pow > 0)]
                    g = rat_gcd([new_pow] + same_sign)
                    # all other exponents of base are multiples of new_pow: reuse
                    # the original expression
                    root = sp.Pow(base, g, evaluate=False) if g != new_pow else new_var
                    var_name = sp.Function(f"p_{count}")(first_indep, second_indep)
                    new_vars.append((root, var_name))
                    new_eqs.append(
                        (
                            var_name,
                            get_new_eq(root, poly_func_eq, first_indep).xreplace(
                                dict(new_vars)
                            ),
                        )
                    )
                    powers[base].append(g)
                    pow_subs[root] = var_name
                    # int(new_pow / g) is always an integer because new_pow is a multiple of g
                    pow_subs[new_var] = var_name ** int(new_pow / g)
                    count += 1
                else:
                    pow_vars = [base] + [
                        p
                        for prev_pow in power_list
                        for expr, p in new_vars
                        if expr.func == sp.Pow
                        and expr.args[1].is_number
                        and expr.args[0] == base
                        and sp.Rational(expr.args[1]) == prev_pow
                    ]
                    # base^new_pow = prod p_i^c_i
                    replacement = sp.Mul(
                        *[p**c for p, c in zip(pow_vars, ans_list.values())]
                    )
                    pow_subs[new_var] = replacement
                removed_vars |= minimize_pow_vars(
                    powers, new_vars, poly_func_eq, new_eqs, noneg=not is_rat
                )
                pow_subs = {e: p for e, p in pow_subs.items() if p not in removed_vars}
            # Stage 3: get the evolution equation for the rest of nonpolynomial functions
            else:
                var_name = sp.Function(f"p_{count}")(first_indep, second_indep)
                new_vars.append((new_var, var_name))
                new_eqs.append(
                    (
                        var_name,
                        get_new_eq(new_var, poly_func_eq, first_indep).subs(new_vars),
                    )
                )
                count += 1
            # Stage 4: Substitute the auxiliary variables in the system's equations
            other_subs = [(e, p) for e, p in new_vars if e not in pow_subs]
            poly_func_eq.extend(new_eqs)
            for i in range(len(poly_func_eq)):
                poly_func_eq[i] = (
                    poly_func_eq[i][0],
                    split_sym_powers(
                        poly_func_eq[i][1].xreplace(pow_subs).subs(other_subs),
                        func_syms,
                    ),
                )
        j += 1
    # Stage 5: assign numbers to the auxiliary variables and make sure polynomial terms cancel
    poly_func_eq = [(f, rhs) for f, rhs in poly_func_eq if f not in removed_vars]
    poly_func_eq = [(f, sp.expand_mul(rhs)) for f, rhs in poly_func_eq]
    poly_func_eq, new_vars = renumber_vars(
        poly_func_eq, new_vars, first_indep, second_indep
    )
    # Stage 6: handle printing option
    if printing:
        pde_order = get_sys_order([expr for _, expr in poly_func_eq])
        print_poly(
            poly_func_eq,
            new_vars,
            first_indep,
            second_indep,
            pde_order,
            p_style=printing,
        )
    return poly_func_eq, new_vars


def rat_gcd(exps: list[sp.Rational]) -> sp.Rational:
    """Computes the largest rational g such that every exponent in `exps` is a
    positive integer multiple of g. For exponents a_i/b_i in lowest terms,
    |g| = gcd(a_i) / lcm(b_i).

    Parameters
    ----------
    exps
        Rational exponents of the same base. They are assumed to have the same
        sign, and the first one gives the sign of the result

    Returns
    -------
    sp.Rational
        The gcd of the exponents with the sign of `exps[0]`, so that
        base^e = (base^g)^k with k a positive integer for every e in `exps`.
        Examples: [1/6, 1/9] -> 1/18, [-1/2, -1/3] -> -1/6
    """
    exps = [sp.Rational(e) for e in exps]
    nums = [abs(e.p) for e in exps]
    denoms = [e.q for e in exps]
    # gcd of the numerators
    num_gcd = nums[0]
    for n in nums[1:]:
        num_gcd = sp.igcd(num_gcd, n)
    # lcm of the denominators
    den_lcm = denoms[0]
    for d in denoms[1:]:
        den_lcm = sp.ilcm(den_lcm, d)
    g = sp.Rational(num_gcd, den_lcm)
    return g if exps[0] > 0 else -g


def split_sym_powers(expr: sp.Expr, func_syms: list[sp.Symbol]) -> sp.Expr:
    """Moves the integer part of a symbolic exponent out of the power, so that
    powers whose exponents differ by an integer share the same symbolic factor:
    base^(s + n + f) -> base^(s + f) * base^n, where s is the symbolic part of
    the exponent, n an integer and 0 <= f < 1.

    Parameters
    ----------
    expr
        The sympy expression to rewrite
    func_syms
        List of independent variable symbols. Only powers whose base depends on
        them are rewritten, so powers of constants are left unchanged

    Returns
    -------
    sp.Expr
        The expression with the symbolic powers rewritten.
        Examples: u^(m - 2) -> u^m * u^(-2), u^(m - 1/3) -> u^(m + 2/3) * u^(-1)
    """
    subs = {}
    for power in expr.atoms(sp.Pow):
        base, exp = power.args
        if not base.free_symbols & set(func_syms):
            continue
        # split the exponent into numeric and symbolic parts: m - 2 -> (-2, m)
        c, s = exp.as_coeff_Add()
        if s == 0 or not c.is_Rational:
            continue
        n = sp.floor(c)
        # skip cases where the integer offset is 0
        if n == 0:
            continue
        subs[power] = sp.Mul(sp.Pow(base, exp - n), sp.Pow(base, n))
    return expr.xreplace(subs)


def minimize_pow_vars(
    powers: dict[sp.Expr, list[sp.Rational]],
    new_vars: list[tuple[sp.Expr, sp.Function]],
    poly_func_eq: list[tuple[sp.Function, sp.Expr]],
    new_eqs: list[tuple[sp.Function, sp.Expr]],
    noneg: bool = False,
) -> set[sp.Function]:
    """Removes the auxiliary variables of fractional powers that can be written as
    a product of integer powers of the base and of the other auxiliary variables
    with the same base.

    The arguments `powers`, `new_vars`, `poly_func_eq` and `new_eqs` are modified
    in place: the removed exponents and variables are deleted, their equations in
    `poly_func_eq` are set to 0, and every occurrence of them is replaced by its
    rewriting.

    Parameters
    ----------
    powers
        Dictionary mapping each base to the list of exponents that have an
        auxiliary variable
    new_vars
        Accumulated list of auxiliary variables in the form (expression, symbol)
    poly_func_eq
        Current system of equations as (function, rhs) tuples
    new_eqs
        Equations introduced in the current iteration that are not yet in
        `poly_func_eq`
    noneg : optional
        If True, only combinations with nonnegative coefficients are accepted, so
        that no negative powers are introduced. Default is False

    Returns
    -------
    set
        The removed auxiliary variables p_i, now written in terms of the base and the
        remaining auxiliary variables of the same base
    """
    removed = set()
    for base in powers.keys():
        for prev_pow in list(powers[base]):
            others = [sp.Integer(1)] + [pw for pw in powers[base] if pw != prev_pow]
            is_new_var, coeffs = is_new_pow_var(prev_pow, others, noneg=noneg)
            if is_new_var:
                continue
            pow_to_var = {sp.Integer(1): base}
            pow_to_var.update(
                {
                    sp.Rational(expr.args[1]): p
                    for expr, p in new_vars
                    if expr.func == sp.Pow
                    and expr.args[1].is_number
                    and expr.args[0] == base
                }
            )
            repeat_var = pow_to_var[prev_pow]
            refac = sp.Mul(
                *[pow_to_var[pw] ** c for pw, c in zip(others, coeffs.values())]
            )
            powers[base].remove(prev_pow)
            new_vars[:] = [(expr, p) for expr, p in new_vars if p != repeat_var]
            removed.add(repeat_var)
            idx = [func for func, _ in poly_func_eq].index(repeat_var)
            poly_func_eq[idx] = (repeat_var, sp.Integer(0))
            for eqs in (poly_func_eq, new_eqs):
                eqs[:] = [(func, rhs.subs(repeat_var, refac)) for func, rhs in eqs]
    return removed


def get_non_pol_var(
    expr: sp.Expr,
    is_rat: bool,
    func_syms: list[sp.Symbol],
    new_var: Optional[sp.Expr] = None,
) -> Optional[sp.Expr]:
    """Recursively searches an expression tree for the innermost non-polynomial
    sub-expression (exp, sin, cos, or non-integer/negative power).

    Parameters
    ----------
    expr
        The sympy expression to search
    is_rat
        If True, negative integer powers are considered polynomial
    func_syms
        List of independent variable symbols
    new_var : optional
        The current candidate non-polynomial variable found during recursion

    Returns
    -------
    expr or None
        The non-polynomial sub-expression found, or None if the expression is
        already polynomial
    """
    args = expr.args
    if expr.func in non_pol_funcs:
        if expr.func == sp.Pow:
            exp = sp.nsimplify(args[1]) if args[1].is_Float else args[1]
            if exp.is_integer:
                if exp > 0 or (exp < 0 and is_rat):
                    return get_non_pol_var(args[0], is_rat, func_syms, new_var=new_var)
        for arg in args:
            if arg.func == sp.Add or arg.func == sp.Mul:
                if all(
                    isinstance(subarg, (sp.Symbol, sp.Integer)) for subarg in arg.args
                ):
                    return expr
            if bool(arg.free_symbols & set(func_syms)):
                return get_non_pol_var(arg, is_rat, func_syms, new_var=expr)
    else:
        if expr.func == sp.Symbol or expr.func == sp.Integer:
            return new_var
        else:
            for arg in args:
                new_var = get_non_pol_var(arg, is_rat, func_syms, new_var=new_var)
    return new_var


def rewrite_as_int(
    powers: list[sp.Rational], new_power: sp.Rational
) -> tuple[sp.Integer, list[sp.Integer]]:
    """Scales a list of rational exponents and a new exponent by the least common
    multiple of their denominators, so that all of them become integers.

    Parameters
    ----------
    powers
        Rational exponents that already have an auxiliary variable
    new_power
        The exponent of the new fractional power

    Returns
    -------
    tuple[sp.Integer, list[sp.Integer]]
        The scaled new exponent and the list of scaled previous exponents
    """
    new_rat = sp.Rational(new_power)
    # powers in list have to be rational
    d = sp.ilcm(*[power.q for power in powers], new_rat.q)
    num_target = new_rat * d
    list_ints = [power * d for power in powers]
    return num_target, list_ints


def int_linear_comb(
    target: sp.Integer, nums: list[sp.Integer], noneg: bool = False
) -> Optional[dict[sp.Integer, int]]:
    """Finds integer coefficients c_i such that sum(c_i * nums_i) = target.

    Parameters
    ----------
    target
        The integer to be written as a linear combination
    nums
        The integers of the linear combination
    noneg : optional
        If True, only nonnegative coefficients are accepted. Default is False

    Returns
    -------
    dict or None
        Dictionary mapping each number of `nums` to its coefficient, or None if
        no combination was found
    """
    g = nums[0]
    coeffs = {nums[0]: 1}

    # Iteratively find GCD and update coefficients
    for i in range(1, len(nums)):
        x, y, g = sp.gcdex(g, nums[i])
        coeffs = {k: int(v * x) for k, v in coeffs.items()}
        coeffs[nums[i]] = int(y)

    # Check if target is divisible by the overall GCD
    if target % g != 0:
        return None

    if noneg:
        if all(n > 0 for n in nums) and target < 0:
            return None
        max_bound = max(abs(target), *(abs(n) for n in nums))
        small = smallest_int_comb(target, nums, max_bound, noneg=True)
        if small is None:
            return None
        return dict(zip(nums, small))

    # Scale coefficients to match the target
    scale = int(target // g)
    coeffs = {k: v * scale for k, v in coeffs.items()}

    max_bound = sum(abs(c) for c in coeffs.values())
    small = smallest_int_comb(target, nums, max_bound)
    return dict(zip(nums, small))


def is_new_pow_var(
    new_pow_var: sp.Rational, prev_pow_vars: list[sp.Rational], noneg: bool = False
) -> tuple[bool, Optional[dict[sp.Integer, int]]]:
    """Checks if a power of a base needs a new auxiliary variable, or if it can be
    written as a product of integer powers of the auxiliary variables already
    introduced for the same base.

    Parameters
    ----------
    new_pow_var
        The exponent of the new power
    prev_pow_vars
        Exponents of the same base that can be used in the combination. The
        exponent 1 stands for the base itself
    noneg : optional
        If True, only combinations with nonnegative coefficients are accepted.
        Default is False

    Returns
    -------
    tuple[bool, dict or None]
        True and None if a new auxiliary variable is needed. Otherwise, False and
        the dictionary with the coefficients of the combination, in the same order
        as `prev_pow_vars`
    """
    if not prev_pow_vars:
        return True, None
    target, pows_int = rewrite_as_int(prev_pow_vars, new_pow_var)
    coeffs = int_linear_comb(target, pows_int, noneg=noneg)
    if coeffs is None:
        return True, coeffs
    return False, coeffs


def smallest_int_comb(
    target: sp.Integer, nums: list[sp.Integer], max_bound: int, noneg: bool = False
) -> Optional[tuple[int, ...]]:
    """Searches the integer coefficients c_i with sum(c_i * nums_i) = target and
    minimal sum(|c_i|). Ties are broken by preferring fewer negative coefficients.

    Parameters
    ----------
    target
        The integer to be written as a linear combination
    nums
        The integers of the linear combination
    max_bound
        Upper bound on |c_i|. If it is at least sum(|c_i|) of a known solution,
        the minimal solution is in the searched range
    noneg : optional
        If True, only nonnegative coefficients are searched. Default is False

    Returns
    -------
    tuple[int] or None
        The coefficients of the minimal combination, in the same order as `nums`,
        or None if no combination exists with |c_i| <= max_bound
    """
    best = None
    for bound in range(1, max_bound + 1):
        if best is not None and bound >= best[0][0]:
            break
        for coeffs in product(
            range(0 if noneg else -bound, bound + 1), repeat=len(nums)
        ):
            if sum(c * n for c, n in zip(coeffs, nums)) != target:
                continue
            key = (sum(abs(c) for c in coeffs), sum(c < 0 for c in coeffs))
            if best is None or key < best[0]:
                best = (key, coeffs)
    return best[1] if best is not None else None


def get_new_eq(
    new_var: sp.Expr,
    func_eq: list[tuple[sp.Function, sp.Expr]],
    first_indep: sp.Symbol,
) -> sp.Expr:
    """Derives the evolution equation for a newly introduced auxiliary variable

    Parameters
    ----------
    new_var
        The non-polynomial sub-expression being introduced as a new variable
    func_eq
        The current system of equations as tuples (function, rhs expression)
    first_indep
        The first independent variable (differentiation variable)

    Returns
    -------
    sp.Expr
        The derived equation for the new auxiliary variable
    """
    refac = [(sp.Derivative(func, first_indep), eq) for func, eq in func_eq]
    wt = sp.nsimplify(sp.Derivative(new_var, first_indep).doit().subs(refac).doit())
    return wt


def polynomialize_and_quadratize(
    func_eq: list[tuple[sp.Function, sp.Expr]],
    diff_ord: Optional[int] = None,
    first_indep: sp.Symbol = sp.symbols("t"),
    second_indep: sp.Symbol = sp.symbols("x"),
    nvars_bound: int = 10,
    printing: Optional[str] = "",  #'pprint' or 'latex'
    verbose: bool = False,
    first_only: bool = False,
) -> Union[
    PDESys,
    tuple[list[tuple[sp.Function, sp.Expr]], list[tuple[sp.Expr, sp.Function]]],
]:
    """Combines polynomialization and quadratization into a single step by first
    transforming the system into polynomial form and then finding a quadratization.

    Parameters
    ----------
    func_eq
        Tuples with the unknown functions and corresponding equations of the PDE
    diff_ord
        The differentiation order of the quadratization
    first_indep : optional
        The first independent variable of the PDE
    second_indep : optional
        The second independent variable of the PDE
    nvars_bound : optional
        The maximum number of variables in the quadratization
    printing : optional
        If 'pprint', prints the quadratization in a human-readable format.
        If 'latex', prints the quadratization in LaTeX format.
    verbose : optional
        If True, prints during the search each quadratization found that improves
        on the previous one, with its number of new variables. The variables are
        expressed in terms of the polynomialization variables p_i
    first_only : optional
        If True, stops the search at the first quadratization found (after removing
        redundant variables) and returns it. This is faster, but the result is not
        guaranteed to have the minimal number of new variables

    Returns
    -------
    PDESys
        The result of the quadratization applied to the polynomialized system
    """
    poly_sys, aux_poly = polynomialize(func_eq, first_indep, second_indep, is_rat=True)
    quadratic_sys = quadratize(
        poly_sys,
        diff_ord=diff_ord,
        first_indep=first_indep,
        nvars_bound=nvars_bound,
        verbose=verbose,
        first_only=first_only,
        prune=False
    )
    if quadratic_sys == []:
        return (poly_sys, aux_poly)
    pde_order = get_sys_order([expr for _, expr in func_eq])
    der_subs = []
    for fun, _ in func_eq:
        der_subs += [
            (
                sp.Derivative(fun, second_indep, i),
                sp.symbols(der_name(fun.name, second_indep.name, i)),
            )
            for i in range(pde_order, 0, -1)
        ] + [(fun, sp.symbols(fun.name))]
    nonpol_vars = [
        (sp.symbols(fun.name), expr.subs(der_subs)) for expr, fun in aux_poly
    ]
    quadratic_sys.set_new_vars(nonpol_vars=nonpol_vars)
    quadratic_sys.prune_quadratization()
    if printing:
        print_quad(quadratic_sys, p_style=printing)
    return quadratic_sys


def renumber_vars(
    poly_func_eq: list[tuple[sp.Function, sp.Expr]],
    new_vars: list[tuple[sp.Expr, sp.Function]],
    first_indep: sp.Symbol,
    second_indep: sp.Symbol,
) -> tuple[list[tuple[sp.Function, sp.Expr]], list[tuple[sp.Expr, sp.Function]]]:
    """Renames the auxiliary variables in the order of `new_vars`,
    removing the gaps left by the variables eliminated during the polynomialization.

    Parameters
    ----------
    poly_func_eq
        The polynomial system as (function, rhs) tuples
    new_vars
        List of auxiliary variables in the form (expression, symbol)
    first_indep
        The first independent variable of the PDE
    second_indep
        The second independent variable of the PDE

    Returns
    -------
    tuple[list[tuple], list[tuple]]
        The system and the list of auxiliary variables with the new names
    """
    rename = {
        p: sp.Function(f"p_{i}")(first_indep, second_indep)
        for i, (_, p) in enumerate(new_vars)
    }
    poly_func_eq = [
        (func.xreplace(rename), rhs.xreplace(rename)) for func, rhs in poly_func_eq
    ]
    new_vars = [(expr.xreplace(rename), rename[p]) for expr, p in new_vars]
    return poly_func_eq, new_vars


def print_poly(
    poly_func_eq: list[tuple[sp.Function, sp.Expr]],
    new_vars: list[tuple[sp.Function, sp.Expr]],
    first_indep: sp.Symbol,
    second_indep: sp.Symbol,
    pde_order: int,
    p_style: str,
) -> None:
    """Prints the polynomialization result, including the auxiliary variables
    and the polynomial PDE system.

    Parameters
    ----------
    poly_func_eq
        The polynomial system as (function, rhs) tuples
    new_vars
        List of auxiliary variables in the form (expression, symbol)
    first_indep
        The first independent variable of the PDE
    second_indep
        The second independent variable of the PDE
    pde_order
        The order of the original PDE, used to name the spatial derivatives
    p_style
        The printing style. 'pprint' for human-readable format,
        'latex' for LaTeX format

    Raises
    ------
    ValueError
        If `p_style` is not 'pprint' or 'latex'
    """
    if p_style not in ["pprint", "latex"]:
        raise ValueError(f"Unknown printing style: {p_style}")

    subs = []
    for fun, _ in poly_func_eq:
        subs += [
            (
                sp.Derivative(fun, second_indep, i),
                sp.symbols(der_name(fun.name, second_indep.name, i)),
            )
            for i in range(pde_order, 0, -1)
        ] + [(fun, sp.symbols(fun.name))]
    subs += [(new_var, sp.symbols(new_var.name)) for _, new_var in new_vars]
    poly_pde = [
        (sp.symbols(der_name(fun.name, first_indep.name)), rhs.subs(subs))
        for fun, rhs in poly_func_eq
    ]
    nonpol_vars = [(sp.symbols(fun.name), expr.subs(subs)) for expr, fun in new_vars]

    print("\nPolynomialization:")
    for name, var in nonpol_vars:
        if p_style == "latex":
            print(sp.latex(sp.Eq(name, var)))
        else:
            sp.pprint(sp.Eq(name, var))
    print("\nPolynomial PDE:")
    for fun, rhs in poly_pde:
        if p_style == "latex":
            print(sp.latex(sp.Eq(fun, rhs)))
        else:
            sp.pprint(sp.Eq(fun, rhs))
