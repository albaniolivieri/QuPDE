from __future__ import annotations

from typing import Optional, Callable, Sequence, Union, TYPE_CHECKING
import re
from functools import reduce
import sympy as sp
from sympy import Derivative as D
from sympy.polys.rings import PolyElement

if TYPE_CHECKING:
    from .fraction_decomp import FractionDecomp
    from .pde_sys import PDESys


def get_sys_order(set_derivs: list[sp.Symbol]) -> int:
    """Gets the maximum order of derivatives in a list of derivatives

    Parameters
    ----------
    set_derivs
        List with the derivatives as expressions

    Returns
    -------
    int
        the maximum order of derivatives
    """
    max_order = 0
    for deriv in set_derivs:
        max_order = reduce(max, [der.args[1][1] for der in deriv.atoms(D)], max_order)
    return max_order


def reduction(
    pol1: tuple[sp.Expr, PolyElement], pol2: tuple[sp.Expr, PolyElement]
) -> tuple[sp.Expr, PolyElement, PolyElement]:
    """Reduces the polynomial pol1 by the polynomial pol2

    Parameters
    ----------
    pol1
        the polynomial to be reduced as a tuple with the symbol, the polynomial and the leading monomial
    pol2
        the polynomial to reduce by as a tuple with the symbol, the polynomial and the leading monomial

    Returns
    -------
    tuple[sp.Expr, PolyElement, PolyElement]
        the reduced polynomial as a tuple with the symbol, the polynomial and the leading monomial
    """
    if pol2[1] != 0:
        coef = pol1[1].coeff(pol2[2])
        if coef != 0:
            new_pol = pol1[1] - coef * pol2[1]
            return (
                pol1[0] - coef.as_expr() * pol2[0],
                new_pol,
                new_pol.leading_monom(),
            )
    return pol1


def diff_dict(
    pol: PolyElement,
    dic: dict,
    frac_decomp: Optional[FractionDecomp] = None,
    order: Optional[int] = 1,
) -> PolyElement:
    """differentiates a polynomial by a dictionary of variables

    Parameters
    ----------
    pol
        polynomial to be differentiated
    dic
        dictionary with the variables to differentiate by
    frac_decomp : optional
        the fraction decomposition of the PDE if it has one (default is None)
    order : optional
        the order of differentiation (default is 1)

    Returns
    -------
    PolyElement
        the differentiated polynomial
    """
    deriv = pol
    for _ in range(1, order + 1):
        deriv = sum(deriv.diff(k) * v for (k, v) in dic.items())
    if frac_decomp:
        return pol.ring(frac_decomp.try_reduce(deriv))
    return deriv


def get_decompositions(monomial: tuple) -> set[tuple]:
    """Returns the decompositions of a monomial to turn it into linear or quadratic

    Parameters
    ----------
    monomial
        Monomial to decompose

    Returns
    -------
    set[tuple]
        the decompositions of the monomial
    """
    if len(monomial) == 0:
        return {(tuple(), tuple())}
    result = set()
    prev_result = get_decompositions(tuple(monomial[:-1]))
    for r in prev_result:
        for i in range(monomial[-1] + 1):
            a, b = tuple(list(r[0]) + [i]), tuple(list(r[1]) + [monomial[-1] - i])
            result.add((min(a, b), max(a, b)))
    return result


def sort_vars(var_list: list[PolyElement], fun: Callable) -> list[PolyElement]:
    """Sorts the list of variables according to the function fun

    Parameters
    ----------
    var_list
        List of variables to sort
    fun
        Function to sort the variables

    Returns
    -------
    list[PolyElement]
        the sorted list of variables
    """
    sorted_list = sorted(var_list, key=fun)
    return sorted_list


def remove_vars(
    list_vars: list[PolyElement], accum_vars: list[PolyElement]
) -> list[PolyElement]:
    """Removes variables if they are already proposed in the quadratization or if they are of degree less than two

    Parameters
    ----------
    list_vars
        Set of variables to check
    accum_vars
        List with all variables proposed up to this point

    Returns
    -------
    list[tuple]
        the filtered list of variables
    """
    for i in range(len(list_vars)):
        tup_list = list(list_vars[i])
        new_tup = list(tup_list)
        if tup_list[0] in accum_vars or sum(tup_list[0].degrees()) <= 1:
            new_tup.remove(tup_list[0])
        if (
            tup_list[1] in accum_vars
            or sum(tup_list[1].degrees()) <= 1
            or tup_list[0] == tup_list[1]
        ):
            new_tup.remove(tup_list[1])
        list_vars[i] = tuple(new_tup)
    return list_vars


def der_name(fun_name: str, var_name: str, order: Optional[int] = None) -> str:
    """Builds the name of the symbol for the derivative of a function

    Parameters
    ----------
    fun_name
        Name of the differentiated function
    var_name
        Name of the variable of differentiation
    order : optional
        Order of the derivative, omitted from the name if None

    Returns
    -------
    str
        the name of the derivative symbol
    """
    sep = "" if "_" in fun_name else "_"
    return f"{fun_name}{sep}{var_name}{'' if order is None else order}"


def get_pol_diff_order(pol: PolyElement) -> int:
    """Gets the derivative order of a polynomial

    Parameters
    ----------
    pol
        polynomial to check

    Returns
    -------
    int
        the derivative order of the polynomial (highest derivative order)
    """
    pattern = r"\w+_[0-9]*[A-Za-z]+[0-9]+$"

    derivs = [x for x in pol.ring.gens if pol.diff(x) != 0]
    order = 0
    for var in derivs:
        var_str = str(var)
        if bool(re.match(pattern, var_str)):
            var_ord = ""
            for char in reversed(var_str):
                if char.isalpha():
                    break
                else:
                    var_ord = char + var_ord
            order = max(order, int(var_ord))
    return order


def print_aux_vars(
    new_vars: Sequence[Union[sp.Expr, PolyElement]],
    p_style: str,
    nonpoly_vars: Sequence[tuple[sp.Symbol, sp.Expr]] = (),
    frac_vars: Sequence[tuple[sp.Symbol, Union[sp.Expr, PolyElement]]] = (),
) -> None:
    """Prints the definitions of the auxiliary variables of a quadratization,
    in the order: polynomialization variables, quadratization variables
    (named w_0, w_1, ...) and fraction variables (as q_i = 1/denominator).

    Parameters
    ----------
    new_vars
        List of quadratization variables as sympy expressions or polynomials
    p_style
        The printing style. 'latex' for LaTeX format, any other value
        for human-readable format (pprint)
    nonpoly_vars : optional
        List of tuples (symbol, expression) with the polynomialization variables
    frac_vars : optional
        List of tuples (symbol, denominator) with the fraction variables

    Returns
    -------
    None
    """
    for name, var in nonpoly_vars:
        eq = sp.Eq(name, var.as_expr())
        print(sp.latex(eq)) if p_style == "latex" else sp.pprint(eq)
    for i, var in enumerate(new_vars):
        eq = sp.Eq(sp.Symbol(f"w_{i}"), var.as_expr())
        print(sp.latex(eq)) if p_style == "latex" else sp.pprint(eq)
    for name, var in frac_vars:
        eq = sp.Eq(name, 1 / var.as_expr())
        print(sp.latex(eq)) if p_style == "latex" else sp.pprint(eq)


def print_partial_quad(
    quad_vars: list[PolyElement], poly_syst: PDESys, p_style: str = "pprint"
) -> None:
    """Prints a quadratization found during the search, with its number of
    new variables. The constants are substituted back into the variables
    before printing.

    Parameters
    ----------
    quad_vars
        List of quadratization variables as polynomials in the ring of `poly_syst`
    poly_syst
        The PDESys being quadratized, used for its constants and fraction variables
    p_style : optional
        The printing style. 'latex' for LaTeX format, any other value
        for human-readable format (pprint)

    Returns
    -------
    None
    """
    consts = poly_syst.pol_consts
    new_vars = [v.as_expr().subs(consts) for v in quad_vars]
    frac_vars = [
        (n, d.as_expr().subs(consts)) for n, d in poly_syst.get_aux_vars()["frac_vars"]
    ]
    print(f"\nQuadratization found ({len(quad_vars)} new variables):")
    print_aux_vars(new_vars, p_style, frac_vars=frac_vars)


def prune_unused_vars(
    poly_sys: list[sp.Eq],
) -> tuple[list[sp.Eq], set[str]]:
    """Removes the auxiliary variables whose values are not needed to compute
    the original unknowns, together with their equations.

    Parameters
    ----------
    quad_sys
        List of sp.Eq with left-hand sides named der_name(var, t)
    orig_vars
        Names of the variables that are always kept (the original unknowns)
    aux_names
        Names of the auxiliary variables (w_i, q_i, p_i) that may be removed
    first_indep, second_indep
        The independent variables

    Returns
    -------
    tuple[list[sp.Eq], set[str]]
        the equations of the variables that are used, and the names of those variables
    """
    quad_sys = poly_sys.get_quad_sys()
    aux = poly_sys.get_aux_vars()
    t, x = poly_sys.first_indep.name, poly_sys.sec_indep.name
    max_order = poly_sys.get_pde_order() + poly_sys.get_diff_quad_order()
    
    aux_names = (
        [f"w_{i}" for i in range(len(aux["new_vars"]))]
        + [q.name for q, _ in aux["frac_vars"]]
        + [p.name for p, _ in aux["nonpoly_vars"]]
    )
    
    aux_of_lhs = {der_name(b, t): b for b in aux_names}
    eq_of = {aux_of_lhs[eq.lhs.name]: eq for eq in quad_sys if eq.lhs.name in aux_of_lhs}
    aux_names_ders = {
        b: {b} | {der_name(b, x, i) for i in range(1, max_order + 1)} for b in aux_names
    }
    used = set()
    stack = [eq for eq in quad_sys if eq.lhs.name not in aux_of_lhs]

    while stack:
        rhs_names = {sym.name for sym in stack.pop().rhs.free_symbols}
        for fun, syms in aux_names_ders.items():
          if fun not in used and syms & rhs_names:
              used.add(fun)
              stack.append(eq_of[fun])
    
    kept = [
        eq
        for eq in quad_sys
        if eq.lhs.name not in aux_of_lhs or aux_of_lhs[eq.lhs.name] in used
    ]
    return kept, used
    
    