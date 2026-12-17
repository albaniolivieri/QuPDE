from typing import Optional, Union
import sympy as sp
from sympy.polys.rings import PolyElement
from .pde_sys import PDESys
from .search_quad import bnb, nearest_neighbor
from .mon_heuristics import by_fun, by_degree_order, by_order_degree
from .utils import get_sys_order, print_aux_vars


def quadratize(
    func_eq: list[tuple[sp.Function, sp.Expr]],
    diff_ord: Optional[int] = None,
    sort_fun: Optional[str] = "by_fun",
    nvars_bound: Optional[int] = 10,
    first_indep: Optional[Union[sp.Symbol, str]] = sp.symbols("t"),
    search_alg: Optional[str] = "bnb",  # 'bnb' or 'inn'
    printing: Optional[str] = "",  #'pprint' or 'latex'
    show_nodes: bool = False,
    verbose: bool = False,
    first_only: bool = False,
    prune: bool = True,
) -> tuple[list[PolyElement], list[PolyElement], int]:
    """Finds a quadratization for a given PDE

    Parameters
    ----------
    func_eq
        Tuples with the unknown functions and corresponding equations of the PDE
    diff_ord : optional
        The differentiation order of the quadratization
    sort_fun : optional
        The function to sort the proposed new variables
    nvars_bound : optional
        The maximum number of variables in the quadratization
    first_indep : optional
        The first independent variable of the PDE
    search_alg : optional
        The search algorithm to use. 'bnb' for branch and bound, 'nn' for incremental nearest neighbor
    printing : optional
        If 'pprint', prints the quadratization in a human-readable format.
        If 'latex', prints the quadratization in LaTeX format.
    show_nodes : optional
        If True, returns the number of nodes traversed by the algorithm
    verbose : optional
        If True, prints during the search each quadratization found that improves
        on the previous one, with its number of new variables. The last one printed
        is the best quadratization found so far
    first_only : optional
        If True, stops the search at the first quadratization found (after removing
        redundant variables) and returns it. This is faster, but the result is not
        guaranteed to have the minimal number of new variables
    prune : optional

    Returns
    -------
    tuple[list[PolyElement], tuple[sp.Symbol, PolyElement], int]
        a tuple with the best quadratization found, the variables introduced
        from rational expressions and the total number of traversed nodes
    """
    if not func_eq:
        raise ValueError("The differential equations list is empty")
    if not isinstance(func_eq[0], tuple):
        raise ValueError(
            "The differential equations list must be a list of tuples of the type (Function, Expression)"
        )
    for func, _ in func_eq:
        if not isinstance(func, sp.Function):
            raise ValueError("The unknown function has to be a Sympy function")
        if len(func.free_symbols) != 2:
            raise ValueError(
                "The unknown function has to depend on a temporal and one spatial variable"
            )

    unkn_fun = [symbol for symbol, _ in func_eq]
    x_var = [
        symbol for symbol in unkn_fun[0].free_symbols if symbol != first_indep
    ].pop()

    if diff_ord is None:
        diff_ord = 3 * get_sys_order([expr for _, expr in func_eq])
    elif not isinstance(diff_ord, int) or diff_ord < 0:
        raise ValueError("The differentiation order must be a non-negative integer")

    if isinstance(first_indep, str):
        first_indep = sp.symbols(first_indep)

    poly_syst = PDESys(func_eq, diff_ord, (first_indep, x_var))
    quad = []
    nodes = 0

    dic_sort_fun = {
        "by_fun": by_fun,
        "by_degree_order": by_degree_order,
        "by_order_degree": by_order_degree,
    }

    try:
        sort_fun = dic_sort_fun[sort_fun]
    except KeyError:
        raise ValueError(f"Unknown sorting function: {sort_fun}")

    if not isinstance(nvars_bound, int) or nvars_bound <= 0:
        raise ValueError(
            "The bound on the number of variables must be a positive integer"
        )

    if search_alg == "inn":
        quad, nodes = nearest_neighbor(
            poly_syst,
            sort_fun,
            new_vars=[],
            verbose=verbose,
            first_only=first_only,
        )
    elif search_alg == "bnb":
        quad, _, nodes = bnb([], nvars_bound, poly_syst, sort_fun, verbose, first_only)
    else:
        raise ValueError(f"Unknown search algorithm: {search_alg}")
    if quad is None:
        print("Quadratization not found")
        if show_nodes:
            return [], nodes
        else:
            return []
    poly_syst.set_new_vars(pol_vars=quad)
    
    _, quad_syst = poly_syst.try_make_quadratic()
    orig_frac_vars = poly_syst.get_aux_vars()["frac_vars"]
    frac_vars = [
        (name, def_var.as_expr().subs(poly_syst.pol_consts))
        for name, def_var in orig_frac_vars
    ]
    poly_syst.set_new_vars(
        pol_vars=[new_var.as_expr().subs(poly_syst.pol_consts) for new_var in quad],
        frac_vars=frac_vars,
    )
    for i in range(len(quad_syst)):
        quad_syst[i] = sp.Eq(
            quad_syst[i].lhs, quad_syst[i].rhs.subs(poly_syst.pol_consts)
        )
    poly_syst.set_quad_sys(quad_syst)
    
    if prune:
        poly_syst.prune_quadratization()

    if printing:
        print_quad(poly_syst, p_style=printing)

    if not isinstance(show_nodes, bool):
        raise ValueError("The show_nodes parameter must be a boolean")

    if show_nodes:
        print("Nodes traversed:", nodes)
        return poly_syst, nodes

    return poly_syst


def check_quadratization(
    func_eq: list[tuple[sp.Function, sp.Expr]],
    new_vars: list[PolyElement],
    n_diff: int,
    first_indep: Optional[sp.Symbol] = sp.symbols("t"),
) -> tuple[bool, list]:
    """Checks if a given set of new variables is a quadratization for the provided PDE

    Parameters
    ----------
    func_eq
        Tuples with the symbol and equations of the PDE
    new_vars
        List of proposed new variables
    n_diff
        The number of second variable differentiations to do
    first_indep : optional
        The first independent variable of the PDE

    Returns
    -------
    tuple[bool, list]
        (True, quadratic system as a list of sp.Eq) if the proposed variables are a
        quadratization, otherwise (False, list of (derivative symbol, polynomial) with
        the non-quadratic part of each equation)
    """
    undef_fun = [symbol for symbol, _ in func_eq]
    x_var = [
        symbol for symbol in undef_fun[0].free_symbols if symbol != first_indep
    ].pop()

    poly_syst = PDESys(func_eq, n_diff, (first_indep, x_var), new_vars)
    bool_r, quad_rep = poly_syst.try_make_quadratic()
    # on failure, quad_rep holds the non-quadratic residues (tuples), not equations
    if not bool_r:
        return False, quad_rep
    quadratic_sys = [
        sp.Eq(quad_rep[i].lhs, quad_rep[i].rhs.subs(poly_syst.pol_consts))
        for i in range(len(quad_rep))
    ]

    return bool_r, quadratic_sys


def print_quad(poly_syst: PDESys, p_style: str):
    """Prints the quadratization result, including the auxiliary variables
    and the quadratic PDE system.

    Parameters
    ----------
    poly_syst
        The polynomial system containing the quadratization result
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
    new_pde = poly_syst.get_quad_sys()
    aux = poly_syst.get_aux_vars()

    print("\nQuadratization:")
    print_aux_vars(
        aux["new_vars"],
        p_style,
        nonpoly_vars=aux["nonpoly_vars"],
        frac_vars=aux["frac_vars"],
    )
    print("\nQuadratic PDE:")
    for exprs in new_pde:
        if p_style == "latex":
            print(sp.latex(exprs))
        else:
            sp.pprint(exprs)
