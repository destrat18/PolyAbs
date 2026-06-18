import logging
from itertools import product

import numpy as np
import pulp
import sympy as sym


def generate_monoids(variables, d):
    """
    Generate all monomials of exact degree d in the variables.
    """
    if d == 0:
        return [sym.S(1)]
    combinations = product(variables, repeat=d)
    return [sym.prod(combo) for combo in combinations]


def generate_handelman_equations_2(degree, f_list, g, variables):
    """
    Generate Handelman equations for sum l * mon(f) = g.
    Returns pos_equations (linear in l for each mon coeff), g_equations (coeffs of g), temp_vars, mon_basis.
    """
    # Generate ordered monoids without duplicates (use multiindices implicitly via product)
    monoids = []
    for i in range(degree + 1):
        combs = product(f_list, repeat=i)
        for combo in combs:
            if i == 0:
                mon = sym.S(1)
            else:
                mon = sym.prod(combo)
            monoids.append(mon)
    temp_vars = [
        sym.symbols(f"l_temp_{i}") for i in range(len(monoids))
    ]  # Unique names
    monoid_exprs = [monoids[i] * temp_vars[i] for i in range(len(monoids))]
    a_pos = sym.simplify(sym.expand(sum(monoid_exprs)))

    pos_equations = []
    mon_basis = []
    for d in range(degree, 0, -1):
        mons_d = generate_monoids(variables, d)
        for mn in mons_d:
            new_assert = a_pos.coeff(mn)
            pos_equations.append(new_assert)
            mon_basis.append(mn)
            a_pos = sym.simplify(a_pos - new_assert * mn)
    pos_equations.append(a_pos)
    mon_basis.append(sym.S(1))  # constant

    # g_equations
    g_exp = sym.simplify(sym.expand(g))
    g_temp = g_exp
    g_equations = []
    for mn in mon_basis[:-1]:
        new_assert = g_temp.coeff(mn)
        g_equations.append(new_assert)
        g_temp = sym.simplify(g_temp - new_assert * mn)
    const_g = g_temp.subs({v: sym.S(0) for v in variables})
    g_equations.append(const_g)

    return pos_equations, g_equations, temp_vars, mon_basis


def generate_f_list(vars):
    """
    Generate f_list for bounds and bound_vars with unique symbol names.
    """
    f_list = []
    bound_vars = []
    for i, var in enumerate(vars):
        l_sym = sym.Symbol(f"bound_l_{i}")
        u_sym = sym.Symbol(f"bound_u_{i}")
        f_list.append(u_sym - var)
        f_list.append(var - l_sym)
        bound_vars.append([l_sym, u_sym])
    return f_list, bound_vars


def solve_lp(rhs_non, M_non, const_row, n_vars):
    """
    Solve the LP using PuLP: min const_row @ l s.t. M_non @ l = rhs_non, l >= 0.
    """
    prob = pulp.LpProblem("handelman_bound", pulp.LpMinimize)
    l_vars = [
        pulp.LpVariable(f"l_{j}", lowBound=0, cat="Continuous") for j in range(n_vars)
    ]
    for i in range(M_non.shape[0]):
        prob += pulp.lpSum(M_non[i, j] * l_vars[j] for j in range(n_vars)) == rhs_non[i]
    prob += pulp.lpSum(const_row[j] * l_vars[j] for j in range(n_vars))
    status = prob.solve(pulp.PULP_CBC_CMD(msg=0))
    if status == pulp.LpStatusOptimal:
        return pulp.value(prob.objective)
    return None


def find_lower_upper_bound(g, variables, bounds, degree):
    """
    Find lower and upper bounds for g over the hyperrectangle bounds using Handelman once (shared equations),
    then two LP solves (min for upper, min for lower reframed).

    Args:
        g: SymPy expression to bound.
        variables: List of SymPy symbols.
        bounds: List of [lower, upper] for each variable.
        degree: Exact Handelman degree to use (required; no auto-escalation).

    Returns:
        (lower, upper): Approximate bounds. If infeasible, (None, None).
    """
    f_list, bound_vars = generate_f_list(variables)
    subs_dict = {bound_vars[i][0]: bounds[i][0] for i in range(len(bounds))}
    subs_dict.update({bound_vars[i][1]: bounds[i][1] for i in range(len(bounds))})

    pos_equations, _, temp_vars, mon_basis = generate_handelman_equations_2(
        degree, f_list, sym.S(0), variables
    )

    # Build M numerically
    M = np.zeros((len(pos_equations), len(temp_vars)))
    for i, eq in enumerate(pos_equations):
        eq_sub = eq.subs(subs_dict)
        p = sym.Poly(eq_sub, *temp_vars)
        for j, tv in enumerate(temp_vars):
            try:
                coef = p.coeff_monomial(tv)
                M[i, j] = float(coef)
            except:
                M[i, j] = 0.0

    # c_g_num
    g_exp = sym.expand(g)
    c_g_num = np.zeros(len(mon_basis))
    g_temp = g_exp
    for idx, mn in enumerate(mon_basis[:-1]):
        coef = g_temp.coeff(mn)
        c_g_num[idx] = float(coef)
        g_temp -= coef * mn
    c_g_num[-1] = float(g_temp.subs({v: 0 for v in variables}))

    M_non = M[:-1, :]
    const_row = M[-1, :]
    c_g_non = c_g_num[:-1]
    c_g_const = c_g_num[-1]

    # Upper bound LP: min const_row @ l s.t. M_non @ l = -c_g_non
    obj_upper = solve_lp(-c_g_non, M_non, const_row, len(temp_vars))
    if obj_upper is None:
        return None, None
    upper = obj_upper + c_g_const

    # Lower bound LP: min const_row @ l s.t. M_non @ l = c_g_non
    obj_lower = solve_lp(c_g_non, M_non, const_row, len(temp_vars))
    if obj_lower is None:
        return None, None
    lower = c_g_const - obj_lower

    return lower, upper


if __name__ == "__main__":
    x = sym.symbols("x")
    g = x**2
    variables = [x]
    bounds = [[-2, 2]]
    degree = 4  # Set manually
    lower, upper = find_lower_upper_bound(g, variables, bounds, degree)
    logging.debug(f"Lower Bound: {lower}")
    logging.debug(f"Upper Bound: {upper}")
