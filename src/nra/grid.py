import argparse
import copy
import hashlib
import logging
import multiprocessing as mp
import os
import pickle
import queue
import threading
import time
import uuid
from itertools import product

import gurobipy as gp
import numpy as np
import pandas as pd
import sympy as sym
from sympy.core.relational import Relational
from sympy.parsing.sympy_parser import parse_expr

# Import dependencies for check_box_assertion
from ..parser import ComparisonNode
from .bounds import generate_handelman_equations_2 as gen_handelman_2

# Runtime cache for check_box_assertion results
# Key: (assertion_hash, box_hash, handelman_degree)
# Value: result string ('inside', 'outside', or 'unknown')
_CHECK_BOX_ASSERTION_CACHE = {}


def clear_check_box_assertion_cache():
    """Clear the runtime cache for check_box_assertion results.

    This can be called between benchmark runs or to free memory.
    """
    global _CHECK_BOX_ASSERTION_CACHE
    cache_size = len(_CHECK_BOX_ASSERTION_CACHE)
    _CHECK_BOX_ASSERTION_CACHE.clear()
    logging.debug(f"[check_box_assertion] Cache cleared: removed {cache_size} entries")
    return cache_size


def get_check_box_assertion_cache_stats():
    """Get statistics about the runtime cache.

    Returns:
        dict: Cache statistics including size
    """
    return {
        "size": len(_CHECK_BOX_ASSERTION_CACHE),
        "entries": list(_CHECK_BOX_ASSERTION_CACHE.keys()),
    }


def generate_monoids(variables, d):

    # Generate all combinations of variables of degree up to d
    monoids = set()

    combinations = product(variables, repeat=d)
    for combo in combinations:
        monoids.add(sym.prod(combo))
    return list(monoids)


def generate_monoids_up_to_degree(var_list, d):

    # Generate all combinations of variables of degree up to d
    monoids = set()
    for i in range(0, d + 1):
        combinations = product(var_list, repeat=i)
        for combo in combinations:
            monoids.add(sym.prod(combo))

    monoids = list(set(monoids))
    return list(monoids)


def generate_handelman_equations(degree, f_list, g, variables):

    start_time = time.time()
    # Generate all possible monoids
    monoids = generate_monoids_up_to_degree(f_list, degree)
    logging.debug(f"Monoids generation time: {time.time()-start_time:.2f}s")

    # create temp variable for each monoind
    temp_vars = []
    for i in range(len(monoids)):
        l = sym.symbols(f"l_{i}")
        monoids[i] = monoids[i] * l
        temp_vars.append(l)

    a_pos = sym.simplify(sym.expand(sum(monoids) - (g)))

    pos_equations = []
    for d in range(degree, 0, -1):
        for mn in generate_monoids(variables, d):
            new_assert = a_pos.coeff(mn)
            pos_equations.append(new_assert)
            a_pos = sym.simplify(a_pos - (new_assert) * mn)
    pos_equations.append(a_pos)

    a_neg = sym.simplify(sym.expand(sum(monoids) - (-1 * g)))

    neq_equations = []
    for d in range(degree, 0, -1):
        for mn in generate_monoids(variables, d):
            new_assert = a_neg.coeff(mn)
            neq_equations.append(new_assert)
            a_neg = sym.simplify(a_neg - (new_assert) * mn)
    neq_equations.append(a_neg)

    return pos_equations, neq_equations, temp_vars


def generate_handelman_equations_2(degree, f_list, g, variables):

    start_time = time.time()
    # Generate all possible monoids
    monoids = generate_monoids_up_to_degree(f_list, degree)
    logging.debug(f"Monoids generation time: {time.time()-start_time:.2f}s")

    # create temp variable for each monoind
    temp_vars = []
    for i in range(len(monoids)):
        l = sym.symbols(f"l_{i}")
        monoids[i] = monoids[i] * l
        temp_vars.append(l)

    a_pos = sym.simplify(sym.expand(sum(monoids)))

    pos_equations = []
    for d in range(degree, 0, -1):
        for mn in generate_monoids(variables, d):
            new_assert = a_pos.coeff(mn)
            pos_equations.append(new_assert)
            a_pos = sym.simplify(a_pos - (new_assert) * mn)
    pos_equations.append(a_pos)

    g_equations = []
    for d in range(degree, 0, -1):
        for mn in generate_monoids(variables, d):
            new_assert = g.coeff(mn)
            g_equations.append(new_assert)
            g = sym.simplify(g - (new_assert) * mn)
    g_equations.append(g)

    return pos_equations, g_equations, temp_vars


def is_feasible_g(equations, g_constants, temp_vars):

    coeff_matrix = []
    for a in equations:
        coeff = []
        for v in [1] + temp_vars:
            try:
                # Extract coefficient and ensure it's a float
                if v == 1:
                    # For constant term, use the polynomial's constant coefficient
                    # Extract the constant term using coeff with all variables set to 0
                    coeff_val = a.as_expr().subs({var: 0 for var in temp_vars})
                else:
                    # For variable terms, extract coefficient
                    # Check if the variable is actually in the polynomial
                    poly_vars = a.gens
                    if v in poly_vars:
                        coeff_val = a.coeff_monomial(v)
                    else:
                        # Variable not in polynomial, coefficient is 0
                        coeff_val = 0

                # Convert to float more robustly
                if hasattr(coeff_val, "evalf"):
                    # If it's a symbolic expression, evaluate it numerically
                    coeff_val = complex(coeff_val.evalf())
                    if coeff_val.imag == 0:
                        coeff_val = coeff_val.real
                    else:
                        # If complex, take real part and log warning
                        logging.warning(
                            f"Complex coefficient found: {coeff_val}, taking real part"
                        )
                        coeff_val = coeff_val.real
                elif hasattr(coeff_val, "is_number") and coeff_val.is_number:
                    coeff_val = float(coeff_val)
                elif isinstance(coeff_val, (int, float)):
                    coeff_val = float(coeff_val)
                else:
                    # If we can't convert, it might still contain variables
                    logging.warning(
                        f"Cannot convert coefficient {coeff_val} to float, using 0"
                    )
                    coeff_val = 0.0

                coeff.append(coeff_val)
            except (TypeError, ValueError, AttributeError) as e:
                # If conversion fails, assume coefficient is 0
                logging.debug(f"Coefficient extraction failed for {v}: {e}")
                coeff.append(0.0)
        coeff_matrix.append(coeff)

    time_part_4 = time.time()
    try:
        M = np.array(coeff_matrix, dtype=float)
        RHS = (M[:, :1] * -1).flatten()
        M = M[:, 1:]

        RHS = RHS + g_constants

        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", 0)
            env.start()
            with gp.Model(env=env) as m:
                m.setObjective(True, gp.GRB.MAXIMIZE)

                lp_l = m.addMVar(shape=len(temp_vars), name="l", ub=float("inf"), lb=0)
                m.addConstr(M @ lp_l == RHS, name="c")

                m.optimize()

                logging.debug(
                    f"[check_box_assertion] LP time(success)={time.time() - time_part_4:.6f}s"
                )
                return not (m.status == gp.GRB.INFEASIBLE), m.runtime
    except Exception as e:
        logging.warning(f"Gurobi optimization failed: {e}")
        logging.debug(
            f"[check_box_assertion] LP time(failed)={time.time() - time_part_4:.6f}s"
        )
        return False, 0.0


# def is_feasible(equations, temp_vars):

#     coeff_matrix = []
#     for a in equations:
#         coeff = []
#         for v in [1]+temp_vars:
#             try:
#                 coeff.append(float(a.coeff_monomial(v)))
#             except:
#                 coeff.append(0)
#         coeff_matrix.append(coeff)

#     M = np.array(coeff_matrix)
#     RHS = (M[:,:1]*-1).flatten()
#     M = M[:,1:]

#     with gp.Env(empty=True) as env:
#         env.setParam('OutputFlag', 0)
#         env.start()
#         with gp.Model(env=env) as m:
#             m.setObjective(True, gp.GRB.MAXIMIZE)

#             lp_l = m.addMVar(shape=len(temp_vars), name="l", ub=float('inf'), lb=0)
#             m.addConstr( M @ lp_l == RHS, name="c")

#             m.optimize()

#             return not(m.status==gp.GRB.INFEASIBLE), m.runtime


# def is_feasible_test(equations, temp_vars):

#     coeff_matrix = []
#     for a in equations:
#         coeff = []
#         for v in [1]+temp_vars:
#             try:
#                 coeff.append(sym.Poly(a.coeff_monomial(v)))
#             except:
#                 coeff.append(0)
#         coeff_matrix.append(coeff)

#     M = np.array(coeff_matrix)
#     RHS = (M[:,:1]*-1).flatten()
#     M = M[:,1:]

#     with gp.Env(empty=True) as env:
#         env.setParam('OutputFlag', 0)
#         env.start()
#         with gp.Model(env=env) as m:
#             m.setObjective(True, gp.GRB.MAXIMIZE)

#             lp_l = m.addMVar(shape=len(temp_vars), name="l", ub=float('inf'), lb=0)
#             m.addConstr( M @ lp_l == RHS, name="c")

#             m.optimize()

#             return not(m.status==gp.GRB.INFEASIBLE), m.runtime


# def read_input(input_path, bounds_path):

#     inputs = []
#     # Read integrand and list of variables
#     with open(input_path) as f:
#         variables = sym.symbols(f.readline().strip().split(" "))

#         # Support language with small expressiveness
#         inp = sym.parse_expr(f.readline())

#         # Convert the input to CNF
#         inp = sym.to_cnf(inp)
#         if isinstance(inp, sym.core.relational.Lt) or isinstance(inp, sym.core.relational.Le):
#             inputs.append(inp.rhs - inp.lhs)
#         elif isinstance(inp, sym.core.relational.Gt) or isinstance(inp, sym.core.relational.Ge):
#             inputs.append(inp.lhs-inp.rhs)
#         else:
#             # we convert the inputs to the form g_i>0 or g_i >=0
#             for exp in inp.args:
#                 if isinstance(exp, sym.core.relational.Lt) or isinstance(exp, sym.core.relational.Le):
#                     inputs.append(exp.rhs - exp.lhs)
#                 elif isinstance(exp, sym.core.relational.Gt) or isinstance(exp, sym.core.relational.Ge):
#                     inputs.append(exp.lhs-exp.rhs)


#     inputs = [sym.simplify(sym.expand(i))for i in inputs]


#     # Read bounds
#     bounds = []
#     with open(bounds_path) as f:

#         n_ineq, n_vars = pd.to_numeric(f.readline().split(" "))
#         n_vars = n_vars -1

#         bounds = []
#         for i in range(n_vars):
#             bounds.append([None, None])

#         for i in range(n_ineq):
#             coeffs = [float(c) for c in f.readline().strip().split(" ")]
#             # print(coeffs)
#             constant = coeffs[0]
#             for j, c in enumerate(coeffs[1:]):
#                 if c < 0:
#                     bounds[j][1] = constant/abs(c)
#                 elif c > 0:
#                     bounds[j][0] = -1*constant/abs(c)
#                 # print(j, c, bounds)

#     return inputs, bounds, variables


def generate_f_list(vars):

    f_list = []
    bound_vars = []

    for i, var in enumerate(vars):
        l = sym.Symbol(f"l_{str(var)}")
        u = sym.Symbol(f"u_{str(var)}")
        f_list.append(u - var)
        f_list.append(var - l)
        bound_vars.append([l, u])
    return f_list, bound_vars


def apply(inp):
    return sym.Poly(inp[0].subs(inp[1]))


class HyperRectangleChecker(mp.Process):

    command = None
    hardhat_instance = None

    # make 'daemon' attribute always return False
    def _get_daemon(self):
        return False

    def _set_daemon(self, value):
        pass

    daemon = property(_get_daemon, _set_daemon)

    def __init__(
        self, equations, equations_g, variables, to_check_queue, checked_queue
    ):
        mp.Process.__init__(self)
        self.check_next = True
        # self.equations = equations
        self.equations = self.equations_g = equations_g
        self.variables = variables
        self.to_check_queue = to_check_queue
        self.checked_queue = checked_queue

    def run(self):

        # Read the queue until it finishes
        while True:
            try:
                # Get a hrect from the to_check_queue
                hrect = self.to_check_queue.get()
                if hrect == None:  # Time to close the process
                    break

                cur_depth, cur_bounds, bound_vars, cur_memoization = hrect

                is_inside_list = []
                is_outside_list = []

                for equation_i, (
                    inside_equations,
                    outside_equations,
                    temp_vars,
                ) in enumerate(self.equations):

                    if cur_memoization[equation_i]:
                        # it means that we already know that this hrect is inside of the current equations
                        is_inside_list.append(True)
                        is_outside_list.append(False)
                    else:

                        # timing
                        start_time = time.time()
                        # Optimization problem
                        subs_dict = {}
                        for cur_dim in range(len(cur_bounds)):
                            subs_dict[bound_vars[cur_dim][0]] = cur_bounds[cur_dim][0]
                            subs_dict[bound_vars[cur_dim][1]] = cur_bounds[cur_dim][1]

                        cur_equations, cur_g_constants = (
                            self.equations_g[equation_i][0],
                            self.equations_g[equation_i][1],
                        )
                        cur_g_constants = np.asarray(cur_g_constants)
                        cur_equations_ = [
                            sym.Poly(a.subs(subs_dict)) for a in cur_equations
                        ]

                        subs_time = time.time() - start_time

                        start_time = time.time()
                        is_inside, inside_runtime = is_feasible_g(
                            cur_equations_, cur_g_constants, temp_vars
                        )

                        is_outside, outside_runtime = is_feasible_g(
                            cur_equations_, cur_g_constants * -1, temp_vars
                        )
                        solver_time = time.time() - start_time

                        stats = {"solver_time": solver_time, "subs_time": subs_time}

                        is_inside_list.append(is_inside)
                        is_outside_list.append(is_outside)

                # Classify the hyper-rectangle
                if sum(is_inside_list) == len(self.equations):
                    # All constraints are satisfied - inside
                    self.checked_queue.put(
                        (
                            0,  # Inside
                            cur_bounds,
                            stats,
                        )
                    )
                elif sum(is_outside_list) > 0:
                    # At least one constraint is completely outside - outer
                    self.checked_queue.put(
                        (
                            1,  # Outside/Outer
                            cur_bounds,
                            stats,
                        )
                    )
                else:
                    # Neither completely inside nor outside - needs splitting
                    # Don't add to border_hrects here, just split and continue

                    # Create two smaller hyper-rects for further analysis
                    i = cur_depth % len(self.variables)
                    i_bounds = cur_bounds[i]

                    s_bound_middle = (i_bounds[0] + i_bounds[1]) / 2

                    left_bounds = copy.deepcopy(cur_bounds)
                    left_bounds[i] = [i_bounds[0], s_bound_middle]
                    self.to_check_queue.put(
                        (
                            cur_depth + 1,
                            left_bounds,
                            bound_vars,
                            is_inside_list,
                        )
                    )

                    right_bounds = copy.deepcopy(cur_bounds)
                    right_bounds[i] = [s_bound_middle, i_bounds[1]]
                    self.to_check_queue.put(
                        (
                            cur_depth + 1,
                            right_bounds,
                            bound_vars,
                            is_inside_list,
                        )
                    )

                    # Signal that we split (don't increment checked count yet)
                    self.checked_queue.put(
                        (
                            2,  # Split (for statistics only)
                            None,  # No bounds to add
                            stats,
                        )
                    )

            except Exception as e:
                logging.exception(e)

        logging.debug("HyperRectangleChecker: I'm done!")


class Checker(mp.Process):

    command = None
    hardhat_instance = None

    # make 'daemon' attribute always return False
    def _get_daemon(self):
        return False

    def _set_daemon(self, value):
        pass

    daemon = property(_get_daemon, _set_daemon)

    def __init__(
        self, equations, equations_g, variables, to_check_queue, checked_queue
    ):
        mp.Process.__init__(self)
        self.check_next = True
        # self.equations = equations
        self.equations = self.equations_g = equations_g
        self.variables = variables
        self.to_check_queue = to_check_queue
        self.checked_queue = checked_queue

    def run(self):

        # Read the queue until it finishes
        while True:
            try:
                # Get a hrect from the to_check_queue
                hrect = self.to_check_queue.get()
                if hrect == None:  # Time to close the process
                    break

                cur_depth, cur_bounds, cur_volume, bound_vars, cur_memoization = hrect

                is_inside_list = []
                is_outside_list = []

                for equation_i, (
                    inside_equations,
                    outside_equations,
                    temp_vars,
                ) in enumerate(self.equations):

                    if cur_memoization[equation_i]:
                        # it means that we already know that this hrect is inside of the current euqations
                        is_inside_list.append(True)
                        is_outside_list.append(False)
                    else:

                        # timing
                        start_time = time.time()
                        # is_feasible_test(inside_equations, temp_vars=temp_vars)
                        # Optimization porblem
                        subs_dict = {}
                        for cur_dim in range(len(cur_bounds)):
                            subs_dict[bound_vars[cur_dim][0]] = cur_bounds[cur_dim][0]
                            subs_dict[bound_vars[cur_dim][1]] = cur_bounds[cur_dim][1]

                        # with mp.Pool(16) as p:
                        #     cur_inside_equations_ = p.map(apply, [(a, subs_dict) for a in inside_equations])

                        # with mp.Pool(16) as p:
                        #     cur_outside_equations_ = p.map(apply, [(a, subs_dict) for a in outside_equations])

                        # cur_inside_equations_ = [
                        #     sym.Poly(a.subs(subs_dict)) for a in inside_equations
                        #     ]

                        # cur_outside_equations_ = [
                        #     sym.Poly(a.subs(subs_dict)) for a in outside_equations
                        #     ]

                        cur_equations, cur_g_constants = (
                            self.equations_g[equation_i][0],
                            self.equations_g[equation_i][1],
                        )
                        cur_g_constants = np.asarray(cur_g_constants)
                        cur_equations_ = [
                            sym.Poly(a.subs(subs_dict)) for a in cur_equations
                        ]

                        subs_time = time.time() - start_time

                        start_time = time.time()
                        # is_inside, inside_runtime = is_feasible(cur_inside_equations_, temp_vars)
                        is_inside, inside_runtime = is_feasible_g(
                            cur_equations_, cur_g_constants, temp_vars
                        )
                        # assert(is_inside==is_inside_g)

                        is_outside, outside_runtime = is_feasible_g(
                            cur_equations_, cur_g_constants * -1, temp_vars
                        )
                        # is_outside, outside_runtime = is_feasible(cur_outside_equations_, temp_vars)
                        # assert(is_outside==is_outside_g)
                        solver_time = time.time() - start_time

                        stats = {"solver_time": solver_time, "subs_time": subs_time}

                        is_inside_list.append(is_inside)
                        is_outside_list.append(is_outside)

                # if it's inside or outside remove it from error
                if sum(is_inside_list) == len(self.equations):
                    self.checked_queue.put(
                        (
                            0,  # Inside
                            cur_volume,  # volume of hyper-rect
                            cur_bounds,
                            stats,
                        )
                    )
                elif sum(is_outside_list) > 0:
                    self.checked_queue.put(
                        (
                            1,  # mean it is outside
                            cur_volume,  # volume of hyper-rect
                            cur_bounds,
                            stats,
                        )
                    )
                else:
                    split_step = 2

                    self.checked_queue.put(
                        (
                            2,  # means it must be splitted
                            cur_volume,  # volume of hyper-rect
                            cur_bounds,
                            split_step,
                            stats,
                        )
                    )

                    # cur_dim = cur_depth%len(self.variables)

                    # splited_ranges = list(np.linspace(cur_bounds[cur_dim][0], cur_bounds[cur_dim][1], split_step+1))

                    # for j in range(len(splited_ranges)-1):

                    #     new_bounds = copy.deepcopy(cur_bounds)
                    #     new_bounds[cur_dim]=[splited_ranges[j], splited_ranges[j+1]]
                    #     self.to_check_queue.put((cur_depth+1, new_bounds, cur_volume/split_step, bound_vars, is_inside_list))

                    # create two smaller hyper-rects
                    i = cur_depth % len(self.variables)
                    i_bounds = cur_bounds[i]

                    s_bound_middle = (i_bounds[0] + i_bounds[1]) / 2

                    left_bounds = copy.deepcopy(cur_bounds)
                    left_bounds[i] = [i_bounds[0], s_bound_middle]
                    self.to_check_queue.put(
                        (
                            cur_depth + 1,
                            left_bounds,
                            cur_volume / 2,
                            bound_vars,
                            is_inside_list,
                        )
                    )

                    right_bounds = copy.deepcopy(cur_bounds)
                    right_bounds[i] = [s_bound_middle, i_bounds[1]]
                    self.to_check_queue.put(
                        (
                            cur_depth + 1,
                            right_bounds,
                            cur_volume / 2,
                            bound_vars,
                            is_inside_list,
                        )
                    )

            except Exception as e:
                logging.exception(e)

        logging.debug("I'm done!")


def normalize_inequality(inequality, variables):
    """
    Normalize an input inequality to a list of expressions in the form g_i > 0.

    Args:
        inequality: String representation of inequality like "(x + y) & (x*y) < 10"
        variables: List of variable names or symbols

    Returns:
        List of sympy expressions in the form g_i where g_i > 0
    """
    # Convert variables to sympy symbols if they're strings
    if isinstance(variables[0], str):
        var_symbols = [sym.Symbol(v) for v in variables]
    else:
        var_symbols = variables

    # Create a local dictionary for parsing
    local_dict = {str(v): v for v in var_symbols}

    # Parse the inequality string
    if isinstance(inequality, str):
        # Replace & with And and | with Or for proper sympy parsing
        inequality_str = inequality.replace("&", " & ").replace("|", " | ")

        # Parse with local dictionary containing our variables
        parsed_expr = parse_expr(
            inequality_str, local_dict=local_dict, transformations="all"
        )
    else:
        parsed_expr = inequality

    # Convert to CNF (Conjunctive Normal Form)
    cnf_expr = sym.to_cnf(parsed_expr)

    normalized_inequalities = []

    # Handle single inequality or conjunction of inequalities
    if isinstance(
        cnf_expr,
        (
            sym.core.relational.Lt,
            sym.core.relational.Le,
            sym.core.relational.Gt,
            sym.core.relational.Ge,
        ),
    ):
        # Single relational expression
        normalized_inequalities.extend(_process_relational(cnf_expr))
    elif isinstance(cnf_expr, sym.And):
        # Conjunction of expressions
        for exp in cnf_expr.args:
            if isinstance(
                exp,
                (
                    sym.core.relational.Lt,
                    sym.core.relational.Le,
                    sym.core.relational.Gt,
                    sym.core.relational.Ge,
                ),
            ):
                normalized_inequalities.extend(_process_relational(exp))
            else:
                # If it's not a relational expression, assume it should be > 0
                normalized_inequalities.append(exp)
    else:
        # Handle case where cnf_expr itself is the inequality or other expressions
        if isinstance(
            cnf_expr,
            (
                sym.core.relational.Lt,
                sym.core.relational.Le,
                sym.core.relational.Gt,
                sym.core.relational.Ge,
            ),
        ):
            normalized_inequalities.extend(_process_relational(cnf_expr))
        else:
            # If it's not a relational expression, assume it should be > 0
            normalized_inequalities.append(cnf_expr)

    # Expand and simplify all expressions
    normalized_inequalities = [
        sym.simplify(sym.expand(expr)) for expr in normalized_inequalities
    ]

    return normalized_inequalities


def _process_relational(relational_expr):
    """
    Process a single relational expression and convert it to g_i > 0 form.

    Args:
        relational_expr: A sympy relational expression (Lt, Le, Gt, Ge)

    Returns:
        List containing the expression in g_i > 0 form
    """
    if isinstance(relational_expr, (sym.core.relational.Lt, sym.core.relational.Le)):
        # For a < b or a <= b, convert to b - a > 0
        return [relational_expr.rhs - relational_expr.lhs]
    elif isinstance(relational_expr, (sym.core.relational.Gt, sym.core.relational.Ge)):
        # For a > b or a >= b, convert to a - b > 0
        return [relational_expr.lhs - relational_expr.rhs]
    else:
        # If it's not a relational expression, assume it should be > 0
        return [relational_expr]


def grid(
    handelman_degree, max_workers, inequality, bounds, variables, threshold_hrects_num
):

    global_start_time = time.time()

    # Normalize the inequality input first
    if isinstance(variables[0], str):
        var_symbols = [sym.Symbol(v) for v in variables]
    else:
        var_symbols = variables

    # Normalize the inequality to a list of expressions in g_i > 0 form
    normalized_inequalities = normalize_inequality(inequality, var_symbols)

    start_time = time.time()

    # Generate symbolic f_is with symbolic variable for upper bound and lower bound
    f_list, bound_vars = generate_f_list(var_symbols)

    # Generate equations for each normalized inequality
    equations_g = [
        generate_handelman_equations_2(
            degree=handelman_degree, f_list=f_list, g=g_i, variables=var_symbols
        )
        for g_i in normalized_inequalities
    ]

    logging.debug(f"Handelman equations generation time: {time.time()-start_time:.2f}s")

    # Create two queues for communication with workers
    to_check_queue = mp.Queue()
    checked_queue = mp.Queue()

    # Create HyperRectangleChecker processes
    checker_list = []
    for _ in range(max_workers):
        checker = HyperRectangleChecker(
            equations=None,
            equations_g=equations_g,
            variables=var_symbols,
            to_check_queue=to_check_queue,
            checked_queue=checked_queue,
        )
        checker.daemon = True
        checker.start()
        checker_list.append(checker)

    # Initialize hyper-rectangle lists
    inside_hrects = []
    border_hrects = []
    outer_hrects = []

    # We put the first hyper-rectangle
    to_check_queue.put(
        (
            0,  # start depth
            bounds,  # starting bounds
            bound_vars,  # bound vars that need to be replaced,
            [False] * len(normalized_inequalities),  # Memoization
            # If a hyperrect implies one literal, it will imply for all the smaller hyper rects which we create in future based on the current one
        )
    )

    total_hrect_checked = 0
    total_solver_time = 0
    total_subs_time = 0
    total_splits = 0

    # Continue until we reach the threshold number of checked rectangles
    while (
        total_hrect_checked < threshold_hrects_num
        and time.time() - global_start_time < 3600
    ):
        try:
            res = checked_queue.get(timeout=1)  # Add timeout to avoid hanging

            total_solver_time += res[-1]["solver_time"]
            total_subs_time += res[-1]["subs_time"]

            if res[0] == 0:  # Inside
                inside_hrects.append(res[1])  # res[1] contains cur_bounds
                total_hrect_checked += 1
            elif res[0] == 1:  # Outer
                outer_hrects.append(res[1])  # res[1] contains cur_bounds
                total_hrect_checked += 1
            elif res[0] == 2:  # Split occurred
                total_splits += 1
                # Don't increment total_hrect_checked for splits

            # Log progress every 50 rectangles
            if total_hrect_checked % 50 == 0 and total_hrect_checked > 0:
                logging.info(
                    f"#HyperR Checked: {total_hrect_checked}, Inside: {len(inside_hrects)}, Border: {len(border_hrects)}, Outer: {len(outer_hrects)}, Splits: {total_splits}, Time: {time.time()-start_time:.2f}s"
                )

                logging.debug(
                    f"Avg subs time: {(total_subs_time)/(total_hrect_checked):.6f}s, Avg solver time: {total_solver_time/(total_hrect_checked):.6f}s"
                )

        except queue.Empty:
            # No more rectangles to process, break
            break

    # Collect remaining rectangles from the queue as border rectangles
    # These are rectangles that were split but never fully resolved
    while not to_check_queue.empty():
        try:
            remaining_hrect = to_check_queue.get_nowait()
            # Extract just the bounds (second element)
            border_hrects.append(remaining_hrect[1])
        except queue.Empty:
            break

    # Clean up any remaining items in checked_queue
    try:
        while True:
            res = checked_queue.get_nowait()
            total_solver_time += res[-1]["solver_time"]
            total_subs_time += res[-1]["subs_time"]

            if res[0] == 0:  # Inside
                inside_hrects.append(res[1])
                total_hrect_checked += 1
            elif res[0] == 1:  # Outer
                outer_hrects.append(res[1])
                total_hrect_checked += 1
            elif res[0] == 2:  # Split
                total_splits += 1
    except queue.Empty:
        pass

    # Final logging
    logging.info(
        f"#HyperR Checked: {total_hrect_checked}, Inside: {len(inside_hrects)}, Border: {len(border_hrects)}, Outer: {len(outer_hrects)}, Time: {time.time()-start_time:.2f}s"
    )

    if total_hrect_checked > 0:
        logging.debug(
            f"Avg subs time: {(total_subs_time)/(total_hrect_checked):.6f}s, Avg solver time: {total_solver_time/(total_hrect_checked):.6f}s"
        )

    # Clean up processes
    for checker in checker_list:
        checker.terminate()
        # checker.join()

    return {
        "inside_hrects": inside_hrects,
        "border_hrects": border_hrects,
        "outer_hrects": outer_hrects,
        "stats": {
            "hrect_checked_num": total_hrect_checked,
            "total_solver_time": total_solver_time,
            "total_subs_time": total_subs_time,
        },
    }


def calculate_approximate_volume(
    degree_list,
    max_workers,
    inputs,
    bounds,
    variables,
    threshold,
):

    global_start_time = time.time()

    # We apply Handelman below
    # The input form of Handelman is f_i>=0 => g_j >=0

    logging.info(
        f"Starting integral calculation with inputs: {inputs}, bounds: {bounds}, and Handelman degrees: {degree_list}"
    )

    start_time = time.time()
    equations = []
    equations_g = []
    # for each clause in RHS, we must apply handelmans
    for i, g_i in enumerate(inputs):

        # RHS

        # Generate symbolic f_is with symbolic variable for upper bound and lower bound
        f_list, bound_vars = generate_f_list(variables)

        # we apply handelman here to generate eqations based on l_is.
        # l_0 + l_1(f_1) + l_2(f_2) + ... + l_n(f_n) = g
        # equations.append(
        # Generate inside_equations, outside_equations, temp_vars
        # generate_handelman_equations(
        # degree=degree_list[i],
        # f_list=f_list,
        # g = g_i,
        # variables=variables
        # )
        # )

        equations_g.append(
            generate_handelman_equations_2(
                degree=degree_list[i], f_list=f_list, g=g_i, variables=variables
            )
        )

    logging.debug(f"Handelman equations generation time: {time.time()-start_time:.2f}s")

    # We run n instance of hardhats which listion on a queue and execute blocks
    # Create two queues
    to_check_queue = mp.Queue()
    checked_queue = mp.Queue()

    checker_list = []
    for _ in range(max_workers):
        checker = Checker(
            equations=None,
            equations_g=equations_g,
            variables=variables,
            to_check_queue=to_check_queue,
            checked_queue=checked_queue,
        )
        checker.daemon = True
        checker.start()
        checker_list.append(checker)

    # We put the first hyper-rectangle
    start_volume = sym.prod([abs(b[1] - b[0]) for b in bounds])

    to_check_queue.put(
        (
            0,  # start depth
            bounds,  # starting bounds
            start_volume,  # start volume
            bound_vars,  # bound vars that need to be replaced,
            [False] * len(inputs),  # Memoization
            # If a hyperrect is implies one literal, it will implies for all the smaller hyper rects which we create in future based on the current one
        )
    )

    error = start_volume  # Start volume
    volume = 0

    total_hrect_checked = 0
    total_solver_time = 0
    total_subs_time = 0

    current_split_step = 2

    while error > threshold and time.time() - global_start_time < 3600:
        res = checked_queue.get()

        total_hrect_checked += 1
        total_solver_time += res[-1]["solver_time"]
        total_subs_time += res[-1]["subs_time"]

        if res[0] == 0:
            error -= res[1]
            volume += res[1]
        elif res[0] == 1:
            error -= res[1]
        elif res[0] == 2:
            current_split_step = max(current_split_step, res[-2])

        # To prevent excessive logging, we only log every 250 hrects
        if total_hrect_checked % 50 == 0:
            logging.info(
                f"#HyperR Checked: {total_hrect_checked}, Error: {error:.6f}, Volume: ({volume:.6f},{volume+error:.6f}), Time: {time.time()-start_time:.2f}s"
            )

            logging.debug(
                f"Avg subs time: {(total_subs_time)/(total_hrect_checked*2):.6f}s, Avg solver time: {total_solver_time/(total_hrect_checked*2):.6f}s, Split step: {current_split_step}"
            )

    # Final logging
    logging.info(
        f"#HyperR Checked: {total_hrect_checked}, Error: {error:.6f}, Volume: ({volume:.6f},{volume+error:.6f}), Time: {time.time()-start_time:.2f}s"
    )

    if total_hrect_checked > 0:
        logging.debug(
            f"Avg subs time: {(total_subs_time)/(total_hrect_checked):.6f}s, Avg solver time: {total_solver_time/(total_hrect_checked):.6f}s"
        )

    for checker in checker_list:
        checker.terminate()
        # checker.join()

    return (
        volume,
        volume + error,
        {
            "hrect_checked_num": total_hrect_checked,
            "total_solver_time": total_solver_time,
            "total_subs_time": total_subs_time,
            "error": error,
        },
    )


def find_upper_bound(g, variables, bounds, degree=None):

    f_list, bound_vars = generate_f_list(variables)

    # Optimization porblem
    subs_dict = {}
    for i in range(len(bounds)):
        subs_dict[bound_vars[i][0]] = bounds[i][0]
        subs_dict[bound_vars[i][1]] = bounds[i][1]

    # Subsitute
    # we apply handelman here to generate eqations based on l_is.
    # l_0 + l_1(f_1) + l_2(f_2) + ... + l_n(f_n) = g

    # Since we need to find upper and lower bounds, we introduce two new variables
    U = sym.Symbol(f"U_{str(uuid.uuid4()).split('-')[0]}")

    # g_c = copy.deepcopy(g)
    # U_c = copy.deepcopy(U)
    # g <= U => U - g>=0
    # TODO: add proof rules
    # if sym.denom(g)!=1:
    #     n, d = sym.fraction(g)
    #     gU = U*d - n
    # else:
    #     gU = U - g
    # g <= U => U - g>=0

    # TODO: Fix this fucking shit, FUCK SYMPY
    if isinstance(g, sym.core.power.Pow):
        root = int(1 / g.args[-1])
        if root > 1:
            U = sym.expand(sym.Pow(U, root, evaluate=False))
            g = g.args[0]

    y = U * 1
    if sym.denom(g) != 1:
        n, d = sym.fraction(g)
        y = sym.Mul(y, d, evaluate=False)
        g = n

    gU = sym.simplify(sym.expand(y - g))
    if degree is None:
        degree = sym.total_degree(gU)

    logging.debug(f"Using degree={degree} for gL: {gU}")

    upper_equations, _, temp_vars = generate_handelman_equations(
        degree=degree, f_list=f_list, g=gU, variables=variables
    )
    equations = [sym.Poly(a.subs(subs_dict)) for a in upper_equations]

    coeff_matrix = []
    for a in equations:
        coeff = []
        for v in [1] + temp_vars + [U]:
            try:
                coeff.append(float(a.coeff_monomial(v)))
            except:
                coeff.append(0)
        coeff_matrix.append(coeff)

    M = np.array(coeff_matrix)
    RHS = (M[:, :1] * -1).flatten()
    M = M[:, 1:]

    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model(env=env) as m:

            lp_l = m.addMVar(
                shape=len(temp_vars) + 1,
                name="l",
                ub=[float("inf")] * len(temp_vars) + [float("inf")],
                lb=[0] * len(temp_vars) + [0],
            )

            m.addConstr(M @ lp_l == RHS, name="c")

            m.setObjective(lp_l[-1], gp.GRB.MINIMIZE)
            m.optimize()

            if m.status == gp.GRB.OPTIMAL:
                return True, float(lp_l[-1].x), m.runtime
            else:
                return False, None, m.runtime


def find_lower_bound(g, variables, bounds, degree=None):
    f_list, bound_vars = generate_f_list(variables)

    # Optimization problem
    subs_dict = {}
    for i in range(len(bounds)):
        subs_dict[bound_vars[i][0]] = bounds[i][0]
        subs_dict[bound_vars[i][1]] = bounds[i][1]

    # Substitute
    # For lower bound: g >= L => g - L >= 0
    L = sym.Symbol(f"L_{str(uuid.uuid4()).split('-')[0]}")

    # Handle powers/fractions symmetrically (as in upper)
    if isinstance(g, sym.core.power.Pow):
        root = int(1 / g.args[-1])
        if root > 1:
            L = sym.expand(sym.Pow(L, root, evaluate=False))
            g = g.args[0]

    y = L * 1
    if sym.denom(g) != 1:
        n, d = sym.fraction(g)
        y = sym.Mul(y, d, evaluate=False)
        g = n

    gL = sym.simplify(sym.expand(g - y))
    if degree is None:
        degree = sym.total_degree(gL)

    logging.debug(f"Using degree={degree} for gL: {gL}")
    lower_equations, _, temp_vars = generate_handelman_equations(
        degree=degree, f_list=f_list, g=gL, variables=variables
    )
    equations = [sym.Poly(a.subs(subs_dict)) for a in lower_equations]

    coeff_matrix = []
    for a in equations:
        coeff = []
        for v in [1] + temp_vars + [L]:
            try:
                coeff.append(float(a.coeff_monomial(v)))
            except:
                coeff.append(0)
        coeff_matrix.append(coeff)

    M = np.array(coeff_matrix)
    RHS = (M[:, :1] * -1).flatten()
    M = M[:, 1:]

    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model(env=env) as m:
            lp_l = m.addMVar(
                shape=len(temp_vars) + 1,
                name="l",
                ub=[float("inf")] * (len(temp_vars) + 1),
                lb=[0] * len(temp_vars) + [-float("inf")],  # Allow negative L
            )

            m.addConstr(M @ lp_l == RHS, name="c")

            m.setObjective(lp_l[-1], gp.GRB.MAXIMIZE)
            m.optimize()

            if m.status == gp.GRB.OPTIMAL:
                L_val = float(lp_l[-1].x)
                return True, L_val, m.runtime
            else:
                # Fallback: assume 0 for positive g if infeasible
                return True, None, m.runtime


# def find_lower_bound(g, variables, bounds):
#     f_list, bound_vars = generate_f_list(variables)

#     # Optimization problem
#     subs_dict = {}
#     for i in range(len(bounds)):
#         subs_dict[bound_vars[i][0]] = bounds[i][0]
#         subs_dict[bound_vars[i][1]] = bounds[i][1]

#     # Substitute
#     # For lower bound: g >= L => g - L >= 0

#     # Introduce L (assuming L >= 0 for symmetry with upper bound)
#     L = sym.Symbol(f"L_{str(uuid.uuid4()).split('-')[0]}")

#     # Handle powers: if g = b^{1/root}, then b >= L^root (direction flips for lower)
#     # TODO: Fix this fucking shit, FUCK SYMPY (mirroring upper)
#     if isinstance(g, sym.core.power.Pow):
#         root = int(1 / g.args[-1])
#         if root > 1:
#             L = sym.expand(sym.Pow(L, root, evaluate=False))
#             g = g.args[0]

#     y = L * 1
#     if sym.denom(g) != 1:
#         n, d = sym.fraction(g)
#         y = sym.Mul(y, d, evaluate=False)
#         g = n

#     gL = sym.simplify(sym.expand(g - y))
#     degree = sym.total_degree(gL)

#     lower_equations, _, temp_vars = generate_handelman_equations(
#         degree=degree, f_list=f_list, g=gL, variables=variables
#     )
#     equations = [sym.Poly(a.subs(subs_dict)) for a in lower_equations]

#     coeff_matrix = []
#     for a in equations:
#         coeff = []
#         for v in [1] + temp_vars + [L]:
#             try:
#                 coeff.append(float(a.coeff_monomial(v)))
#             except:
#                 coeff.append(0)
#         coeff_matrix.append(coeff)

#     M = np.array(coeff_matrix)
#     RHS = (M[:, :1] * -1).flatten()
#     M = M[:, 1:]

#     with gp.Env(empty=True) as env:
#         env.setParam("OutputFlag", 0)
#         env.start()
#         with gp.Model(env=env) as m:

#             lp_l = m.addMVar(
#                 shape=len(temp_vars) + 1,
#                 name="l",
#                 ub=[float("inf")] * len(temp_vars) + [float("inf")],
#                 lb=[0] * len(temp_vars) + [0],
#             )

#             m.addConstr(M @ lp_l == RHS, name="c")

#             m.setObjective(
#                 lp_l[-1], gp.GRB.MAXIMIZE
#             )  # Maximize L for tightest lower bound
#             m.optimize()

#             if m.status == gp.GRB.OPTIMAL:
#                 return True, float(lp_l[-1].x), m.runtime
#             else:
#                 return False, None, m.runtime


# def find_lower_bound(g, variables, bounds):
#     """
#     Find the lower bound L such that L <= g over the given bounds.
#     This is the dual of find_upper_bound - we want to maximize L subject to g - L >= 0.
#     """

#     f_list, bound_vars = generate_f_list(variables)

#     # Optimization problem
#     subs_dict = {}
#     for i in range(len(bounds)):
#         subs_dict[bound_vars[i][0]] = bounds[i][0]
#         subs_dict[bound_vars[i][1]] = bounds[i][1]

#     # Substitute
#     # we apply handelman here to generate equations based on l_is.
#     # l_0 + l_1(f_1) + l_2(f_2) + ... + l_n(f_n) = g

#     # Since we need to find lower bound, we introduce a new variable L
#     L = sym.Symbol(f"L_{str(uuid.uuid4()).split('-')[0]}")

#     # L <= g => g - L >= 0
#     # TODO: add proof rules
#     # Handle special cases similar to upper bound

#     # TODO: Fix this fucking shit, FUCK SYMPY
#     if isinstance(g, sym.core.power.Pow):
#         root = int(1 / g.args[-1])
#         if root > 1:
#             L = sym.expand(sym.Pow(L, root, evaluate=False))
#             g = g.args[0]

#     y = L * 1
#     if sym.denom(g) != 1:
#         n, d = sym.fraction(g)
#         y = sym.Mul(y, d, evaluate=False)
#         g = n

#     # For lower bound: g - L >= 0 (equivalent to L <= g)
#     gL = sym.simplify(sym.expand(g - y))
#     degree = sym.total_degree(gL)

#     lower_equations, _, temp_vars = generate_handelman_equations(
#         degree=degree, f_list=f_list, g=gL, variables=variables
#     )
#     equations = [sym.Poly(a.subs(subs_dict)) for a in lower_equations]

#     coeff_matrix = []
#     for a in equations:
#         coeff = []
#         for v in [1] + temp_vars + [L]:
#             try:
#                 coeff.append(float(a.coeff_monomial(v)))
#             except:
#                 coeff.append(0)
#         coeff_matrix.append(coeff)

#     M = np.array(coeff_matrix)
#     RHS = (M[:, :1] * -1).flatten()
#     M = M[:, 1:]

#     with gp.Env(empty=True) as env:
#         env.setParam("OutputFlag", 0)
#         env.start()
#         with gp.Model(env=env) as m:

#             lp_l = m.addMVar(
#                 shape=len(temp_vars) + 1,
#                 name="l",
#                 ub=[float("inf")] * len(temp_vars) + [float("inf")],
#                 lb=[0] * len(temp_vars) + [-float("inf")],  # L can be negative
#             )

#             m.addConstr(M @ lp_l == RHS, name="c")

#             # Maximize L (which is the last variable) to find the lower bound
#             m.setObjective(lp_l[-1], gp.GRB.MAXIMIZE)
#             m.optimize()

#             if m.status == gp.GRB.OPTIMAL:
#                 return True, float(lp_l[-1].x), m.runtime
#             else:
#                 return False, None, m.runtime


def find_bounds_optimized(g, variables, bounds, degree=None):
    """
    Efficiently compute both lower and upper bounds for expression g over given bounds.
    Computes Handelman equations once and uses LP solver twice with different objectives.

    Args:
        g: Symbolic expression to find bounds for
        variables: List of variables
        bounds: List of [lower, upper] bounds for each variable
        degree: Degree for Handelman equations (optional, auto-computed if None)

    Returns:
        tuple: (lower_bound, upper_bound) where each is (success, value, runtime)
    """

    f_list, bound_vars = generate_f_list(variables)

    # Build substitution dictionary for bounds
    subs_dict = {}
    for i in range(len(bounds)):
        subs_dict[bound_vars[i][0]] = bounds[i][0]
        subs_dict[bound_vars[i][1]] = bounds[i][1]

    # Create bound variables
    L = sym.Symbol(f"L_{str(uuid.uuid4()).split('-')[0]}")
    U = sym.Symbol(f"U_{str(uuid.uuid4()).split('-')[0]}")

    # Handle special cases for powers and fractions (apply to both bounds)
    g_processed = g
    L_processed = L * 1
    U_processed = U * 1

    if isinstance(g, sym.core.power.Pow):
        root = int(1 / g.args[-1])
        if root > 1:
            L_processed = sym.expand(sym.Pow(L, root, evaluate=False))
            U_processed = sym.expand(sym.Pow(U, root, evaluate=False))
            g_processed = g.args[0]

    if sym.denom(g_processed) != 1:
        n, d = sym.fraction(g_processed)
        L_processed = sym.Mul(L_processed, d, evaluate=False)
        U_processed = sym.Mul(U_processed, d, evaluate=False)
        g_processed = n

    # Create expressions for bounds
    # Lower bound: g - L >= 0 (maximize L)
    # Upper bound: U - g >= 0 (minimize U)
    gL = sym.simplify(sym.expand(g_processed - L_processed))
    gU = sym.simplify(sym.expand(U_processed - g_processed))

    if degree is None:
        degree = max(sym.total_degree(gL), sym.total_degree(gU))

    logging.debug(f"Using degree={degree} for bounds computation")

    # Generate Handelman equations for lower bound constraint (g - L >= 0)
    lower_equations, _, lower_temp_vars = generate_handelman_equations(
        degree=degree, f_list=f_list, g=gL, variables=variables
    )

    # Generate Handelman equations for upper bound constraint (U - g >= 0)
    upper_equations, _, upper_temp_vars = generate_handelman_equations(
        degree=degree, f_list=f_list, g=gU, variables=variables
    )

    # Substitute bounds into equations
    lower_equations_substituted = [sym.Poly(a.subs(subs_dict)) for a in lower_equations]
    upper_equations_substituted = [sym.Poly(a.subs(subs_dict)) for a in upper_equations]

    # Build coefficient matrices for lower bound (g - L >= 0, maximize L)
    lower_coeff_matrix = []
    for a in lower_equations_substituted:
        coeff = []
        for v in [1] + lower_temp_vars + [L]:
            try:
                coeff.append(float(a.coeff_monomial(v)))
            except:
                coeff.append(0)
        lower_coeff_matrix.append(coeff)

    # Build coefficient matrices for upper bound (U - g >= 0, minimize U)
    upper_coeff_matrix = []
    for a in upper_equations_substituted:
        coeff = []
        for v in [1] + upper_temp_vars + [U]:
            try:
                coeff.append(float(a.coeff_monomial(v)))
            except:
                coeff.append(0)
        upper_coeff_matrix.append(coeff)

    # Solve for lower bound
    M_lower = np.array(lower_coeff_matrix)
    RHS_lower = (M_lower[:, :1] * -1).flatten()
    M_lower = M_lower[:, 1:]

    # Solve for upper bound
    M_upper = np.array(upper_coeff_matrix)
    RHS_upper = (M_upper[:, :1] * -1).flatten()
    M_upper = M_upper[:, 1:]

    lower_result = None
    upper_result = None

    # Solve lower bound optimization (maximize L)
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model(env=env) as m:
            lp_l_lower = m.addMVar(
                shape=len(lower_temp_vars) + 1,
                name="l_lower",
                ub=[float("inf")] * (len(lower_temp_vars) + 1),
                lb=[0] * len(lower_temp_vars) + [-float("inf")],  # Allow negative L
            )

            m.addConstr(M_lower @ lp_l_lower == RHS_lower, name="c_lower")
            m.setObjective(lp_l_lower[-1], gp.GRB.MAXIMIZE)
            m.optimize()

            if m.status == gp.GRB.OPTIMAL:
                lower_result = (True, float(lp_l_lower[-1].x), m.runtime)
            else:
                lower_result = (False, None, m.runtime)

    # Solve upper bound optimization (minimize U)
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model(env=env) as m:
            lp_l_upper = m.addMVar(
                shape=len(upper_temp_vars) + 1,
                name="l_upper",
                ub=[float("inf")] * (len(upper_temp_vars) + 1),
                lb=[0] * len(upper_temp_vars) + [0],  # U >= 0
            )

            m.addConstr(M_upper @ lp_l_upper == RHS_upper, name="c_upper")
            m.setObjective(lp_l_upper[-1], gp.GRB.MINIMIZE)
            m.optimize()

            if m.status == gp.GRB.OPTIMAL:
                upper_result = (True, float(lp_l_upper[-1].x), m.runtime)
            else:
                upper_result = (False, None, m.runtime)

    return lower_result, upper_result


def calculate_approximate_wmi(
    max_workers,
    w,
    bounds,
    S,
    variables,
    epsilon,
):

    start_time = time.time()

    # We apply Handelman below
    # The input form of Handelman is f_i>=0 => g >=0

    # Normalize the weight function
    if type(w) == str:
        w = sym.parse_expr(w, evaluate=False)

    variables = [sym.Symbol(v) for v in variables]

    ###### for psi+ ######
    has_upper_bound, upper_bound, runtime = find_upper_bound(
        g=w, bounds=bounds, variables=variables
    )

    if not has_upper_bound:
        raise Exception("Upper bound not found.")

    logging.info(f"Upper bound for weight function found: [0, {upper_bound}]")

    # We introduce a new variable
    y_symbol = sym.Symbol(f"y_{str(uuid.uuid4()).split('-')[0]}")

    y = y_symbol * 1

    # TODO: Fix this fucking shit, FUCK SYMPY
    if isinstance(w, sym.core.power.Pow):
        root = int(1 / w.args[-1])
        if root > 1:
            y = sym.expand(sym.Pow(y, root, evaluate=False))
            w = w.args[0]

    if sym.denom(w) != 1:
        n, d = sym.fraction(w)

        new_integrand = n - sym.Mul(y, d, evaluate=False)
    else:
        new_integrand = w - y

    # # TODO: add proof rules
    # if sym.denom(w)!=1:
    #     n, d = sym.fraction(w)
    #     new_integrand = n - d*y
    # else:
    #     new_integrand = w - y

    new_bounds = bounds + [[0, upper_bound]]
    new_vars = variables + [y_symbol]
    inputs = [new_integrand]

    # we convert the inputs to the form g_i>0 or g_i >=0
    if (S != True) & (S != 1):
        for exp in S:
            if isinstance(exp, sym.core.relational.Lt) or isinstance(
                exp, sym.core.relational.Le
            ):
                inputs.append(exp.rhs - exp.lhs)
            elif isinstance(exp, sym.core.relational.Gt) or isinstance(
                exp, sym.core.relational.Ge
            ):
                inputs.append(exp.lhs - exp.rhs)

    inputs = [sym.expand(i) for i in inputs]

    if upper_bound != 0:
        lower_psi_plus, upper_psi_plus, psi_plus_stats = calculate_approximate_volume(
            degree_list=[sym.total_degree(i) for i in inputs],
            max_workers=max_workers,
            inputs=inputs,
            bounds=new_bounds,
            variables=new_vars,
            threshold=epsilon,
        )
    else:
        lower_psi_plus, upper_psi_plus = 0
        psi_plus_stats = {
            "hrect_checked_num": 0,
            "total_solver_time": 0,
            "total_subs_time": 0,
        }

    logging.info(f"Result: ({lower_psi_plus},{upper_psi_plus})")

    return (
        lower_psi_plus,
        upper_psi_plus,
        {
            "hrect_checked_num": psi_plus_stats["hrect_checked_num"],
            "total_solver_time": psi_plus_stats["total_solver_time"],
            "total_subs_time": psi_plus_stats["total_subs_time"],
        },
    )


def find_bounds(g, variables, bounds, degree=None):
    """
    Simple wrapper that returns just the lower and upper bound values.

    Args:
        g: Symbolic expression to find bounds for
        variables: List of variables
        bounds: List of [lower, upper] bounds for each variable
        degree: Degree for Handelman equations (optional, auto-computed if None)

    Returns:
        tuple: (lower_bound, upper_bound) as float values, or None if optimization failed
    """
    lower_result, upper_result = find_bounds_optimized(g, variables, bounds, degree)

    lower_bound = lower_result[1] if lower_result[0] else None
    upper_bound = upper_result[1] if upper_result[0] else None

    return lower_bound, upper_bound


def check_box_assertion(
    box, assert_stmt, handelman_degree=None, use_memory=False, cache_dir=None
):
    """
    Check if a BoundedBoxDomain is inside, outside, or unknown with respect to an AssertStmt.

    This function uses Handelman's Theorem to verify whether the box satisfies the assertion
    constraint. The approach is:

    1. Convert the assertion to a polynomial inequality g(x) >= 0
    2. Use Handelman's theorem to check if:
       - The constraint is satisfied everywhere in the box (INSIDE)
       - The negation of the constraint is satisfied everywhere in the box (OUTSIDE)
       - Neither can be proven (UNKNOWN)

    According to Handelman's Theorem, given a satisfiable system Φ of linear inequalities
    that define a compact polytope, if Φ entails g(x) > 0, then g can be expressed as
    a non-negative linear combination of products of the inequalities in Φ.

    Args:
        box: BoundedBoxDomain object representing the hyperrectangle
        assert_stmt: AssertStmt object with a condition to check
        handelman_degree: Degree for Handelman equations (optional, auto-computed if None)
        use_memory: If True, enable caching of monoid generation results (default: False)
        cache_dir: Directory path for cache files (required if use_memory is True)

    Returns:
        str: 'inside' if the box satisfies the assertion,
             'outside' if the box violates the assertion,
             'unknown' if neither can be proven
    """
    # Validate that handelman_degree is provided
    if handelman_degree is None:
        raise ValueError(
            "check_box_assertion: handelman_degree must be provided (not None)"
        )

    # Get variable names early for cache key generation
    var_names = list(box.var_names)

    # Generate cache key components for runtime result caching
    assertion_hash = assert_stmt.to_hash(var_names=var_names)
    box_hash = box.to_hash()

    # Check cache immediately before any computation
    cache_key = (assertion_hash, box_hash, handelman_degree)
    if cache_key in _CHECK_BOX_ASSERTION_CACHE:
        cached_result = _CHECK_BOX_ASSERTION_CACHE[cache_key]
        logging.debug(
            f"[check_box_assertion] Cache HIT (early): returning '{cached_result}'"
        )
        return cached_result

    time_part_1 = time.time()
    # Extract the condition from the assertion
    condition = assert_stmt.condition

    # Convert condition to sympy expression
    # We need to convert the AST to a symbolic inequality
    if not isinstance(condition, ComparisonNode):
        raise ValueError("Assertion condition must be a comparison")

    # Get bounds from the box
    bounds = []
    for var in var_names:
        interval = box.intervals[box.var_names.index(var)]
        bounds.append([interval.lower, interval.upper])

    # Create sympy symbols
    variables = [sym.Symbol(v) for v in var_names]

    # Convert the comparison to a polynomial inequality g >= 0 or g > 0
    # Use the new to_sympy() method for AST nodes
    left_expr = condition.left.to_sympy()
    right_expr = condition.right.to_sympy()

    # Normalize to the form g >= 0 (for >=, >) or g > 0
    # According to Handelman, we work with g >= 0 form
    if condition.op in [">", ">="]:
        g = left_expr - right_expr
    elif condition.op in ["<", "<="]:
        g = right_expr - left_expr
    elif condition.op == "==":
        # For equality, we need both g >= 0 and -g >= 0
        # This is complex, so we'll treat it as unknown for now
        return "unknown"
    elif condition.op == "!=":
        # Inequality is also complex to handle with Handelman
        return "unknown"
    else:
        raise ValueError(f"Unsupported comparison operator: {condition.op}")

    g = sym.simplify(sym.expand(g))

    # Generate f_list for the box bounds
    f_list, bound_vars = generate_f_list(variables)

    # Check cache if use_memory is enabled
    cache_hit = False
    if use_memory and cache_dir is not None:
        # Generate cache key from assertion hash and degree
        cache_key = assert_stmt.to_hash(var_names=var_names)
        cache_filename = os.path.join(cache_dir, f"{cache_key}_{handelman_degree}.pkl")

        # Try to load from cache
        if os.path.exists(cache_filename):
            try:
                with open(cache_filename, "rb") as f:
                    cached_data = pickle.load(f)
                    pos_equations = cached_data["pos_equations"]
                    g_equations = cached_data["g_equations"]
                    temp_vars = cached_data["temp_vars"]
                    mon_basis = cached_data["mon_basis"]
                    # f_list and bound_vars must be regenerated as they are box-specific symbolic bounds
                    # Actually they are NOT box-specific, they are variable-specific
                    # But we already generated them above, so we can use them
                    cache_hit = True
                    logging.debug(
                        f"[check_box_assertion] Cache HIT: loaded from {cache_filename}"
                    )
            except Exception as e:
                logging.debug(
                    f"[check_box_assertion] Cache load failed: {e}, regenerating..."
                )
                cache_hit = False

    # Generate Handelman equations if not loaded from cache
    if not cache_hit:
        pos_equations, g_equations, temp_vars, mon_basis = gen_handelman_2(
            degree=handelman_degree, f_list=f_list, g=sym.S(0), variables=variables
        )

        # Save to cache if use_memory is enabled
        if use_memory and cache_dir is not None:
            try:
                cache_key = assert_stmt.to_hash(var_names=var_names)
                cache_filename = os.path.join(
                    cache_dir, f"{cache_key}_{handelman_degree}.pkl"
                )

                with open(cache_filename, "wb") as f:
                    pickle.dump(
                        {
                            "pos_equations": pos_equations,
                            "g_equations": g_equations,
                            "temp_vars": temp_vars,
                            "mon_basis": mon_basis,
                        },
                        f,
                    )
                logging.debug(
                    f"[check_box_assertion] Cache MISS: saved to {cache_filename}"
                )
            except Exception as e:
                logging.debug(f"[check_box_assertion] Cache save failed: {e}")

    # Print timing for part 1 (setup + Handelman basis generation)
    logging.debug(
        f"[check_box_assertion] Generate time={time.time() - time_part_1:.6f}s"
    )
    time_part_2 = time.time()

    # Build substitution dictionary for the specific box bounds
    subs_dict = {}
    for i in range(len(bounds)):
        subs_dict[bound_vars[i][0]] = bounds[i][0]
        subs_dict[bound_vars[i][1]] = bounds[i][1]

    # Substitute the box bounds into the equations
    # Handle potential issues with sympy.Poly by ensuring proper conversion
    equations_substituted = []
    for a in pos_equations:
        a_sub = a.subs(subs_dict)
        # Convert to Poly with explicit generators (temp_vars)
        try:
            poly = sym.Poly(a_sub, *temp_vars)
        except:
            # If that fails, try without explicit generators
            try:
                poly = sym.Poly(a_sub)
            except:
                # Last resort: just use the expression itself
                poly = a_sub
        equations_substituted.append(poly)

    # Extract coefficients of g
    g_exp = sym.simplify(sym.expand(g))
    g_constants = np.zeros(len(mon_basis))
    g_temp = g_exp
    for idx, mn in enumerate(mon_basis[:-1]):
        coef = g_temp.coeff(mn)
        g_constants[idx] = float(coef) if coef else 0.0
        g_temp = g_temp - coef * mn if coef else g_temp
    # Constant term
    const_term = g_temp.subs({v: 0 for v in variables})
    g_constants[-1] = float(const_term) if const_term else 0.0

    logging.debug(f"[check_box_assertion] Subs time={time.time() - time_part_2:.6f}s")
    time_part_3 = time.time()

    # Check if g >= 0 is satisfied (box is inside)
    is_inside, _ = is_feasible_g(equations_substituted, g_constants, temp_vars)

    # Check if -g >= 0 is satisfied (box is outside)
    is_outside, _ = is_feasible_g(equations_substituted, -g_constants, temp_vars)

    logging.debug(f"[check_box_assertion] Check time={time.time() - time_part_3:.6f}s")
    # Compute and print the classification for debugging/visibility
    if is_inside and not is_outside:
        _result = "inside"
    elif is_outside and not is_inside:
        _result = "outside"
    elif is_outside and is_inside:
        # If the box is degenerate in any dimension (lower == upper), treat it as a point
        # and prefer classifying it as inside.
        _result = "unknown"
        for lo, hi in bounds:
            if float(lo) == float(hi):
                _result = "inside"
                break

    else:
        _result = "unknown"

    try:
        _assertion_str = str(assert_stmt)
    except Exception:
        try:
            _assertion_str = str(condition)
        except Exception:
            _assertion_str = repr(assert_stmt)

    try:
        _box_str = str(box)
    except Exception:
        _box_str = f"vars={var_names}, bounds={bounds}"

    logging.debug(f"[check_box_assertion] assertion={_assertion_str}")
    logging.debug(f"[check_box_assertion] box={_box_str}")
    logging.debug(f"[check_box_assertion] result={_result}")

    # Store result in runtime cache before returning
    cache_key = (assertion_hash, box_hash, handelman_degree)
    _CHECK_BOX_ASSERTION_CACHE[cache_key] = _result
    logging.debug(
        f"[check_box_assertion] Cache MISS: stored result '{_result}' in cache"
    )

    # Determine the result
    return _result


if __name__ == "__main__":

    result = grid(
        max_workers=1,
        inequality="x > 0",
        bounds=[[-10, 10]],
        variables=["x"],
        threshold_hrects_num=10,
        handelman_degree=1,
    )

    logging.debug(f"Grid analysis completed!")
    logging.debug(
        f"Inside rectangles: {len(result['inside_hrects'])}:{result['inside_hrects']}"
    )
    logging.debug(
        f"Border rectangles: {len(result['border_hrects'])}: {result['border_hrects']}"
    )
    logging.debug(
        f"Outer rectangles: {len(result['outer_hrects'])}: {result['outer_hrects']}"
    )
    logging.debug(f"Total checked: {result['stats']['hrect_checked_num']}")
