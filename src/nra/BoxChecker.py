"""
NewBoxChecker - Enhanced Box Checker with Bound Computation Support

FINAL VERSION with all bug fixes
"""

import fcntl
import hashlib
import logging
import multiprocessing as mp
import os
import pickle
import tempfile
import time
from itertools import product
from queue import Empty
from typing import Dict, List, Optional, Tuple

import numpy as np
import sympy as sym
from highspy import Highs, HighsModelStatus, HighsStatus

from src.parser import AndNode, ComparisonNode, ConditionNode, OrNode

try:
    import gurobipy as gp
except Exception:
    gp = None


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================


def get_relevant_variables_from_condition(condition: ConditionNode) -> set:
    """Extract all variable names from condition (recursive for And/Or nodes)."""
    relevant_vars = set()
    if isinstance(condition, ComparisonNode):
        left_sympy = condition.left.to_sympy()
        right_sympy = condition.right.to_sympy()
        relevant_vars.update(str(s) for s in left_sympy.free_symbols)
        relevant_vars.update(str(s) for s in right_sympy.free_symbols)
    elif isinstance(condition, AndNode):
        for operand in condition.operands:
            relevant_vars.update(get_relevant_variables_from_condition(operand))
    elif isinstance(condition, OrNode):
        for operand in condition.operands:
            relevant_vars.update(get_relevant_variables_from_condition(operand))
    return relevant_vars


def get_relevant_variables_from_expression(expr_sympy: sym.Expr) -> set:
    """Extract variable names from SymPy expression."""
    return {str(s) for s in expr_sympy.free_symbols}


def compute_box_hash_for_relevant_vars(box, relevant_var_names: List[str]) -> str:
    """Compute hash for box considering only relevant variables."""
    all_var_names = list(box.var_names)
    relevant_intervals = []
    for var_name in relevant_var_names:
        idx = all_var_names.index(var_name)
        interval = box.intervals[idx]
        relevant_intervals.append(
            (var_name, float(interval.lower), float(interval.upper))
        )
    box_data = str(sorted(relevant_intervals))
    return hashlib.sha256(box_data.encode("utf-8")).hexdigest()[:16]


def compute_condition_hash(
    condition: ConditionNode, var_names: Optional[List[str]] = None
) -> str:
    """Compute unique hash for condition."""
    condition_str = condition.to_str()
    if var_names:
        hash_input = f"{condition_str}|vars:{','.join(sorted(var_names))}"
    else:
        hash_input = condition_str
    return hashlib.sha256(hash_input.encode("utf-8")).hexdigest()[:16]


def compute_expression_hash(expr_sympy: sym.Expr, var_names: List[str]) -> str:
    """Compute unique hash for expression with canonicalization."""
    expr_expanded = sym.expand(expr_sympy)
    expr_str = str(expr_expanded)
    var_str = ",".join(sorted(var_names))
    hash_input = f"{expr_str}|vars:{var_str}"
    return hashlib.sha256(hash_input.encode("utf-8")).hexdigest()[:16]


def atomic_write_pickle(filepath: str, data: dict) -> bool:
    """Atomically write pickle data using temp file + rename."""
    try:
        dir_path = os.path.dirname(filepath)
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=dir_path, delete=False, suffix=".tmp"
        ) as tmp_file:
            pickle.dump(data, tmp_file)
            tmp_path = tmp_file.name
        os.replace(tmp_path, filepath)
        return True
    except Exception as e:
        logging.warning(f"[atomic_write_pickle] Failed: {e}")
        try:
            if "tmp_path" in locals() and os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except Exception:
            pass
        return False


def safe_read_pickle_with_lock(filepath: str) -> Optional[dict]:
    """Safely read pickle file with shared lock."""
    if not os.path.exists(filepath):
        return None
    try:
        with open(filepath, "rb") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_SH)
            try:
                data = pickle.load(f)
                return data
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    except Exception as e:
        logging.warning(f"[safe_read_pickle] Failed: {e}")
        return None


# ============================================================================
# LP SOLVER ABSTRACTION
# ============================================================================


class LPSolver:
    """Abstract LP solver interface."""

    def solve_feasibility(
        self, M: np.ndarray, RHS: np.ndarray, nonneg: bool = True
    ) -> Tuple[bool, float]:
        raise NotImplementedError

    def solve_optimization(
        self, M: np.ndarray, RHS: np.ndarray, obj: np.ndarray, nonneg: bool = True
    ) -> Tuple[Optional[float], float]:
        raise NotImplementedError


class GurobiSolver(LPSolver):
    """Gurobi-based LP solver."""

    def __init__(self, verbose: bool = False):
        if gp is None:
            raise ImportError("gurobipy not available")
        self.verbose = verbose

    def solve_feasibility(
        self, M: np.ndarray, RHS: np.ndarray, nonneg: bool = True
    ) -> Tuple[bool, float]:
        start_time = time.time()
        try:
            with gp.Env(empty=True) as env:
                env.setParam("OutputFlag", 1 if self.verbose else 0)
                env.start()
                with gp.Model(env=env) as model:
                    n_vars = M.shape[1]
                    lb = 0.0 if nonneg else -gp.GRB.INFINITY
                    lp_vars = model.addMVar(
                        shape=n_vars, name="lambda", lb=lb, ub=gp.GRB.INFINITY
                    )
                    model.addConstr(M @ lp_vars == RHS, name="handelman")
                    model.setObjective(0.0, gp.GRB.MAXIMIZE)
                    model.optimize()
                    is_feasible = model.status != gp.GRB.INFEASIBLE
                    return is_feasible, time.time() - start_time
        except Exception as e:
            logging.warning(f"[GurobiSolver] Failed: {e}")
            return False, time.time() - start_time

    def solve_optimization(
        self, M: np.ndarray, RHS: np.ndarray, obj: np.ndarray, nonneg: bool = True
    ) -> Tuple[Optional[float], float]:
        start_time = time.time()
        try:
            with gp.Env(empty=True) as env:
                env.setParam("OutputFlag", 1 if self.verbose else 0)
                env.start()
                with gp.Model(env=env) as model:
                    n_vars = M.shape[1]
                    lb = 0.0 if nonneg else -gp.GRB.INFINITY
                    lp_vars = model.addMVar(
                        shape=n_vars, name="lambda", lb=lb, ub=gp.GRB.INFINITY
                    )
                    model.addConstr(M @ lp_vars == RHS, name="constraints")
                    model.setObjective(obj @ lp_vars, gp.GRB.MINIMIZE)
                    model.optimize()
                    if model.status == gp.GRB.OPTIMAL:
                        return model.objVal, time.time() - start_time
                    return None, time.time() - start_time
        except Exception as e:
            logging.warning(f"[GurobiSolver] Optimization failed: {e}")
            return None, time.time() - start_time


class HighsSolver(LPSolver):
    """HiGHS-based LP solver."""

    def __init__(self, verbose: bool = False):
        self.verbose = verbose

    def solve_feasibility(
        self, M: np.ndarray, RHS: np.ndarray, nonneg: bool = True
    ) -> Tuple[bool, float]:
        start_time = time.time()
        try:
            highs = Highs()
            highs.setOptionValue("output_flag", self.verbose)
            m, n = M.shape
            col_cost = np.zeros(n, dtype=float)
            col_lower = np.zeros(n) if nonneg else np.full(n, -1e30)
            col_upper = np.full(n, 1e30)

            highs.addCols(
                n,
                col_cost.tolist(),
                col_lower.tolist(),
                col_upper.tolist(),
                0,
                [],
                [],
                [],
            )

            for i in range(m):
                indices, values = [], []
                for j in range(n):
                    if M[i, j] != 0.0:
                        indices.append(j)
                        values.append(M[i, j])
                highs.addRow(RHS[i], RHS[i], len(indices), indices, values)

            highs.setOptionValue("presolve", "on")
            status = highs.run()
            runtime = time.time() - start_time

            if status != HighsStatus.kOk:
                return False, runtime

            model_status = highs.getModelStatus()
            is_feasible = model_status not in (
                HighsModelStatus.kInfeasible,
                HighsModelStatus.kUnboundedOrInfeasible,
            )
            return is_feasible, runtime
        except Exception as e:
            logging.warning(f"[HighsSolver] Failed: {e}")
            return False, time.time() - start_time

    def solve_optimization(
        self, M: np.ndarray, RHS: np.ndarray, obj: np.ndarray, nonneg: bool = True
    ) -> Tuple[Optional[float], float]:
        start_time = time.time()
        try:
            highs = Highs()
            highs.setOptionValue("output_flag", self.verbose)
            m, n = M.shape
            col_lower = np.zeros(n) if nonneg else np.full(n, -1e30)
            col_upper = np.full(n, 1e30)

            highs.addCols(
                n, obj.tolist(), col_lower.tolist(), col_upper.tolist(), 0, [], [], []
            )

            for i in range(m):
                indices, values = [], []
                for j in range(n):
                    if M[i, j] != 0.0:
                        indices.append(j)
                        values.append(M[i, j])
                highs.addRow(RHS[i], RHS[i], len(indices), indices, values)

            highs.setOptionValue("presolve", "on")
            status = highs.run()
            runtime = time.time() - start_time

            if status != HighsStatus.kOk:
                return None, runtime

            model_status = highs.getModelStatus()
            if model_status == HighsModelStatus.kOptimal:
                return highs.getObjectiveValue(), runtime
            return None, runtime
        except Exception as e:
            logging.warning(f"[HighsSolver] Optimization failed: {e}")
            return None, time.time() - start_time


class ORToolsSolver(LPSolver):
    """OR-Tools-based LP solver."""

    def __init__(self, verbose: bool = False):
        from ortools.linear_solver import pywraplp

        self._pywraplp = pywraplp
        self.verbose = verbose

    def solve_feasibility(
        self, M: np.ndarray, RHS: np.ndarray, nonneg: bool = True
    ) -> Tuple[bool, float]:
        pywraplp = self._pywraplp
        start_time = time.time()
        try:
            solver = pywraplp.Solver.CreateSolver("GLOP")
            if solver is None:
                raise RuntimeError("Failed to create solver")

            m, n = M.shape
            vars_ = []
            lb = 0.0 if nonneg else -solver.infinity()
            for j in range(n):
                var = solver.NumVar(lb, solver.infinity(), f"x_{j}")
                vars_.append(var)

            for i in range(m):
                ct = solver.RowConstraint(RHS[i], RHS[i], f"row_{i}")
                for j in range(n):
                    if M[i, j] != 0.0:
                        ct.SetCoefficient(vars_[j], M[i, j])

            solver.Minimize(0)
            status = solver.Solve()
            runtime = time.time() - start_time
            is_feasible = status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE)
            return is_feasible, runtime
        except Exception as e:
            logging.warning(f"[ORToolsSolver] Failed: {e}")
            return False, time.time() - start_time

    def solve_optimization(
        self, M: np.ndarray, RHS: np.ndarray, obj: np.ndarray, nonneg: bool = True
    ) -> Tuple[Optional[float], float]:
        pywraplp = self._pywraplp
        start_time = time.time()
        try:
            solver = pywraplp.Solver.CreateSolver("GLOP")
            if solver is None:
                raise RuntimeError("Failed to create solver")

            m, n = M.shape
            vars_ = []
            lb = 0.0 if nonneg else -solver.infinity()
            for j in range(n):
                var = solver.NumVar(lb, solver.infinity(), f"x_{j}")
                vars_.append(var)

            for i in range(m):
                ct = solver.RowConstraint(RHS[i], RHS[i], f"row_{i}")
                for j in range(n):
                    if M[i, j] != 0.0:
                        ct.SetCoefficient(vars_[j], M[i, j])

            objective = solver.Objective()
            for j in range(n):
                objective.SetCoefficient(vars_[j], obj[j])
            objective.SetMinimization()

            status = solver.Solve()
            runtime = time.time() - start_time
            if status == pywraplp.Solver.OPTIMAL:
                return solver.Objective().Value(), runtime
            return None, runtime
        except Exception as e:
            logging.warning(f"[ORToolsSolver] Optimization failed: {e}")
            return None, time.time() - start_time


# ============================================================================
# HANDELMAN FUNCTIONS
# ============================================================================


def generate_monoids(variables: List[sym.Symbol], degree: int) -> List[sym.Expr]:
    """Generate all monomial combinations of exact degree."""
    if degree == 0:
        return [sym.S(1)]
    monoids = set()
    combinations = product(variables, repeat=degree)
    for combo in combinations:
        monoids.add(sym.prod(combo))
    return list(monoids)


def generate_monoids_up_to_degree(
    var_list: List[sym.Expr], degree: int
) -> List[sym.Expr]:
    """Generate all monomial combinations up to degree (including degree 0)."""
    monoids = []
    for d in range(0, degree + 1):
        if d == 0:
            monoids.append(sym.S(1))
        else:
            combinations = product(var_list, repeat=d)
            for combo in combinations:
                mon = sym.prod(combo)
                if mon not in monoids:
                    monoids.append(mon)
    return monoids


def generate_f_list(
    variables: List[sym.Symbol],
) -> Tuple[List[sym.Expr], List[List[sym.Symbol]]]:
    """Generate constraint list f_i representing box bounds."""
    f_list = []
    bound_vars = []
    for var in variables:
        l_sym = sym.Symbol(f"l_{str(var)}")
        u_sym = sym.Symbol(f"u_{str(var)}")
        f_list.append(u_sym - var)
        f_list.append(var - l_sym)
        bound_vars.append([l_sym, u_sym])
    return f_list, bound_vars


def generate_handelman_equations(
    degree: int, f_list: List[sym.Expr], g: sym.Expr, variables: List[sym.Symbol]
) -> Tuple[List[sym.Expr], List[sym.Expr], List[sym.Symbol]]:
    """Generate Handelman equations for checking g >= 0 (for assertion checking)."""
    monoids = generate_monoids_up_to_degree(f_list, degree)
    temp_vars: List[sym.Symbol] = []
    for i in range(len(monoids)):
        l = sym.symbols(f"l_{i}")
        monoids[i] = monoids[i] * l
        temp_vars.append(l)

    a_pos = sym.simplify(sym.expand(sum(monoids) - g))
    pos_equations: List[sym.Expr] = []
    for d in range(degree, 0, -1):
        for mn in generate_monoids(variables, d):
            coeff = a_pos.coeff(mn)
            pos_equations.append(coeff)
            a_pos = sym.simplify(a_pos - coeff * mn)
    pos_equations.append(a_pos)

    a_neg = sym.simplify(sym.expand(sum(monoids) - (-1 * g)))
    neg_equations: List[sym.Expr] = []
    for d in range(degree, 0, -1):
        for mn in generate_monoids(variables, d):
            coeff = a_neg.coeff(mn)
            neg_equations.append(coeff)
            a_neg = sym.simplify(a_neg - coeff * mn)
    neg_equations.append(a_neg)

    return pos_equations, neg_equations, temp_vars


def generate_handelman_equations_for_bounds(
    degree: int, f_list: List[sym.Expr], g: sym.Expr, variables: List[sym.Symbol]
) -> Tuple[List[sym.Expr], List[sym.Expr], List[sym.Symbol], List[sym.Expr]]:
    """
    Generate Handelman equations for bound computation (based on original bounds.py).

    Returns:
        pos_equations: Coefficients of monomials in Handelman representation (linear in lambdas)
        g_equations: Coefficients of g in monomial basis
        temp_vars: Lambda variables
        mon_basis: Monomial basis
    """
    # Generate monoid basis
    monoids = []
    for i in range(degree + 1):
        combs = product(f_list, repeat=i)
        for combo in combs:
            if i == 0:
                mon = sym.S(1)
            else:
                mon = sym.prod(combo)
            monoids.append(mon)

    # Create lambda variables
    temp_vars = [sym.symbols(f"l_{i}") for i in range(len(monoids))]

    # Build Handelman sum: sum(lambda_i * monoid_i)
    monoid_exprs = [monoids[i] * temp_vars[i] for i in range(len(monoids))]

    a_pos = sym.simplify(sym.expand(sum(monoid_exprs)))

    # Extract coefficients of monomials (these are linear in lambdas)
    pos_equations: List[sym.Expr] = []
    mon_basis: List[sym.Expr] = []

    for d in range(degree, 0, -1):
        mons_d = generate_monoids(variables, d)
        for mn in mons_d:
            new_assert = a_pos.coeff(mn)
            pos_equations.append(new_assert)
            mon_basis.append(mn)
            a_pos = sym.simplify(a_pos - new_assert * mn)

    # Constant term
    pos_equations.append(a_pos)
    mon_basis.append(sym.S(1))

    # # Extract coefficients of g in the same monomial basis
    # g_exp = sym.simplify(sym.expand(g))
    # g_temp = g_exp
    # g_equations: List[sym.Expr] = []

    # for mn in mon_basis[:-1]:
    #     new_assert = g_temp.coeff(mn)
    #     if new_assert is None:
    #         new_assert = sym.S(0)
    #     g_equations.append(new_assert)
    #     g_temp = sym.simplify(g_temp - new_assert * mn)

    # # Constant term of g
    # const_g = g_temp.subs({v: sym.S(0) for v in variables}) if variables else g_temp
    # g_equations.append(const_g)

    # Extract coefficients of g in the same monomial basis (FIXED)
    g_exp = sym.simplify(sym.expand(g))
    g_equations: List[sym.Expr] = []

    # Create polynomial for direct coefficient extraction
    try:
        g_poly = sym.Poly(g_exp, variables) if variables else None
    except:
        g_poly = None

    for mn in mon_basis[:-1]:
        try:
            if g_poly is not None:
                # Use Poly.coeff_monomial for direct extraction ✅
                coeff = g_poly.coeff_monomial(mn)
                g_equations.append(coeff if coeff is not None else sym.S(0))
            else:
                coeff = g_exp.coeff(mn)
                g_equations.append(coeff if coeff is not None else sym.S(0))
        except:
            g_equations.append(sym.S(0))

    # Constant term (direct extraction)
    try:
        if g_poly is not None:
            const_g = g_poly.coeff_monomial(sym.S(1))
            g_equations.append(const_g if const_g is not None else sym.S(0))
        else:
            const_g = (
                g_exp.subs({v: sym.S(0) for v in variables}) if variables else g_exp
            )
            g_equations.append(const_g)
    except:
        const_g = g_exp.subs({v: sym.S(0) for v in variables}) if variables else g_exp
        g_equations.append(const_g)

    return pos_equations, g_equations, temp_vars, mon_basis


def is_feasible_lp(
    equations: List[sym.Poly],
    temp_vars: List[sym.Symbol],
    solver: LPSolver,
) -> Tuple[bool, float]:
    """Check feasibility of Handelman equations."""
    coeff_matrix: List[List[float]] = []
    for equation in equations:
        coeff_row: List[float] = []
        for v in [1] + temp_vars:
            try:
                if v == 1:
                    coeff_val = equation.as_expr().subs({var: 0 for var in temp_vars})
                else:
                    poly_vars = equation.gens
                    if v in poly_vars:
                        coeff_val = equation.coeff_monomial(v)
                    else:
                        coeff_val = 0

                if hasattr(coeff_val, "evalf"):
                    coeff_val = complex(coeff_val.evalf())
                    if coeff_val.imag == 0:
                        coeff_val = coeff_val.real
                    else:
                        coeff_val = coeff_val.real
                elif hasattr(coeff_val, "is_number") and coeff_val.is_number:
                    coeff_val = float(coeff_val)
                elif isinstance(coeff_val, (int, float)):
                    coeff_val = float(coeff_val)
                else:
                    coeff_val = 0.0

                coeff_row.append(coeff_val)
            except (TypeError, ValueError, AttributeError):
                coeff_row.append(0.0)
        coeff_matrix.append(coeff_row)

    M_full = np.array(coeff_matrix, dtype=float)
    RHS = (M_full[:, :1] * -1).flatten()
    M = M_full[:, 1:]

    return solver.solve_feasibility(M, RHS, nonneg=True)


def safe_float_convert(val) -> float:
    """Safely convert SymPy expression to float."""
    try:
        if hasattr(val, "evalf"):
            return float(val.evalf())
        elif hasattr(val, "is_number"):
            return float(val)
        else:
            return float(val)
    except Exception as e:
        raise TypeError(f"Cannot convert expression to float: {val}, error: {e}")


def solve_bounds_lp(
    pos_equations: List[sym.Expr],
    g_equations: List[sym.Expr],
    temp_vars: List[sym.Symbol],
    solver: LPSolver,
) -> Tuple[Optional[float], Optional[float], float]:
    """
    Solve LPs to compute bounds (FIXED: based on original bounds.py with error handling).
    """
    start_time = time.time()

    try:
        # Build M matrix from pos_equations
        M = np.zeros((len(pos_equations), len(temp_vars)))
        for i, eq in enumerate(pos_equations):
            try:
                p = sym.Poly(eq, temp_vars)
                for j, tv in enumerate(temp_vars):
                    try:
                        coef = p.coeff_monomial(tv)
                        M[i, j] = safe_float_convert(coef)
                    except:
                        M[i, j] = 0.0
            except Exception as e:
                logging.warning(
                    f"[solve_bounds_lp] Failed to process pos_equation {i}: {e}"
                )
                # Leave row as zeros

        # Build cg_num vector from g_equations
        cg_num = np.zeros(len(g_equations))
        for idx, coef in enumerate(g_equations):
            try:
                cg_num[idx] = safe_float_convert(coef)
            except Exception as e:
                logging.warning(
                    f"[solve_bounds_lp] Failed to convert g_equation {idx}: {coef}, error: {e}"
                )
                cg_num[idx] = 0.0

        # Split matrices
        M_non = M[:-1, :]
        const_row = M[-1, :]
        cg_non = cg_num[:-1]
        cg_const = cg_num[-1]

        # Upper bound LP: minimize -cg_non @ lambda s.t. M_non @ lambda = -cg_non
        obj_upper, _ = solver.solve_optimization(M_non, -cg_non, const_row, nonneg=True)
        if obj_upper is None:
            upper = None
        else:
            upper = obj_upper + cg_const

        # Lower bound LP: minimize cg_non @ lambda s.t. M_non @ lambda = cg_non
        obj_lower, _ = solver.solve_optimization(M_non, cg_non, const_row, nonneg=True)
        if obj_lower is None:
            lower = None
        else:
            lower = cg_const - obj_lower

        total_runtime = time.time() - start_time
        return lower, upper, total_runtime

    except Exception as e:
        logging.error(f"[solve_bounds_lp] Critical error: {e}")
        return None, None, time.time() - start_time


# ============================================================================
# DISK CACHE
# ============================================================================


class HandelmanDiskCache:
    """Manages disk-based caching for both assertion checking and bound computation."""

    def __init__(self, cache_dir: Optional[str] = None):
        self.cache_dir = cache_dir
        self._memory_cache: Dict[Tuple, dict] = {}

    def _get_cache_path(self, condition_hash: str, degree: int) -> str:
        return os.path.join(self.cache_dir, f"handelman_{condition_hash}_{degree}.pkl")

    def _get_bounds_cache_path(self, expr_hash: str, degree: int) -> str:
        return os.path.join(self.cache_dir, f"bounds_{expr_hash}_{degree}.pkl")

    def load(self, condition_hash: str, degree: int) -> Optional[dict]:
        """Load equations for assertion checking."""
        if not self.cache_dir:
            return None

        cache_key = (condition_hash, degree)
        if cache_key in self._memory_cache:
            return self._memory_cache[cache_key]

        if not os.path.exists(self.cache_dir):
            return None

        cache_path = self._get_cache_path(condition_hash, degree)
        data = safe_read_pickle_with_lock(cache_path)
        if data is not None:
            if all(k in data for k in ["pos_equations", "neg_equations", "temp_vars"]):
                self._memory_cache[cache_key] = data
                return data
            try:
                os.unlink(cache_path)
            except Exception:
                pass
        return None

    def save(
        self,
        condition_hash: str,
        degree: int,
        pos_equations: List[sym.Expr],
        neg_equations: List[sym.Expr],
        temp_vars: List[sym.Symbol],
    ) -> bool:
        """Save equations for assertion checking."""
        if not self.cache_dir:
            return False

        cache_key = (condition_hash, degree)
        data = {
            "pos_equations": pos_equations,
            "neg_equations": neg_equations,
            "temp_vars": temp_vars,
        }
        self._memory_cache[cache_key] = data

        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            cache_path = self._get_cache_path(condition_hash, degree)
            return atomic_write_pickle(cache_path, data)
        except Exception as e:
            logging.warning(f"[HandelmanCache] Save failed: {e}")
            return False

    def load_bounds_equations(self, expr_hash: str, degree: int) -> Optional[dict]:
        """Load equations for bound computation."""
        if not self.cache_dir:
            return None

        cache_key = ("bounds", expr_hash, degree)
        if cache_key in self._memory_cache:
            return self._memory_cache[cache_key]

        if not os.path.exists(self.cache_dir):
            return None

        cache_path = self._get_bounds_cache_path(expr_hash, degree)
        data = safe_read_pickle_with_lock(cache_path)
        if data is not None:
            required_keys = ["pos_equations", "g_equations", "temp_vars", "bound_vars"]
            if all(k in data for k in required_keys):
                self._memory_cache[cache_key] = data
                return data
            try:
                os.unlink(cache_path)
            except Exception:
                pass
        return None

    def save_bounds_equations(
        self,
        expr_hash: str,
        degree: int,
        pos_equations: List[sym.Expr],
        g_equations: List[sym.Expr],
        temp_vars: List[sym.Symbol],
        bound_vars: List[List[sym.Symbol]],
    ) -> bool:
        """Save equations for bound computation."""
        if not self.cache_dir:
            return False

        cache_key = ("bounds", expr_hash, degree)
        data = {
            "pos_equations": pos_equations,
            "g_equations": g_equations,
            "temp_vars": temp_vars,
            "bound_vars": bound_vars,
        }
        self._memory_cache[cache_key] = data

        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            cache_path = self._get_bounds_cache_path(expr_hash, degree)
            return atomic_write_pickle(cache_path, data)
        except Exception as e:
            logging.warning(f"[BoundsCache] Save failed: {e}")
            return False


# ============================================================================
# CHECK BOX ASSERTION
# ============================================================================


def check_box_assertion(
    box,
    condition: ConditionNode,
    handelman_degree: Optional[int] = None,
    handelman_cache: Optional[HandelmanDiskCache] = None,
    runtime_cache: Optional[Dict[Tuple, str]] = None,
    solver: Optional[LPSolver] = None,
) -> str:
    """Check if box satisfies/violates/unknown w.r.t. condition."""
    if handelman_degree is None:
        raise ValueError("handelman_degree must be provided")
    if solver is None:
        raise ValueError("LPSolver instance required")

    relevant_var_names_set = get_relevant_variables_from_condition(condition)
    all_var_names = list(box.var_names)
    relevant_var_names = [v for v in all_var_names if v in relevant_var_names_set]
    relevant_variables = [sym.Symbol(name) for name in relevant_var_names]

    condition_hash = compute_condition_hash(condition, relevant_var_names)
    box_hash = compute_box_hash_for_relevant_vars(box, relevant_var_names)

    runtime_cache_key = (box_hash, condition_hash, handelman_degree)
    if runtime_cache is not None and runtime_cache_key in runtime_cache:
        return runtime_cache[runtime_cache_key]

    if isinstance(condition, AndNode):
        conjunct_results = []
        for conjunct in condition.operands:
            result = check_box_assertion(
                box, conjunct, handelman_degree, handelman_cache, runtime_cache, solver
            )
            conjunct_results.append(result)
            if result == "outside":
                if runtime_cache is not None:
                    runtime_cache[runtime_cache_key] = "outside"
                return "outside"

        result = "inside" if all(r == "inside" for r in conjunct_results) else "unknown"
        if runtime_cache is not None:
            runtime_cache[runtime_cache_key] = result
        return result

    if isinstance(condition, OrNode):
        disjunct_results = []
        for disjunct in condition.operands:
            result = check_box_assertion(
                box, disjunct, handelman_degree, handelman_cache, runtime_cache, solver
            )
            disjunct_results.append(result)
            if result == "inside":
                if runtime_cache is not None:
                    runtime_cache[runtime_cache_key] = "inside"
                return "inside"

        result = (
            "outside" if all(r == "outside" for r in disjunct_results) else "unknown"
        )
        if runtime_cache is not None:
            runtime_cache[runtime_cache_key] = result
        return result

    if not isinstance(condition, ComparisonNode):
        return "unknown"

    if box.is_point():
        subs_dict = {
            sym.Symbol(var): float(interval.lower)
            for var, interval in zip(all_var_names, box.intervals)
        }
        left_val = float(condition.left.to_sympy().subs(subs_dict).evalf())
        right_val = float(condition.right.to_sympy().subs(subs_dict).evalf())

        if condition.op in ["<", "<="]:
            satisfied = (
                left_val <= right_val if condition.op == "<=" else left_val < right_val
            )
        elif condition.op in [">", ">="]:
            satisfied = (
                left_val >= right_val if condition.op == ">=" else left_val > right_val
            )
        elif condition.op == "==":
            satisfied = left_val == right_val
        else:
            raise ValueError(f"Unsupported operator: {condition.op}")

        result = "inside" if satisfied else "outside"
        if runtime_cache is not None:
            runtime_cache[runtime_cache_key] = result
        return result

    left_expr = condition.left.to_sympy()
    right_expr = condition.right.to_sympy()
    if condition.op in ["<", "<="]:
        g = right_expr - left_expr
    elif condition.op in [">", ">="]:
        g = left_expr - right_expr
    elif condition.op == "==":
        return "unknown"
    else:
        raise ValueError(f"Unsupported operator: {condition.op}")

    g = sym.simplify(sym.expand(g))
    f_list, bound_vars = generate_f_list(relevant_variables)

    handelman_data = None
    if handelman_cache is not None:
        handelman_data = handelman_cache.load(condition_hash, handelman_degree)

    if handelman_data is not None:
        pos_equations = handelman_data["pos_equations"]
        neg_equations = handelman_data["neg_equations"]
        temp_vars = handelman_data["temp_vars"]
    else:
        pos_equations, neg_equations, temp_vars = generate_handelman_equations(
            degree=handelman_degree, f_list=f_list, g=g, variables=relevant_variables
        )
        if handelman_cache is not None:
            handelman_cache.save(
                condition_hash,
                handelman_degree,
                pos_equations,
                neg_equations,
                temp_vars,
            )

    subs_dict = {}
    for i, var_name in enumerate(relevant_var_names):
        idx_in_box = all_var_names.index(var_name)
        interval = box.intervals[idx_in_box]
        subs_dict[bound_vars[i][0]] = interval.lower
        subs_dict[bound_vars[i][1]] = interval.upper

    pos_eqs_sub = [
        sym.Poly(eq.subs(subs_dict)) if hasattr(eq, "subs") else sym.Poly(eq)
        for eq in pos_equations
    ]
    neg_eqs_sub = [
        sym.Poly(eq.subs(subs_dict)) if hasattr(eq, "subs") else sym.Poly(eq)
        for eq in neg_equations
    ]

    is_inside, _ = is_feasible_lp(pos_eqs_sub, temp_vars, solver=solver)
    is_outside, _ = is_feasible_lp(neg_eqs_sub, temp_vars, solver=solver)

    if is_inside and not is_outside:
        result = "inside"
    elif is_outside and not is_inside:
        result = "outside"
    elif is_inside and is_outside:
        result = "outside" if condition.op in ["<", ">"] else "inside"
    else:
        result = "unknown"

    if runtime_cache is not None:
        runtime_cache[runtime_cache_key] = result

    return result


# ============================================================================
# COMPUTE BOUNDS
# ============================================================================


def compute_bounds_on_box(
    box,
    expr_sympy: sym.Expr,
    degree: int,
    handelman_cache: Optional[HandelmanDiskCache] = None,
    runtime_cache: Optional[Dict[Tuple, Tuple[float, float]]] = None,
    solver: Optional[LPSolver] = None,
) -> Tuple[Optional[float], Optional[float]]:
    """Compute tight lower and upper bounds for expression over box."""
    if solver is None:
        raise ValueError("LPSolver instance required")

    relevant_var_names_set = get_relevant_variables_from_expression(expr_sympy)
    all_var_names = list(box.var_names)
    relevant_var_names = [v for v in all_var_names if v in relevant_var_names_set]
    relevant_variables = [sym.Symbol(name) for name in relevant_var_names]

    if not relevant_variables:
        try:
            val = float(expr_sympy.evalf())
            return (val, val)
        except:
            return (None, None)

    expr_hash = compute_expression_hash(expr_sympy, relevant_var_names)
    box_hash = compute_box_hash_for_relevant_vars(box, relevant_var_names)

    runtime_cache_key = (box_hash, expr_hash, degree)
    if runtime_cache is not None and runtime_cache_key in runtime_cache:
        return runtime_cache[runtime_cache_key]

    if box.is_point():
        subs_dict = {
            sym.Symbol(var): float(interval.lower)
            for var, interval in zip(all_var_names, box.intervals)
        }
        try:
            val = float(expr_sympy.subs(subs_dict).evalf())
            if runtime_cache is not None:
                runtime_cache[runtime_cache_key] = (val, val)
            return (val, val)
        except:
            pass

    f_list, bound_vars = generate_f_list(relevant_variables)

    bounds_data = None
    if handelman_cache is not None:
        bounds_data = handelman_cache.load_bounds_equations(expr_hash, degree)

    if bounds_data is not None:
        pos_equations = bounds_data["pos_equations"]
        g_equations = bounds_data["g_equations"]
        temp_vars = bounds_data["temp_vars"]
        bound_vars_cached = bounds_data["bound_vars"]
    else:
        pos_equations, g_equations, temp_vars, _ = (
            generate_handelman_equations_for_bounds(
                degree=degree, f_list=f_list, g=expr_sympy, variables=relevant_variables
            )
        )
        if handelman_cache is not None:
            handelman_cache.save_bounds_equations(
                expr_hash, degree, pos_equations, g_equations, temp_vars, bound_vars
            )
        bound_vars_cached = bound_vars

    subs_dict = {}
    for i, var_name in enumerate(relevant_var_names):
        idx_in_box = all_var_names.index(var_name)
        interval = box.intervals[idx_in_box]
        subs_dict[bound_vars_cached[i][0]] = interval.lower
        subs_dict[bound_vars_cached[i][1]] = interval.upper

    pos_eqs_sub = [eq.subs(subs_dict) for eq in pos_equations]
    g_eqs_sub = [eq.subs(subs_dict) for eq in g_equations]

    lower, upper, _ = solve_bounds_lp(pos_eqs_sub, g_eqs_sub, temp_vars, solver)

    if lower is not None and upper is not None:
        if lower > upper:
            lower, upper = upper, lower

    result = (lower, upper)
    if runtime_cache is not None:
        runtime_cache[runtime_cache_key] = result

    return result


# ============================================================================
# WORKER PROCESS
# ============================================================================


class Checker(mp.Process):
    """Worker process handling both assertion checking and bound computation."""

    def __init__(
        self,
        worker_id: int,
        task_queue: mp.Queue,
        result_queue: mp.Queue,
        cache_dir: Optional[str],
        solver: LPSolver,
    ):
        super().__init__()
        self.worker_id = worker_id
        self.task_queue = task_queue
        self.result_queue = result_queue
        self.cache_dir = cache_dir
        self.solver = solver
        self.daemon = False

        self.runtime_cache: Dict[Tuple, str] = {}
        self.bounds_runtime_cache: Dict[Tuple, Tuple[float, float]] = {}
        self.handelman_cache = HandelmanDiskCache(cache_dir)

    def run(self):
        """Process tasks from queue until stop signal."""
        logging.info(f"[Checker-{self.worker_id}] Started")

        while True:
            try:
                task = self.task_queue.get(timeout=1)
                if task is None:
                    logging.info(f"[Checker-{self.worker_id}] Received stop signal")
                    break

                task_type = task[0]
                start_time = time.time()

                if task_type == "check":
                    _, task_id, box, condition, degree = task
                    try:
                        result = check_box_assertion(
                            box=box,
                            condition=condition,
                            handelman_degree=degree,
                            handelman_cache=self.handelman_cache,
                            runtime_cache=self.runtime_cache,
                            solver=self.solver,
                        )
                    except Exception as e:
                        logging.error(f"[Checker-{self.worker_id}] Error: {e}")
                        result = "unknown"

                    elapsed = time.time() - start_time
                    self.result_queue.put(("check", task_id, result, elapsed))

                elif task_type == "bounds":
                    _, task_id, box, expr_sympy, degree = task
                    try:
                        result = compute_bounds_on_box(
                            box=box,
                            expr_sympy=expr_sympy,
                            degree=degree,
                            handelman_cache=self.handelman_cache,
                            runtime_cache=self.bounds_runtime_cache,
                            solver=self.solver,
                        )
                    except Exception as e:
                        logging.error(f"[Checker-{self.worker_id}] Bounds error: {e}")
                        result = (None, None)

                    elapsed = time.time() - start_time
                    self.result_queue.put(("bounds", task_id, result, elapsed))

                else:
                    logging.warning(
                        f"[Checker-{self.worker_id}] Unknown task type: {task_type}"
                    )

            except Empty:
                continue
            except Exception as e:
                logging.error(f"[Checker-{self.worker_id}] Unexpected error: {e}")

        logging.info(f"[Checker-{self.worker_id}] Stopped")


# ============================================================================
# BOX CHECKER MANAGER
# ============================================================================


class BoxChecker:
    """Manager coordinating multiple worker processes."""

    def __init__(
        self,
        max_workers: int,
        solver: LPSolver,
        cache_dir: Optional[str] = None,
    ):
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")

        self.max_workers = max_workers
        self.solver = solver
        self.cache_dir = cache_dir
        self.task_queue = mp.Queue()
        self.result_queue = mp.Queue()
        self.workers: List[Checker] = []

        for i in range(max_workers):
            worker = Checker(
                worker_id=i,
                task_queue=self.task_queue,
                result_queue=self.result_queue,
                cache_dir=self.cache_dir,
                solver=self.solver,
            )
            worker.start()
            self.workers.append(worker)

        logging.info(f"[BoxChecker] Started {max_workers} worker processes")
        self.task_counter = 0

    def check_box(
        self,
        box,
        condition: ConditionNode,
        handelman_degree: Optional[int] = None,
    ) -> str:
        """Check single box against condition."""
        if handelman_degree is None:
            raise ValueError("handelman_degree must be provided")

        task_id = self.task_counter
        self.task_counter += 1
        task = ("check", task_id, box, condition, handelman_degree)
        self.task_queue.put(task)

        while True:
            try:
                task_type, result_id, result, elapsed = self.result_queue.get(
                    timeout=600
                )
                if task_type == "check" and result_id == task_id:
                    return result
                else:
                    self.result_queue.put((task_type, result_id, result, elapsed))
            except Empty:
                logging.warning(f"[BoxChecker] Timeout for task {task_id}")
                return "unknown"

    def check_boxes(
        self,
        boxes,
        condition: ConditionNode,
        handelman_degree: Optional[int] = None,
    ) -> List[Tuple[str, float]]:
        """Check multiple boxes in parallel."""
        if handelman_degree is None:
            raise ValueError("handelman_degree must be provided")

        tasks = []
        for box in boxes:
            task_id = self.task_counter
            self.task_counter += 1
            task = ("check", task_id, box, condition, handelman_degree)
            tasks.append(task_id)
            self.task_queue.put(task)

        results: List[Tuple[int, str, float]] = []
        for _ in range(len(tasks)):
            try:
                task_type, result_id, result, elapsed = self.result_queue.get(
                    timeout=600
                )
                if task_type == "check":
                    results.append((result_id, result, elapsed))
            except Empty:
                results.append((-1, "unknown", 0.0))

        results.sort(key=lambda x: x[0])
        return [(result, elapsed) for _, result, elapsed in results]

    def compute_bounds(
        self,
        box,
        expr_sympy: sym.Expr,
        degree: int,
    ) -> Tuple[Optional[float], Optional[float]]:
        """Compute bounds for single box-expression pair."""
        task_id = self.task_counter
        self.task_counter += 1
        task = ("bounds", task_id, box, expr_sympy, degree)
        self.task_queue.put(task)

        while True:
            try:
                task_type, result_id, result, elapsed = self.result_queue.get(
                    timeout=600
                )
                if task_type == "bounds" and result_id == task_id:
                    return result
                else:
                    self.result_queue.put((task_type, result_id, result, elapsed))
            except Empty:
                logging.warning(f"[BoxChecker] Bounds timeout for task {task_id}")
                return (None, None)

    def compute_bounds_batch(
        self,
        boxes,
        expr_sympy: sym.Expr,
        degree: int,
    ) -> List[Tuple[Optional[float], Optional[float]]]:
        """Compute bounds for multiple boxes with same expression (parallel)."""
        tasks = []
        for box in boxes:
            task_id = self.task_counter
            self.task_counter += 1
            task = ("bounds", task_id, box, expr_sympy, degree)
            tasks.append(task_id)
            self.task_queue.put(task)

        results: List[Tuple[int, Tuple[float, float], float]] = []
        for _ in range(len(tasks)):
            try:
                task_type, result_id, result, elapsed = self.result_queue.get(
                    timeout=600
                )
                if task_type == "bounds":
                    results.append((result_id, result, elapsed))
            except Empty:
                results.append((-1, (None, None), 0.0))

        results.sort(key=lambda x: x[0])
        return [result for _, result, _ in results]

    def shutdown(self):
        """Shutdown all worker processes gracefully."""
        logging.info(f"[BoxChecker] Shutting down {len(self.workers)} workers...")
        for _ in self.workers:
            self.task_queue.put(None)

        for worker in self.workers:
            worker.join(timeout=5)
            if worker.is_alive():
                logging.warning(
                    f"[BoxChecker] Worker {worker.worker_id} terminating..."
                )
                worker.terminate()

        logging.info("[BoxChecker] All workers stopped")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()
        return False


# ============================================================================
# UTILITY
# ============================================================================


def estimate_optimal_workers() -> int:
    """Estimate optimal number of workers based on CPU count."""
    try:
        cpu_count = mp.cpu_count()
        return max(1, cpu_count - 1)
    except Exception:
        return 4
        return 4
