<p align="center">
    <img src="assets/freire1-2x2-collage.png" alt="freire1 tool comparison collage" width="100%" />
</p>

# PolyAbs: Parallel Abstract Interpretation for Polynomial Programs with Range Bound Assertions

[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**PolyAbs** is a static verification tool for polynomial programs based on abstract interpretation. It proves range-bound assertions (e.g., `x ∈ [-20, -4] ∪ [4, 20]`) by computing over-approximations of reachable states as powersets of hyper-rectangles (boxes). Key technical contributions include novel abstract transformers and refinement operators that more precisely account for the semantics of polynomial assignments and guards, while supporting parallelization and efficient implementation. This is achieved by leveraging Farkas' Lemma and Handelman's Theorem, and by exploiting geometric properties of unions of hyper-rectangles.

The analysis runs in two phases:

1. **Phase 1 — Widening:** computes a sound over-approximation of the reachable set by iterating the transfer functions with widening until a fixpoint is reached.
2. **Phase 2 — Narrowing:** refines the result to reduce over-approximation, improving precision without losing soundness.

Preprint: [https://hal.science/hal-05616940v1](https://hal.science/hal-05616940v1).
CAV 2026 artifact evaluation: [https://doi.org/10.5281/zenodo.19764229](https://doi.org/10.5281/zenodo.19764229).


---
## Installation

PolyAbs can be set up either from the repository's Dockerfile or in a local Python virtual environment.

### Option 1: Docker

Build the image from the provided Dockerfile:

```bash
docker build -t polyabs:latest .
```

Then start a shell in the container with the repository mounted in `/workspace`:

```bash
docker run --rm -it -u "$(id -u):$(id -g)" -e HOME=/home/vscode -v "$PWD":/workspace -w /workspace polyabs:latest bash
```

Inside the container, run the interpreter commands shown below.

### Option 2: Local `.venv`

Create and activate a virtual environment in the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Debian/Ubuntu, `python3 -m venv` requires the `python3-venv` package.


---
## Writing a Program

Programs are written in a simple NRA (Nonlinear Real Arithmetic) language. The grammar is defined in [`grammar.lark`](grammar.lark).

```
@vars   [x, y]          // variable names (ordered)
@bounds [[-10,10],[-10,10]]   // global bounding box (one interval per var)
@init   {[[-1,1],[-1,1]]}     // initial abstract state (powerset of boxes)

while (x*x + y*y < 4) {
    x = x + y
    y = y - x
}

assert({[[-10,-2],[2,10]]})   // assertion: powerset of boxes
```

Key constructs:

| Construct | Syntax |
|---|---|
| Variable declaration | `@vars [x, y, ...]` |
| Global bounds | `@bounds [[lo,hi], ...]` |
| Initial state | `@init { [[lo,hi],...], ... }` |
| While loop | `while (cond) { ... }` |
| If / if-else | `if (cond) { ... } else { ... }` |
| Assertion | `assert(powerset)` or `assert(comparison)` |
| Interval constant | `[lo, hi]` |
| Powerset constant | `{ [[...]], [[...]] }` |

Conditions support `<`, `<=`, `==`, `!=`, `>=`, `>`, `&&`, `||`, and arbitrary polynomial expressions over declared variables.

---

## Running PolyAbs

After installing via Docker or `.venv`, run the interpreter from the repository root:

```bash
python main.py interpret -i <program.txt> -c <config.ini> [-o <output_dir>]
```

This runs the two-phase abstract interpreter and checks all assertions. Results are written to `<output_dir>/expr_<name>_<timestamp>/`:

| File | Content |
|---|---|
| `assertion_<id>.csv` | Per-box assertion results (`inside` / `outside` / `unknown`) |
| `phase1_states.csv` | Abstract state at each CFG node after Phase 1 |
| `phase2_states.csv` | Abstract state after Phase 2 (narrowing) |
| `stats_<name>.csv` | Per-iteration timing and box counts |

---

## Example: `motivation`

**Program** ([`benchmarks/motivation/motivation.txt`](benchmarks/motivation/motivation.txt)):

```
@vars   [x]
@bounds [[-20, 20]]
@init    {[[-1,1]]}

while ((x*x) < 16) {
    if(x>=0)
    {
        x = x + 1
    }
    else
    {
        x = x - 1
    }
}

assert({[[-20,-4]],[[4,20]]})
```

**Run:**

From the repository root after activating your local `.venv`:

```bash
source .venv/bin/activate
python main.py interpret -i benchmarks/motivation/motivation.txt \
                         -c benchmarks/motivation/config.server.ini \
                         -o ./out
```

Or, with Docker:

```bash
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/home/vscode -v "$PWD":/workspace -w /workspace polyabs:latest bash -lc 'python main.py interpret -i benchmarks/motivation/motivation.txt -c benchmarks/motivation/config.server.ini -o /tmp/out'
```

The command above was verified during this update. It exited with `0`, wrote its results to `/tmp/out/expr_motivation_2026_06_18__08_59_20/`, and produced `assertion_10.csv` with both reachable boxes marked `inside`.

**`assertion_10.csv`** (all program states satisfy the assertion):

```
assertion_node_id,assertion_condition,result,x_lower,x_upper
10,"{[[-20, -4]], [[4, 20]]}",inside,4.0,4.0
10,"{[[-20, -4]], [[4, 20]]}",inside,-4.0,-4.0
```

Both reachable boxes (`x ∈ [4,4]` and `x ∈ [-4,-4]`) are classified `inside` the asserted set, so the assertion is **verified**.

---

## Configuration (`config.server.ini`)

```ini
[interpreter]
semantics = grid                          # 'grid' (Handelman) or 'nodet' (conservative box)
apply_widening = true                     # Phase 1 widening
apply_narrowing = true                    # Phase 2 narrowing
max_phase1_iteration = 200               # widening iteration budget
max_phase2_iteration = 100               # narrowing iteration budget
max_post_phase_iteration = 20            # extra stabilisation iterations (0 to disable)
max_workers = 16                         # parallel worker processes
k_collapsor = 10                         # max disjuncts before collapsing (empty = unlimited)

[grid]
handelman_polynomial_degree = 3          # degree of Handelman certificates
epsilon = 0.1                            # split threshold (0.0 to disable)
max_guard_box_refinement_count_per_iteration = 1
max_assertion_refinement_count_per_iteration = 0
solver = highs                           # LP solver: 'highs', 'ortools', 'gurobi'
rounding_digits = 4                      # bound rounding (empty to disable)
split_on_largest_dimension_only = true   # splitting strategy

[util]
save_cfg_as_dot = true                   # write CFG as .dot file
cache_dir = cache                        # LP result cache (relative to output)
log_level = ERROR                        # DEBUG / INFO / WARNING / ERROR
```

**`semantics`** selects the transfer function strategy:
- `grid` — Handelman linearization; tight bounds on nonlinear expressions using LP.
- `nodet` — conservative: nonlinear expressions are widened to the full variable range (faster, less precise).

**`solver`** selects the LP backend used by `BoxChecker` and the grid semantics. `highs` and `ortools` are open-source and always available; `gurobi` requires a license but is faster for large problems.

---

## Extending PolyAbs

### Add a new abstract domain

Subclass `AbstractDomain` in [`src/domains/abstract_domain.py`](src/domains/abstract_domain.py):

```python
from src.domains.abstract_domain import AbstractDomain

class MyDomain(AbstractDomain):
    def join(self, other): ...
    def meet(self, other): ...
    def widen(self, other): ...
    def narrow(self, other): ...
    def is_bottom(self): ...
    def is_top(self): ...
    def subseteq(self, other): ...
    def add(self, other): ...
    def sub(self, other): ...
    def mul(self, other): ...
```

Then pair it with a custom semantics (see below) and pass it to `AbstractInterpreter`.

The existing powerset lifting ([`src/domains/powerset_domain.py`](src/domains/powerset_domain.py)) is generic over any base domain `T`. You can reuse it directly to promote your single-box domain to a disjunctive domain without rewriting the join/widen/parallel-narrowing logic.

### Add or swap semantics

Subclass `AbstractSemantic` in [`src/semantics/abstract_semantic.py`](src/semantics/abstract_semantic.py):

```python
from src.semantics.abstract_semantic import AbstractSemantic

class MySemantics(AbstractSemantic):
    def evaluate_guard(self, domain, guard, node, succ_edges): ...
    def evaluate_assignment(self, domain, stmt, node, succ_edges): ...
    def check_assertion(self, domain, condition): ...
```

Two concrete implementations are already provided and can serve as starting points:

- [`PowerSetBoundedBoxAbstractSemantic`](src/semantics/power_set_bounded_box_abstract_semantics.py) — standard interval arithmetic lifted over powersets.
- [`PowerSetBoundedBoxAbstractSemanticWithNodet`](src/semantics/power_set_bounded_box_abstract_semantics_nodet.py) — same, but nonlinear sub-expressions are conservatively widened to the global bound (the classical box/interval domain behaviour).
- [`PowerSetBoundedBoxAbstractSemanticWithGrid`](src/semantics/power_set_bounded_box_abstract_semantics_grid.py) — extends the base with Handelman linearization for tight nonlinear bounds.

Since all three share the same powerset-lifted `evaluate_guard` / `evaluate_assignment` skeleton, you can mix the base class and override only the expression-evaluation method (`_eval_expr_on_single_box`) to plug in a different approximation strategy.

Pass your semantics to `AbstractInterpreter` via the `semantic=` argument in [`main.py`](main.py).

### Use `BoxChecker` as a standalone tool

[`src/nra/BoxChecker.py`](src/nra/BoxChecker.py) classifies a hyper-rectangle (box) with respect to a polynomial condition as **INSIDE**, **OUTSIDE**, or **UNKNOWN**, using Handelman's theorem and LP. It has no dependency on the abstract interpreter and can be used independently:

```python
from src.nra.BoxChecker import BoxChecker, HighsSolver, ORToolsSolver, GurobiSolver

solver = HighsSolver()          # or ORToolsSolver() / GurobiSolver()
checker = BoxChecker(
    var_names=["x", "y"],
    globals_by_var={"x": (-10.0, 10.0), "y": (-10.0, 10.0)},
    solver=solver,
    handelman_degree=3,
)
# condition is a parsed ConditionNode (from src.parser)
result = checker.check(box, condition)  # returns "inside" / "outside" / "unknown"
```

The LP solver is injected at construction time, so you can swap `HighsSolver`, `ORToolsSolver`, and `GurobiSolver` without changing any other code — or implement your own by subclassing `LPSolver`.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.


