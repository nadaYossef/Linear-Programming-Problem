# Linear Programming Solver

An interactive Streamlit app that explains two methods for solving linear optimization problems with nonnegative variables.

| Method | Inputs | Output |
| --- | --- | --- |
| Graphical | Two variables | Constraint lines, feasible region, corner points, and the best feasible point |
| Simplex | Two or more variables | Tableau iterations, pivot choices, and the final objective and variable values |

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run "app (1).py"
```

Tests (no browser needed; Streamlit is stubbed):

```bash
python -m unittest discover -s tests -v
```

In the sidebar, choose a method and whether to maximize or minimize. Enter the number of constraints, then enter the objective coefficients and each constraint’s coefficients, inequality type, and right-hand side. Select **Solve LP**. Review all coefficients after switching methods because some inputs can carry over.

## Worked examples

### Graphical minimization

Minimize `2x₁ + 3x₂` subject to `x₁ + x₂ ≥ 6`, `2x₁ + x₂ ≥ 7`, and `x₁ + 4x₂ ≥ 8`. The optimum is **x₁ = 5⅓, x₂ = ⅔**, with **Z ≈ 12.67**. The app plots the feasible corner points and highlights the optimum.

![Optimal point from the worked graphical example](linear-optimal-plot.svg)

### Simplex maximization

Maximize `2x₁ + 4x₂ + x₃ + x₄` subject to these constraints.

| x₁ | x₂ | x₃ | x₄ | Type | RHS |
| ---: | ---: | ---: | ---: | :---: | ---: |
| 1 | 3 | 0 | 1 | ≤ | 4 |
| 2 | 1 | 0 | 0 | ≤ | 3 |
| 0 | 1 | 4 | 1 | ≤ | 3 |

The optimum is **(1, 1, 0.5, 0)**, with **Z = 6.50**.

The objective values above agree with an independent SciPy solve. The graphical plot uses a finite viewing window.

## Tests and a fix

`tests/test_simplex.py` checks the Simplex solver on six problems with known answers: both examples above (Example A through the Simplex path, which needs three artificial variables), three problems mixing `≥`, `≤` and `=` constraints, and an infeasible problem.

Writing these tests found a sign error in the Big-M path, now fixed. The penalty for an artificial variable was entered in the Z-row as `-M` instead of `+M`, so any problem with a `≥` or `=` constraint was reported as unbounded or infeasible. The two examples in the first version of this README did not exercise that path, which is how the error went unnoticed. All six tests pass after the fix.

![Simplex final solution](Simplex%20methods/7.png)

## Reading the results

The graphical view draws each constraint boundary, shades the feasible region within the plot, and evaluates feasible intersections against the objective. The simplex view shows the initial tableau, the entering and leaving variables at each pivot, and the resulting variable values. The app uses the Big-M approach when artificial variables are needed.

Enter each variable's coefficient in the same order throughout. For example, enter `1, 0, 4, 1` for an expression with no second-variable term. The app assumes all decision variables are nonnegative and normalizes constraints with negative right-hand sides before solving.

| Repository item | Purpose |
| --- | --- |
| `app (1).py` | Streamlit interface and both solvers |
| `tests/test_simplex.py` | Six Simplex checks with known answers |
| `requirements.txt` | Python dependencies |
| `Graphical Method/` | Supplementary graphical-method material |
| `Simplex methods/` | Supplementary simplex-method material |
| `linear-optimal-plot.svg` | Plot for the graphical minimization example above |

This is an educational solver. Known limits:

- The graphical method evaluates the corner points inside its fixed viewing window, so it does not detect an unbounded maximization (for example `max x + y` with only `x - y ≤ 1` returns a finite corner) and can miss an optimum outside the window.
- The Simplex method uses the most-negative-coefficient rule without Bland's rule, so it can cycle on degenerate problems, and it reports one optimum when several exist.
- `M = 10000` is fixed; very large or very small coefficients can cause numerical trouble (two-phase Simplex avoids this).

Check feasibility and the original objective when interpreting a new result. For real problems use `scipy.optimize.linprog`, PuLP or OR-Tools.
