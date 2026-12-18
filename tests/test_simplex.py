"""Checks the Simplex solver against known answers (also verified with scipy.optimize.linprog).

Run from the repository root: python -m unittest discover -s tests
Streamlit is replaced by a stub that records st.success / st.error, so no browser is needed.
"""
import importlib.util
import re
import sys
import types
import unittest
from pathlib import Path

LOG = []


class _Any:
    def __getattr__(self, name):
        return _noop

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _noop(*args, **kwargs):
    return _Any()


_st = types.ModuleType("streamlit")
_st.__getattr__ = lambda name: _noop
_st.success = lambda msg, *a, **k: LOG.append(("ok", msg))
_st.error = lambda msg, *a, **k: LOG.append(("error", msg))
sys.modules["streamlit"] = _st

_spec = importlib.util.spec_from_file_location("lp_app", Path(__file__).resolve().parent.parent / "app (1).py")
app = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(app)


def solve(c, rows, types_, sense):
    LOG.clear()
    app.SimplexSolver(c, rows, types_, sense).solve()
    kind, msg = LOG[-1]
    if kind == "error":
        return kind, None
    return kind, float(re.search(r"`(-?[\d.]+)`", msg).group(1))


class SimplexTest(unittest.TestCase):
    def assertOptimum(self, result, z):
        self.assertEqual(result[0], "ok")
        self.assertAlmostEqual(result[1], z, places=3)

    def test_readme_example_b_max_with_le_constraints(self):
        self.assertOptimum(solve([2, 4, 1, 1], [[1, 3, 0, 1, 4], [2, 1, 0, 0, 3], [0, 1, 4, 1, 3]],
                                 ["<=", "<=", "<="], "Maximization"), 6.5)

    def test_readme_example_a_min_with_ge_constraints(self):
        # Big-M path: three >= constraints, so three artificial variables
        self.assertOptimum(solve([2, 3], [[1, 1, 6], [2, 1, 7], [1, 4, 8]],
                                 [">=", ">=", ">="], "Minimization"), 38 / 3)

    def test_min_with_mixed_constraints(self):
        self.assertOptimum(solve([1, 1], [[1, 1, 4], [1, 0, 3]], [">=", "<="], "Minimization"), 4)

    def test_max_with_ge_constraint(self):
        self.assertOptimum(solve([1, 1], [[1, 1, 2], [1, 0, 3], [0, 1, 3]], [">=", "<=", "<="], "Maximization"), 6)

    def test_equality_constraint(self):
        self.assertOptimum(solve([2, 3], [[1, 1, 4], [1, 0, 3]], ["=", "<="], "Minimization"), 9)

    def test_infeasible_problem_is_reported(self):
        kind, _ = solve([1, 1], [[1, 1, 1], [1, 1, 3]], ["<=", ">="], "Maximization")
        self.assertEqual(kind, "error")


if __name__ == "__main__":
    unittest.main()
