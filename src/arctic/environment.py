"""Environment check: which solvers and numerical libraries work on this machine.

uv run python -m arctic.environment
"""

import sys

import numpy as np

from arctic.equilibrium import check_equilibrium
from arctic.instances import ANALYTIC_CASES
from arctic.solvers import SOLVERS, Solver

TOLERANCE = 1e-3


def check_solver(solver: Solver) -> tuple[str, str]:
    case = ANALYTIC_CASES[1]
    result = solver(case.auction)
    if result.equilibrium is None:
        detail = result.detail.strip().splitlines()[0] if result.detail else "no detail"
        return ("SKIP" if "licen" in detail.lower() else "FAIL"), detail
    report = check_equilibrium(case.auction, result.equilibrium, TOLERANCE)
    detail = f"prices = {np.round(result.equilibrium.prices, 4)}"
    if report.violations:
        return "FAIL", f"{detail}, violates {', '.join(report.violations)}"
    return "PASS", detail


def check_gurobi() -> tuple[str, str]:
    try:
        import gurobipy as gp

        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", 0)
            env.start()
            with gp.Model(env=env) as m:
                x = m.addVar(lb=0)
                y = m.addVar(lb=0)
                m.setObjective(x + y, gp.GRB.MAXIMIZE)
                m.addConstr(x + y <= 3)
                m.optimize()
                val = m.ObjVal
    except Exception as e:
        return "FAIL", f"{type(e).__name__}: {e}"
    return ("PASS" if abs(val - 3) < 1e-6 else "FAIL"), f"objective = {val}"


def check_highs() -> tuple[str, str]:
    try:
        import highspy

        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        inf = highspy.kHighsInf
        h.addVar(0, inf)
        h.addVar(0, inf)
        h.changeColCost(0, 1)
        h.changeColCost(1, 1)
        h.changeObjectiveSense(highspy.ObjSense.kMaximize)
        h.addRow(-inf, 3, 2, np.array([0, 1], dtype=np.int32), np.array([1.0, 1.0]))
        h.run()
        val = h.getInfo().objective_function_value
    except Exception as e:
        return "FAIL", f"{type(e).__name__}: {e}"
    return ("PASS" if abs(val - 3) < 1e-6 else "FAIL"), f"objective = {val}"


def check_jax() -> tuple[str, str]:
    try:
        import jax

        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp

        val = float(jax.jit(lambda x: jnp.sum(x**2))(jnp.arange(4.0)))
        device = jax.devices()[0].platform
    except Exception as e:
        return "FAIL", f"{type(e).__name__}: {e}"
    return ("PASS" if val == 14.0 else "FAIL"), f"value = {val}, device = {device}"


def run_checks() -> list[tuple[str, str, str]]:
    """(name, PASS | SKIP | FAIL, detail) for every solver and library."""
    checks = [
        (name, lambda s=solver: check_solver(s)) for name, solver in SOLVERS.items()
    ]
    checks += [("gurobi", check_gurobi), ("highs", check_highs), ("jax", check_jax)]
    return [(name, *check()) for name, check in checks]


def main() -> int:
    results = run_checks()
    for name, status, detail in results:
        print(f"[{status}] {name}: {detail}")
    return 1 if any(status == "FAIL" for _, status, _ in results) else 0


if __name__ == "__main__":
    sys.exit(main())
