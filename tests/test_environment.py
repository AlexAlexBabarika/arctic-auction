from arctic.environment import run_checks


def test_nothing_installed_is_broken():
    statuses = {name: status for name, status, _ in run_checks()}
    assert "FAIL" not in statuses.values(), statuses
    assert statuses["convex-clarabel"] == "PASS"
