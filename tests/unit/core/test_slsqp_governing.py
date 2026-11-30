from types import SimpleNamespace

import numpy as np
import pytest

from process.core.data_structure.base import DataStructure
from process.core.solver.solver import ScipySLSQP


def test_stage_three_includes_helium_ash_equality(monkeypatch):
    data = DataStructure()
    data.numerics.icc[:4] = [2, 62, 93, 30]
    solver = ScipySLSQP(data=data)
    solver.set_constraints(m=4, meq=3)

    def evaluate(_x, *, equality_only=False):
        assert equality_only
        assert 62 in solver._active_constraint_ids()[: solver.meq]
        return 0.0, np.array([0.0, 0.2, 0.0])

    monkeypatch.setattr(solver, "_evaluate", evaluate)
    assert solver._residual(np.ones(1)) == pytest.approx(0.2 / np.sqrt(3))
    assert solver._metrics(np.array([0.0, 0.2, 0.0, 0.0]), meq=3)[1:4] == (
        0.2,
        0.0,
        0.0,
    )


def test_slsqp_restarts_with_clean_model_state(monkeypatch):
    data = DataStructure()
    models = SimpleNamespace(model=SimpleNamespace(data=data, values=[1]))
    solver = ScipySLSQP(data=data)
    solver.set_evaluators(SimpleNamespace(caller=SimpleNamespace(models=models)))
    solver.set_opt_params(np.ones(1))
    solver.set_bounds(np.zeros(1), np.full(1, 2.0))
    data.physics.f_nd_alpha_thermal_electron = 0.07

    class RestartCheckedError(Exception):
        pass

    attempts = 0

    def minimise(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        assert models.model.data is data
        assert models.model.values == [1]
        assert data.physics.f_nd_alpha_thermal_electron == pytest.approx(0.07)
        if attempts == 2:
            assert data.numerics.n_model_calls == 3
            raise RestartCheckedError
        models.model.values.append(99)
        data.physics.f_nd_alpha_thermal_electron = 2.0
        data.numerics.n_model_calls += 3
        raise ZeroDivisionError("failed model evaluation")

    solver.set_constraints(m=1, meq=1)
    monkeypatch.setattr("process.core.solver.solver.optimize.minimize", minimise)
    with pytest.raises(RestartCheckedError):
        solver.solve()
