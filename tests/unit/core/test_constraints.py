import contextlib

import pytest

from process.core.data_structure.base import DataStructure
from process.core.exceptions import ProcessValueError
from process.core.solver.constraints import ConstraintManager, constraint_eqns


@pytest.mark.parametrize(
    "constraint_registration",
    ConstraintManager._constraint_registry.values(),
    ids=[f"constraint_{i}" for i in ConstraintManager._constraint_registry],
)
def test_constraint_functions(constraint_registration):
    """A simple test that runs a constraint with PROCESS' default initialisation to check
    that no attribute or type errors (etc) occur.
    """
    # Allow zero division errors because this means all of the attributes exist
    # and are initialised with a number.
    # Allow ProcessValueError because that happens when a constraint is incompatible with
    # the default flags (i_pulsed_plant=0 or itart=0).
    with contextlib.suppress(ZeroDivisionError, ProcessValueError):
        # call the constraint equation and check no error occurs
        constraint_registration.constraint_equation(
            constraint_registration, DataStructure()
        )


@pytest.mark.parametrize(
    ("ash_fraction", "alpha_source", "defect"),
    [
        (0.05, 2.0e17, 0.0),
        (0.06, 2.0e17, 0.01),
        (0.04, 2.0e17, -0.01),
        (0.05, 1.0e-30, 0.05),
        (0.05, 0.0, 0.05),
    ],
)
def test_helium_ash_balance(ash_fraction, alpha_source, defect):
    """Check the physical defect and the signed, scaled solver residual."""
    data = DataStructure()
    data.physics.nd_plasma_electrons_vol_avg = 1.0e20
    data.physics.nd_plasma_alphas_thermal_vol_avg = ash_fraction * 1.0e20
    data.physics.fusden_alpha_total_vol_avg = alpha_source
    data.physics.t_energy_confinement = 5.0
    data.constraints.f_t_alpha_energy_confinement_min = 5.0
    data.numerics.icc[0] = 62

    result = ConstraintManager.evaluate_constraint(62, data)
    assert result.symbol == "="
    assert result.residual == pytest.approx(defect)
    assert constraint_eqns(1, -1, data)[0][0] == pytest.approx(10.0 * defect)
    assert constraint_eqns(1, -1, data, with_scale=False)[0][0] == pytest.approx(defect)


@pytest.mark.parametrize("electron_density", [0.0, -1.0, float("nan")])
def test_helium_ash_balance_rejects_invalid_density(electron_density):
    data = DataStructure()
    data.physics.nd_plasma_electrons_vol_avg = electron_density
    with pytest.raises(ProcessValueError, match="positive finite electron density"):
        ConstraintManager.evaluate_constraint(62, data)


@pytest.mark.parametrize(
    ("margin", "separatrix_power", "upper_bound"),
    [(1.0, 0.0, 60.0), (1.0, 60.0, 60.0), (1.0, 65.0, 60.0), (1.2, 55.0, 50.0)],
)
def test_l_mode_separatrix_power_limit(margin, separatrix_power, upper_bound):
    data = DataStructure()
    data.divertor.n_divertors = 0
    data.physics.p_l_h_threshold_mw = 60.0
    data.physics.p_plasma_separatrix_mw = separatrix_power
    data.constraints.f_l_mode_margin = margin
    data.numerics.icc[0] = 22

    result = ConstraintManager.evaluate_constraint(22, data)
    assert result.symbol == "<="
    assert result.constraint_value == pytest.approx(separatrix_power)
    assert result.constraint_bound == pytest.approx(upper_bound)
    assert constraint_eqns(1, -1, data)[0][0] == pytest.approx(
        (upper_bound - separatrix_power) / upper_bound
    )
