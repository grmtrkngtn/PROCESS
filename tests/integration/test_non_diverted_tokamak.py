"""Full-model checks for the tokamak exhaust boundary."""

import re
from pathlib import Path

import numpy as np
import pytest

from process.core.caller import Caller
from process.core.exceptions import ProcessValidationError
from process.core.io.mfile import MFile
from process.core.process_output import OutputFileManager
from process.main import SingleRun, process_cli

INPUTS = Path(__file__).parents[1] / "regression" / "input_files"


def make_input(tmp_path, name, divertors=None, *, parabolic=True, constraint=None):
    source = INPUTS / (
        "spherical_tokamak_eval.IN.DAT"
        if name.startswith("double")
        else "large_tokamak_eval.IN.DAT"
    )
    contents = source.read_text()
    if not name.startswith("double"):
        # Use the same ECRH model as large_tokamak_control. The lower-hybrid
        # model in large_tokamak_eval currently fails on scalar profile inputs.
        contents = re.sub(
            r"(?m)^i_hcd_primary\s*=\s*6\b", "i_hcd_primary = 10", contents
        )
        # Close the existing transport/radiation balance for the comparison.
        contents = contents.replace(
            "f_p_plasma_core_rad_reduction = 0.6", "f_p_plasma_core_rad_reduction = 1.0"
        )
        contents = re.sub(r"(?m)^icc = 68\b.*\n", "", contents)
        if parabolic:
            contents = contents.replace("i_plasma_pedestal = 1", "i_plasma_pedestal = 0")
    if divertors is not None:
        if divertors == 0:
            # The target model must stay inactive even when Wade is selected.
            contents = re.sub(
                r"(?m)^i_div_heat_load\s*=\s*[012]", "i_div_heat_load = 2", contents
            )
        else:
            # Verify explicit counts win even when the legacy switch conflicts.
            contents = re.sub(
                r"(?m)^i_single_null\s*=\s*[01]",
                f"i_single_null = {divertors - 1}",
                contents,
            )
        contents += f"\nn_divertors = {divertors}\n"
    if constraint is not None:
        contents += f"\nicc = {constraint}\n"
    path = tmp_path / f"{name}.IN.DAT"
    path.write_text(contents)
    return path


def evaluate(tmp_path, cli_runner, name, divertors=None, *, parabolic=True):
    input_path = make_input(tmp_path, name, divertors, parabolic=parabolic)
    cli_runner(process_cli, args=["-i", str(input_path)])
    output = tmp_path / f"{name}.MFILE.DAT"
    assert output.exists()
    return MFile(output).get


def test_non_diverted_power_and_geometry(tmp_path, cli_runner):
    single = evaluate(tmp_path, cli_runner, "single")
    zero = evaluate(tmp_path, cli_runner, "zero", 0)

    assert single("n_divertors") == 1
    assert zero("n_divertors") == 0
    for key in (
        "rmajor",
        "p_plasma_rad_mw",
        "p_plasma_separatrix_mw",
        "p_fusion_total_mw",
    ):
        assert zero(key) == pytest.approx(single(key))
    assert zero("nd_plasma_separatrix_electron") == 0
    assert zero("len_sol_outboard_power_decay") > 0
    for key in (
        "len_div_outboard_lower_power_spreading",
        "f_ster_div_single",
        "pflux_div_heat_load_mw",
        "p_div_nuclear_heat_total_mw",
        "p_div_rad_total_mw",
        "p_div_heat_deposited_mw",
        "p_div_secondary_heat_mw",
        "p_div_coolant_pump_mw",
        "p_div_coolant_pump_elec_mw",
        "life_div_fpy",
        "dz_xpoint_divertor",
        "dz_divertor",
    ):
        assert zero(key) == 0, key
    assert zero("n_iter_vacuum_pumps") > 0
    assert zero("vachtmw") == pytest.approx(single("vachtmw"))

    assert zero("p_plasma_exhaust_unallocated_mw") == pytest.approx(
        zero("p_plasma_separatrix_mw")
    )
    assert zero("p_fw_rad_total_mw") + zero("p_fw_hcd_rad_total_mw") == pytest.approx(
        zero("p_plasma_rad_mw")
    )
    for key in (
        "p_plasma_imbalance_mw",
        "p_reactor_imbalance_mw",
        "p_plant_imbalance_mw",
    ):
        assert zero(key) == pytest.approx(0.0, abs=1e-6)
    primary = zero("p_plant_primary_heat_mw")
    assert primary == pytest.approx(
        zero("p_fw_blkt_heat_deposited_mw") + zero("p_shld_heat_deposited_mw")
    )
    assert zero("p_plant_electric_gross_mw") == pytest.approx(
        primary * zero("eta_turbine")
    )
    gross = zero("p_plant_electric_gross_mw")
    recirc = zero("p_plant_electric_recirc_mw")
    assert zero("p_plant_electric_net_mw") == pytest.approx(gross - recirc)
    coolant_electric = zero("p_coolant_pump_elec_total_mw")
    coolant_mechanical = zero("p_fw_blkt_coolant_pump_mw") + zero(
        "p_shld_coolant_pump_mw"
    )
    assert coolant_electric == pytest.approx(
        coolant_mechanical / zero("eta_coolant_pump_electric")
    )
    assert zero("p_coolant_pump_loss_total_mw") == pytest.approx(
        coolant_electric - coolant_mechanical
    )

    clearance = zero("dz_fw_plasma_gap")
    assert clearance > 0
    assert zero("dz_fw_half") == pytest.approx(
        zero("kappa") * zero("rminor") + clearance
    )
    wall_blanket_stack = sum(
        zero(key)
        for key in ("dz_fw_half", "dz_fw_upper", "dz_blkt_upper", "dr_shld_blkt_gap")
    )
    assert zero("z_tf_inside_half") == pytest.approx(
        wall_blanket_stack
        + sum(
            zero(key)
            for key in (
                "dz_shld_lower",
                "dz_vv_lower",
                "dz_shld_vv_gap",
                "dz_shld_thermal",
                "dr_tf_shld_gap",
            )
        )
    )
    assert zero("z_tf_top") == pytest.approx(
        wall_blanket_stack
        + sum(
            zero(key)
            for key in (
                "dz_shld_upper",
                "dz_vv_upper",
                "dz_shld_vv_gap",
                "dz_shld_thermal",
                "dr_tf_shld_gap",
                "dr_tf_inboard",
            )
        )
    )
    assert zero("a_fw_total") / zero("a_fw_total_full_coverage") > (
        single("a_fw_total") / single("a_fw_total_full_coverage")
    )


@pytest.mark.parametrize(("case", "count"), [("single", 1), ("double", 2)])
def test_explicit_divertor_count_matches_legacy(tmp_path, cli_runner, case, count):
    legacy = evaluate(tmp_path, cli_runner, case)
    explicit = evaluate(tmp_path, cli_runner, f"{case}-explicit", count)
    assert explicit("n_divertors") == legacy("n_divertors") == count
    for key in (
        "p_plant_primary_heat_mw",
        "p_plant_electric_net_mw",
        "z_tf_inside_half",
        "a_fw_total",
    ):
        assert explicit(key) == pytest.approx(legacy(key))


def test_repeated_evaluations_clear_divertor_results(tmp_path):
    run = SingleRun(make_input(tmp_path, "switch", parabolic=False))
    try:
        data = run.data
        caller = Caller(run.models, data)
        # Retain all physical inputs and bypass the equality solver.
        fixed = np.array([])
        data.fwbs.i_p_coolant_pumping = 0
        data.heat_transport.p_div_coolant_pump_mw = 3.0
        data.divertor.pflux_div_heat_load_mw = 2.0
        caller._call_models_once(fixed)
        assert data.divertor.a_div_surface_total > 0
        assert data.physics.p_div_lower_outboard_separatrix_mw > 0
        assert data.power.p_div_coolant_pump_elec_mw > 0
        caller._call_models_once(fixed)
        radial_build = data.build.rbld
        data.divertor.n_divertors = 0
        for _ in range(2):
            caller._call_models_once(fixed)
            assert data.build.rbld == pytest.approx(radial_build)
            assert data.divertor.a_div_surface_total == 0
            assert data.divertor.m_div_plate == 0
            assert data.physics.p_div_lower_outboard_separatrix_mw == 0
            assert data.physics.len_div_outboard_lower_scarabosio15_power_spreading == 0
            assert data.power.p_div_coolant_pump_elec_mw == 0
            assert data.divertor.pflux_div_heat_load_mw == 0
        data.divertor.n_divertors = 1
        caller._call_models_once(fixed)
        assert data.divertor.a_div_surface_total > 0
        assert data.power.p_plasma_exhaust_unallocated_mw == 0
        assert data.heat_transport.p_div_coolant_pump_mw == 3
        assert data.divertor.pflux_div_heat_load_mw == 2
    finally:
        OutputFileManager.finish()


@pytest.mark.parametrize("constraint", [18, 68, 78])
def test_divertor_constraint_rejected(tmp_path, constraint):
    try:
        with pytest.raises(
            ProcessValidationError, match="Divertor constraints are unavailable"
        ):
            SingleRun(make_input(tmp_path, "invalid", 0, constraint=constraint))
    finally:
        OutputFileManager.finish()


def test_non_diverted_dcll_accounts_for_aperture_heating(tmp_path, cli_runner):
    input_path = make_input(tmp_path, "dcll", 0)
    settings = input_path.read_text().replace(
        "i_p_coolant_pumping = 3", "i_p_coolant_pumping = 1"
    )
    input_path.write_text(
        settings + "\ni_blanket_type = 5\nf_a_fw_outboard_hcd = 0.02\n"
    )
    cli_runner(process_cli, args=["-i", str(input_path)])
    get = MFile(tmp_path / "dcll.MFILE.DAT").get
    assert get("p_fw_hcd_nuclear_heat_mw") == pytest.approx(
        0.02 * get("p_neutron_total_mw")
    )
    assert get("p_div_coolant_pump_elec_mw") == 0.0
    assert get("p_plant_imbalance_mw") == pytest.approx(0.0, abs=1e-6)


def test_non_diverted_spherical_tokamak_radial_constraint(tmp_path, cli_runner):
    get = evaluate(tmp_path, cli_runner, "double-derived-non-diverted", 0)
    assert get("n_divertors") == 0
    # Spherical reference case solves constraint 11 as an equality.
    assert get("val_eq_con011") == pytest.approx(get("rmajor"))
    assert get("res_eq_con011") == pytest.approx(0.0, abs=1e-6)
    assert get("p_plasma_exhaust_unallocated_mw") == pytest.approx(
        get("p_plasma_separatrix_mw")
    )


def test_divertor_heat_load_objective_rejected(tmp_path):
    input_path = make_input(tmp_path, "target-objective", 0)
    with input_path.open("a") as stream:
        stream.write("\ni_figure_merit = 9\n")
    try:
        with pytest.raises(
            ProcessValidationError, match="Figure of merit 9 requires a divertor"
        ):
            SingleRun(input_path)
    finally:
        OutputFileManager.finish()
