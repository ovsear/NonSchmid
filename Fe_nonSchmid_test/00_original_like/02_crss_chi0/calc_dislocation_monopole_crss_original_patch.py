#!/usr/bin/env python
# coding: utf-8

"""
Patched dislocation_monopole_crss calculation.

This file is adapted from iprPy/calculation/dislocation_monopole_crss/
calc_dislocation_monopole_crss.py for current atomman/iprPy APIs.

Main fixes:
1. crss() explicitly accepts symbols.
2. Python 3 integer division for hold atom types.
3. Replaced am.tools.is_int with isinstance(...).
4. Replaced deprecated lmp.atom_data.dump(...) with
   system.dump('atom_data', f='initial.dat', potential=potential).
5. Replaced iprPy.tools.fill_template with filltemplate.
6. Removed erroneous '\\n'.join(...) around filltemplate output.
7. Replaced deprecated output.finds(...) with current Log API:
   output.simulations[*].thermo.
8. Replaced lmp.run positional mpi_command call with named arguments.

The physical stress definitions are kept as in the original script:
- dislocation line direction parallel to z;
- primary slip plane in xz;
- chi rotates the stress state about z.
"""

from pathlib import Path
import sys
import uuid
from copy import deepcopy

import numpy as np
import pandas as pd

from DataModelDict import DataModelDict as DM

import atomman as am
import atomman.lammps as lmp
import atomman.unitconvert as uc

import iprPy


calculation_style = "dislocation_monopole_crss"
record_style = f"calculation_{calculation_style}"
script = Path(__file__).stem
pkg_name = f"iprPy.calculation.{calculation_style}.{script}"


def main(*args):
    """
    Main function for running the calculation from an iprPy style input file.

    In your current workflow, you are mostly using crss() directly from
    run_crss_chi0_original.py. This main() is kept for completeness.
    """
    with open(args[0]) as f:
        input_dict = iprPy.input.parse(f, allsingular=True)

    process_input(input_dict, *args[1:])

    potential = lmp.Potential(input_dict["potential"], input_dict["potential_dir"])

    axes = np.array([
        input_dict["x-axis"],
        input_dict["y-axis"],
        input_dict["z-axis"],
    ])

    results_dict = crss(
        input_dict["lammps_command"],
        input_dict["initial_system"],
        potential,
        input_dict["C"],
        symbols=input_dict.get("symbols", None),
        mpi_command=input_dict["mpi_command"],
        chi=input_dict["chi_angle"],
        sigma=input_dict["sigma"],
        tau_1=input_dict["tau_1"],
        tau_2=input_dict["tau_2"],
        press=input_dict["press"],
        rss_steps=input_dict["rss_steps"],
        axes=axes,
    )

    record = iprPy.load_record(record_style)
    record.buildcontent(input_dict, results_dict)

    with open("results.json", "w") as f:
        record.content.json(fp=f, indent=4)


def crss(
    lammps_command,
    system,
    potential,
    C,
    symbols=None,
    mpi_command=None,
    chi=0.0,
    sigma=0.0,
    tau_1=0.0,
    tau_2=0.0,
    press=0.0,
    rss_steps=0,
    axes=None,
    etol=0.0,
    ftol=1e-6,
    maxiter=100000,
    maxeval=100000,
):
    """
    Performs a LAMMPS simulation for evaluating the critical resolved shear
    stress of a dislocation monopole system for a given stress orientation.

    The stress states defined by this calculation are for a dislocation with
    line direction parallel to the z-axis and primary slip plane in the xz-plane.

    Parameters
    ----------
    lammps_command : str
        Command for running LAMMPS.
    system : atomman.System
        Dislocation monopole system.
    potential : atomman.lammps.Potential
        LAMMPS potential object.
    C : atomman.ElasticConstants
        Elastic constants.
    symbols : list, tuple, optional
        Element-model symbols corresponding to system atom types.
        For your current Fe monopole, this is usually ('Fe', 'Fe').

    Keyword Parameters
    ------------------
    mpi_command : str or None
        MPI prefix, e.g. 'mpirun -np 8'. None means serial.
    chi : float
        Angle in degrees between the MRSS plane and xz slip plane.
    sigma : float
        Incremental MRSS magnitude per step, in atomman internal units.
    tau_1, tau_2 : float
        Non-glide stress components.
    press : float
        Hydrostatic pressure.
    rss_steps : int
        Number of RSS increments.
    axes : array_like or None
        Crystal axes transformation for C.
    etol, ftol, maxiter, maxeval
        LAMMPS minimization settings.
    """

    strains = crss_strain_states(
        C,
        chi=chi,
        sigma=sigma,
        tau_1=tau_1,
        tau_2=tau_2,
        press=press,
        axes=axes,
    )

    delta_strain = strains["sigma_strain"]
    initial_strain = strains["tau_strain"]

    # Upper half of atom types are fixed boundary atom types.
    # For your Fe dislocation: type 1 = mobile Fe, type 2 = boundary Fe.
    hold_atypes = range(system.natypes // 2 + 1, system.natypes + 1)

    results = strain_system(
        lammps_command,
        system,
        potential,
        symbols,
        mpi_command=mpi_command,
        delta_strain=delta_strain,
        initial_strain=initial_strain,
        hold_atypes=hold_atypes,
        number_of_steps=rss_steps,
        etol=etol,
        ftol=ftol,
        maxiter=maxiter,
        maxeval=maxeval,
    )

    results["rss"] = sigma * results["strain_step"]

    diff2 = np.diff(results["E_total"], n=2)
    results["relax_indices"] = np.where(diff2 < 0)[0] + 2

    return results


def crss_strain_states(
    C,
    chi=0.0,
    sigma=0.0,
    tau_1=0.0,
    tau_2=0.0,
    press=0.0,
    axes=None,
):
    """
    Computes strain states associated with the CRSS stress state.

    Stress convention:
    - dislocation line direction: z;
    - primary slip plane: xz;
    - chi rotation axis: z.
    """

    if axes is not None:
        C = C.transform(axes)

    # MRSS shear stress for chi = 0.
    # Original convention: shear in yz before chi rotation.
    sigma_tensor = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, sigma],
        [0.0, sigma, 0.0],
    ])

    tau_1_tensor = np.array([
        [-tau_1, 0.0, 0.0],
        [0.0, tau_1, 0.0],
        [0.0, 0.0, 0.0],
    ])

    tau_2_tensor = np.array([
        [0.0, 0.0, 0.0],
        [0.0, tau_2, 0.0],
        [0.0, 0.0, -tau_2],
    ])

    press_tensor = np.array([
        [-press, 0.0, 0.0],
        [0.0, -press, 0.0],
        [0.0, 0.0, -press],
    ])

    tau_tensor = tau_1_tensor + tau_2_tensor + press_tensor

    chi_rad = chi / 180.0 * np.pi

    T = np.array([
        [np.cos(chi_rad), np.sin(chi_rad), 0.0],
        [-np.sin(chi_rad), np.cos(chi_rad), 0.0],
        [0.0, 0.0, 1.0],
    ])

    sigma_tensor = np.einsum("il,jm,lm->ij", T, T, sigma_tensor)
    tau_tensor = np.einsum("il,jm,lm->ij", T, T, tau_tensor)

    # Voigt order used by atomman ElasticConstants:
    # xx, yy, zz, yz, xz, xy
    sigma6 = np.array([
        sigma_tensor[0, 0],
        sigma_tensor[1, 1],
        sigma_tensor[2, 2],
        sigma_tensor[1, 2],
        sigma_tensor[0, 2],
        sigma_tensor[0, 1],
    ])

    tau6 = np.array([
        tau_tensor[0, 0],
        tau_tensor[1, 1],
        tau_tensor[2, 2],
        tau_tensor[1, 2],
        tau_tensor[0, 2],
        tau_tensor[0, 1],
    ])

    sigma_strain6 = C.Sij.dot(sigma6)
    tau_strain6 = C.Sij.dot(tau6)

    return {
        "sigma_strain": sigma_strain6,
        "tau_strain": tau_strain6,
    }


def strain_system(
    lammps_command,
    system,
    potential,
    symbols,
    mpi_command=None,
    delta_strain=np.zeros(6),
    initial_strain=np.zeros(6),
    hold_atypes=None,
    number_of_steps=0,
    etol=0.0,
    ftol=1e-5,
    maxiter=10000,
    maxeval=100000,
):
    """
    Applies strains to an atomic system in LAMMPS and relaxes the energy.

    This patched version uses current atomman APIs:
    - system.dump('atom_data', f='initial.dat', potential=potential)
    - lmp.run(..., script_name='strain_system.in', mpi_command=mpi_command)
    - output.simulations[*].thermo for postprocessing.
    """

    if hold_atypes is None:
        hold_atypes = []

    if isinstance(hold_atypes, (int, np.integer)):
        hold_atypes = np.array([hold_atypes], dtype=int)
    else:
        hold_atypes = np.asarray(list(hold_atypes), dtype=int)

    if len(hold_atypes) == 0:
        hold_info = ""
    else:
        move_atypes = np.setdiff1d(np.arange(1, system.natypes + 1), hold_atypes)

        hold_info = "\n".join([
            "",
            "# Fix boundary region atoms",
            "group           move type " + " ".join(np.char.mod("%d", move_atypes)),
            "group           hold subtract all move",
            "fix             nomove hold setforce 0.0 0.0 0.0",
            "",
        ])

    lammps_units = lmp.style.unit(potential.units)

    with open("strain_system.template") as f:
        template = f.read()

    lammps_variables = {}

    # Correct current atomman usage. This returns units, atom_style, boundary,
    # read_data, pair_style, pair_coeff and mass lines together.
    lammps_variables["atomman_system_info"] = system.dump(
        "atom_data",
        f="initial.dat",
        potential=potential,
    )

    # Already included above when potential is passed to system.dump().
    lammps_variables["atomman_pair_info"] = ""

    lammps_variables["hold_info"] = hold_info
    lammps_variables["energy_tolerance"] = etol
    lammps_variables["force_tolerance"] = uc.get_in_units(ftol, lammps_units["force"])
    lammps_variables["maximum_iterations"] = maxiter
    lammps_variables["maximum_evaluations"] = maxeval

    # Original script used number_of_steps + 1.
    lammps_variables["number_of_steps"] = number_of_steps + 1

    lammps_variables["delta_strain_xx"] = delta_strain[0]
    lammps_variables["delta_strain_yy"] = delta_strain[1]
    lammps_variables["delta_strain_zz"] = delta_strain[2]
    lammps_variables["delta_strain_xy"] = delta_strain[5]
    lammps_variables["delta_strain_xz"] = delta_strain[4]
    lammps_variables["delta_strain_yz"] = delta_strain[3]

    lammps_variables["initial_strain_xx"] = initial_strain[0]
    lammps_variables["initial_strain_yy"] = initial_strain[1]
    lammps_variables["initial_strain_zz"] = initial_strain[2]
    lammps_variables["initial_strain_xy"] = initial_strain[5]
    lammps_variables["initial_strain_xz"] = initial_strain[4]
    lammps_variables["initial_strain_yz"] = initial_strain[3]

    with open("strain_system.in", "w") as f:
        f.write(iprPy.tools.filltemplate(template, lammps_variables, "<", ">"))

    output = lmp.run(
        lammps_command,
        script_name="strain_system.in",
        mpi_command=mpi_command,
    )

    # ------------------------------------------------------------------
    # Extract thermo data using current atomman Log API.
    #
    # For this quasistatic calculation, each block corresponds to a
    # minimization at a given strain state. We keep the last thermo row
    # from each block, i.e. the relaxed state.
    # ------------------------------------------------------------------

    thermo_rows = []

    for i, sim in enumerate(output.simulations):
        thermo = getattr(sim, "thermo", None)
        if thermo is None or len(thermo) == 0:
            continue

        required = {"Step", "PotEng", "Pxx", "Pyy", "Pzz", "Pxy", "Pxz", "Pyz"}
        if not required.issubset(set(thermo.columns)):
            continue

        row = thermo.iloc[-1].copy()
        row["block_index"] = i
        thermo_rows.append(row)

    if len(thermo_rows) == 0:
        raise RuntimeError(
            "No valid thermo blocks found in LAMMPS output. "
            "Check strain_system.in and log.lammps."
        )

    thermo_final = pd.DataFrame(thermo_rows).reset_index(drop=True)

    lammps_step = np.asarray(thermo_final["Step"].values, dtype=int)
    E_total = uc.set_in_units(
        thermo_final["PotEng"].values,
        lammps_units["energy"],
    )
    p_xx = uc.set_in_units(
        thermo_final["Pxx"].values,
        lammps_units["pressure"],
    )
    p_yy = uc.set_in_units(
        thermo_final["Pyy"].values,
        lammps_units["pressure"],
    )
    p_zz = uc.set_in_units(
        thermo_final["Pzz"].values,
        lammps_units["pressure"],
    )
    p_xy = uc.set_in_units(
        thermo_final["Pxy"].values,
        lammps_units["pressure"],
    )
    p_xz = uc.set_in_units(
        thermo_final["Pxz"].values,
        lammps_units["pressure"],
    )
    p_yz = uc.set_in_units(
        thermo_final["Pyz"].values,
        lammps_units["pressure"],
    )

    # The template usually outputs the LAMMPS variable s_step. Depending on
    # parser/version, the column name may differ. If not found, use sequential
    # block indices as strain steps.
    step_candidates = [
        "s_step",
        "v_s_step",
        "S_step",
        "v_sstep",
        "Sstep",
        "v_s_step".lower(),
    ]

    step_col = None
    for c in step_candidates:
        if c in thermo_final.columns:
            step_col = c
            break

    if step_col is not None:
        strain_step = (
            np.asarray(thermo_final[step_col].values, dtype=float)
            .round()
            .astype(int)
        )
    else:
        strain_step = np.arange(len(thermo_final), dtype=int)

    return {
        "lammps_step": lammps_step,
        "E_total": E_total,
        "p_xx": p_xx,
        "p_yy": p_yy,
        "p_zz": p_zz,
        "p_xy": p_xy,
        "p_xz": p_xz,
        "p_yz": p_yz,
        "strain_step": strain_step,
    }


def process_input(input_dict, UUID=None, build=True):
    """
    Processes str input parameters.

    This is kept mostly for compatibility with the original iprPy script.
    Your current direct-function workflow does not rely on this.
    """

    input_dict["script"] = script

    if UUID is not None:
        input_dict["calc_key"] = UUID
    else:
        input_dict["calc_key"] = input_dict.get("calc_key", str(uuid.uuid4()))

    iprPy.input.subset("units").interpret(input_dict)

    input_dict["dislocation_boundaryshape"] = input_dict.get(
        "dislocation_boundaryshape",
        "cylinder",
    )
    input_dict["forcetolerance"] = input_dict.get(
        "forcetolerance",
        "1.0e-6 eV/angstrom",
    )

    input_dict["dislocation_boundaryscale"] = iprPy.input.boolean(
        input_dict.get("dislocation_boundaryscale", False)
    )

    input_dict["rss_steps"] = int(input_dict.get("number_rss_steps", 0))

    input_dict["chi_angle"] = float(input_dict.get("chi_angle", 0.0))

    input_dict["sigma"] = iprPy.input.value(
        input_dict,
        "rss_per_step",
        default_unit=input_dict["pressure_unit"],
        default_term="0.0 GPa",
    )
    input_dict["tau_1"] = iprPy.input.value(
        input_dict,
        "tau_1",
        default_unit=input_dict["pressure_unit"],
        default_term="0.0 GPa",
    )
    input_dict["tau_2"] = iprPy.input.value(
        input_dict,
        "tau_2",
        default_unit=input_dict["pressure_unit"],
        default_term="0.0 GPa",
    )
    input_dict["press"] = iprPy.input.value(
        input_dict,
        "hydrostaticpressure",
        default_unit=input_dict["pressure_unit"],
        default_term="0.0 GPa",
    )

    if input_dict.get("annealtemperature", 0.0) == 0.0:
        input_dict["annealsteps"] = int(input_dict.get("annealsteps", 0))
    else:
        input_dict["annealsteps"] = int(input_dict.get("annealsteps", 10000))

    iprPy.input.subset("lammps_commands").interpret(input_dict)
    iprPy.input.subset("lammps_minimize").interpret(input_dict)
    iprPy.input.subset("lammps_potential").interpret(input_dict)
    iprPy.input.subset("atomman_systemload").interpret(input_dict, build=build)
    iprPy.input.subset("dislocation").interpret(input_dict)
    iprPy.input.subset("atomman_elasticconstants").interpret(input_dict, build=build)


if __name__ == "__main__":
    main(*sys.argv[1:])