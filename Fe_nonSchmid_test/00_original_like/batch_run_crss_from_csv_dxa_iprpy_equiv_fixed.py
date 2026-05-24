from pathlib import Path
import shutil
import subprocess
import sys
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd


# ============================================================
# Manual configuration
# ============================================================
ROOT = Path(__file__).resolve().parent

JOBS_CSV = ROOT / "jobs.csv"
DISL_DUMP = ROOT / "01_dislocation_z" / "disl.dump"
POTENTIAL_DIR = ROOT / "potential"
POTENTIAL_FILE = POTENTIAL_DIR / "Fe_Mishin2006.eam.alloy"

# New result directory. It does not overwrite the energy based results.
RUN_ROOT = ROOT / "03_crss_batch_results_dxa_iprpy"

# Run one serial LAMMPS Python job per process.
# Keep this at 16 only if memory is sufficient. Otherwise use 4 or 8.
MAX_PARALLEL_JOBS = 16
SKIP_FINISHED = True

# LAMMPS Python interface settings.
LAMMPS_CMDARGS = ["-screen", "none", "-log", "log.lammps"]

# Elastic constants, GPa.
C11_GPA = 243.0
C12_GPA = 145.0
C44_GPA = 116.0

# Minimization settings.
ETOL = 0.0
FTOL = 1.0e-6
MAXITER = 100000
MAXEVAL = 1000000

# DXA settings.
# This version judges displacement with respect to the previous valid DXA frame.
DXA_USE_FRACTIONAL = True
DXA_DISP_THRESHOLD_FRAC = 0.006
DXA_DISP_THRESHOLD_A = 0.8

# Initial low load steps may contain core settling. They are recorded but not used for CRSS triggering.
DXA_IGNORE_STEPS_LEQ = 5

# DXA quality control.
DXA_MIN_POINTS = 4
DXA_MIN_Z_SPAN_FRAC = 0.60

# Keep temporary DXA dumps for debugging. False removes tmp_dxa_step_*.dump after analysis.
KEEP_DXA_DUMPS = True

# If DXA fails at a step, continue to next step.
ALLOW_DXA_FAIL = True

# Stop immediately once the previous-frame displacement exceeds threshold.
STOP_ON_DXA_JUMP = True


# ============================================================
# Utility functions for the batch driver
# ============================================================
def safe_job_name(name: str) -> str:
    s = str(name).strip()
    if not s:
        raise ValueError("Empty job_name found in jobs.csv.")
    for ch in [" ", "/", "\\", ":", ";", ",", "\t"]:
        s = s.replace(ch, "_")
    return s


def check_required_files() -> None:
    required = [JOBS_CSV, DISL_DUMP, POTENTIAL_FILE]
    missing = [p for p in required if not p.exists()]
    if missing:
        print("Missing required files:")
        for p in missing:
            print("  ", p)
        raise FileNotFoundError("Required files are missing. Check paths above.")


def generate_job_script(job_dir: Path, row: pd.Series) -> None:
    job_name = safe_job_name(row["job_name"])

    chi_angle = float(row["chi_angle"])
    tau_1_GPa = float(row["tau_1_GPa"])
    tau_2_GPa = float(row["tau_2_GPa"])
    press_GPa = float(row["press_GPa"])
    rss_per_step_GPa = float(row["rss_per_step_GPa"])
    rss_steps = int(row["rss_steps"])

    job_script = f'''\
from pathlib import Path
import json
import traceback

import numpy as np
import pandas as pd

import atomman as am
import atomman.unitconvert as uc

from lammps import lammps
from ovito.io import import_file
from ovito.modifiers import DislocationAnalysisModifier


# ============================================================
# Job parameters
# ============================================================
job_name = {job_name!r}

system_file = "disl.dump"
symbols = ("Fe", "Fe")

chi_angle = {chi_angle}
tau_1_GPa = {tau_1_GPa}
tau_2_GPa = {tau_2_GPa}
press_GPa = {press_GPa}
rss_per_step_GPa = {rss_per_step_GPa}
rss_steps = {rss_steps}

C11_GPa = {C11_GPA}
C12_GPa = {C12_GPA}
C44_GPa = {C44_GPA}

etol = {ETOL}
ftol = {FTOL}
maxiter = {MAXITER}
maxeval = {MAXEVAL}

lammps_cmdargs = {LAMMPS_CMDARGS!r}

# DXA parameters
DXA_USE_FRACTIONAL = {DXA_USE_FRACTIONAL}
DXA_DISP_THRESHOLD_FRAC = {DXA_DISP_THRESHOLD_FRAC}
DXA_DISP_THRESHOLD_A = {DXA_DISP_THRESHOLD_A}
DXA_IGNORE_STEPS_LEQ = {DXA_IGNORE_STEPS_LEQ}
DXA_MIN_POINTS = {DXA_MIN_POINTS}
DXA_MIN_Z_SPAN_FRAC = {DXA_MIN_Z_SPAN_FRAC}
KEEP_DXA_DUMPS = {KEEP_DXA_DUMPS}
ALLOW_DXA_FAIL = {ALLOW_DXA_FAIL}
STOP_ON_DXA_JUMP = {STOP_ON_DXA_JUMP}


# ============================================================
# Stress to strain conversion.
# This is copied from the original iprPy dislocation_monopole_crss convention:
# line direction z; primary slip plane xz; chi rotation about z.
# ============================================================
def rotation_chi(chi_deg):
    chi = np.deg2rad(float(chi_deg))
    return np.array([
        [np.cos(chi), np.sin(chi), 0.0],
        [-np.sin(chi), np.cos(chi), 0.0],
        [0.0, 0.0, 1.0],
    ])


def compute_strain_states(C, chi_deg, sigma_GPa, tau1_GPa, tau2_GPa, press_GPa):
    sigma = uc.set_in_units(float(sigma_GPa), "GPa")
    tau1 = uc.set_in_units(float(tau1_GPa), "GPa")
    tau2 = uc.set_in_units(float(tau2_GPa), "GPa")
    press = uc.set_in_units(float(press_GPa), "GPa")

    sigma_tensor = np.array([
        [0.0,   0.0,   0.0],
        [0.0,   0.0,   sigma],
        [0.0,   sigma, 0.0],
    ])

    tau_1_tensor = np.array([
        [-tau1, 0.0,   0.0],
        [0.0,   tau1,  0.0],
        [0.0,   0.0,   0.0],
    ])

    tau_2_tensor = np.array([
        [0.0,   0.0,   0.0],
        [0.0,   tau2,  0.0],
        [0.0,   0.0,  -tau2],
    ])

    press_tensor = np.array([
        [-press, 0.0, 0.0],
        [0.0, -press, 0.0],
        [0.0, 0.0, -press],
    ])

    tau_tensor = tau_1_tensor + tau_2_tensor + press_tensor

    T = rotation_chi(chi_deg)
    sigma_tensor = np.einsum("il,jm,lm->ij", T, T, sigma_tensor)
    tau_tensor = np.einsum("il,jm,lm->ij", T, T, tau_tensor)

    # Voigt order used by atomman ElasticConstants: xx yy zz yz xz xy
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

    return sigma_strain6, tau_strain6


# ============================================================
# OVITO DXA helper functions
# ============================================================
def get_cell_matrix_and_origin(data):
    M = np.asarray(data.cell)
    H = M[:, :3]
    origin = M[:, 3]
    return H, origin


def cart_to_frac(points, H, origin):
    return np.linalg.solve(H, (points - origin).T).T


def extract_dxa_core(dump_file):
    pipeline = import_file(str(dump_file))

    dxa = DislocationAnalysisModifier()
    dxa.input_crystal_structure = DislocationAnalysisModifier.Lattice.BCC
    pipeline.modifiers.append(dxa)

    data = pipeline.compute()

    if not hasattr(data, "dislocations"):
        return None

    network = data.dislocations
    if not hasattr(network, "lines"):
        return None

    lines = []
    for line in network.lines:
        if not hasattr(line, "points"):
            continue

        pts = np.asarray(line.points)
        if pts.ndim == 2 and pts.shape[0] >= DXA_MIN_POINTS:
            lines.append(pts)

    if len(lines) == 0:
        return None

    # Single screw-dislocation model: use the longest DXA line.
    pts = max(lines, key=lambda a: a.shape[0])

    H, origin = get_cell_matrix_and_origin(data)
    frac = cart_to_frac(pts, H, origin)

    z_span = float(np.max(pts[:, 2]) - np.min(pts[:, 2]))
    lz = float(np.linalg.norm(H[:, 2]))

    return {{
        "x_core": float(np.median(pts[:, 0])),
        "y_core": float(np.median(pts[:, 1])),
        "z_core": float(np.median(pts[:, 2])),
        "sx_core": float(np.median(frac[:, 0])),
        "sy_core": float(np.median(frac[:, 1])),
        "sz_core": float(np.median(frac[:, 2])),
        "n_dxa_lines": int(len(lines)),
        "n_line_points": int(pts.shape[0]),
        "z_span": z_span,
        "box_lz": lz,
        "z_span_frac": float(z_span / lz) if lz > 0 else np.nan,
    }}


def dxa_after_current_minimization(lmp, step):
    dump_file = Path(f"tmp_dxa_step_{{step}}.dump")
    lmp.command(f"write_dump all custom {{dump_file}} id type x y z c_peatom modify sort id")

    try:
        core = extract_dxa_core(dump_file)
    finally:
        if dump_file.exists() and not KEEP_DXA_DUMPS:
            try:
                dump_file.unlink()
            except Exception:
                pass

    return core


def core_displacement(core, ref_core):
    dx = core["x_core"] - ref_core["x_core"]
    dy = core["y_core"] - ref_core["y_core"]
    dr_A = float(np.sqrt(dx * dx + dy * dy))

    dsx = core["sx_core"] - ref_core["sx_core"]
    dsy = core["sy_core"] - ref_core["sy_core"]
    dr_frac = float(np.sqrt(dsx * dsx + dsy * dsy))

    return dr_A, dr_frac, dx, dy, dsx, dsy


def core_is_valid(core):
    if core is None:
        return False, "no_core"

    if core.get("n_line_points", 0) < DXA_MIN_POINTS:
        return False, "too_few_points"

    z_span_frac = core.get("z_span_frac", np.nan)
    if np.isfinite(z_span_frac) and z_span_frac < DXA_MIN_Z_SPAN_FRAC:
        return False, "short_z_span"

    return True, "ok"


# ============================================================
# LAMMPS Python CRSS + DXA loop.
# The LAMMPS command sequence below follows the original iprPy
# strain_system.template rather than a hand-derived loading path.
# ============================================================
def get_thermo_gpa(lmp, key):
    # LAMMPS metal pressure unit is bar; 1 GPa = 10000 bar.
    return float(lmp.get_thermo(key)) / 10000.0


def redefine_variable_equal(lmp, name, value):
    try:
        lmp.command(f"variable {{name}} delete")
    except Exception:
        pass
    lmp.command(f"variable {{name}} equal {{value}}")


def run():
    print("========================================")
    print("Running iprPy-equivalent DXA-CRSS job:", job_name)
    print("chi_angle =", chi_angle)
    print("tau_1_GPa =", tau_1_GPa)
    print("tau_2_GPa =", tau_2_GPa)
    print("press_GPa =", press_GPa)
    print("rss_per_step_GPa =", rss_per_step_GPa)
    print("rss_steps =", rss_steps)
    print("DXA uses previous-frame displacement")
    print("DXA_USE_FRACTIONAL =", DXA_USE_FRACTIONAL)
    print("DXA_DISP_THRESHOLD_FRAC =", DXA_DISP_THRESHOLD_FRAC)
    print("DXA_DISP_THRESHOLD_A =", DXA_DISP_THRESHOLD_A)
    print("========================================")

    pot_dir = Path("../../potential").resolve()
    pot_file = "Fe_Mishin2006.eam.alloy"
    if not (pot_dir / pot_file).exists():
        raise FileNotFoundError(f"Potential file not found: {{pot_dir / pot_file}}")

    builder = am.build_lammps_potential(
        pair_style="eam/alloy",
        elements="Fe",
        symbols="Fe",
        paramfile=pot_file,
        units="metal",
        atom_style="atomic",
        id="local-Fe-Mishin2006",
        potid="local-Fe-Mishin2006",
    )
    potential = builder.potential()
    potential.pot_dir = str(pot_dir)

    system = am.load("atom_dump", system_file, symbols=symbols)

    C = am.ElasticConstants(
        C11=uc.set_in_units(C11_GPa, "GPa"),
        C12=uc.set_in_units(C12_GPa, "GPa"),
        C44=uc.set_in_units(C44_GPa, "GPa"),
    )

    delta_strain6, initial_strain6 = compute_strain_states(
        C=C,
        chi_deg=chi_angle,
        sigma_GPa=rss_per_step_GPa,
        tau1_GPa=tau_1_GPa,
        tau2_GPa=tau_2_GPa,
        press_GPa=press_GPa,
    )

    # This line is the current atomman equivalent of the iprPy template's
    # atomman_system_info plus pair_info. It writes initial.dat and returns
    # the LAMMPS setup block.
    atomman_system_info = system.dump("atom_data", f="initial.dat", potential=potential)

    hold_atypes = np.arange(system.natypes // 2 + 1, system.natypes + 1, dtype=int)
    move_atypes = np.setdiff1d(np.arange(1, system.natypes + 1, dtype=int), hold_atypes)

    lmp = lammps(cmdargs=lammps_cmdargs)

    rows = []
    dxa_rows = []

    ref_core = None
    prev_core = None
    jump_found = False
    jump_info = None

    try:
        lmp.command("clear")
        lmp.commands_string(atomman_system_info)

        # Make box triclinic to allow shear strains.
        lmp.command("change_box all triclinic")

        # Get initial boundary dimensions exactly as in strain_system.template.
        lmp.command("variable xmax equal xhi")
        lmp.command("variable xmin equal xlo")
        lmp.command("variable ymax equal yhi")
        lmp.command("variable ymin equal ylo")
        lmp.command("variable zmax equal zhi")
        lmp.command("variable zmin equal zlo")

        # Define strain states to add every step.
        lmp.command(f"variable delta_strain_xx equal {{delta_strain6[0]:.17e}}")
        lmp.command(f"variable delta_strain_yy equal {{delta_strain6[1]:.17e}}")
        lmp.command(f"variable delta_strain_zz equal {{delta_strain6[2]:.17e}}")
        lmp.command(f"variable delta_strain_xy equal {{delta_strain6[5]:.17e}}")
        lmp.command(f"variable delta_strain_xz equal {{delta_strain6[4]:.17e}}")
        lmp.command(f"variable delta_strain_yz equal {{delta_strain6[3]:.17e}}")

        # Define initial strain state.
        lmp.command(f"variable initial_strain_xx equal {{initial_strain6[0]:.17e}}")
        lmp.command(f"variable initial_strain_yy equal {{initial_strain6[1]:.17e}}")
        lmp.command(f"variable initial_strain_zz equal {{initial_strain6[2]:.17e}}")
        lmp.command(f"variable initial_strain_xy equal {{initial_strain6[5]:.17e}}")
        lmp.command(f"variable initial_strain_xz equal {{initial_strain6[4]:.17e}}")
        lmp.command(f"variable initial_strain_yz equal {{initial_strain6[3]:.17e}}")

        # Fixed boundary atoms. For current Fe monopole: type 1 moves, type 2 is fixed.
        lmp.command("group move type " + " ".join(str(i) for i in move_atypes))
        lmp.command("group hold subtract all move")
        lmp.command("fix nomove hold setforce 0.0 0.0 0.0")

        # Computed property variables, as in template.
        lmp.command("compute peatom all pe/atom")
        lmp.command("variable s_step equal 0")
        lmp.command("thermo 1")
        lmp.command("thermo_style custom step pe pxx pyy pzz pxy pxz pyz v_s_step")
        lmp.command("thermo_modify format float %.13e")

        # Run minimization on undeformed system.
        lmp.command(f"minimize {{etol}} {{ftol}} {{maxiter}} {{maxeval}}")

        # Define variable a and b before dynamic variables are defined.
        # Values are updated at each Python loop iteration.
        lmp.command("variable a equal 1")
        lmp.command("variable b equal v_a-1")

        # Dynamic variables copied from the original strain_system.template.
        lmp.command("variable nxhi equal ${{xmax}}*(1+${{delta_strain_xx}}*v_b+${{initial_strain_xx}})")
        lmp.command("variable nxlo equal ${{xmin}}*(1+${{delta_strain_xx}}*v_b+${{initial_strain_xx}})")
        lmp.command("variable nyhi equal ${{ymax}}*(1+${{delta_strain_yy}}*v_b+${{initial_strain_yy}})")
        lmp.command("variable nylo equal ${{ymin}}*(1+${{delta_strain_yy}}*v_b+${{initial_strain_yy}})")
        lmp.command("variable nzhi equal ${{zmax}}*(1+${{delta_strain_zz}}*v_b+${{initial_strain_zz}})")
        lmp.command("variable nzlo equal ${{zmin}}*(1+${{delta_strain_zz}}*v_b+${{initial_strain_zz}})")
        lmp.command("variable nxy equal (${{delta_strain_xy}}*v_b+${{initial_strain_xy}})*(${{ymax}}-${{ymin}})")
        lmp.command("variable nxz equal (${{delta_strain_xz}}*v_b+${{initial_strain_xz}})*(${{zmax}}-${{zmin}})")
        lmp.command("variable nyz equal (${{delta_strain_yz}}*v_b+${{initial_strain_yz}})*(${{zmax}}-${{zmin}})")
        lmp.command("variable s_step equal v_b")

        # Original iprPy uses number_of_steps = rss_steps + 1 and b = a - 1.
        # Therefore b runs from 0 to rss_steps.
        for step in range(rss_steps + 1):
            a_value = step + 1
            redefine_variable_equal(lmp, "a", a_value)

            # Redefine box dimensions for the strain state.
            lmp.command("unfix nomove")
            lmp.command(
                "change_box all "
                "x final ${{nxlo}} ${{nxhi}} "
                "y final ${{nylo}} ${{nyhi}} "
                "z final ${{nzlo}} ${{nzhi}} "
                "xy final ${{nxy}} "
                "xz final ${{nxz}} "
                "yz final ${{nyz}} remap units box"
            )
            lmp.command("fix nomove hold setforce 0.0 0.0 0.0")

            # Run minimization on deformed system.
            lmp.command(f"minimize {{etol}} {{ftol}} {{maxiter}} {{maxeval}}")

            rss_GPa = float(step * rss_per_step_GPa)

            row = {{
                "strain_step": int(step),
                "rss_GPa": rss_GPa,
                "E_total_eV": float(lmp.get_thermo("pe")),
                "p_xx_GPa": get_thermo_gpa(lmp, "pxx"),
                "p_yy_GPa": get_thermo_gpa(lmp, "pyy"),
                "p_zz_GPa": get_thermo_gpa(lmp, "pzz"),
                "p_xy_GPa": get_thermo_gpa(lmp, "pxy"),
                "p_xz_GPa": get_thermo_gpa(lmp, "pxz"),
                "p_yz_GPa": get_thermo_gpa(lmp, "pyz"),
            }}
            rows.append(row)

            # DXA after every relaxed strain state.
            try:
                core = dxa_after_current_minimization(lmp, step)
            except Exception as e:
                if not ALLOW_DXA_FAIL:
                    raise
                dxa_rows.append({{
                    **row,
                    "dxa_status": "dxa_error",
                    "dxa_error": repr(e),
                }})
                continue

            valid, valid_reason = core_is_valid(core)

            if not valid:
                dxa_rows.append({{
                    **row,
                    "dxa_status": valid_reason,
                }})
                continue

            if ref_core is None:
                ref_core = dict(core)

            if prev_core is None:
                prev_core = dict(core)

            dr_ref_A, dr_ref_frac, dx_ref, dy_ref, dsx_ref, dsy_ref = core_displacement(core, ref_core)
            dr_prev_A, dr_prev_frac, dx_prev, dy_prev, dsx_prev, dsy_prev = core_displacement(core, prev_core)

            dxa_row = {{
                **row,
                "dxa_status": "ok",
                **core,
                "dx_from_ref_A": float(dx_ref),
                "dy_from_ref_A": float(dy_ref),
                "dr_from_ref_A": float(dr_ref_A),
                "dsx_from_ref": float(dsx_ref),
                "dsy_from_ref": float(dsy_ref),
                "dr_from_ref_frac": float(dr_ref_frac),
                "dx_from_prev_A": float(dx_prev),
                "dy_from_prev_A": float(dy_prev),
                "dr_from_prev_A": float(dr_prev_A),
                "dsx_from_prev": float(dsx_prev),
                "dsy_from_prev": float(dsy_prev),
                "dr_from_prev_frac": float(dr_prev_frac),
            }}
            dxa_rows.append(dxa_row)

            # Use previous-frame displacement for the jump criterion.
            if step <= DXA_IGNORE_STEPS_LEQ:
                moved = False
            else:
                if DXA_USE_FRACTIONAL:
                    moved = dr_prev_frac >= DXA_DISP_THRESHOLD_FRAC
                else:
                    moved = dr_prev_A >= DXA_DISP_THRESHOLD_A

            prev_core = dict(core)

            if moved:
                jump_found = True
                jump_info = dict(dxa_row)
                try:
                    lmp.command(f"write_dump all custom dxa_jump_step_{{step}}.dump id type x y z c_peatom modify sort id")
                except Exception:
                    pass
                if STOP_ON_DXA_JUMP:
                    break

    finally:
        try:
            lmp.close()
        except Exception:
            pass

    raw = pd.DataFrame(rows)
    raw.to_csv("crss_raw.csv", index=False)

    dxa_df = pd.DataFrame(dxa_rows)
    dxa_df.to_csv("dxa_core_track.csv", index=False)

    if jump_found and jump_info is not None:
        critical_step = int(jump_info["strain_step"])
        crss_GPa = float(jump_info["rss_GPa"])
    else:
        critical_step = None
        crss_GPa = None

    summary = {{
        "job_name": job_name,
        "chi_angle": chi_angle,
        "tau_1_GPa": tau_1_GPa,
        "tau_2_GPa": tau_2_GPa,
        "press_GPa": press_GPa,
        "rss_per_step_GPa": rss_per_step_GPa,
        "rss_steps": rss_steps,
        "dxa_jump_detected": bool(jump_found),
        "critical_step": critical_step,
        "crss_GPa": crss_GPa,
        "jump_info": jump_info,
        "criterion": "previous_frame_dxa_core_displacement",
        "dxa_disp_threshold_A": DXA_DISP_THRESHOLD_A,
        "dxa_disp_threshold_frac": DXA_DISP_THRESHOLD_FRAC,
        "dxa_use_fractional": DXA_USE_FRACTIONAL,
        "dxa_ignore_steps_leq": DXA_IGNORE_STEPS_LEQ,
        "dxa_min_points": DXA_MIN_POINTS,
        "dxa_min_z_span_frac": DXA_MIN_Z_SPAN_FRAC,
        "C11_GPa": C11_GPa,
        "C12_GPa": C12_GPa,
        "C44_GPa": C44_GPa,
    }}

    with open("summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    print("Saved crss_raw.csv, dxa_core_track.csv and summary.json")
    print("summary =", json.dumps(summary, indent=4))


if __name__ == "__main__":
    try:
        run()
    except Exception:
        with open("run_exception.log", "w") as f:
            traceback.print_exc(file=f)
        raise
'''

    (job_dir / "run_crss_job.py").write_text(job_script)


def prepare_job_dir(row: pd.Series) -> Path:
    job_name = safe_job_name(row["job_name"])
    job_dir = RUN_ROOT / job_name
    job_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(DISL_DUMP, job_dir / "disl.dump")
    generate_job_script(job_dir, row)
    return job_dir


def run_one_job(job_dir: Path) -> dict:
    summary_file = job_dir / "summary.json"

    if SKIP_FINISHED and summary_file.exists():
        try:
            with open(summary_file) as f:
                summary = json.load(f)
            summary["status"] = "skipped_existing"
            summary["returncode"] = 0
            return summary
        except Exception:
            pass

    cmd = [sys.executable, "run_crss_job.py"]
    completed = subprocess.run(
        cmd,
        cwd=job_dir,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
    )

    with open(job_dir / "run_stdout.log", "w") as f:
        f.write(completed.stdout)

    if completed.returncode != 0:
        return {
            "job_name": job_dir.name,
            "status": "failed",
            "returncode": completed.returncode,
            "crss_GPa": None,
            "critical_step": None,
        }

    if not summary_file.exists():
        return {
            "job_name": job_dir.name,
            "status": "finished_no_summary",
            "returncode": completed.returncode,
            "crss_GPa": None,
            "critical_step": None,
        }

    with open(summary_file) as f:
        summary = json.load(f)

    summary["status"] = "finished"
    summary["returncode"] = completed.returncode
    return summary


def main() -> None:
    check_required_files()

    jobs = pd.read_csv(JOBS_CSV)
    required_cols = [
        "job_name",
        "chi_angle",
        "tau_1_GPa",
        "tau_2_GPa",
        "press_GPa",
        "rss_per_step_GPa",
        "rss_steps",
    ]

    missing_cols = [c for c in required_cols if c not in jobs.columns]
    if missing_cols:
        raise ValueError(f"jobs.csv missing columns: {missing_cols}")

    if jobs[required_cols].isna().any().any():
        bad = jobs[jobs[required_cols].isna().any(axis=1)]
        raise ValueError(f"jobs.csv contains NaN in required columns:\\n{bad}")

    RUN_ROOT.mkdir(parents=True, exist_ok=True)

    job_dirs = [prepare_job_dir(row) for _, row in jobs.iterrows()]

    all_summaries = []
    n_workers = max(1, int(MAX_PARALLEL_JOBS))

    print(f"Prepared {len(job_dirs)} jobs. Running with {n_workers} parallel worker processes.")
    print(f"Results directory: {RUN_ROOT}")

    with ProcessPoolExecutor(max_workers=n_workers) as exe:
        future_map = {exe.submit(run_one_job, job_dir): job_dir for job_dir in job_dirs}

        for fut in as_completed(future_map):
            job_dir = future_map[fut]
            try:
                summary = fut.result()
            except Exception as e:
                summary = {
                    "job_name": job_dir.name,
                    "status": "driver_exception",
                    "returncode": None,
                    "error": repr(e),
                    "crss_GPa": None,
                    "critical_step": None,
                }

            all_summaries.append(summary)
            print("Result:", summary.get("job_name"), summary.get("status"), summary.get("crss_GPa"))

    summary_df = pd.DataFrame(all_summaries)
    summary_df = summary_df.sort_values("job_name").reset_index(drop=True)
    summary_df.to_csv(RUN_ROOT / "batch_summary.csv", index=False)

    print("\\n============================================================")
    print("All jobs finished.")
    print("Summary file:", RUN_ROOT / "batch_summary.csv")
    print("============================================================")
    print(summary_df)


if __name__ == "__main__":
    main()
