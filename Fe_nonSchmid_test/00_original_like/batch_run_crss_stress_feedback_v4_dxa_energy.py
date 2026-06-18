from pathlib import Path
import shutil
import subprocess
import sys
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

# ============================================================
# Script overview
# ============================================================
# This script performs a batch of atomistic CRSS calculations for a dislocation
# system using LAMMPS, atomman, and OVITO.  Each row in jobs.csv defines one
# loading case, including chi angle, non-glide stresses, pressure, RSS increment,
# and number of loading steps.  The driver script creates an independent working
# directory for every job, writes a job-specific parameter file, generates a
# worker script, and runs multiple jobs in parallel.
#
# Overall workflow:
#
#   1. Read global settings and input paths.
#      The script expects:
#          - jobs.csv
#          - 01_dislocation_z/disl.dump
#          - potential/Fe_Mishin2006.eam.alloy
#      Results are written to a new batch result directory so that the original
#      input files are not overwritten.
#
#   2. Prepare one job directory for each row in jobs.csv.
#      For every job, the driver:
#          - sanitizes the job name;
#          - copies the initial dislocation dump into the job folder;
#          - writes job_params.json;
#          - writes run_crss_stress_worker.py from the embedded WORKER_SCRIPT.
#
#   3. Run each job through the embedded worker script.
#      The worker script:
#          - loads the initial dislocation structure with atomman;
#          - initializes LAMMPS using the Mishin Fe EAM/alloy potential;
#          - converts the prescribed stress state into an elastic strain tensor;
#          - applies strain increments through triclinic box deformation;
#          - minimizes the structure after every loading step;
#          - records actual relaxed stress, energy, and applied strain.
#
#   4. Optional stress-feedback correction.
#      If USE_STRESS_FEEDBACK = True, the worker does not simply follow the
#      nominal strain path.  Instead, after each nominal loading step, it compares
#      the relaxed actual stress tensor against the target theoretical stress
#      tensor and iteratively corrects the applied strain using the elastic
#      compliance tensor:
#
#          delta_epsilon = S : (sigma_target - sigma_actual)
#
#      The feedback loop stops when the maximum stress error is below
#      STRESS_FEEDBACK_TOL_GPA or when STRESS_FEEDBACK_MAX_ITER is reached.
#      The stress-feedback history is written to stress_feedback_trace.csv.
#
#   5. Dislocation tracking by OVITO DXA.
#      After each relaxed loading step, the worker writes a temporary dump file
#      and uses OVITO's DislocationAnalysisModifier to extract the dislocation
#      line.  The script tracks the dislocation core position using the median
#      line coordinates and records displacement relative to:
#          - the initial valid DXA reference frame;
#          - the previous valid DXA frame.
#
#      First motion is detected when the DXA core displacement exceeds the chosen
#      threshold after the ignored initial steps.  The threshold can be evaluated
#      either in fractional coordinates or in Angstrom.
#
#   6. Periodic-slip confirmation.
#      The script can continue after first detected motion and test whether the
#      dislocation has advanced by a prescribed periodic distance.  This prevents
#      identifying a small, transient DXA displacement as a fully confirmed CRSS
#      event.  The final CRSS reported in summary.json can be either:
#          - confirmed periodic-slip CRSS; or
#          - first-motion fallback CRSS, depending on REQUIRE_CONFIRMED_CRSS.
#
#   7. Frame and energy output.
#      The worker can save relaxed dump frames from just before first motion to
#      the end of the post-motion window.  It also records total potential energy
#      at each loading step and can generate energy curves:
#          - energy_trace.csv
#          - energy_curve_total.png
#          - energy_curve_relative.png
#
#   8. Collect batch results.
#      After all jobs finish, the driver reads each job's summary.json and writes
#      a combined batch_summary.csv in the batch result directory.
#
#
# Main modules / sections:
#
#   Manual configuration
#       Defines input paths, potential file, output directory, parallel job count,
#       LAMMPS command-line options, elastic constants, minimization settings,
#       stress-feedback controls, DXA thresholds, periodic-slip settings, and
#       energy/frame output options.
#
#   WORKER_SCRIPT
#       A self-contained Python script written into every job folder.  It performs
#       the actual LAMMPS loading/minimization calculation, stress feedback, DXA
#       analysis, energy recording, motion-frame saving, and job-level summary
#       generation.
#
#   Stress/strain utilities
#       Functions such as rotation_chi(), tensor_to_voigt6(), voigt6_to_tensor(),
#       stress_gpa_to_atomman_units(), and strain_from_stress6_gpa() handle tensor
#       rotations, Voigt notation, unit conversion, and elastic stress-to-strain
#       conversion.
#
#   Loading-state construction
#       compute_stress_and_strain_states() builds the RSS increment, non-glide
#       stress state, pressure state, and their corresponding elastic strain
#       tensors.  These define the nominal loading path.
#
#   LAMMPS box deformation and minimization
#       set_current_strain_variables(), define_box_shape_variables(), and
#       apply_box_strain_and_minimize() control the triclinic simulation cell,
#       apply the current strain tensor, remap atom positions, constrain hold
#       atoms, and minimize the structure.
#
#   Stress-feedback solver
#       solve_strain_for_target_stress() compares target and actual stress after
#       relaxation, applies compliance-based strain corrections, and records both
#       the final stress row and the full feedback trace.
#
#   DXA analysis and core tracking
#       extract_dxa_core(), dxa_after_current_minimization(), core_displacement(),
#       core_is_valid(), and related functions use OVITO DXA to identify the
#       dislocation core and quantify its motion during loading.
#
#   Motion / periodic-slip logic
#       The run() function detects first dislocation motion, optionally continues
#       through a post-motion window, evaluates periodic-slip confirmation, and
#       decides the CRSS definition written to summary.json.
#
#   Output generation
#       The worker writes:
#          - crss_raw.csv
#          - dxa_core_track.csv
#          - dxa_frame_displacement.csv
#          - stress_trace.csv
#          - stress_feedback_trace.csv
#          - energy_trace.csv
#          - saved_motion_frames.csv
#          - summary.json
#
#   Batch driver
#       safe_job_name(), check_required_files(), make_job_params(),
#       prepare_job_dir(), run_one_job(), and main() handle input validation,
#       job-folder creation, parallel execution, error handling, and final
#       aggregation into batch_summary.csv.
#
# Notes:
#
#   - LAMMPS thermo pressure uses the pressure sign convention.  The worker
#     converts it to continuum Cauchy stress using:
#
#          actual_sigma_GPa = - lammps_pressure_GPa
#
#   - Stress components are stored in Voigt order:
#
#          xx, yy, zz, yz, xz, xy
#
#   - SHEAR_STRAIN_SCALE controls how tensor shear strain components are mapped
#     to LAMMPS triclinic tilt factors.  The current value preserves the
#     engineering-shear-like convention used in the existing workflow.
#
#   - This script is intended for static/quasi-static loading with minimization
#     after each strain step, not finite-temperature molecular dynamics.
# ============================================================


# ============================================================
# Manual configuration
# ============================================================
ROOT = Path(__file__).resolve().parent

JOBS_CSV = ROOT / "jobs.csv"
DISL_DUMP = ROOT / "01_dislocation_z" / "disl.dump"
POTENTIAL_DIR = ROOT / "potential"
POTENTIAL_FILE = POTENTIAL_DIR / "Fe_Mishin2006.eam.alloy"

# New result directory. This script does not overwrite the original results.
RUN_ROOT = ROOT / "03_crss_batch_results_stress_feedback_v4_dxa_energy"

# Run one serial LAMMPS Python job per process.
MAX_PARALLEL_JOBS = 12
SKIP_FINISHED = True

# LAMMPS Python interface settings.
LAMMPS_CMDARGS = ["-screen", "none", "-log", "log.lammps"]

# Elastic constants, GPa.
C11_GPA = 243.0
C12_GPA = 145.0
C44_GPA = 116.0

# Shear strain scale used when applying tensor shear strains to LAMMPS triclinic tilt factors.
# For small strain, triclinic tilt corresponds to engineering shear-like box tilt.
# Keeping 2.0 preserves the convention already used in your current iprPy-equivalent script.
SHEAR_STRAIN_SCALE = 2.0

# Minimization settings.
ETOL = 1.0e-12
FTOL = 1.0e-12
MAXITER = 300000
MAXEVAL = 3000000

# ============================================================
# New stress output and optional stress-feedback control
# ============================================================
# Always output stress_trace.csv for every job.
OUTPUT_STRESS_TRACE = True

# False: original strain-controlled loading path, only records actual stress.
# True : after each nominal strain step, iteratively adjusts the applied strain tensor
#        so that the relaxed actual stress tensor approaches the theoretical target stress tensor.
USE_STRESS_FEEDBACK = True

# Stress-feedback settings. Only used when USE_STRESS_FEEDBACK = True.
STRESS_FEEDBACK_MAX_ITER = 20
STRESS_FEEDBACK_TOL_GPA = 1.0e-3
STRESS_FEEDBACK_RELAX = 0.5

# Components to correct.
# "all"       : xx yy zz yz xz xy
# "nonzero"   : only components whose target stress magnitude is above STRESS_COMPONENT_ABS_MIN_GPA
# list/tuple   : any subset, e.g. ["xx", "yy", "zz", "yz", "xz", "xy"]
STRESS_FEEDBACK_COMPONENTS = "all"
STRESS_COMPONENT_ABS_MIN_GPA = 1.0e-12

# Safety cap on cumulative feedback correction strain, relative to the nominal strain of that step.
# This only prevents runaway correction in pathological cases. Set to None to disable.
MAX_CORRECTION_STRAIN_NORM = 5.0e-2

# ============================================================
# DXA settings
# ============================================================
DXA_USE_FRACTIONAL = True
DXA_DISP_THRESHOLD_FRAC = 0.006
DXA_DISP_THRESHOLD_A = 0.8
DXA_IGNORE_STEPS_LEQ = 5
DXA_MIN_POINTS = 4
DXA_MIN_Z_SPAN_FRAC = 0.60
KEEP_DXA_DUMPS = True
ALLOW_DXA_FAIL = True

# ============================================================
# V3 periodic-slip confirmation settings
# ============================================================
# V2 stops at the first detectable DXA motion. V3 records that event as
# first_motion, then continues for a post-motion window to test whether the
# dislocation has moved at least one periodic dislocation position.
STOP_ON_DXA_JUMP = False

# Continue this many additional loading increments after first motion is detected.
POST_MOTION_STEPS = 20

# Write clearly named dumps for the first-motion and post-motion states.
SAVE_MOTION_WINDOW_DUMPS = True
MOTION_DUMP_DIR = "motion_window_dumps"

# Use the Lim-style confirmed slip criterion if a period is supplied.
# If both thresholds are None, V3 will still save the post-motion window and
# report first_motion, but confirmed_periodic_slip will remain False.
CONFIRM_PERIODIC_SLIP = True
PERIODIC_DISLOCATION_DISTANCE_A = None      # e.g. set to the +x easy-core spacing in Angstrom
PERIODIC_DISLOCATION_FRACTION = None        # optional alternative threshold in fractional coordinate
PERIODIC_SLIP_DIRECTION = "first_motion"              # "x", "y", "radial", or "first_motion"
PERIODIC_SLIP_SIGN = 1.0                   # use +1 for +x/+y, -1 for -x/-y
STOP_AFTER_CONFIRMED_PERIODIC_SLIP = False
STOP_AFTER_POST_MOTION_WINDOW = False

# Which value should be written to crss_GPa in summary.json.
# True : crss_GPa is confirmed_crss_GPa only. If not confirmed, crss_GPa = None.
# False: crss_GPa falls back to first_motion_crss_GPa if confirmed_crss_GPa is unavailable.
REQUIRE_CONFIRMED_CRSS = False

# ============================================================
# V4 frame and energy output settings
# ============================================================
# V4 keeps the V3 first-motion / periodic-slip logic, and additionally
# saves all relaxed frames from one frame before first motion to the run end.
SAVE_FRAMES_FROM_PRE_MOTION_TO_END = True
PRE_MOTION_FRAMES_TO_SAVE = 1
MOTION_FRAME_DUMP_DIR = "motion_frames_from_pre_motion_to_end"

# Output a dedicated per-frame DXA displacement table.
OUTPUT_DXA_FRAME_DISPLACEMENT = True
DXA_FRAME_DISPLACEMENT_FILE = "dxa_frame_displacement.csv"

# Output energy data and energy curve figures for every job.
OUTPUT_ENERGY_TRACE = True
ENERGY_TRACE_FILE = "energy_trace.csv"
OUTPUT_ENERGY_PLOTS = True
ENERGY_CURVE_TOTAL_FILE = "energy_curve_total.png"
ENERGY_CURVE_RELATIVE_FILE = "energy_curve_relative.png"
SAVED_MOTION_FRAMES_FILE = "saved_motion_frames.csv"

# ===========================================================
# Template
# ==========================================================
WORKER_SCRIPT = r'''
from pathlib import Path
import json
import traceback
import shutil

import numpy as np
import pandas as pd

import atomman as am
import atomman.unitconvert as uc

from lammps import lammps
from ovito.io import import_file
from ovito.modifiers import DislocationAnalysisModifier


VOIGT_LABELS = ("xx", "yy", "zz", "yz", "xz", "xy")


def load_params():
    with open("job_params.json", "r") as f:
        return json.load(f)


P = load_params()

job_name = P["job_name"]
system_file = P["system_file"]
symbols = tuple(P["symbols"])

chi_angle = float(P["chi_angle"])
tau_1_GPa = float(P["tau_1_GPa"])
tau_2_GPa = float(P["tau_2_GPa"])
press_GPa = float(P["press_GPa"])
rss_per_step_GPa = float(P["rss_per_step_GPa"])
rss_steps = int(P["rss_steps"])

C11_GPa = float(P["C11_GPa"])
C12_GPa = float(P["C12_GPa"])
C44_GPa = float(P["C44_GPa"])
SHEAR_STRAIN_SCALE = float(P["SHEAR_STRAIN_SCALE"])

etol = float(P["ETOL"])
ftol = float(P["FTOL"])
maxiter = int(P["MAXITER"])
maxeval = int(P["MAXEVAL"])
lammps_cmdargs = list(P["LAMMPS_CMDARGS"])

OUTPUT_STRESS_TRACE = bool(P["OUTPUT_STRESS_TRACE"])
USE_STRESS_FEEDBACK = bool(P["USE_STRESS_FEEDBACK"])
STRESS_FEEDBACK_MAX_ITER = int(P["STRESS_FEEDBACK_MAX_ITER"])
STRESS_FEEDBACK_TOL_GPA = float(P["STRESS_FEEDBACK_TOL_GPA"])
STRESS_FEEDBACK_RELAX = float(P["STRESS_FEEDBACK_RELAX"])
STRESS_FEEDBACK_COMPONENTS = P["STRESS_FEEDBACK_COMPONENTS"]
STRESS_COMPONENT_ABS_MIN_GPA = float(P["STRESS_COMPONENT_ABS_MIN_GPA"])
MAX_CORRECTION_STRAIN_NORM = P["MAX_CORRECTION_STRAIN_NORM"]
if MAX_CORRECTION_STRAIN_NORM is not None:
    MAX_CORRECTION_STRAIN_NORM = float(MAX_CORRECTION_STRAIN_NORM)

DXA_USE_FRACTIONAL = bool(P["DXA_USE_FRACTIONAL"])
DXA_DISP_THRESHOLD_FRAC = float(P["DXA_DISP_THRESHOLD_FRAC"])
DXA_DISP_THRESHOLD_A = float(P["DXA_DISP_THRESHOLD_A"])
DXA_IGNORE_STEPS_LEQ = int(P["DXA_IGNORE_STEPS_LEQ"])
DXA_MIN_POINTS = int(P["DXA_MIN_POINTS"])
DXA_MIN_Z_SPAN_FRAC = float(P["DXA_MIN_Z_SPAN_FRAC"])
KEEP_DXA_DUMPS = bool(P["KEEP_DXA_DUMPS"])
ALLOW_DXA_FAIL = bool(P["ALLOW_DXA_FAIL"])
STOP_ON_DXA_JUMP = bool(P["STOP_ON_DXA_JUMP"])
POST_MOTION_STEPS = int(P["POST_MOTION_STEPS"])
SAVE_MOTION_WINDOW_DUMPS = bool(P["SAVE_MOTION_WINDOW_DUMPS"])
MOTION_DUMP_DIR = str(P["MOTION_DUMP_DIR"])
CONFIRM_PERIODIC_SLIP = bool(P["CONFIRM_PERIODIC_SLIP"])
PERIODIC_DISLOCATION_DISTANCE_A = P["PERIODIC_DISLOCATION_DISTANCE_A"]
if PERIODIC_DISLOCATION_DISTANCE_A is not None:
    PERIODIC_DISLOCATION_DISTANCE_A = float(PERIODIC_DISLOCATION_DISTANCE_A)
PERIODIC_DISLOCATION_FRACTION = P["PERIODIC_DISLOCATION_FRACTION"]
if PERIODIC_DISLOCATION_FRACTION is not None:
    PERIODIC_DISLOCATION_FRACTION = float(PERIODIC_DISLOCATION_FRACTION)
PERIODIC_SLIP_DIRECTION = str(P["PERIODIC_SLIP_DIRECTION"]).lower()
PERIODIC_SLIP_SIGN = float(P["PERIODIC_SLIP_SIGN"])
STOP_AFTER_CONFIRMED_PERIODIC_SLIP = bool(P["STOP_AFTER_CONFIRMED_PERIODIC_SLIP"])
STOP_AFTER_POST_MOTION_WINDOW = bool(P["STOP_AFTER_POST_MOTION_WINDOW"])
REQUIRE_CONFIRMED_CRSS = bool(P["REQUIRE_CONFIRMED_CRSS"])

SAVE_FRAMES_FROM_PRE_MOTION_TO_END = bool(P["SAVE_FRAMES_FROM_PRE_MOTION_TO_END"])
PRE_MOTION_FRAMES_TO_SAVE = int(P["PRE_MOTION_FRAMES_TO_SAVE"])
MOTION_FRAME_DUMP_DIR = str(P["MOTION_FRAME_DUMP_DIR"])
OUTPUT_DXA_FRAME_DISPLACEMENT = bool(P["OUTPUT_DXA_FRAME_DISPLACEMENT"])
DXA_FRAME_DISPLACEMENT_FILE = str(P["DXA_FRAME_DISPLACEMENT_FILE"])
OUTPUT_ENERGY_TRACE = bool(P["OUTPUT_ENERGY_TRACE"])
ENERGY_TRACE_FILE = str(P["ENERGY_TRACE_FILE"])
OUTPUT_ENERGY_PLOTS = bool(P["OUTPUT_ENERGY_PLOTS"])
ENERGY_CURVE_TOTAL_FILE = str(P["ENERGY_CURVE_TOTAL_FILE"])
ENERGY_CURVE_RELATIVE_FILE = str(P["ENERGY_CURVE_RELATIVE_FILE"])
SAVED_MOTION_FRAMES_FILE = str(P["SAVED_MOTION_FRAMES_FILE"])


def rotation_chi(chi_deg):
    chi = np.deg2rad(float(chi_deg))
    return np.array([
        [np.cos(chi), np.sin(chi), 0.0],
        [-np.sin(chi), np.cos(chi), 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=float)


def tensor_to_voigt6(tensor):
    return np.array([
        tensor[0, 0], tensor[1, 1], tensor[2, 2],
        tensor[1, 2], tensor[0, 2], tensor[0, 1],
    ], dtype=float)


def voigt6_to_tensor(v6):
    return np.array([
        [v6[0], v6[5], v6[4]],
        [v6[5], v6[1], v6[3]],
        [v6[4], v6[3], v6[2]],
    ], dtype=float)


def stress_gpa_to_atomman_units(stress6_gpa):
    return np.array([uc.set_in_units(float(x), "GPa") for x in stress6_gpa], dtype=float)


def strain_from_stress6_gpa(C, stress6_gpa):
    return C.Sij.dot(stress_gpa_to_atomman_units(stress6_gpa))


def compute_stress_and_strain_states(C, chi_deg, rss_increment_GPa, tau1_GPa, tau2_GPa, press_GPa):
    """
    Returns four arrays in Voigt order xx yy zz yz xz xy:
      sigma_increment6_GPa: stress increment per RSS step
      initial_stress6_GPa : fixed non-glide / pressure stress state at step 0
      delta_strain6       : elastic strain increment corresponding to sigma_increment6_GPa
      initial_strain6     : elastic strain corresponding to initial_stress6_GPa
    """
    sigma = float(rss_increment_GPa)
    tau1 = float(tau1_GPa)
    tau2 = float(tau2_GPa)
    press = float(press_GPa)

    # Resolved shear stress increment. Before chi rotation, the line direction is z
    # and the primary slip plane is xz, following the iprPy dislocation_monopole_crss convention.
    sigma_tensor = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, sigma],
        [0.0, sigma, 0.0],
    ], dtype=float)

    tau_1_tensor = np.array([
        [-tau1, 0.0, 0.0],
        [0.0, tau1, 0.0],
        [0.0, 0.0, 0.0],
    ], dtype=float)

    tau_2_tensor = np.array([
        [0.0, 0.0, 0.0],
        [0.0, tau2, 0.0],
        [0.0, 0.0, -tau2],
    ], dtype=float)

    # Positive press_GPa means hydrostatic compression, i.e. negative Cauchy stress.
    press_tensor = np.array([
        [-press, 0.0, 0.0],
        [0.0, -press, 0.0],
        [0.0, 0.0, -press],
    ], dtype=float)

    initial_tensor = tau_1_tensor + tau_2_tensor + press_tensor

    T = rotation_chi(chi_deg)
    sigma_tensor = np.einsum("il,jm,lm->ij", T, T, sigma_tensor)
    initial_tensor = np.einsum("il,jm,lm->ij", T, T, initial_tensor)

    sigma_increment6_GPa = tensor_to_voigt6(sigma_tensor)
    initial_stress6_GPa = tensor_to_voigt6(initial_tensor)

    delta_strain6 = strain_from_stress6_gpa(C, sigma_increment6_GPa)
    initial_strain6 = strain_from_stress6_gpa(C, initial_stress6_GPa)

    return sigma_increment6_GPa, initial_stress6_GPa, delta_strain6, initial_strain6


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

    pts = max(lines, key=lambda a: a.shape[0])

    H, origin = get_cell_matrix_and_origin(data)
    frac = cart_to_frac(pts, H, origin)

    z_span = float(np.max(pts[:, 2]) - np.min(pts[:, 2]))
    lz = float(np.linalg.norm(H[:, 2]))

    return {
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
    }


def dxa_after_current_minimization(lmp, step):
    dump_file = Path(f"tmp_dxa_step_{step}.dump")
    lmp.command(f"write_dump all custom {dump_file} id type x y z c_peatom modify sort id")

    try:
        core = extract_dxa_core(dump_file)
    finally:
        if dump_file.exists() and not KEEP_DXA_DUMPS and not SAVE_FRAMES_FROM_PRE_MOTION_TO_END:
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


def make_motion_dump(lmp, step, tag):
    if not SAVE_MOTION_WINDOW_DUMPS:
        return None
    dump_dir = Path(MOTION_DUMP_DIR)
    dump_dir.mkdir(parents=True, exist_ok=True)
    filename = dump_dir / f"{tag}_step_{int(step):06d}.dump"
    try:
        lmp.command(f"write_dump all custom {filename} id type x y z c_peatom modify sort id")
        return str(filename)
    except Exception:
        return None


def copy_tmp_dxa_dump_to_motion_frames(step, tag):
    """Copy an already written tmp_dxa_step_*.dump into the V4 motion-frame folder.

    This avoids rewriting older frames after the simulation has advanced.  The
    previous frame can only be copied if the temporary DXA dump is still present,
    therefore V4 keeps KEEP_DXA_DUMPS=True by default.
    """
    if not SAVE_FRAMES_FROM_PRE_MOTION_TO_END:
        return None

    step = int(step)
    src = Path(f"tmp_dxa_step_{step}.dump")
    if not src.exists():
        return None

    dump_dir = Path(MOTION_FRAME_DUMP_DIR)
    dump_dir.mkdir(parents=True, exist_ok=True)
    dst = dump_dir / f"{tag}_step_{step:06d}.dump"
    try:
        shutil.copy2(src, dst)
        return str(dst)
    except Exception:
        return None


def make_energy_outputs(raw_df, dxa_df):
    if raw_df.empty:
        return None

    cols = [c for c in [
        "strain_step", "rss_GPa", "E_total_eV",
        "feedback_enabled", "feedback_iter", "feedback_converged", "stress_error_max_abs_GPa",
    ] if c in raw_df.columns]
    energy_df = raw_df[cols].copy()
    energy_df["dE_from_initial_eV"] = energy_df["E_total_eV"] - float(energy_df["E_total_eV"].iloc[0])
    energy_df["dE_from_prev_eV"] = energy_df["E_total_eV"].diff()

    if dxa_df is not None and not dxa_df.empty:
        dxa_cols = [c for c in [
            "strain_step", "dxa_status", "x_core", "y_core", "sx_core", "sy_core",
            "dx_from_prev_A", "dy_from_prev_A", "dr_from_prev_A",
            "dsx_from_prev", "dsy_from_prev", "dr_from_prev_frac",
            "dx_from_ref_A", "dy_from_ref_A", "dr_from_ref_A",
            "moved_by_dxa_threshold", "post_first_motion_step",
            "periodic_progress_A", "periodic_progress_frac", "motion_frame_dump",
        ] if c in dxa_df.columns]
        if "strain_step" in dxa_cols:
            energy_df = energy_df.merge(dxa_df[dxa_cols], on="strain_step", how="left")

    if OUTPUT_ENERGY_TRACE:
        energy_df.to_csv(ENERGY_TRACE_FILE, index=False)

    if OUTPUT_ENERGY_PLOTS:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(7.0, 4.5))
            ax.plot(energy_df["rss_GPa"], energy_df["E_total_eV"], marker="o")
            ax.set_xlabel("RSS (GPa)")
            ax.set_ylabel("Total potential energy (eV)")
            ax.set_title("Energy curve")
            fig.tight_layout()
            fig.savefig(ENERGY_CURVE_TOTAL_FILE, dpi=300)
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(7.0, 4.5))
            ax.plot(energy_df["rss_GPa"], energy_df["dE_from_initial_eV"], marker="o")
            ax.set_xlabel("RSS (GPa)")
            ax.set_ylabel("Energy change from initial state (eV)")
            ax.set_title("Relative energy curve")
            fig.tight_layout()
            fig.savefig(ENERGY_CURVE_RELATIVE_FILE, dpi=300)
            plt.close(fig)
        except Exception as e:
            with open("energy_plot_warning.log", "w") as f:
                f.write(repr(e))

    return energy_df


def periodic_progress_from_row(dxa_row, first_motion_direction=None):
    """Return signed progress relative to the initial valid DXA reference.

    For PERIODIC_SLIP_DIRECTION = "x" or "y", the progress is the signed
    Cartesian displacement along that axis and its corresponding fractional
    displacement.  For "radial", the progress is the radial displacement.
    For "first_motion", the projection direction is fixed by the first
    detected motion vector.
    """
    direction = PERIODIC_SLIP_DIRECTION

    if direction == "x":
        progress_A = PERIODIC_SLIP_SIGN * float(dxa_row.get("dx_from_ref_A", np.nan))
        progress_frac = PERIODIC_SLIP_SIGN * float(dxa_row.get("dsx_from_ref", np.nan))
        return progress_A, progress_frac

    if direction == "y":
        progress_A = PERIODIC_SLIP_SIGN * float(dxa_row.get("dy_from_ref_A", np.nan))
        progress_frac = PERIODIC_SLIP_SIGN * float(dxa_row.get("dsy_from_ref", np.nan))
        return progress_A, progress_frac

    if direction == "radial":
        return float(dxa_row.get("dr_from_ref_A", np.nan)), float(dxa_row.get("dr_from_ref_frac", np.nan))

    if direction == "first_motion":
        if first_motion_direction is None:
            return float("nan"), float("nan")
        ux, uy = first_motion_direction
        progress_A = ux * float(dxa_row.get("dx_from_ref_A", np.nan)) + uy * float(dxa_row.get("dy_from_ref_A", np.nan))
        # Fractional projection is only approximate if the box is strongly triclinic,
        # but is useful as a diagnostic companion to the Cartesian projection.
        progress_frac = ux * float(dxa_row.get("dsx_from_ref", np.nan)) + uy * float(dxa_row.get("dsy_from_ref", np.nan))
        return progress_A, progress_frac

    raise ValueError(f"Unknown PERIODIC_SLIP_DIRECTION: {PERIODIC_SLIP_DIRECTION}")


def periodic_slip_is_confirmed(progress_A, progress_frac):
    if not CONFIRM_PERIODIC_SLIP:
        return False

    confirmed_by_A = False
    confirmed_by_frac = False

    if PERIODIC_DISLOCATION_DISTANCE_A is not None and np.isfinite(progress_A):
        confirmed_by_A = progress_A >= PERIODIC_DISLOCATION_DISTANCE_A

    if PERIODIC_DISLOCATION_FRACTION is not None and np.isfinite(progress_frac):
        confirmed_by_frac = progress_frac >= PERIODIC_DISLOCATION_FRACTION

    return bool(confirmed_by_A or confirmed_by_frac)


def core_is_valid(core):
    if core is None:
        return False, "no_core"

    if core.get("n_line_points", 0) < DXA_MIN_POINTS:
        return False, "too_few_points"

    z_span_frac = core.get("z_span_frac", np.nan)
    if np.isfinite(z_span_frac) and z_span_frac < DXA_MIN_Z_SPAN_FRAC:
        return False, "short_z_span"

    return True, "ok"


def get_lammps_pressure6_gpa(lmp):
    # LAMMPS metal pressure unit is bar; 1 GPa = 10000 bar.
    return np.array([
        float(lmp.get_thermo("pxx")) / 10000.0,
        float(lmp.get_thermo("pyy")) / 10000.0,
        float(lmp.get_thermo("pzz")) / 10000.0,
        float(lmp.get_thermo("pyz")) / 10000.0,
        float(lmp.get_thermo("pxz")) / 10000.0,
        float(lmp.get_thermo("pxy")) / 10000.0,
    ], dtype=float)


def get_actual_stress6_gpa(lmp):
    # LAMMPS thermo pressure tensor follows pressure sign convention.
    # For continuum Cauchy stress, use sigma = -p.
    return -get_lammps_pressure6_gpa(lmp)


def redefine_variable_equal(lmp, name, value):
    try:
        lmp.command(f"variable {name} delete")
    except Exception:
        pass
    lmp.command(f"variable {name} equal {float(value):.17e}")


def set_current_strain_variables(lmp, strain6_tensor):
    # strain6_tensor is the true small-strain tensor in Voigt order xx yy zz yz xz xy.
    # LAMMPS tilt variables use engineering-shear-like box tilt, hence the scale factor.
    box_strain = {
        "xx": strain6_tensor[0],
        "yy": strain6_tensor[1],
        "zz": strain6_tensor[2],
        "yz": SHEAR_STRAIN_SCALE * strain6_tensor[3],
        "xz": SHEAR_STRAIN_SCALE * strain6_tensor[4],
        "xy": SHEAR_STRAIN_SCALE * strain6_tensor[5],
    }
    for key, value in box_strain.items():
        redefine_variable_equal(lmp, f"current_strain_{key}", value)


def define_box_shape_variables(lmp):
    # Important: use v_current_strain_* instead of ${current_strain_*}.
    # ${...} is expanded when this command is parsed, which would freeze the
    # strain values at their initial values. v_... keeps the expression dynamic
    # so that later Python-side redefinition of current_strain_* is honored.
    lmp.command("variable nxhi equal ${xmax}*(1+v_current_strain_xx)")
    lmp.command("variable nxlo equal ${xmin}*(1+v_current_strain_xx)")
    lmp.command("variable nyhi equal ${ymax}*(1+v_current_strain_yy)")
    lmp.command("variable nylo equal ${ymin}*(1+v_current_strain_yy)")
    lmp.command("variable nzhi equal ${zmax}*(1+v_current_strain_zz)")
    lmp.command("variable nzlo equal ${zmin}*(1+v_current_strain_zz)")
    lmp.command("variable nxy equal v_current_strain_xy*(${ymax}-${ymin})")
    lmp.command("variable nxz equal v_current_strain_xz*(${zmax}-${zmin})")
    lmp.command("variable nyz equal v_current_strain_yz*(${zmax}-${zmin})")


def apply_box_strain_and_minimize(lmp, strain6_tensor):
    set_current_strain_variables(lmp, strain6_tensor)
    lmp.command("unfix nomove")
    lmp.command(
        "change_box all "
        "x final ${nxlo} ${nxhi} "
        "y final ${nylo} ${nyhi} "
        "z final ${nzlo} ${nzhi} "
        "xy final ${nxy} "
        "xz final ${nxz} "
        "yz final ${nyz} remap units box"
    )
    lmp.command("fix nomove hold setforce 0.0 0.0 0.0")
    lmp.command(f"minimize {etol} {ftol} {maxiter} {maxeval}")


def component_mask(target6_gpa):
    if isinstance(STRESS_FEEDBACK_COMPONENTS, str):
        if STRESS_FEEDBACK_COMPONENTS.lower() == "all":
            return np.ones(6, dtype=bool)
        if STRESS_FEEDBACK_COMPONENTS.lower() == "nonzero":
            return np.abs(target6_gpa) > STRESS_COMPONENT_ABS_MIN_GPA
        raise ValueError(f"Unknown STRESS_FEEDBACK_COMPONENTS: {STRESS_FEEDBACK_COMPONENTS}")

    requested = set(str(x).lower() for x in STRESS_FEEDBACK_COMPONENTS)
    return np.array([label in requested for label in VOIGT_LABELS], dtype=bool)


def make_stress_row(step, rss_GPa, target6, actual6, pressure6, strain6, correction6,
                    feedback_iter, feedback_converged, stress_error_norm, stress_error_max_abs):
    err6 = target6 - actual6
    row = {
        "strain_step": int(step),
        "rss_GPa": float(rss_GPa),
        "feedback_enabled": bool(USE_STRESS_FEEDBACK),
        "feedback_iter": int(feedback_iter),
        "feedback_converged": bool(feedback_converged),
        "stress_error_norm_GPa": float(stress_error_norm),
        "stress_error_max_abs_GPa": float(stress_error_max_abs),
        "E_total_eV": float(lmp_global.get_thermo("pe")),
    }

    for i, label in enumerate(VOIGT_LABELS):
        row[f"target_sigma_{label}_GPa"] = float(target6[i])
        row[f"actual_sigma_{label}_GPa"] = float(actual6[i])
        row[f"error_sigma_{label}_GPa"] = float(err6[i])
        row[f"lammps_p_{label}_GPa"] = float(pressure6[i])
        row[f"applied_strain_{label}"] = float(strain6[i])
        row[f"correction_strain_{label}"] = float(correction6[i])
    return row


def solve_strain_for_target_stress(lmp, step, nominal_strain6, target_stress6_GPa):
    """
    Applies nominal strain and, if enabled, iteratively corrects the strain tensor by
    delta_epsilon = S : (sigma_target - sigma_actual).
    """
    mask = component_mask(target_stress6_GPa)
    current_strain6 = nominal_strain6.copy()
    correction_total6 = np.zeros(6, dtype=float)
    feedback_trace = []

    max_iter = STRESS_FEEDBACK_MAX_ITER if USE_STRESS_FEEDBACK else 1
    converged = False
    last_actual6 = None
    last_pressure6 = None
    last_error6 = None
    last_error_norm = np.nan
    last_error_max_abs = np.nan

    for it in range(max_iter):
        apply_box_strain_and_minimize(lmp, current_strain6)
        actual6 = get_actual_stress6_gpa(lmp)
        pressure6 = get_lammps_pressure6_gpa(lmp)
        error6 = target_stress6_GPa - actual6
        masked_error6 = np.where(mask, error6, 0.0)

        error_norm = float(np.linalg.norm(masked_error6))
        error_max_abs = float(np.max(np.abs(masked_error6))) if np.any(mask) else 0.0
        converged = error_max_abs <= STRESS_FEEDBACK_TOL_GPA

        feedback_trace.append(make_stress_row(
            step=step,
            rss_GPa=step * rss_per_step_GPa,
            target6=target_stress6_GPa,
            actual6=actual6,
            pressure6=pressure6,
            strain6=current_strain6,
            correction6=correction_total6,
            feedback_iter=it,
            feedback_converged=converged,
            stress_error_norm=error_norm,
            stress_error_max_abs=error_max_abs,
        ))

        last_actual6 = actual6
        last_pressure6 = pressure6
        last_error6 = error6
        last_error_norm = error_norm
        last_error_max_abs = error_max_abs

        if (not USE_STRESS_FEEDBACK) or converged:
            break

        dstrain6 = strain_from_stress6_gpa(C_global, masked_error6)
        dstrain6 *= STRESS_FEEDBACK_RELAX

        proposed_correction6 = correction_total6 + dstrain6
        if MAX_CORRECTION_STRAIN_NORM is not None:
            corr_norm = float(np.linalg.norm(proposed_correction6))
            if corr_norm > MAX_CORRECTION_STRAIN_NORM:
                proposed_correction6 *= MAX_CORRECTION_STRAIN_NORM / corr_norm
                dstrain6 = proposed_correction6 - correction_total6

        correction_total6 += dstrain6
        current_strain6 = nominal_strain6 + correction_total6

    final_row = make_stress_row(
        step=step,
        rss_GPa=step * rss_per_step_GPa,
        target6=target_stress6_GPa,
        actual6=last_actual6,
        pressure6=last_pressure6,
        strain6=current_strain6,
        correction6=correction_total6,
        feedback_iter=len(feedback_trace) - 1,
        feedback_converged=converged,
        stress_error_norm=last_error_norm,
        stress_error_max_abs=last_error_max_abs,
    )
    return current_strain6, final_row, feedback_trace


def run():
    global C_global, lmp_global

    print("========================================")
    print("Running stress-output / optional-stress-feedback DXA-CRSS job:", job_name)
    print("chi_angle =", chi_angle)
    print("tau_1_GPa =", tau_1_GPa)
    print("tau_2_GPa =", tau_2_GPa)
    print("press_GPa =", press_GPa)
    print("rss_per_step_GPa =", rss_per_step_GPa)
    print("rss_steps =", rss_steps)
    print("USE_STRESS_FEEDBACK =", USE_STRESS_FEEDBACK)
    print("POST_MOTION_STEPS =", POST_MOTION_STEPS)
    print("PERIODIC_DISLOCATION_DISTANCE_A =", PERIODIC_DISLOCATION_DISTANCE_A)
    print("PERIODIC_DISLOCATION_FRACTION =", PERIODIC_DISLOCATION_FRACTION)
    print("PERIODIC_SLIP_DIRECTION =", PERIODIC_SLIP_DIRECTION)
    print("SAVE_FRAMES_FROM_PRE_MOTION_TO_END =", SAVE_FRAMES_FROM_PRE_MOTION_TO_END)
    print("MOTION_FRAME_DUMP_DIR =", MOTION_FRAME_DUMP_DIR)
    print("OUTPUT_ENERGY_TRACE =", OUTPUT_ENERGY_TRACE)
    print("========================================")

    pot_dir = Path("../../potential").resolve()
    pot_file = P["potential_file_name"]
    if not (pot_dir / pot_file).exists():
        raise FileNotFoundError(f"Potential file not found: {pot_dir / pot_file}")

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

    C_global = am.ElasticConstants(
        C11=uc.set_in_units(C11_GPa, "GPa"),
        C12=uc.set_in_units(C12_GPa, "GPa"),
        C44=uc.set_in_units(C44_GPa, "GPa"),
    )

    sigma_increment6_GPa, initial_stress6_GPa, delta_strain6, initial_strain6 = compute_stress_and_strain_states(
        C=C_global,
        chi_deg=chi_angle,
        rss_increment_GPa=rss_per_step_GPa,
        tau1_GPa=tau_1_GPa,
        tau2_GPa=tau_2_GPa,
        press_GPa=press_GPa,
    )

    atomman_system_info = system.dump("atom_data", f="initial.dat", potential=potential)

    hold_atypes = np.arange(system.natypes // 2 + 1, system.natypes + 1, dtype=int)
    move_atypes = np.setdiff1d(np.arange(1, system.natypes + 1, dtype=int), hold_atypes)

    lmp_global = lammps(cmdargs=lammps_cmdargs)

    rows = []
    dxa_rows = []
    stress_rows = []
    feedback_rows = []
    saved_motion_frame_rows = []

    ref_core = None
    prev_core = None

    # V2-compatible first-motion state.
    jump_found = False
    jump_info = None

    # V3 Lim-style confirmed periodic-slip state.
    first_motion_found = False
    first_motion_step = None
    first_motion_info = None
    first_motion_direction = None
    post_motion_count = 0

    confirmed_periodic_slip = False
    confirmed_slip_step = None
    confirmed_slip_info = None

    try:
        lmp_global.command("clear")
        lmp_global.commands_string(atomman_system_info)
        lmp_global.command("change_box all triclinic")

        # Reference dimensions. All applied strain states are defined relative to this cell.
        lmp_global.command("variable xmax equal xhi")
        lmp_global.command("variable xmin equal xlo")
        lmp_global.command("variable ymax equal yhi")
        lmp_global.command("variable ymin equal ylo")
        lmp_global.command("variable zmax equal zhi")
        lmp_global.command("variable zmin equal zlo")

        # Initialize current strain variables before defining dynamic box variables.
        set_current_strain_variables(lmp_global, np.zeros(6, dtype=float))
        define_box_shape_variables(lmp_global)

        lmp_global.command("group move type " + " ".join(str(i) for i in move_atypes))
        lmp_global.command("group hold subtract all move")
        lmp_global.command("fix nomove hold setforce 0.0 0.0 0.0")

        lmp_global.command("compute peatom all pe/atom")
        lmp_global.command("thermo 1")
        lmp_global.command("thermo_style custom step pe pxx pyy pzz pxy pxz pyz")
        lmp_global.command("thermo_modify format float %.13e")

        # Minimize the undeformed input once before the strain path starts.
        lmp_global.command(f"minimize {etol} {ftol} {maxiter} {maxeval}")

        for step in range(rss_steps + 1):
            rss_GPa = float(step * rss_per_step_GPa)
            nominal_strain6 = initial_strain6 + step * delta_strain6
            target_stress6_GPa = initial_stress6_GPa + step * sigma_increment6_GPa

            final_strain6, row, fb_trace = solve_strain_for_target_stress(
                lmp_global, step, nominal_strain6, target_stress6_GPa
            )

            stress_rows.append(row)
            feedback_rows.extend(fb_trace)

            # Backward-compatible raw output, but with corrected stress notation added.
            raw_row = {
                "strain_step": int(step),
                "rss_GPa": rss_GPa,
                "E_total_eV": float(lmp_global.get_thermo("pe")),
                "feedback_enabled": bool(USE_STRESS_FEEDBACK),
                "feedback_iter": int(row["feedback_iter"]),
                "feedback_converged": bool(row["feedback_converged"]),
                "stress_error_max_abs_GPa": float(row["stress_error_max_abs_GPa"]),
            }
            for label in VOIGT_LABELS:
                raw_row[f"p_{label}_GPa"] = float(row[f"lammps_p_{label}_GPa"])
                raw_row[f"sigma_{label}_GPa"] = float(row[f"actual_sigma_{label}_GPa"])
                raw_row[f"target_sigma_{label}_GPa"] = float(row[f"target_sigma_{label}_GPa"])
                raw_row[f"applied_strain_{label}"] = float(row[f"applied_strain_{label}"])
            rows.append(raw_row)

            try:
                core = dxa_after_current_minimization(lmp_global, step)
            except Exception as e:
                if not ALLOW_DXA_FAIL:
                    raise
                dxa_rows.append({
                    **raw_row,
                    "dxa_status": "dxa_error",
                    "dxa_error": repr(e),
                })
                continue

            valid, valid_reason = core_is_valid(core)
            if not valid:
                dxa_rows.append({
                    **raw_row,
                    "dxa_status": valid_reason,
                })
                continue

            if ref_core is None:
                ref_core = dict(core)
            if prev_core is None:
                prev_core = dict(core)

            dr_ref_A, dr_ref_frac, dx_ref, dy_ref, dsx_ref, dsy_ref = core_displacement(core, ref_core)
            dr_prev_A, dr_prev_frac, dx_prev, dy_prev, dsx_prev, dsy_prev = core_displacement(core, prev_core)

            dxa_row = {
                **raw_row,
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
            }
            dxa_rows.append(dxa_row)

            if step <= DXA_IGNORE_STEPS_LEQ:
                moved = False
            else:
                moved = dr_prev_frac >= DXA_DISP_THRESHOLD_FRAC if DXA_USE_FRACTIONAL else dr_prev_A >= DXA_DISP_THRESHOLD_A

            dxa_rows[-1]["moved_by_dxa_threshold"] = bool(moved)
            dxa_rows[-1]["dxa_motion_metric"] = "dr_from_prev_frac" if DXA_USE_FRACTIONAL else "dr_from_prev_A"
            dxa_rows[-1]["dxa_motion_threshold"] = float(DXA_DISP_THRESHOLD_FRAC if DXA_USE_FRACTIONAL else DXA_DISP_THRESHOLD_A)

            if moved and not first_motion_found:
                first_motion_found = True
                first_motion_step = int(step)
                first_motion_info = dict(dxa_row)

                # Keep the original V2 names as aliases for backward compatibility.
                jump_found = True
                jump_info = dict(dxa_row)

                # If requested, define the projection direction from the first-motion vector.
                if PERIODIC_SLIP_DIRECTION == "first_motion":
                    norm = float(np.sqrt(dx_ref * dx_ref + dy_ref * dy_ref))
                    if norm > 0:
                        first_motion_direction = (float(dx_ref / norm), float(dy_ref / norm))
                    else:
                        first_motion_direction = (1.0, 0.0)

                dump_path = make_motion_dump(lmp_global, step, "first_motion")
                if dump_path is not None:
                    first_motion_info["motion_dump"] = dump_path
                    jump_info["motion_dump"] = dump_path

                # V4: copy the first-motion previous frame(s) and the first-motion frame
                # into a dedicated folder.  These dumps are the relaxed states used for DXA.
                if SAVE_FRAMES_FROM_PRE_MOTION_TO_END:
                    for pre_step in range(max(0, step - PRE_MOTION_FRAMES_TO_SAVE), step):
                        pre_path = copy_tmp_dxa_dump_to_motion_frames(pre_step, "pre_first_motion")
                        saved_motion_frame_rows.append({
                            "frame_tag": "pre_first_motion",
                            "strain_step": int(pre_step),
                            "rss_GPa": float(pre_step * rss_per_step_GPa),
                            "frame_dump": pre_path,
                        })
                    cur_path = copy_tmp_dxa_dump_to_motion_frames(step, "first_motion")
                    dxa_rows[-1]["motion_frame_dump"] = cur_path
                    saved_motion_frame_rows.append({
                        "frame_tag": "first_motion",
                        "strain_step": int(step),
                        "rss_GPa": float(rss_GPa),
                        "frame_dump": cur_path,
                    })

                # Preserve the old behavior if explicitly requested.
                if STOP_ON_DXA_JUMP:
                    prev_core = dict(core)
                    break

            if first_motion_found:
                post_motion_count = int(step - first_motion_step)
                progress_A, progress_frac = periodic_progress_from_row(dxa_row, first_motion_direction)
                dxa_rows[-1]["post_first_motion_step"] = post_motion_count
                dxa_rows[-1]["periodic_progress_A"] = float(progress_A)
                dxa_rows[-1]["periodic_progress_frac"] = float(progress_frac)

                if SAVE_MOTION_WINDOW_DUMPS and step >= first_motion_step:
                    tag = "post_motion" if step > first_motion_step else "first_motion_repeat"
                    dump_path = make_motion_dump(lmp_global, step, tag)
                    if dump_path is not None:
                        dxa_rows[-1]["motion_dump"] = dump_path

                # V4: save every relaxed frame from first_motion_step to the run end.
                # The previous frame was copied when first motion was first detected.
                if SAVE_FRAMES_FROM_PRE_MOTION_TO_END and step > first_motion_step:
                    frame_path = copy_tmp_dxa_dump_to_motion_frames(step, "post_first_motion")
                    dxa_rows[-1]["motion_frame_dump"] = frame_path
                    saved_motion_frame_rows.append({
                        "frame_tag": "post_first_motion",
                        "strain_step": int(step),
                        "rss_GPa": float(rss_GPa),
                        "post_first_motion_step": int(post_motion_count),
                        "periodic_progress_A": float(progress_A),
                        "periodic_progress_frac": float(progress_frac),
                        "frame_dump": frame_path,
                    })

                if (not confirmed_periodic_slip) and periodic_slip_is_confirmed(progress_A, progress_frac):
                    confirmed_periodic_slip = True
                    confirmed_slip_step = int(step)
                    confirmed_slip_info = dict(dxa_rows[-1])
                    confirmed_slip_info["confirmed_by_periodic_distance_A"] = PERIODIC_DISLOCATION_DISTANCE_A
                    confirmed_slip_info["confirmed_by_periodic_fraction"] = PERIODIC_DISLOCATION_FRACTION
                    confirmed_slip_info["periodic_progress_A"] = float(progress_A)
                    confirmed_slip_info["periodic_progress_frac"] = float(progress_frac)
                    make_motion_dump(lmp_global, step, "confirmed_periodic_slip")

                    if STOP_AFTER_CONFIRMED_PERIODIC_SLIP:
                        prev_core = dict(core)
                        break

                if (not confirmed_periodic_slip) and STOP_AFTER_POST_MOTION_WINDOW and post_motion_count >= POST_MOTION_STEPS:
                    prev_core = dict(core)
                    break

            prev_core = dict(core)

    finally:
        try:
            lmp_global.close()
        except Exception:
            pass

    raw_df = pd.DataFrame(rows)
    dxa_df = pd.DataFrame(dxa_rows)
    stress_df = pd.DataFrame(stress_rows)
    feedback_df = pd.DataFrame(feedback_rows)
    saved_frames_df = pd.DataFrame(saved_motion_frame_rows)

    raw_df.to_csv("crss_raw.csv", index=False)
    dxa_df.to_csv("dxa_core_track.csv", index=False)
    stress_df.to_csv("stress_trace.csv", index=False)
    feedback_df.to_csv("stress_feedback_trace.csv", index=False)
    saved_frames_df.to_csv(SAVED_MOTION_FRAMES_FILE, index=False)

    if OUTPUT_DXA_FRAME_DISPLACEMENT:
        disp_cols = [c for c in [
            "strain_step", "rss_GPa", "dxa_status",
            "x_core", "y_core", "z_core", "sx_core", "sy_core", "sz_core",
            "dx_from_prev_A", "dy_from_prev_A", "dr_from_prev_A",
            "dsx_from_prev", "dsy_from_prev", "dr_from_prev_frac",
            "dx_from_ref_A", "dy_from_ref_A", "dr_from_ref_A",
            "dsx_from_ref", "dsy_from_ref", "dr_from_ref_frac",
            "moved_by_dxa_threshold", "dxa_motion_metric", "dxa_motion_threshold",
            "post_first_motion_step", "periodic_progress_A", "periodic_progress_frac",
            "E_total_eV", "stress_error_max_abs_GPa", "feedback_converged",
            "motion_dump", "motion_frame_dump",
        ] if c in dxa_df.columns]
        dxa_df[disp_cols].to_csv(DXA_FRAME_DISPLACEMENT_FILE, index=False)

    energy_df = make_energy_outputs(raw_df, dxa_df)

    if first_motion_found and first_motion_info is not None:
        first_motion_crss_GPa = float(first_motion_info["rss_GPa"])
    else:
        first_motion_crss_GPa = None

    if confirmed_periodic_slip and confirmed_slip_info is not None:
        confirmed_crss_GPa = float(confirmed_slip_info["rss_GPa"])
    else:
        confirmed_crss_GPa = None

    if confirmed_crss_GPa is not None:
        critical_step = int(confirmed_slip_step)
        crss_GPa = confirmed_crss_GPa
        crss_definition = "confirmed_periodic_slip"
    elif (not REQUIRE_CONFIRMED_CRSS) and first_motion_crss_GPa is not None:
        critical_step = int(first_motion_step)
        crss_GPa = first_motion_crss_GPa
        crss_definition = "first_motion_fallback"
    else:
        critical_step = None
        crss_GPa = None
        crss_definition = "unconfirmed"

    summary = {
        "job_name": job_name,
        "chi_angle": chi_angle,
        "tau_1_GPa": tau_1_GPa,
        "tau_2_GPa": tau_2_GPa,
        "press_GPa": press_GPa,
        "rss_per_step_GPa": rss_per_step_GPa,
        "rss_steps": rss_steps,
        "dxa_jump_detected": bool(jump_found),
        "first_motion_detected": bool(first_motion_found),
        "first_motion_step": first_motion_step,
        "first_motion_crss_GPa": first_motion_crss_GPa,
        "first_motion_info": first_motion_info,
        "confirmed_periodic_slip_detected": bool(confirmed_periodic_slip),
        "confirmed_slip_step": confirmed_slip_step,
        "confirmed_crss_GPa": confirmed_crss_GPa,
        "confirmed_slip_info": confirmed_slip_info,
        "critical_step": critical_step,
        "crss_GPa": crss_GPa,
        "crss_definition": crss_definition,
        "jump_info": jump_info,
        "v4_saved_frame_count": int(len(saved_motion_frame_rows)),
        "saved_motion_frames_file": SAVED_MOTION_FRAMES_FILE,
        "motion_frame_dump_dir": MOTION_FRAME_DUMP_DIR,
        "dxa_frame_displacement_file": DXA_FRAME_DISPLACEMENT_FILE,
        "energy_trace_file": ENERGY_TRACE_FILE,
        "energy_curve_total_file": ENERGY_CURVE_TOTAL_FILE if OUTPUT_ENERGY_PLOTS else None,
        "energy_curve_relative_file": ENERGY_CURVE_RELATIVE_FILE if OUTPUT_ENERGY_PLOTS else None,
        "criterion": "first_motion_plus_periodic_dislocation_position_confirmation",
        "first_motion_criterion": "previous_frame_dxa_core_displacement",
        "confirmed_slip_criterion": "core displacement from initial valid DXA reference reaches at least one periodic dislocation position",
        "post_motion_steps": POST_MOTION_STEPS,
        "periodic_dislocation_distance_A": PERIODIC_DISLOCATION_DISTANCE_A,
        "periodic_dislocation_fraction": PERIODIC_DISLOCATION_FRACTION,
        "periodic_slip_direction": PERIODIC_SLIP_DIRECTION,
        "periodic_slip_sign": PERIODIC_SLIP_SIGN,
        "require_confirmed_crss": REQUIRE_CONFIRMED_CRSS,
        "stress_output_file": "stress_trace.csv",
        "stress_feedback_trace_file": "stress_feedback_trace.csv",
        "stress_sign_convention": "actual_sigma_GPa = - lammps_pressure_GPa",
        "use_stress_feedback": bool(USE_STRESS_FEEDBACK),
        "stress_feedback_max_iter": STRESS_FEEDBACK_MAX_ITER,
        "stress_feedback_tol_GPa": STRESS_FEEDBACK_TOL_GPA,
        "stress_feedback_relax": STRESS_FEEDBACK_RELAX,
        "stress_feedback_components": STRESS_FEEDBACK_COMPONENTS,
        "C11_GPa": C11_GPa,
        "C12_GPa": C12_GPa,
        "C44_GPa": C44_GPa,
        "SHEAR_STRAIN_SCALE": SHEAR_STRAIN_SCALE,
        "sigma_increment6_GPa_xx_yy_zz_yz_xz_xy": sigma_increment6_GPa.tolist(),
        "initial_stress6_GPa_xx_yy_zz_yz_xz_xy": initial_stress6_GPa.tolist(),
    }

    with open("summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    print("Saved crss_raw.csv, dxa_core_track.csv, dxa_frame_displacement.csv, energy_trace.csv, stress_trace.csv, stress_feedback_trace.csv, saved_motion_frames.csv and summary.json")
    print("summary =", json.dumps(summary, indent=4))


if __name__ == "__main__":
    try:
        C_global = None
        lmp_global = None
        run()
    except Exception:
        with open("run_exception.log", "w") as f:
            traceback.print_exc(file=f)
        raise
'''
# ===========================================================
# Template
# ==========================================================


def safe_job_name(name: str) -> str: # Check if the job name is valid and sanitize it for use as a directory name.
    s = str(name).strip()
    if not s:
        raise ValueError("Empty job_name found in jobs.csv.")
    for ch in [" ", "/", "\\", ":", ";", ",", "\t"]:
        s = s.replace(ch, "_")
    return s


def check_required_files() -> None: # Check if all required files are present.
    required = [JOBS_CSV, DISL_DUMP, POTENTIAL_FILE]
    missing = [p for p in required if not p.exists()]
    if missing:
        print("Missing required files:")
        for p in missing:
            print("  ", p)
        raise FileNotFoundError("Required files are missing. Check paths above.")


def make_job_params(row: pd.Series) -> dict: # Create a dictionary of parameters for the job based on the input row and global constants.
    return {
        "job_name": safe_job_name(row["job_name"]),
        "system_file": "disl.dump",
        "symbols": ["Fe", "Fe"],
        "chi_angle": float(row["chi_angle"]),
        "tau_1_GPa": float(row["tau_1_GPa"]),
        "tau_2_GPa": float(row["tau_2_GPa"]),
        "press_GPa": float(row["press_GPa"]),
        "rss_per_step_GPa": float(row["rss_per_step_GPa"]),
        "rss_steps": int(row["rss_steps"]),
        "potential_file_name": POTENTIAL_FILE.name,
        "C11_GPa": C11_GPA,
        "C12_GPa": C12_GPA,
        "C44_GPa": C44_GPA,
        "SHEAR_STRAIN_SCALE": SHEAR_STRAIN_SCALE,
        "ETOL": ETOL,
        "FTOL": FTOL,
        "MAXITER": MAXITER,
        "MAXEVAL": MAXEVAL,
        "LAMMPS_CMDARGS": LAMMPS_CMDARGS,
        "OUTPUT_STRESS_TRACE": OUTPUT_STRESS_TRACE,
        "USE_STRESS_FEEDBACK": USE_STRESS_FEEDBACK,
        "STRESS_FEEDBACK_MAX_ITER": STRESS_FEEDBACK_MAX_ITER,
        "STRESS_FEEDBACK_TOL_GPA": STRESS_FEEDBACK_TOL_GPA,
        "STRESS_FEEDBACK_RELAX": STRESS_FEEDBACK_RELAX,
        "STRESS_FEEDBACK_COMPONENTS": STRESS_FEEDBACK_COMPONENTS,
        "STRESS_COMPONENT_ABS_MIN_GPA": STRESS_COMPONENT_ABS_MIN_GPA,
        "MAX_CORRECTION_STRAIN_NORM": MAX_CORRECTION_STRAIN_NORM,
        "DXA_USE_FRACTIONAL": DXA_USE_FRACTIONAL,
        "DXA_DISP_THRESHOLD_FRAC": DXA_DISP_THRESHOLD_FRAC,
        "DXA_DISP_THRESHOLD_A": DXA_DISP_THRESHOLD_A,
        "DXA_IGNORE_STEPS_LEQ": DXA_IGNORE_STEPS_LEQ,
        "DXA_MIN_POINTS": DXA_MIN_POINTS,
        "DXA_MIN_Z_SPAN_FRAC": DXA_MIN_Z_SPAN_FRAC,
        "KEEP_DXA_DUMPS": KEEP_DXA_DUMPS,
        "ALLOW_DXA_FAIL": ALLOW_DXA_FAIL,
        "STOP_ON_DXA_JUMP": STOP_ON_DXA_JUMP,
        "POST_MOTION_STEPS": POST_MOTION_STEPS,
        "SAVE_MOTION_WINDOW_DUMPS": SAVE_MOTION_WINDOW_DUMPS,
        "MOTION_DUMP_DIR": MOTION_DUMP_DIR,
        "CONFIRM_PERIODIC_SLIP": CONFIRM_PERIODIC_SLIP,
        "PERIODIC_DISLOCATION_DISTANCE_A": PERIODIC_DISLOCATION_DISTANCE_A,
        "PERIODIC_DISLOCATION_FRACTION": PERIODIC_DISLOCATION_FRACTION,
        "PERIODIC_SLIP_DIRECTION": PERIODIC_SLIP_DIRECTION,
        "PERIODIC_SLIP_SIGN": PERIODIC_SLIP_SIGN,
        "STOP_AFTER_CONFIRMED_PERIODIC_SLIP": STOP_AFTER_CONFIRMED_PERIODIC_SLIP,
        "STOP_AFTER_POST_MOTION_WINDOW": STOP_AFTER_POST_MOTION_WINDOW,
        "REQUIRE_CONFIRMED_CRSS": REQUIRE_CONFIRMED_CRSS,
        "SAVE_FRAMES_FROM_PRE_MOTION_TO_END": SAVE_FRAMES_FROM_PRE_MOTION_TO_END,
        "PRE_MOTION_FRAMES_TO_SAVE": PRE_MOTION_FRAMES_TO_SAVE,
        "MOTION_FRAME_DUMP_DIR": MOTION_FRAME_DUMP_DIR,
        "OUTPUT_DXA_FRAME_DISPLACEMENT": OUTPUT_DXA_FRAME_DISPLACEMENT,
        "DXA_FRAME_DISPLACEMENT_FILE": DXA_FRAME_DISPLACEMENT_FILE,
        "OUTPUT_ENERGY_TRACE": OUTPUT_ENERGY_TRACE,
        "ENERGY_TRACE_FILE": ENERGY_TRACE_FILE,
        "OUTPUT_ENERGY_PLOTS": OUTPUT_ENERGY_PLOTS,
        "ENERGY_CURVE_TOTAL_FILE": ENERGY_CURVE_TOTAL_FILE,
        "ENERGY_CURVE_RELATIVE_FILE": ENERGY_CURVE_RELATIVE_FILE,
        "SAVED_MOTION_FRAMES_FILE": SAVED_MOTION_FRAMES_FILE,
    }


def prepare_job_dir(row: pd.Series) -> Path:
    job_name = safe_job_name(row["job_name"])
    job_dir = RUN_ROOT / job_name
    job_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(DISL_DUMP, job_dir / "disl.dump")
    (job_dir / "run_crss_stress_worker.py").write_text(WORKER_SCRIPT)

    params = make_job_params(row)
    with open(job_dir / "job_params.json", "w") as f:
        json.dump(params, f, indent=4)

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

    cmd = [sys.executable, "run_crss_stress_worker.py"]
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
        raise ValueError(f"jobs.csv contains NaN in required columns:\n{bad}")

    RUN_ROOT.mkdir(parents=True, exist_ok=True)

    job_dirs = [prepare_job_dir(row) for _, row in jobs.iterrows()]

    all_summaries = []
    n_workers = max(1, int(MAX_PARALLEL_JOBS))

    print(f"Prepared {len(job_dirs)} jobs. Running with {n_workers} parallel worker processes.")
    print(f"Results directory: {RUN_ROOT}")
    print(f"USE_STRESS_FEEDBACK = {USE_STRESS_FEEDBACK}")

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

    print("\n============================================================")
    print("All jobs finished.")
    print("Summary file:", RUN_ROOT / "batch_summary.csv")
    print("============================================================")
    print(summary_df)


if __name__ == "__main__":
    main()
