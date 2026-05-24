from pathlib import Path
import json
import ast

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Manual configuration
# ============================================================
ROOT = Path(__file__).resolve().parent

# If INPUT_CSV is None, the script searches these locations in order:
#   1. ./batch_summary.csv
#   2. ./03_crss_batch_results_dxa_iprpy/batch_summary.csv
#   3. ./03_crss_batch_results_dxa_iprpy/batch_summary_filtered.csv
#   4. ./05_dxa_selected/dxa_crss_summary.csv
INPUT_CSV = None

OUT_DIR = ROOT / "04_fit_lim_nonschmid_dxa"

# Current local MD coordinate system:
# z = slip direction = Burgers direction = dislocation line
# y = slip plane normal
SLIP_DIRECTION_M = np.array([0.0, 0.0, 1.0])
SLIP_NORMAL_N = np.array([0.0, 1.0, 0.0])

# In DAMASK lattice.f90, lattice_st = sd x sn.
# Therefore for sd = z and sn = y, st = z x y = -x.
TRANSVERSE_T = np.cross(SLIP_DIRECTION_M, SLIP_NORMAL_N)

# Fitting data selection.
# For the new DXA summary CSV, this default uses the full A/B/C/D matrix.
# To test only the base chi curve, set FIT_GROUPS = ["A_base"].
FIT_GROUPS = ["A_base", "B_tau1", "C_tau2", "D_press"]
EXCLUDE_GROUPS = ["E_combo"]

# If False, all nonzero pressure cases are excluded.
USE_PRESSURE_CASES = True

# Require successful DXA detection if the column exists.
REQUIRE_DXA_JUMP = True

# Require finished status if the column exists.
VALID_STATUSES = {"finished", "skipped_existing"}

# Optional numerical filters. Set to None to disable.
MIN_CRSS_GPA = None
MAX_CRSS_GPA = None

# Optional manual validation file with columns:
#   job_name,use_for_fit
# Only rows with use_for_fit True are retained.
MANUAL_VALIDATION_CSV = None

# Plotting.
DPI = 300


# ============================================================
# Input utilities
# ============================================================
def auto_find_input_csv() -> Path:
    candidates = [
        ROOT / "batch_summary.csv",
        ROOT / "03_crss_batch_results_dxa_iprpy" / "batch_summary.csv",
        ROOT / "03_crss_batch_results_dxa_iprpy" / "batch_summary_filtered.csv",
        ROOT / "05_dxa_selected" / "dxa_crss_summary.csv",
        ROOT / "03_crss_batch_results" / "batch_summary_filtered.csv",
        ROOT / "03_crss_batch_results" / "batch_summary.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Cannot find input CSV automatically. Set INPUT_CSV manually at the top of this script."
    )


def parse_group(job_name: str) -> str:
    name = str(job_name)
    if name.startswith("A_base"):
        return "A_base"
    if name.startswith("B_tau1"):
        return "B_tau1"
    if name.startswith("C_tau2"):
        return "C_tau2"
    if name.startswith("D_press"):
        return "D_press"
    if name.startswith("E_combo"):
        return "E_combo"
    return "unknown"


def choose_crss_column(df: pd.DataFrame) -> str:
    # New DXA online batch output uses crss_GPa.
    # Offline DXA post-processing may use dxa_crss_GPa.
    # Older energy filtering used filtered_crss_GPa.
    for col in ["dxa_crss_GPa", "crss_GPa", "filtered_crss_GPa", "fit_crss_GPa"]:
        if col in df.columns:
            return col
    raise ValueError(
        "Cannot find CRSS column. Expected one of: dxa_crss_GPa, crss_GPa, filtered_crss_GPa."
    )


def normalize_bool_series(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.lower().isin(["true", "1", "yes", "y", "t"])


def load_md_results() -> pd.DataFrame:
    input_csv = Path(INPUT_CSV) if INPUT_CSV is not None else auto_find_input_csv()
    if not input_csv.exists():
        raise FileNotFoundError(f"Cannot find input CSV: {input_csv}")

    df = pd.read_csv(input_csv)

    if "job_name" not in df.columns:
        raise ValueError("Input CSV must contain job_name.")

    if "group" not in df.columns:
        df["group"] = df["job_name"].apply(parse_group)

    crss_col = choose_crss_column(df)
    df["fit_crss_GPa"] = pd.to_numeric(df[crss_col], errors="coerce")

    required = ["chi_angle", "tau_1_GPa", "tau_2_GPa", "press_GPa", "fit_crss_GPa"]
    for col in required[:-1]:
        if col not in df.columns:
            raise ValueError(f"Input CSV missing required column: {col}")
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "status" in df.columns and VALID_STATUSES is not None:
        df = df[df["status"].astype(str).isin(VALID_STATUSES)].copy()

    if REQUIRE_DXA_JUMP and "dxa_jump_detected" in df.columns:
        df = df[normalize_bool_series(df["dxa_jump_detected"])].copy()

    # Compatibility with old filtered files.
    if "filtered_status" in df.columns:
        df = df[df["filtered_status"].astype(str).eq("ok")].copy()

    if not USE_PRESSURE_CASES:
        df = df[np.isclose(df["press_GPa"], 0.0)].copy()

    if FIT_GROUPS is not None:
        df = df[df["group"].isin(FIT_GROUPS)].copy()

    if EXCLUDE_GROUPS:
        df = df[~df["group"].isin(EXCLUDE_GROUPS)].copy()

    if MIN_CRSS_GPA is not None:
        df = df[df["fit_crss_GPa"] >= float(MIN_CRSS_GPA)].copy()

    if MAX_CRSS_GPA is not None:
        df = df[df["fit_crss_GPa"] <= float(MAX_CRSS_GPA)].copy()

    if MANUAL_VALIDATION_CSV is not None:
        vfile = Path(MANUAL_VALIDATION_CSV)
        if not vfile.is_absolute():
            vfile = ROOT / vfile
        if not vfile.exists():
            raise FileNotFoundError(f"Cannot find manual validation CSV: {vfile}")

        valid = pd.read_csv(vfile)
        if "job_name" not in valid.columns or "use_for_fit" not in valid.columns:
            raise ValueError("Manual validation CSV must contain job_name,use_for_fit columns.")

        valid = valid[normalize_bool_series(valid["use_for_fit"])]
        df = df[df["job_name"].isin(valid["job_name"])].copy()

    df = df.dropna(subset=required).copy()

    if len(df) < 6:
        raise RuntimeError(
            f"Not enough valid MD points for fitting tauP + five limC coefficients. n={len(df)}"
        )

    df = df.sort_values(["group", "tau_1_GPa", "tau_2_GPa", "press_GPa", "chi_angle"]).reset_index(drop=True)

    print("Input CSV:", input_csv)
    print("CRSS column used:", crss_col)
    print("Fitting groups:")
    print(df.groupby("group").size())
    print()
    print("CRSS range by group:")
    print(df.groupby("group")["fit_crss_GPa"].agg(["count", "min", "max", "mean"]))
    print()

    return df


# ============================================================
# Stress tensor construction. This must match the CRSS calculation.
# ============================================================
def rotation_chi(chi_deg: float) -> np.ndarray:
    chi = np.deg2rad(float(chi_deg))
    return np.array([
        [np.cos(chi), np.sin(chi), 0.0],
        [-np.sin(chi), np.cos(chi), 0.0],
        [0.0, 0.0, 1.0],
    ])


def stress_tensor_from_md_params(
    chi_deg: float,
    crss_gpa: float,
    tau1_gpa: float,
    tau2_gpa: float,
    press_gpa: float,
) -> np.ndarray:
    # MRSS shear at chi = 0: sigma_yz.
    B0 = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
    ])

    # tau_1 tensor.
    B1 = np.array([
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
    ])

    # tau_2 tensor.
    B2 = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0],
    ])

    # press > 0 means hydrostatic compression: -p I.
    Bp = -np.eye(3)

    S0 = (
        float(crss_gpa) * B0
        + float(tau1_gpa) * B1
        + float(tau2_gpa) * B2
        + float(press_gpa) * Bp
    )

    T = rotation_chi(chi_deg)
    return T @ S0 @ T.T


# ============================================================
# DAMASK Lim projections
# ============================================================
def project_uv(stress: np.ndarray, u: np.ndarray, v: np.ndarray) -> float:
    # For symmetric stress, sigma : sym(u⊗v) = u·sigma·v.
    return float(u @ stress @ v)


def lim_features_from_stress(stress: np.ndarray) -> dict:
    """
    Matches the DAMASK Lim form:
      abs(tau_schmid) =
        tauP - C1*Pmt - C2*Ptn - C3*Pnn - C4*Ptt - C5*Pmm

    For the sign convention in plastic_phenopowerlaw:
      if tau_schmid >= 0:
          sgn = 1
      else:
          sgn = -1
      mVec = sgn * lattice_sd
      nVec = lattice_sn
      tVec = sgn * lattice_st

    Current local basis:
      sd = z
      sn = y
      st = sd x sn = -x
    """

    sd = SLIP_DIRECTION_M / np.linalg.norm(SLIP_DIRECTION_M)
    sn = SLIP_NORMAL_N / np.linalg.norm(SLIP_NORMAL_N)
    st = np.cross(sd, sn)
    st = st / np.linalg.norm(st)

    tau_schmid = project_uv(stress, sd, sn)
    sgn = 1.0 if tau_schmid >= 0.0 else -1.0

    m = sgn * sd
    n = sn
    t = sgn * st

    return {
        "tau_schmid": float(tau_schmid),
        "abs_tau_schmid": float(abs(tau_schmid)),
        "Pmt": project_uv(stress, m, t),
        "Ptn": project_uv(stress, t, n),
        "Pnn": project_uv(stress, n, n),
        "Ptt": project_uv(stress, t, t),
        "Pmm": project_uv(stress, m, m),
    }


def predict_abs_tau_schmid_from_features(params: np.ndarray, features: dict) -> float:
    tauP, C1, C2, C3, C4, C5 = params
    return (
        tauP
        - C1 * features["Pmt"]
        - C2 * features["Ptn"]
        - C3 * features["Pnn"]
        - C4 * features["Ptt"]
        - C5 * features["Pmm"]
    )


def residual_at_crss(
    crss_gpa: float,
    chi_deg: float,
    tau1_gpa: float,
    tau2_gpa: float,
    press_gpa: float,
    params: np.ndarray,
) -> float:
    S = stress_tensor_from_md_params(
        chi_deg=chi_deg,
        crss_gpa=crss_gpa,
        tau1_gpa=tau1_gpa,
        tau2_gpa=tau2_gpa,
        press_gpa=press_gpa,
    )
    f = lim_features_from_stress(S)
    return f["abs_tau_schmid"] - predict_abs_tau_schmid_from_features(params, f)


def predict_crss_for_case(
    chi_deg: float,
    tau1_gpa: float,
    tau2_gpa: float,
    press_gpa: float,
    params: np.ndarray,
) -> float:
    # Residual is linear in CRSS as long as tau_schmid sign does not change.
    # The current stress states have positive tau_schmid in the fitted CRSS range.
    r0 = residual_at_crss(0.0, chi_deg, tau1_gpa, tau2_gpa, press_gpa, params)
    r1 = residual_at_crss(1.0, chi_deg, tau1_gpa, tau2_gpa, press_gpa, params)
    a = r1 - r0
    if abs(a) < 1.0e-14:
        return np.nan
    return -r0 / a


# ============================================================
# Fit
# ============================================================
def build_design_matrix(df: pd.DataFrame):
    rows = []
    y = []
    feature_rows = []

    for _, row in df.iterrows():
        S = stress_tensor_from_md_params(
            chi_deg=row["chi_angle"],
            crss_gpa=row["fit_crss_GPa"],
            tau1_gpa=row["tau_1_GPa"],
            tau2_gpa=row["tau_2_GPa"],
            press_gpa=row["press_GPa"],
        )
        f = lim_features_from_stress(S)

        rows.append([
            1.0,
            -f["Pmt"],
            -f["Ptn"],
            -f["Pnn"],
            -f["Ptt"],
            -f["Pmm"],
        ])
        y.append(f["abs_tau_schmid"])
        feature_rows.append(f)

    A = np.asarray(rows, dtype=float)
    y = np.asarray(y, dtype=float)
    feat_df = pd.DataFrame(feature_rows)

    return A, y, feat_df


def fit_lim_parameters(df: pd.DataFrame):
    A, y, feat_df = build_design_matrix(df)

    params, residuals, rank, singular_values = np.linalg.lstsq(A, y, rcond=None)

    y_pred = A @ params
    residual = y_pred - y

    result_df = pd.concat([df.reset_index(drop=True), feat_df], axis=1)
    result_df["tau_schmid_MD_GPa"] = y
    result_df["tau_schmid_fit_GPa"] = y_pred
    result_df["tau_residual_GPa"] = residual

    pred_crss = []
    for _, row in result_df.iterrows():
        pred = predict_crss_for_case(
            chi_deg=row["chi_angle"],
            tau1_gpa=row["tau_1_GPa"],
            tau2_gpa=row["tau_2_GPa"],
            press_gpa=row["press_GPa"],
            params=params,
        )
        pred_crss.append(pred)

    result_df["pred_crss_GPa"] = pred_crss
    result_df["crss_residual_GPa"] = result_df["pred_crss_GPa"] - result_df["fit_crss_GPa"]

    metrics = {
        "n_points": int(len(result_df)),
        "rank": int(rank),
        "singular_values": singular_values.tolist(),
        "condition_number": float(singular_values[0] / singular_values[-1]) if singular_values[-1] > 0 else np.inf,
        "rmse_tau_GPa": float(np.sqrt(np.mean(result_df["tau_residual_GPa"] ** 2))),
        "rmse_crss_GPa": float(np.sqrt(np.nanmean(result_df["crss_residual_GPa"] ** 2))),
        "max_abs_crss_residual_GPa": float(np.nanmax(np.abs(result_df["crss_residual_GPa"]))),
    }
    return params, result_df, metrics


# ============================================================
# Plots
# ============================================================
def plot_md_vs_fit(result_df: pd.DataFrame, out_dir: Path):
    plt.figure()
    plt.scatter(result_df["fit_crss_GPa"], result_df["pred_crss_GPa"])

    vmin = min(result_df["fit_crss_GPa"].min(), result_df["pred_crss_GPa"].min())
    vmax = max(result_df["fit_crss_GPa"].max(), result_df["pred_crss_GPa"].max())

    plt.plot([vmin, vmax], [vmin, vmax], linestyle="--")
    plt.xlabel("DXA MD CRSS (GPa)")
    plt.ylabel("Fitted CRSS (GPa)")
    plt.tight_layout()
    plt.savefig(out_dir / "fit_md_vs_pred_crss.png", dpi=DPI)
    plt.close()


def plot_residual_vs_chi(result_df: pd.DataFrame, out_dir: Path):
    plt.figure()
    for group, sub in result_df.groupby("group"):
        plt.scatter(sub["chi_angle"], sub["crss_residual_GPa"], label=group)
    plt.axhline(0.0, linestyle="--")
    plt.xlabel("chi angle (degree)")
    plt.ylabel("CRSS residual: fit - MD (GPa)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "fit_residual_vs_chi.png", dpi=DPI)
    plt.close()


def plot_base_crss_chi(result_df: pd.DataFrame, out_dir: Path):
    sub = result_df[result_df["group"].eq("A_base")].copy()
    if len(sub) == 0:
        # Fall back to all zero-background points.
        sub = result_df[
            np.isclose(result_df["tau_1_GPa"], 0.0)
            & np.isclose(result_df["tau_2_GPa"], 0.0)
            & np.isclose(result_df["press_GPa"], 0.0)
        ].copy()

    if len(sub) == 0:
        return

    sub = sub.sort_values("chi_angle")
    plt.figure()
    plt.plot(sub["chi_angle"], sub["fit_crss_GPa"], marker="o", label="DXA MD")
    plt.plot(sub["chi_angle"], sub["pred_crss_GPa"], marker="s", label="fit")
    plt.xlabel("chi angle (degree)")
    plt.ylabel("CRSS (GPa)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "fit_base_crss_vs_chi.png", dpi=DPI)
    plt.close()


def plot_tau1_tau2_families(result_df: pd.DataFrame, out_dir: Path):
    sub1 = result_df[result_df["group"].eq("B_tau1")].copy()
    if len(sub1) > 0:
        plt.figure()
        for tau1, sub in sub1.groupby("tau_1_GPa"):
            sub = sub.sort_values("chi_angle")
            plt.plot(sub["chi_angle"], sub["fit_crss_GPa"], marker="o", linestyle="", label=f"MD tau1={tau1:g}")
            plt.plot(sub["chi_angle"], sub["pred_crss_GPa"], linestyle="-", label=f"fit tau1={tau1:g}")
        plt.xlabel("chi angle (degree)")
        plt.ylabel("CRSS (GPa)")
        plt.legend(fontsize=7, ncol=2)
        plt.tight_layout()
        plt.savefig(out_dir / "fit_tau1_families.png", dpi=DPI)
        plt.close()

    sub2 = result_df[result_df["group"].eq("C_tau2")].copy()
    if len(sub2) > 0:
        plt.figure()
        for tau2, sub in sub2.groupby("tau_2_GPa"):
            sub = sub.sort_values("chi_angle")
            plt.plot(sub["chi_angle"], sub["fit_crss_GPa"], marker="o", linestyle="", label=f"MD tau2={tau2:g}")
            plt.plot(sub["chi_angle"], sub["pred_crss_GPa"], linestyle="-", label=f"fit tau2={tau2:g}")
        plt.xlabel("chi angle (degree)")
        plt.ylabel("CRSS (GPa)")
        plt.legend(fontsize=7, ncol=2)
        plt.tight_layout()
        plt.savefig(out_dir / "fit_tau2_families.png", dpi=DPI)
        plt.close()


def plot_pressure_families(result_df: pd.DataFrame, out_dir: Path):
    sub = result_df[result_df["group"].eq("D_press")].copy()
    if len(sub) == 0:
        return

    plt.figure()
    for press, s in sub.groupby("press_GPa"):
        s = s.sort_values("chi_angle")
        plt.plot(s["chi_angle"], s["fit_crss_GPa"], marker="o", linestyle="", label=f"MD p={press:g}")
        plt.plot(s["chi_angle"], s["pred_crss_GPa"], linestyle="-", label=f"fit p={press:g}")
    plt.xlabel("chi angle (degree)")
    plt.ylabel("CRSS (GPa)")
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(out_dir / "fit_pressure_families.png", dpi=DPI)
    plt.close()


def save_results(params: np.ndarray, result_df: pd.DataFrame, metrics: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    tauP, C1, C2, C3, C4, C5 = params

    param_dict = {
        "tauP_GPa": float(tauP),
        "limC1": float(C1),
        "limC2": float(C2),
        "limC3": float(C3),
        "limC4": float(C4),
        "limC5": float(C5),
        "lim_c_line_for_DAMASK": f"lim_c {C1:.10g} {C2:.10g} {C3:.10g} {C4:.10g} {C5:.10g}",
        "basis": {
            "m_slip_direction": SLIP_DIRECTION_M.tolist(),
            "n_slip_plane_normal": SLIP_NORMAL_N.tolist(),
            "t_transverse_m_cross_n": TRANSVERSE_T.tolist(),
        },
        "data_selection": {
            "fit_groups": FIT_GROUPS,
            "exclude_groups": EXCLUDE_GROUPS,
            "use_pressure_cases": USE_PRESSURE_CASES,
            "require_dxa_jump": REQUIRE_DXA_JUMP,
            "valid_statuses": sorted(list(VALID_STATUSES)) if VALID_STATUSES else None,
            "min_crss_GPa": MIN_CRSS_GPA,
            "max_crss_GPa": MAX_CRSS_GPA,
            "manual_validation_csv": MANUAL_VALIDATION_CSV,
        },
        "metrics": metrics,
    }

    with open(out_dir / "fit_parameters.json", "w") as f:
        json.dump(param_dict, f, indent=4)

    result_df.to_csv(out_dir / "fit_pointwise_results.csv", index=False)

    summary_by_group = result_df.groupby("group")["fit_crss_GPa"].agg(["count", "min", "max", "mean"])
    summary_by_group.to_csv(out_dir / "fit_input_summary_by_group.csv")

    with open(out_dir / "fit_parameters.txt", "w") as f:
        f.write("Fitted Lim non-Schmid parameters\n")
        f.write("================================\n")
        f.write(f"tauP_GPa = {tauP:.12g}\n")
        f.write(f"limC1    = {C1:.12g}\n")
        f.write(f"limC2    = {C2:.12g}\n")
        f.write(f"limC3    = {C3:.12g}\n")
        f.write(f"limC4    = {C4:.12g}\n")
        f.write(f"limC5    = {C5:.12g}\n\n")
        f.write("DAMASK material.config line:\n")
        f.write(f"lim_c {C1:.10g} {C2:.10g} {C3:.10g} {C4:.10g} {C5:.10g}\n\n")
        f.write("Metrics:\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")
        f.write("\nInput CRSS summary by group:\n")
        f.write(summary_by_group.to_string())
        f.write("\n")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Output directory:", OUT_DIR)
    print("m =", SLIP_DIRECTION_M)
    print("n =", SLIP_NORMAL_N)
    print("t = m x n =", TRANSVERSE_T)

    df = load_md_results()
    print("Number of fitting points:", len(df))
    print(df[["job_name", "group", "chi_angle", "tau_1_GPa", "tau_2_GPa", "press_GPa", "fit_crss_GPa"]].head())

    params, result_df, metrics = fit_lim_parameters(df)

    save_results(params, result_df, metrics, OUT_DIR)

    plot_md_vs_fit(result_df, OUT_DIR)
    plot_residual_vs_chi(result_df, OUT_DIR)
    plot_base_crss_chi(result_df, OUT_DIR)
    plot_tau1_tau2_families(result_df, OUT_DIR)
    plot_pressure_families(result_df, OUT_DIR)

    tauP, C1, C2, C3, C4, C5 = params

    print()
    print("Fitted parameters:")
    print(f"tauP_GPa = {tauP:.12g}")
    print(f"limC1    = {C1:.12g}")
    print(f"limC2    = {C2:.12g}")
    print(f"limC3    = {C3:.12g}")
    print(f"limC4    = {C4:.12g}")
    print(f"limC5    = {C5:.12g}")
    print()
    print("DAMASK line:")
    print(f"lim_c {C1:.10g} {C2:.10g} {C3:.10g} {C4:.10g} {C5:.10g}")
    print()
    print("Metrics:")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    print()
    print("Saved files:")
    for name in [
        "fit_parameters.txt",
        "fit_parameters.json",
        "fit_pointwise_results.csv",
        "fit_input_summary_by_group.csv",
        "fit_md_vs_pred_crss.png",
        "fit_base_crss_vs_chi.png",
        "fit_residual_vs_chi.png",
        "fit_tau1_families.png",
        "fit_tau2_families.png",
        "fit_pressure_families.png",
    ]:
        path = OUT_DIR / name
        if path.exists():
            print(path)


if __name__ == "__main__":
    main()
