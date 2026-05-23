from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import atomman.lammps as lmp

# =========================
# 手动参数区
# =========================
LOG_FILE = "log.lammps"

# 这里填你 run_crss_chi0_original.py 里设置的每步 RSS
RSS_PER_STEP_GPA = 0.005

OUT_CSV = "crss_chi0_from_log.csv"

# =========================
# 读取 LAMMPS log
# =========================
log_path = Path(LOG_FILE)
if not log_path.exists():
    raise FileNotFoundError(f"Cannot find {LOG_FILE}")

log = lmp.Log(str(log_path))

rows = []

for i, sim in enumerate(log.simulations):
    if not hasattr(sim, "thermo"):
        continue
    thermo = sim.thermo
    if thermo is None or len(thermo) == 0:
        continue

    # 只保留包含需要列的 thermo block
    cols = set(thermo.columns)
    required = {"Step", "PotEng", "Pxx", "Pyy", "Pzz", "Pxy", "Pxz", "Pyz"}
    if not required.issubset(cols):
        continue

    # 每个 minimize block 取最后一行，即该加载步弛豫后的状态
    row = thermo.iloc[-1].copy()
    row["block_index"] = i
    rows.append(row)

if len(rows) == 0:
    raise RuntimeError("No valid thermo blocks found in log.lammps")

df = pd.DataFrame(rows).reset_index(drop=True)

# =========================
# 识别 strain_step
# =========================
# strain_system.template 里 thermo_style 包含 v_s_step
# 不同版本解析出的列名可能是 v_s_step、S_step 或 s_step
candidate_step_cols = ["v_s_step", "S_step", "s_step", "v_sstep", "Sstep"]

step_col = None
for c in candidate_step_cols:
    if c in df.columns:
        step_col = c
        break

if step_col is not None:
    strain_step = df[step_col].astype(float).round().astype(int).to_numpy()
else:
    # 如果 log 里没有解析出 v_s_step，则默认：
    # 第一个 block 是未加载初始弛豫，后面依次为 1,2,3...
    strain_step = np.arange(len(df), dtype=int)

df_out = pd.DataFrame({
    "strain_step": strain_step,
    "rss_GPa": strain_step * RSS_PER_STEP_GPA,
    "lammps_step": df["Step"].to_numpy(dtype=int),
    "E_total_eV": df["PotEng"].to_numpy(dtype=float),
    "p_xx_bar": df["Pxx"].to_numpy(dtype=float),
    "p_yy_bar": df["Pyy"].to_numpy(dtype=float),
    "p_zz_bar": df["Pzz"].to_numpy(dtype=float),
    "p_xy_bar": df["Pxy"].to_numpy(dtype=float),
    "p_xz_bar": df["Pxz"].to_numpy(dtype=float),
    "p_yz_bar": df["Pyz"].to_numpy(dtype=float),
})

# LAMMPS metal 单位下 pressure 默认是 bar，转成 GPa
for comp in ["xx", "yy", "zz", "xy", "xz", "yz"]:
    df_out[f"p_{comp}_GPa"] = df_out[f"p_{comp}_bar"] / 10000.0

df_out.to_csv(OUT_CSV, index=False)

print(f"Saved: {OUT_CSV}")
print(f"Number of relaxed states: {len(df_out)}")
print(df_out.head())
print(df_out.tail())

# =========================
# 原始 iprPy 判据：势能二阶差分 < 0
# =========================
E = df_out["E_total_eV"].to_numpy()

if len(E) >= 3:
    diff2 = np.diff(E, n=2)
    candidate_indices = np.where(diff2 < 0)[0] + 2

    print("\nCandidate relaxation indices from diff2(E) < 0:")
    print(candidate_indices[:30])

    if len(candidate_indices) > 0:
        idx = int(candidate_indices[0])
        print("\nFirst candidate event:")
        print(df_out.iloc[max(idx - 5, 0): idx + 6])
        print(f"\nCandidate CRSS ≈ {df_out.loc[idx, 'rss_GPa']:.6f} GPa")

        pd.DataFrame({
            "index": candidate_indices,
            "strain_step": df_out.loc[candidate_indices, "strain_step"].to_numpy(),
            "rss_GPa": df_out.loc[candidate_indices, "rss_GPa"].to_numpy(),
            "E_total_eV": df_out.loc[candidate_indices, "E_total_eV"].to_numpy(),
            "diff2E": diff2[candidate_indices - 2],
        }).to_csv("candidate_relaxation_events.csv", index=False)

        print("Saved: candidate_relaxation_events.csv")
else:
    print("Not enough points for second difference analysis.")

# =========================
# 画图
# =========================
plt.figure()
plt.plot(df_out["rss_GPa"], df_out["E_total_eV"], marker="o", markersize=2)
plt.xlabel("RSS (GPa)")
plt.ylabel("Total potential energy (eV)")
plt.tight_layout()
plt.savefig("chi0_E_vs_RSS_from_log.png", dpi=300)

if len(E) >= 3:
    plt.figure()
    plt.plot(df_out["rss_GPa"].to_numpy()[2:], diff2, marker="o", markersize=2)
    plt.xlabel("RSS (GPa)")
    plt.ylabel("Second difference of energy")
    plt.tight_layout()
    plt.savefig("chi0_diff2E_vs_RSS_from_log.png", dpi=300)

print("Saved figures.")