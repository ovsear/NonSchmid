from pathlib import Path
import pandas as pd


# ============================================================
# 手动参数区
# ============================================================
OUT_CSV = Path("jobs.csv")

# 每步 5 MPa
RSS_PER_STEP_GPA = 0.005

# 建议先扫到 2.5 GPa。
# 你的 chi = +30 已经到约 1.295 GPa；
# 加 tau_1/tau_2 后可能更高，所以不建议只用 300 步。
RSS_STEPS = 500

# 是否加入压力扫描
INCLUDE_PRESSURE_SCAN = True

# 是否加入 tau_1/tau_2 组合验证
# 第一版拟合不需要，建议 False。
INCLUDE_COMBINED_VALIDATION = False


def tag_float(x: float) -> str:
    """
    把数值转成适合文件夹名的字符串。
    例如 -30.0 -> m30p0, 0.25 -> p0p25
    """
    x = float(x)
    sign = "m" if x < 0 else "p"
    s = f"{abs(x):.2f}".rstrip("0").rstrip(".")
    s = s.replace(".", "p")
    return sign + s


def add_row(rows, group, chi, tau1, tau2, press):
    job_name = (
        f"{group}_"
        f"chi_{tag_float(chi)}_"
        f"t1_{tag_float(tau1)}_"
        f"t2_{tag_float(tau2)}_"
        f"p_{tag_float(press)}"
    )

    rows.append({
        "job_name": job_name,
        "chi_angle": chi,
        "tau_1_GPa": tau1,
        "tau_2_GPa": tau2,
        "press_GPa": press,
        "rss_per_step_GPa": RSS_PER_STEP_GPA,
        "rss_steps": RSS_STEPS,
    })


def main():
    rows = []

    # ------------------------------------------------------------
    # A 组：基础 CRSS-chi 曲线
    # ------------------------------------------------------------
    chi_full = [-25, -20, -15, -10, -5, 0, 5, 10, 15, 20, 25]

    for chi in chi_full:
        add_row(
            rows,
            group="A_base",
            chi=chi,
            tau1=0.0,
            tau2=0.0,
            press=0.0,
        )

    # ------------------------------------------------------------
    # B 组：tau_1 扫描
    # ------------------------------------------------------------
    tau_values = [-0.114, -0.057, 0.0, 0.057, 0.114]

    for chi in chi_full:
        for tau1 in tau_values:
            add_row(
                rows,
                group="B_tau1",
                chi=chi,
                tau1=tau1,
                tau2=0.0,
                press=0.0,
            )

    # ------------------------------------------------------------
    # C 组：tau_2 扫描
    # ------------------------------------------------------------
    for chi in chi_full:
        for tau2 in tau_values:
            add_row(
                rows,
                group="C_tau2",
                chi=chi,
                tau1=0.0,
                tau2=tau2,
                press=0.0,
            )

    # ------------------------------------------------------------
    # D 组：压力扫描，可选
    # ------------------------------------------------------------
    if INCLUDE_PRESSURE_SCAN:
        chi_pressure = [-30, -20, -10, 0, 10, 20, 30]
        press_values = [-1.0, -0.75, -0.5, 0.0, 0.5, 0.75, 1.0]

        for chi in chi_pressure:
            for press in press_values:
                add_row(
                    rows,
                    group="D_press",
                    chi=chi,
                    tau1=0.0,
                    tau2=0.0,
                    press=press,
                )

    # ------------------------------------------------------------
    # E 组：tau_1/tau_2 组合验证，可选
    # ------------------------------------------------------------
    if INCLUDE_COMBINED_VALIDATION:
        chi_validation = [-30, -15, 0, 15, 30]
        combo_values = [
            (-0.5, -0.5),
            (-0.5,  0.5),
            ( 0.5, -0.5),
            ( 0.5,  0.5),
        ]

        for chi in chi_validation:
            for tau1, tau2 in combo_values:
                add_row(
                    rows,
                    group="E_combo",
                    chi=chi,
                    tau1=tau1,
                    tau2=tau2,
                    press=0.0,
                )

    df = pd.DataFrame(rows)

    # 防止重复 job_name
    if df["job_name"].duplicated().any():
        dup = df[df["job_name"].duplicated(keep=False)]
        raise RuntimeError(f"Duplicated job names found:\n{dup}")

    df.to_csv(OUT_CSV, index=False)

    print(f"Saved {OUT_CSV.resolve()}")
    print(f"Number of jobs = {len(df)}")
    print()
    print(df.groupby(df["job_name"].str.split("_").str[0]).size())
    print()
    print(df.head())
    print("...")
    print(df.tail())


if __name__ == "__main__":
    main()