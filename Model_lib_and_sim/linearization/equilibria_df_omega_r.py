import os
import warnings

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

warnings.filterwarnings("ignore", category=RuntimeWarning)

from models.twintrack_v3 import TwinTrackModel, TwinTrackState


# ------------------------------------------------------------------
# Dynamika systému - 3 neznámé [vx, vy, yaw_rate] pro dané (df, omega_rear)
# ------------------------------------------------------------------
def model_eq_3(x, omega_rear, df, model):
    vx, vy, yaw_rate = x
    p = model.params

    wy_fl = p.front_track_width / 2.0
    v_wx_fl = vx - yaw_rate * wy_fl
    v_wy_fl = vy + yaw_rate * p.front_axle_len
    v_long_fl = np.cos(df) * v_wx_fl + np.sin(df) * v_wy_fl
    omega_fl = v_long_fl / p.front_wheel_radius

    wy_fr = -p.front_track_width / 2.0
    v_wx_fr = vx - yaw_rate * wy_fr
    v_wy_fr = vy + yaw_rate * p.front_axle_len
    v_long_fr = np.cos(df) * v_wx_fr + np.sin(df) * v_wy_fr
    omega_fr = v_long_fr / p.front_wheel_radius

    state = TwinTrackState(
        vx=vx,
        vy=vy,
        yaw_rate=yaw_rate,
        omega_fl=omega_fl,
        omega_fr=omega_fr,
        omega_rl=omega_rear,
        omega_rr=omega_rear,
    )

    state_dot, _ = model.derivatives(state, steer=df)

    return np.array([
        state_dot.vx * p.mass,
        state_dot.vy * p.mass,
        state_dot.yaw_rate * p.moment_of_inertia,
    ])


# ------------------------------------------------------------------
# Řešič
# ------------------------------------------------------------------
def solve_point_lsq(x0, omega_rear, df, model, lb, ub, resid_tol=1e-1):
    x0_clipped = np.clip(x0, lb, ub)

    res = least_squares(
        model_eq_3,
        x0_clipped,
        args=(omega_rear, df, model),
        bounds=(lb, ub),
        method="trf",
        ftol=1e-8,
        xtol=1e-10,
        max_nfev=1000,
        x_scale="jac",
        diff_step=1e-3,
    )

    ok = res.success and np.linalg.norm(res.fun) <= resid_tol
    x = res.x

    if not ok:
        x0_alt = np.clip(x0_clipped + np.array([0.0, 0.5, 2.0]), lb, ub)
        res2 = least_squares(
            model_eq_3,
            x0_alt,
            args=(omega_rear, df, model),
            bounds=(lb, ub),
            method="trf",
            ftol=1e-8,
            xtol=1e-10,
            max_nfev=1000,
            x_scale="jac",
            diff_step=1e-3,
        )
        ok2 = res2.success and np.linalg.norm(res2.fun) <= resid_tol
        if ok2 or np.linalg.norm(res2.fun) < np.linalg.norm(res.fun):
            x = res2.x
            ok = ok2

    return x, ok


def get_bounds(omega_rear, model):
    vx_wheel = omega_rear * model.params.rear_wheel_radius
    lb = np.array([max(0.25 * vx_wheel, 0.2), -15.0, -40.0])
    ub = np.array([max(1.25 * vx_wheel, 1.5), 15.0, 40.0])
    return lb, ub


# ------------------------------------------------------------------
# Výpočet stabilní větve: Analytický Ackermannův odhad
# ------------------------------------------------------------------
def get_ackermann_guess(omega_rear, df, model):
    p = model.params
    L = p.front_axle_len + p.rear_axle_len

    vx = omega_rear * p.rear_wheel_radius
    yaw_rate = (vx / L) * np.tan(df)
    vy = p.rear_axle_len * yaw_rate

    return np.array([vx, vy, yaw_rate])


def solve_stable_layer(omega_rear, df_vec, model, resid_tol):
    n = len(df_vec)
    layer = np.zeros((n, 3))
    conv = np.ones(n, dtype=bool)
    lb, ub = get_bounds(omega_rear, model)

    for i in range(n):
        x0 = get_ackermann_guess(omega_rear, df_vec[i], model)
        layer[i], conv[i] = solve_point_lsq(x0, omega_rear, df_vec[i], model, lb, ub, resid_tol)

    return layer, conv


# ------------------------------------------------------------------
# Výpočet nestabilních větví
# ------------------------------------------------------------------
def solve_seed_layer_unstable(omega_rear, df_vec, model, resid_tol, branch_type):
    n = len(df_vec)
    layer = np.zeros((n, 3))
    conv = np.zeros(n, dtype=bool)
    lb, ub = get_bounds(omega_rear, model)
    vx_wheel = omega_rear * model.params.rear_wheel_radius

    x0_base = (
        np.array([vx_wheel * 0.85, -vx_wheel * 0.4, 15.0])
        if branch_type == 1
        else np.array([vx_wheel * 0.85, vx_wheel * 0.4, -15.0])
    )

    for i in range(n):
        if i >= 2 and conv[i - 1] and conv[i - 2]:
            x0 = 2 * layer[i - 1] - layer[i - 2]
        elif i >= 1 and conv[i - 1]:
            x0 = layer[i - 1]
        else:
            x0 = x0_base
        layer[i], conv[i] = solve_point_lsq(x0, omega_rear, df_vec[i], model, lb, ub, resid_tol)
    return layer, conv


def solve_layer_seq_unstable(
    omega_rear, df_vec, model, resid_tol, prevLayer, prevConv, prevPrevLayer, prevPrevConv, scale_ratio
):
    n = len(df_vec)
    layer = np.zeros((n, 3))
    conv = np.zeros(n, dtype=bool)
    lb, ub = get_bounds(omega_rear, model)

    for i in range(n):
        if prevConv[i] and prevPrevLayer is not None and prevPrevConv[i]:
            x0 = 2 * prevLayer[i] - prevPrevLayer[i]
        elif prevConv[i]:
            x0 = prevLayer[i] * np.array([scale_ratio, scale_ratio, 1.0])
        elif i >= 2 and conv[i - 1] and conv[i - 2]:
            x0 = 2 * layer[i - 1] - layer[i - 2]
        elif i >= 1 and conv[i - 1]:
            x0 = layer[i - 1]
        else:
            conv[i] = False
            continue
        layer[i], conv[i] = solve_point_lsq(x0, omega_rear, df_vec[i], model, lb, ub, resid_tol)
    return layer, conv


# ------------------------------------------------------------------
# Funkce pro export tabulek
# ------------------------------------------------------------------
def save_branch_to_csv(omega_r_vec, df_vec, Z_matrix, filename, folder="lookups"):
    """Vytvoří 2D vyhledávací tabulku pro konkrétní větev a uloží ji do složky."""
    if not os.path.exists(folder):
        os.makedirs(folder)

    df_deg = np.round(np.rad2deg(df_vec), 2)
    # Z_matrix má tvar (nDf, nOmega), Pandas vyžaduje řádky=omega_r, sloupce=df, proto .T
    df_out = pd.DataFrame(Z_matrix.T, index=np.round(omega_r_vec, 2), columns=df_deg)
    df_out.index.name = "omega_r_rad_s"
    df_out.columns.name = "df_deg"

    file_path = os.path.join(folder, filename)
    df_out.to_csv(file_path)


# ------------------------------------------------------------------
# Spuštění
# ------------------------------------------------------------------
def main():
    model = TwinTrackModel()
    RESID_TOL = 1e-1

    df1 = np.deg2rad(np.linspace(-25, 7, 65))
    df2 = np.deg2rad(np.linspace(-7, 7, 29))
    df3 = np.deg2rad(np.linspace(25, -7, 65))

    nDf1, nDf2, nDf3 = len(df1), len(df2), len(df3)

    omega_r_vec = np.linspace(30.0, 250.0, 30)
    omega_r_seed = 120.0
    seed_idx = np.argmin(np.abs(omega_r_vec - omega_r_seed))
    nOmega = len(omega_r_vec)

    results1 = np.zeros((nDf1, 3, nOmega))
    results2 = np.zeros((nDf2, 3, nOmega))
    results3 = np.zeros((nDf3, 3, nOmega))

    conv1 = np.zeros((nDf1, nOmega), dtype=bool)
    conv2 = np.zeros((nDf2, nOmega), dtype=bool)
    conv3 = np.zeros((nDf3, nOmega), dtype=bool)

    print(f"Počítám semínkovou vrstvu (omega_r = {omega_r_vec[seed_idx]:.1f} rad/s)...")
    omega_r = omega_r_vec[seed_idx]
    results2[:, :, seed_idx], conv2[:, seed_idx] = solve_stable_layer(omega_r, df2, model, RESID_TOL)
    results1[:, :, seed_idx], conv1[:, seed_idx] = solve_seed_layer_unstable(omega_r, df1, model, RESID_TOL, branch_type=1)
    results3[:, :, seed_idx], conv3[:, seed_idx] = solve_seed_layer_unstable(omega_r, df3, model, RESID_TOL, branch_type=3)

    print(f"Šířím vrstvy pro vyšší otáčky (omega_r > {omega_r_vec[seed_idx]:.1f} rad/s)...")
    for k in range(seed_idx + 1, nOmega):
        omega_r = omega_r_vec[k]
        ratio = omega_r_vec[k] / omega_r_vec[k - 1]
        p21 = results1[:, :, k - 2] if k >= seed_idx + 2 else None
        c21 = conv1[:, k - 2] if k >= seed_idx + 2 else None
        p23 = results3[:, :, k - 2] if k >= seed_idx + 2 else None
        c23 = conv3[:, k - 2] if k >= seed_idx + 2 else None

        results1[:, :, k], conv1[:, k] = solve_layer_seq_unstable(
            omega_r, df1, model, RESID_TOL, results1[:, :, k - 1], conv1[:, k - 1], p21, c21, ratio
        )
        results2[:, :, k], conv2[:, k] = solve_stable_layer(omega_r, df2, model, RESID_TOL)
        results3[:, :, k], conv3[:, k] = solve_layer_seq_unstable(
            omega_r, df3, model, RESID_TOL, results3[:, :, k - 1], conv3[:, k - 1], p23, c23, ratio
        )

    print(f"Šířím vrstvy pro nižší otáčky (omega_r < {omega_r_vec[seed_idx]:.1f} rad/s)...")
    for k in range(seed_idx - 1, -1, -1):
        omega_r = omega_r_vec[k]
        ratio = omega_r_vec[k] / omega_r_vec[k + 1]
        p21 = results1[:, :, k + 2] if k <= seed_idx - 2 else None
        c21 = conv1[:, k + 2] if k <= seed_idx - 2 else None
        p23 = results3[:, :, k + 2] if k <= seed_idx - 2 else None
        c23 = conv3[:, k + 2] if k <= seed_idx - 2 else None

        results1[:, :, k], conv1[:, k] = solve_layer_seq_unstable(
            omega_r, df1, model, RESID_TOL, results1[:, :, k + 1], conv1[:, k + 1], p21, c21, ratio
        )
        results2[:, :, k], conv2[:, k] = solve_stable_layer(omega_r, df2, model, RESID_TOL)
        results3[:, :, k], conv3[:, k] = solve_layer_seq_unstable(
            omega_r, df3, model, RESID_TOL, results3[:, :, k + 1], conv3[:, k + 1], p23, c23, ratio
        )

    # Data příprava a filtrace
    DF1, OMEGA1 = np.meshgrid(np.rad2deg(df1), omega_r_vec, indexing="ij")
    DF2, OMEGA2 = np.meshgrid(np.rad2deg(df2), omega_r_vec, indexing="ij")
    DF3, OMEGA3 = np.meshgrid(np.rad2deg(df3), omega_r_vec, indexing="ij")

    VX1, VX2, VX3 = results1[:, 0, :].copy(), results2[:, 0, :].copy(), results3[:, 0, :].copy()
    VY1, VY2, VY3 = results1[:, 1, :].copy(), results2[:, 1, :].copy(), results3[:, 1, :].copy()
    R1, R2, R3 = results1[:, 2, :].copy(), results2[:, 2, :].copy(), results3[:, 2, :].copy()

    for data in [VX1, VY1, R1]:
        data[~conv1] = np.nan
    for data in [VX2, VY2, R2]:
        data[~conv2] = np.nan
    for data in [VX3, VY3, R3]:
        data[~conv3] = np.nan

    BETA1 = np.rad2deg(np.arctan2(VY1, VX1))
    BETA2 = np.rad2deg(np.arctan2(VY2, VX2))
    BETA3 = np.rad2deg(np.arctan2(VY3, VX3))

    # Export do 12 CSV tabulek ve složce 'lookups'
    print("Ukládám data do 12 CSV tabulek ve složce 'lookups'...")

    # Stabilní větev
    save_branch_to_csv(omega_r_vec, df2, BETA2, "beta_stable.csv")
    save_branch_to_csv(omega_r_vec, df2, VX2, "vx_stable.csv")
    save_branch_to_csv(omega_r_vec, df2, VY2, "vy_stable.csv")
    save_branch_to_csv(omega_r_vec, df2, R2, "yaw_rate_stable.csv")

    # Nestabilní větev 1 (záporné úhly / drift)
    save_branch_to_csv(omega_r_vec, df1, BETA1, "beta_drift1.csv")
    save_branch_to_csv(omega_r_vec, df1, VX1, "vx_drift1.csv")
    save_branch_to_csv(omega_r_vec, df1, VY1, "vy_drift1.csv")
    save_branch_to_csv(omega_r_vec, df1, R1, "yaw_rate_drift1.csv")

    # Nestabilní větev 3 (kladné úhly / drift)
    save_branch_to_csv(omega_r_vec, df3, BETA3, "beta_drift3.csv")
    save_branch_to_csv(omega_r_vec, df3, VX3, "vx_drift3.csv")
    save_branch_to_csv(omega_r_vec, df3, VY3, "vy_drift3.csv")
    save_branch_to_csv(omega_r_vec, df3, R3, "yaw_rate_drift3.csv")

    print("Tabulky byly úspěšně vytvořeny.")

    # ------------------------------------------------------------------
    # Vykreslení (Bodový mrak / Scatter plot)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(14, 9))
    fig.patch.set_facecolor("white")

    def plot_scatter(ax, Z1, Z2, Z3, z_label):
        for X, Y, Z, color in zip([DF1, DF2, DF3], [OMEGA1, OMEGA2, OMEGA3], [Z1, Z2, Z3], ["r", "b", "r"]):
            mask = ~np.isnan(Z)
            ax.scatter(X[mask], Y[mask], Z[mask], c=color, s=15, alpha=0.6, edgecolors="none")

        ax.set_xlabel(r"$\delta_f$ (deg)")
        ax.set_ylabel(r"$\omega_{rear}$ (rad/s)")
        ax.set_zlabel(z_label)
        ax.view_init(elev=30, azim=-37.5)

    ax1 = fig.add_subplot(221, projection="3d")
    plot_scatter(ax1, BETA1, BETA2, BETA3, r"$\beta$ (deg)")

    ax2 = fig.add_subplot(222, projection="3d")
    plot_scatter(ax2, VY1, VY2, VY3, r"$v_y$ (m/s)")

    ax3 = fig.add_subplot(223, projection="3d")
    plot_scatter(ax3, R1, R2, R3, "Yaw rate r (rad/s)")

    ax4 = fig.add_subplot(224, projection="3d")
    plot_scatter(ax4, VX1, VX2, VX3, r"$v_x$ (m/s)")

    plt.suptitle("RC Model equilibria surfaces (parametrized by $\\delta_f$ and $\\omega_{rear}$)", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()