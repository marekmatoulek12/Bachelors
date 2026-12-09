import json
import os
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares
from scipy.signal import ss2tf, ss2zpk, TransferFunction
from models.twintrack_v3 import TwinTrackModel, TwinTrackState

class MatrixCalculator():
    def __init__(self, lookups_folder: str = "lookups"):
        self.model = TwinTrackModel()
        folder = lookups_folder
        if not os.path.exists(folder):
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            folder = os.path.join(project_root, folder)
        if not os.path.exists(folder):
            raise FileNotFoundError(f"Složka '{folder}' neexistuje.")
        self.folder = folder
        self.vx = 0.0
        self.vy = 0.0
        self.yaw_rate = 0.0

        self._interpolators = {}
        for branch in ["drift1", "stable", "drift3"]:
            self._interpolators[branch] = {}
            for prefix in ["vx", "vy", "yaw_rate"]:
                file_path = os.path.join(folder, f"{prefix}_{branch}.csv")
                if not os.path.exists(file_path):
                    raise FileNotFoundError(f"Chybí soubor {file_path}.")

                df_data = pd.read_csv(file_path, index_col=0)
                omega_r_vals = df_data.index.values.astype(float)
                df_vals = df_data.columns.values.astype(float)
                Z = df_data.values.astype(float)

                # RegularGridInterpolator vyžaduje vzestupně seřazené osy (drift3 má df od +25 do -7 deg)
                if df_vals[0] > df_vals[-1]:
                    df_vals = df_vals[::-1]
                    Z = Z[:, ::-1]
                if omega_r_vals[0] > omega_r_vals[-1]:
                    omega_r_vals = omega_r_vals[::-1]
                    Z = Z[::-1, :]

                self._interpolators[branch][prefix] = RegularGridInterpolator(
                    (omega_r_vals, df_vals),
                    Z,
                    method="linear",
                    bounds_error=False,
                    fill_value=np.nan,
                )


    def get_eqv(self, omega_r: float, df: float, branch: str = "stable", polish: bool = True) -> np.ndarray:
        """
        Interpoluje ekvilibrium [vx, vy, yaw_rate] z přednačtených CSV tabulek
        pro zadané omega_r [rad/s] a df [deg].
        """
        if branch not in ["drift1", "stable", "drift3"]:
            raise ValueError(f"Neplatná větev: {branch}. Vyber z: ['drift1', 'stable', 'drift3']")

        eq_values = {}

        for prefix in ["vx", "vy", "yaw_rate"]:
            interp = self._interpolators[branch][prefix]
            val = float(interp([[omega_r, df]])[0])
            if np.isnan(val):
                raise ValueError(
                    f"Bod (omega_r={omega_r:.2f} rad/s, df={df:.2f} deg) leží mimo oblast větve '{branch}'."
                )
            eq_values[prefix] = val

        x_eq = np.array([eq_values["vx"], eq_values["vy"], eq_values["yaw_rate"]], dtype=float)

        # Dotažení interpolovaného bodu řešičem, aby f(x_eq, u_eq) == 0 s vysokou přesností
        if polish:
            p = self.model.params
            scale = np.array([p.mass, p.mass, p.moment_of_inertia])
            u_eq = np.array([df, omega_r], dtype=float)
            res = least_squares(
                lambda xb: self._model_derivatives(xb, u_eq) * scale,
                x_eq,
                ftol=1e-10,
                xtol=1e-10,
            )
            if res.success:
                x_eq = res.x

        self.df, self.omega_r, self.branch = df, omega_r, branch
        self.vx, self.vy, self.yaw_rate = x_eq
        return x_eq



    # states: vx, vy, yaw_rate
    # inputs: omega_r, df

    def _model_derivatives(self, x, u):
        vx, vy, yaw_rate = x
        df, omega_r = u
        df = np.deg2rad(df)

        p = self.model.params
        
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
            vx=vx, vy=vy, yaw_rate=yaw_rate,
            omega_fl=omega_fl, omega_fr=omega_fr,
            omega_rl=omega_r, omega_rr=omega_r
        )
        dots, _ = self.model.derivatives(state, df)
        return np.array([
            dots.vx,
            dots.vy,
            dots.yaw_rate,
        ], dtype=float)

    def calc_matrices(self, df, omega_r, branch):
        x_0 = self.get_eqv(omega_r, df, branch)
        u_0 = np.array([df, omega_r], dtype=float)
        print(f"x_0:\n {x_0}")
        print(f"u_0:\n {u_0}")

        delta = 1e-6

        """calc matrix A"""
        self.A = np.zeros((3,3), dtype=float)
        for i in range(3):
            delta_vec = np.zeros(3, dtype=float).T
            delta_vec[i] = delta
            x_p = x_0 + delta_vec
            x_m = x_0 - delta_vec
            self.A[:, i] = (self._model_derivatives(x_p, u_0) - self._model_derivatives(x_m, u_0))/(2*delta)
        print(f"A:\n {self.A}")

        """calc matrix B"""
        self.B = np.zeros((3, 2), dtype=float)
        for i in range(2):
            delta_vec = np.zeros(2, dtype=float).T
            delta_vec[i] = delta
            u_p = u_0 + delta_vec
            u_m = u_0 - delta_vec
            self.B[:, i] = (self._model_derivatives(x_0, u_p) - self._model_derivatives(x_0, u_m))/(2*delta)
        print(f"B:\n {self.B}")

        self.C = np.eye(3, dtype=float)
        print(f"C:\n {self.C}")
        self.D = np.zeros((3,2), dtype=float)
        print(f"D:\n {self.D}")



    def transfer_functions(self):
        state_names = ["vx", "vy", "yaw_rate"]
        input_names = ["df", "omega_r"]

        eigvals = np.linalg.eigvals(self.A)
        print(f"Póly systému (eigvals A):\n{eigvals}\n")

        tfs = {}
        for in_idx, in_name in enumerate(input_names):
            num_all, den = ss2tf(self.A, self.B, self.C, self.D, input=in_idx)
            den = np.trim_zeros(den, "f")

            for out_idx, out_name in enumerate(state_names):
                # Ořízneme vedoucí nulu u s^3, aby nevznikalo varování BadCoefficients
                num = np.trim_zeros(num_all[out_idx], "f")
                tf_siso = TransferFunction(num, den)
                zeros, poles, gain = ss2zpk(
                    self.A, self.B, self.C[out_idx : out_idx + 1, :], self.D[out_idx : out_idx + 1, :], input=in_idx
                )
                tfs[(out_name, in_name)] = tf_siso
                print(f"--- Přenos {out_name} / {in_name} ---")
                print(tf_siso)
                print(f"Nuly: {zeros}, Zesílení k: {gain:.4f}\n")

        return tfs

                
def main():

    df = 15
    omega_r = 150

    matrix_calculator = MatrixCalculator()
    matrix_calculator.calc_matrices(df, omega_r, "drift3")
    # matrix_calculator.transfer_functions()
    matrix_calculator.save_matrices()

if __name__ == "__main__":
    main()
