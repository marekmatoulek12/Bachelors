import numpy as np
from linearization.state_space_matrices import MatrixCalculator
from scipy.linalg import eigvals, solve_continuous_are, solve_discrete_are
from scipy.signal import cont2discrete
from dataclasses import dataclass, fields
import os
import json

class LQR():
    def __init__(self,
                 #                 vx   vy   y_r df  om_r
                 max_vals: tuple= (0.5, 0.5, 1,  5,  20),
                 #              df  om_r branch
                 eq_input: tuple= (15, 150, "drift3")):

        self.vx_max, self.vy_max, self.yaw_rate_max, self.df_max, self.omega_r_max = max_vals 
        self.df, self.omega_r, self.branch = eq_input

        self.Q = np.diag([1/(self.vx_max**2), 1/(self.vy_max**2), 1/(self.yaw_rate_max**2)])
        self.R = np.diag([1/(self.df_max**2), 1/(self.omega_r_max**2)])

        self.MC = MatrixCalculator()
        self.MC.calc_matrices(self.df, self.omega_r, self.branch)

    # continuous time LQR
    def lqr(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Spočítá optimální stavovou zpětnou vazbu K pro spojitý LQR."""
        A, B, Q, R = self.MC.A, self.MC.B, self.Q, self.R
        P = solve_continuous_are(A, B, Q, R)
        # np.linalg.solve(R, ...) je numericky přesnější než inverze np.linalg.inv(R)
        K = np.linalg.solve(R, B.T @ P)
        poles = eigvals(A - B @ K)
        self.A, self.B, self.C, self.D, self.K = A, B, self.MC.C, self.MC.D, K
        return K, P, poles

    # discrete time LQR
    def dlqr(self, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Diskretizuje systém (ZOH) a spočítá diskrétní LQR matici K_d."""
        A, B, Q, R = self.MC.A, self.MC.B, self.Q, self.R
        n_x, n_u = B.shape
        Ad, Bd, Cd, Dd, _ = cont2discrete((A, B, np.eye(n_x), np.zeros((n_x, n_u))), dt, method="zoh")
        Pd = solve_discrete_are(Ad, Bd, Q, R)
        Kd = np.linalg.solve(R + Bd.T @ Pd @ Bd, Bd.T @ Pd @ Ad)
        poles_d = eigvals(Ad - Bd @ Kd)
        self.A, self.B, self.C, self.D, self.K = Ad, Bd, Cd, Dd, Kd
        return Kd, Pd, poles_d

    def save_matrices(self, lookups_folder: str = "lookups") -> str:
        """
        Uloží parametry ekvilibria a stavové matice A, B, C, D do souboru
        Model_lib_and_sim/lookups/eq_matrices/EQ_matrices_{df}_{omega_r}_{branch}.json.
        """
        folder = lookups_folder
        if not os.path.exists(folder):
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            folder = os.path.join(project_root, folder)
        if not os.path.exists(folder):
            raise FileNotFoundError(f"Složka '{folder}' neexistuje.")
        self.folder = folder

        if self.A is None or self.B is None or self.C is None or self.D is None:
            raise RuntimeError("Matice ještě nebyly spočítány. Nejprve zavolej calc_matrices(df, omega_r, branch).")

        save_dir = os.path.join(self.folder, "eq_matrices")
        os.makedirs(save_dir, exist_ok=True)

        df_str = int(self.df) if self.df.is_integer() else self.df
        omega_str = int(self.omega_r) if self.omega_r.is_integer() else self.omega_r
        filename = f"EQ_matrices_{df_str}_{omega_str}_{self.branch}.json"
        file_path = os.path.join(save_dir, filename)

        payload = {
            "equilibrium": {
                "df": self.df,
                "omega_r": self.omega_r,
                "branch": self.branch,
                "vx": float(self.MC.vx),
                "vy": float(self.MC.vy),
                "yaw_rate": float(self.MC.yaw_rate),
            },
            "matrices": {
                "A": self.A.tolist(),
                "B": self.B.tolist(),
                "C": self.C.tolist(),
                "D": self.D.tolist(),
                "K": self.K.tolist(),
            },
        }

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=4)

        print(f"Matice uloženy do: {file_path}")
        return file_path

def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))

@dataclass(frozen=True)
class PIDGains:
    kp: float
    ki: float = 0.0
    kd: float = 0.0

@dataclass(frozen=True)
class RearTorqueCommand:
    left_torque: float
    right_torque: float
    slip_ratio_ref: float
    omega_ref_left: float
    omega_ref_right: float

class PIDController:
    """Discrete PID controller with clamping and simple anti-windup."""

    def __init__(
        self,
        gains: PIDGains,
        output_limit: tuple[float, float] | None = None,
        integrator_limit: tuple[float, float] | None = None,
    ) -> None:
        self.gains = gains
        self.output_limit = output_limit
        self.integrator_limit = integrator_limit
        self.integral = 0.0
        self.previous_error: float | None = None

    def reset(self) -> None:
        self.integral = 0.0
        self.previous_error = None

    def step(self, error: float, dt: float) -> float:
        if dt <= 0.0:
            raise ValueError("dt must be positive")

        derivative = 0.0
        if self.previous_error is not None and self.gains.kd != 0.0:
            derivative = (error - self.previous_error) / dt

        candidate_integral = self.integral + error * dt
        if self.integrator_limit is not None:
            candidate_integral = clamp(candidate_integral, self.integrator_limit[0], self.integrator_limit[1])

        unclamped = (
            self.gains.kp * error
            + self.gains.ki * candidate_integral
            + self.gains.kd * derivative
        )
        output = unclamped
        if self.output_limit is not None:
            output = clamp(output, self.output_limit[0], self.output_limit[1])

        # Accept the new integral when unsaturated, or when it helps move the
        # saturated output back toward the allowed range.
        if output == unclamped or (unclamped > output and error < 0.0) or (unclamped < output and error > 0.0):
            self.integral = candidate_integral

        self.previous_error = error
        return output

def main():
    lqr = LQR(eq_input=(20, 90, "drift3"))
    # K, P, poles = lqr.lqr(lqr.MC.A, lqr.MC.B, lqr.Q, lqr.R)

    # print("Matice K:\n", np.round(K, 4))
    # print("Póly uzavřené smyčky:", np.round(poles, 3))
    # assert np.all(np.real(poles) < 0), "Uzavřená smyčka není stabilní!"

    Kd, Pd, poles_d = lqr.dlqr(dt=0.01)
    print("Diskrétní K_d (dt=0.01 s):\n", np.round(Kd, 4))
    print("Velikosti pólů |z| (musí být < 1):", np.round(np.abs(poles_d), 4))
    lqr.save_matrices()

if __name__ == "__main__":
    main()
