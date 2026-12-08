import matplotlib.pyplot as plt
from math import pi
from model_comparison import ComparisonConfig, ModelComparison

config = ComparisonConfig(
    wheel_speed_scales={
        "fl": 2.0 * pi / 60.0,
        "fr": 2.0 * pi / 60.0,
        "rl": 2.0 * pi / 60.0,
        "rr": 2.0 * pi / 60.0,
    },
    wheel_speed_signs={"fl": 1.0, "fr": 1.0, "rl": 1.0, "rr": 1.0},
    steering_scale_rad_per_unit=pi / 180.0,
    acceleration_rotation_rad=0.0,
    velocity_mode="column",  # použije přímo sloupec 'vx' z logu
)

result = ModelComparison(signal_config=config).run("csst_0__10_3_0_log_1795694570.csv")

print("RMSE výsledky:")
for metric, val in result.rmse.items():
    print(f"  {metric}: {val:.4f}")

# 2. Extrakce časové osy a signálů (t_{k+1} = timestamp + dt)
t = [s.timestamp + s.dt for s in result.samples]

vx_meas = [s.measured_next.vx for s in result.samples]
vx_pred = [s.predicted_next.vx for s in result.samples]

r_meas = [s.measured_next.yaw_rate for s in result.samples]
r_pred = [s.predicted_next.yaw_rate for s in result.samples]

ax_meas = [s.measured_accel_x for s in result.samples]
ax_pred = [s.predicted_accel_x for s in result.samples]

ay_meas = [s.measured_accel_y for s in result.samples]
ay_pred = [s.predicted_accel_y for s in result.samples]

# 3. Vykreslení logu vs. predikce modelu
fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

axes[0].plot(t, vx_meas, label="Log (měřeno)", linewidth=1.5)
axes[0].plot(t, vx_pred, "--", label="Model (1-step predikce)", linewidth=1.2)
axes[0].set_ylabel("vx [m/s]")
axes[0].set_title(f"Porovnání logu a TwinTrackModel (RMSE vx = {result.rmse['next_vx']:.4f} m/s)")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(t, r_meas, label="Log (měřeno)", linewidth=1.5)
axes[1].plot(t, r_pred, "--", label="Model (1-step predikce)", linewidth=1.2)
axes[1].set_ylabel("yaw_rate [rad/s]")
axes[1].set_title(f"Úhlová rychlost stáčení (RMSE r = {result.rmse['next_yaw_rate']:.4f} rad/s)")
axes[1].legend()
axes[1].grid(True)

axes[2].plot(t, ax_meas, label="IMU accel_x", linewidth=1.5)
axes[2].plot(t, ax_pred, "--", label="Model accel_x", linewidth=1.2)
axes[2].set_ylabel("ax [m/s²]")
axes[2].set_title(f"Podélné zrychlení (RMSE ax = {result.rmse['accel_x']:.4f} m/s²)")
axes[2].legend()
axes[2].grid(True)

axes[3].plot(t, ay_meas, label="IMU accel_y", linewidth=1.5)
axes[3].plot(t, ay_pred, "--", label="Model accel_y", linewidth=1.2)
axes[3].set_ylabel("ay [m/s²]")
axes[3].set_xlabel("Čas [s]")
axes[3].set_title(f"Příčné zrychlení (RMSE ay = {result.rmse['accel_y']:.4f} m/s²)")
axes[3].legend()
axes[3].grid(True)

plt.tight_layout()
plt.show()