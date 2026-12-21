import signal

import numpy as np
import rclpy
from rclpy.signals import SignalHandlerOptions

from .Blueprints import LoggingConnectionBP, PIDController, PIDGains, LQR

class InitTest(LoggingConnectionBP):
    def __init__(self, node_name: str = "init_test", test_length: float = 20.0, timer_period: float = 0.01):
        super().__init__(
            node_name=node_name,
            control_loop=self.control_loop,
            timer_period=timer_period,
            use_fw_encoders=True,
        )
        self.test_length = test_length
        self.timer_period = timer_period

        self.start_time = self.get_clock().now().nanoseconds / 1e9

    def control_loop(self):
        current_time = self.get_clock().now().nanoseconds / 1e9
        elapsed_time = current_time - self.start_time
        rpm_req = 0.0
        steering_angle_req_deg = 0.0

        if elapsed_time >= self.test_length:
            self.get_logger().info("Test length exceeded. Stopping test.")
            return False

        # Logovani pozadavku (rizeni ve stupnich)
        self.log_commands(rpm_req, steering_angle_req_deg)

        # Publikovani pozadavku
        self.publish_data()

        # Logovani do CSV
        self.log_data()

        return True

class Drift(LoggingConnectionBP):
    def __init__(self, node_name: str = "drift", test_length: float = 20.0, timer_period: float = 0.01):
        super().__init__(
            node_name=node_name,
            control_loop=self.control_loop,
            timer_period=timer_period,
            use_fw_encoders=False,
        )
        self.test_length = test_length
        self.timer_period = timer_period
    
        self.start_time = self.get_clock().now().nanoseconds / 1e9

        self.speed2rpm_controller = PIDController(
            gains=PIDGains(kp=70, ki=150, kd=0),
            output_limit=(-200, 200),
            integrator_limit=(-200, 200),
        )

        self.LQR = LQR(20, 90, "drift3")
        self.Kd = self.LQR.K

        self.start_time = self.get_clock().now().nanoseconds / 1e9
        self.phase = 1
        self.phase_time = {self.phase: [self.start_time, self.start_time]}
        self.sensors_ready = False

    def control_loop(self):
        current_time = self.get_clock().now().nanoseconds / 1e9
        total_elapsed = current_time - self.start_time

        if total_elapsed >= self.test_length:
            self.get_logger().info("Test length exceeded. Stopping test.")
            return False

        if not self.all_data_available():
            return True

        if not self.sensors_ready:
            self.start_time = current_time
            self.phase_time[self.phase] = [current_time, current_time]
            self.sensors_ready = True

        elapsed_time = current_time - self.phase_time[self.phase][0]

        match self.phase:
            case 1:  # getting up to speed
                phase_1_dur = self.LQR.vx  # accelerating at 1 m/s^2
                vx_req = min(self.LQR.vx, (elapsed_time / phase_1_dur) * self.LQR.vx)
                rpm_req_ff = self.vx2rpm(vx_req)
                rpm_req_fb = self.speed2rpm_controller.step(vx_req - self.vx, self.timer_period)
                rpm_req = rpm_req_ff + rpm_req_fb

                v_ampl = np.sqrt(self.LQR.vx**2 + self.LQR.vy**2)
                curve_radius = v_ampl / -self.LQR.yaw_rate
                steer_req = (elapsed_time/phase_1_dur) * float(self.rad2deg(-np.arctan(0.3 / curve_radius)))

                if self.vx >= 0.95 * self.LQR.vx:
                    self.phase_time[self.phase][1] = current_time
                    self.phase = 3
                    self.phase_time[self.phase] = [current_time, current_time]

            case 2:  # kicking off
                # v_ampl = np.sqrt(self.LQR.vx**2 + self.LQR.vy**2)
                # curve_radius = v_ampl / -self.LQR.yaw_rate
                # steer_req = float(self.rad2deg(-np.arctan(0.3 / curve_radius))) # keeping the same steering angle

                # rpm_req = float(self.rad_s2rpm(200.0))

                if True: # self.vy >= 0.65 * self.LQR.vy and self.yaw_rate <= 0.75 * self.LQR.yaw_rate:
                    self.phase_time[self.phase][1] = current_time
                    self.phase = 3
                    self.phase_time[self.phase] = [current_time, current_time]

            case 3:  # drifting

                # so far no saturation limits, should add that

                state_vec = np.array([self.vx, self.vy, self.yaw_rate], dtype=float)
                delta_x = state_vec - self.LQR.x_eq
                control_action = self.LQR.u_eq - (self.Kd @ delta_x)

                steer_req = float(
                    np.clip(control_action[0], -self.car.max_steer_deg, self.car.max_steer_deg)
                )
                omega_req_rad_s = float(np.clip(control_action[1], 0.0, 200.0))
                rpm_req = float(self.rad_s2rpm(omega_req_rad_s))

        self.log_commands(rpm_req, steer_req)
        self.publish_data()
        self.log_data()

        return True

def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)

    def sgn_str(x: float) -> str:
        return "" if x >= 0 else "_"

    """ INIT TEST SETUP """
    # test_length = 20.0  # seconds
    # timer_period = 0.05  # 20 Hz
    # node = InitTest(
    #     node_name="biases_test",
    #     test_length=test_length,
    #     timer_period=timer_period,
    # )

    """ DRIFTING SETUP """
    test_length = 20
    timer_period = 0.01
    node = Drift(
        node_name="drift",
        test_length=test_length,
        timer_period=timer_period, # do not change
    )
    

    """ SPUSTENI TESTU """
    stop_requested = False
    previous_sigint_handler = signal.getsignal(signal.SIGINT)

    def request_stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, request_stop)
    try:
        while rclpy.ok() and not node.should_stop and not stop_requested:
            rclpy.spin_once(node, timeout_sec=timer_period)
    finally:
        try:
            if node is not None:
                try:
                    node.destroy_blueprint_node()
                except Exception:
                    pass
        finally:
            try:
                rclpy.shutdown()
            finally:
                signal.signal(signal.SIGINT, previous_sigint_handler)


if __name__ == "__main__":
    main()