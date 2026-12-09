"""
servo_controller.py - Gimbal / Servo Control Module

Input is ground-station CONTROLDATA (Flutter WebSocket 0xFB, PWM 1000–2000),
not RC CH10. Output is still Servo Pin 4 via apm.set_servo.
A 1.0 Hz low-pass filter smooths the command.
"""
import time
import math
import apm
from typing import Optional


class ServoController:
    # Standard 90-deg gimbal servo scale: ~1000..2000 us across +-45 deg (~11.11 us/deg)
    PWM_MIN_US = 1000
    PWM_CENTER_US = 1500
    PWM_MAX_US = 2000
    US_PER_DEG = 500.0 / 45.0
    PITCH_SIGN = 1  # +1: positive angle increases PWM; flip to -1 if linkage is inverted

    def __init__(self, pin: int = 4, cutoff_hz: float = 1.0):
        self.pin = pin
        self.cutoff_hz = cutoff_hz
        self.target_val: float = float(self.PWM_CENTER_US)
        self.filtered_val: float = float(self.PWM_CENTER_US)
        self.laser_pwm: int = 1000
        self.has_target: bool = False
        self.first_run: bool = True
        self.last_time: Optional[float] = None
        self.last_sent_pwm: int = -1

    @classmethod
    def _clamp_safe_pwm(cls, pwm: float) -> int:
        iv = int(round(pwm))
        if iv < cls.PWM_MIN_US:
            return cls.PWM_MIN_US
        if iv > cls.PWM_MAX_US:
            return cls.PWM_MAX_US
        return iv

    def set_target(self, pwm: int, laser_pwm: Optional[int] = None) -> None:
        """Accept a ground-station servo PWM (same range as Flutter _servoValue)."""
        if laser_pwm is not None and 800 <= int(laser_pwm) <= 2200:
            self.laser_pwm = int(laser_pwm)
        if pwm is None or not (800 <= pwm <= 2200):
            return
        self.target_val = float(pwm)
        self.has_target = True

    def recenter(self, laser_pwm: Optional[int] = None) -> int:
        """Return gimbal servo smoothly to neutral 1500 us."""
        self.set_target(self.PWM_CENTER_US, laser_pwm=laser_pwm)
        return self.PWM_CENTER_US

    def step_pwm(self, delta_us: int, laser_pwm: Optional[int] = None) -> int:
        """Adjust current gimbal target relatively by `delta_us` (clamped 1000..2000 us)."""
        base = self.target_val if self.has_target else float(self.PWM_CENTER_US)
        new_pwm = self._clamp_safe_pwm(base + float(delta_us))
        self.set_target(new_pwm, laser_pwm=laser_pwm)
        return new_pwm

    def set_angle_ddeg(self, pitch_ddeg: int, laser_pwm: Optional[int] = None) -> int:
        """Set gimbal pitch angle in 0.1 deg relative to neutral center (clamped 1000..2000 us)."""
        deg = float(pitch_ddeg) * 0.1
        new_pwm = self._clamp_safe_pwm(self.PWM_CENTER_US + deg * self.US_PER_DEG * self.PITCH_SIGN)
        self.set_target(new_pwm, laser_pwm=laser_pwm)
        return new_pwm

    def step_angle_ddeg(self, delta_ddeg: int, laser_pwm: Optional[int] = None) -> int:
        """Step gimbal pitch angle relatively in 0.1 deg (clamped 1000..2000 us)."""
        delta_us = int(round((float(delta_ddeg) * 0.1) * self.US_PER_DEG * self.PITCH_SIGN))
        return self.step_pwm(delta_us, laser_pwm=laser_pwm)

    def update(self) -> None:
        """
        Drive servo toward the last ground-station target.
        Applies a low-pass filter (default 1.0 Hz) to smooth input fluctuations.
        """
        if not self.has_target:
            return

        now = time.perf_counter()
        if self.first_run or self.last_time is None:
            self.filtered_val = self.target_val
            self.first_run = False
            self.last_time = now
        else:
            dt = now - self.last_time
            self.last_time = now
            if dt > 0:
                # Cutoff frequency fc = 1.0 Hz -> tau = 1 / (2 * pi * fc)
                tau = 1.0 / (2.0 * math.pi * self.cutoff_hz)
                alpha = dt / (tau + dt)
                self.filtered_val = self.filtered_val + alpha * (self.target_val - self.filtered_val)

        rounded_pwm = int(self.filtered_val + 0.5)
        if rounded_pwm != self.last_sent_pwm:
            try:
                apm.set_servo(self.pin, rounded_pwm)
                self.last_sent_pwm = rounded_pwm
            except Exception:
                # In case APMControllerServo pointer is temporarily not ready
                pass


g_servo_controller = ServoController()
