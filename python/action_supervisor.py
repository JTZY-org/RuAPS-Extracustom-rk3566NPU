# /etc/rknn/action_supervisor.py
"""Table-driven 6D-state + 4x5 decision-matrix ActionSupervisor & SafetyShield (er2-embodied-cmd31-v2 Rev 2)."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, Optional, Tuple
import protocol as P

if TYPE_CHECKING:
    from apm import TelemetryData

NAV_SPEED_SIGN = (1, 1, 1)  # nav_speed -> FLU (+fwd, +left, +up)
HARD_FAILSAFE_MASK = 0x001C  # AngleLimit | MPUNoRespond | ESCNoRespond (exclude RCLose/FakeRCLose for Web GCS)
LOW_AGL_GUARD_CM = 25.0

# Declarative skill table: skill_id -> (m_xy, m_z, m_yaw, v_max, accel, dwell_s, is_timed_vel)
SKILL_SPECS: Dict[int, Tuple[int, int, int, float, float, float, bool]] = {
    0xD1: (1, 0, 0, 50.0, 60.0, 0.35, False),
    0xD2: (0, 1, 0, 35.0, 50.0, 0.35, False),
    0xD7: (0, 0, 1, 35.0, 60.0, 0.35, False),  # deg/s, deg/s^2
    0xD8: (0, 0, 0, 50.0, 60.0, 0.15, True),
    0xD9: (1, 1, 1, 50.0, 60.0, 0.35, False),
    0xDA: (1, 0, 1, 50.0, 60.0, 0.35, False),
    0xCB: (0, 1, 0, 35.0, 50.0, 0.35, False),
    0xB0: (0, 1, 0, 50.0, 50.0, 0.35, False),
}

# 4x5 decision matrix: rows=(CONTINUE, ARRIVED, SETTLED_RESIDUAL, ABORT)
DECISION_W = ((1, 0, 0, 0, 0), (0, 10, 0, 0, 0), (-3, 0, 6, 0, 3), (0, 0, 5, 100, 0))
TERMINAL_STATES = frozenset({2, 3, 4, 5, 6, 7, 8, 9})

def _is_num(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

def _f(v: object, d: float = 0.0) -> float:
    return float(v) if _is_num(v) else d

def trapezoidal_profile_time(d: float, v_max: float, accel: float) -> float:
    d = max(0.0, float(d))
    return 0.0 if (d <= 0.0 or v_max <= 0.0 or accel <= 0.0) else ((d / v_max + v_max / accel) if d > (v_max * v_max / accel) else (2.0 * math.sqrt(d / accel)))

def _read_telem(t: Optional["TelemetryData"]):
    if not t:
        return False, False, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, 0, False
    df, fs = t.get("sys_disarm_flag"), int(_f(t.get("sys_failsafe_flag"))) & HARD_FAILSAFE_MASK
    ns, eu, gy = t.get("nav_speed") or (), t.get("att_euler_angle") or (), t.get("gyro_angle_rate") or ()
    core_ok = len(ns) >= 3 and len(eu) >= 2 and len(gy) >= 3 and all(_is_num(v) for v in (*ns[:3], *eu[:2], *gy[:3]))
    g = lambda seq, i: float(seq[i]) if (len(seq) > i and _is_num(seq[i])) else 0.0
    sonar = _f(t.get("rangefinder_agl_alt_cm"), -1.0)
    return df is False, df is True, fs != 0, NAV_SPEED_SIGN[0] * g(ns, 0), NAV_SPEED_SIGN[1] * g(ns, 1), NAV_SPEED_SIGN[2] * g(ns, 2), g(eu, 0), g(eu, 1), g(gy, 0), g(gy, 1), g(gy, 2), (0.0 < sonar < LOW_AGL_GUARD_CM), int(_f(t.get("accel_clipped_times"))), core_ok

class SafetyShield:
    """Reusable safety clamp for speed loops, NanoTrack, and future RL (`set_speed`)."""
    def __init__(self, low_agl_cm: float = LOW_AGL_GUARD_CM) -> None:
        self.low_agl_cm, self.low_agl_active = float(low_agl_cm), False
    def filter_speed(self, vx: float, vy: float, vz: float, yaw: float, telemetry: Optional["TelemetryData"], max_xy: float, max_vz: float, max_yaw: float):
        _, disarmed, hard_fs, *_r, low_agl, _, core_ok = _read_telem(telemetry)
        self.low_agl_active = low_agl
        if disarmed or hard_fs or not core_ok:
            return 0.0, 0.0, 0.0, 0.0, low_agl
        cl = lambda val, lim: -lim if val < -lim else (lim if val > lim else val)
        ox, oy, oz, oyaw = cl(vx, max_xy), cl(vy, max_xy), cl(vz, max_vz), cl(yaw, max_yaw)
        return (0.0, 0.0, min(0.0, oz), oyaw, True) if low_agl else (ox, oy, oz, oyaw, False)

class ActionSupervisor:
    """Table-driven 200 Hz supervisor & 20B `0xFD 0x07` v2 Rev 2 downlink publisher."""
    def __init__(self, shield: Optional[SafetyShield] = None) -> None:
        self.shield = shield or SafetyShield()
        self.action_seq = self.last_skill_id = self.fault_flags = self.dwell_ms = self._clip0 = self._burst = 0
        self.skill_state, self.dwell_verified, self._is_final = P.NAV_STATE_IDLE, False, True
        self._rem = [0, 0, 0, 0]
        self._spec: Optional[Tuple[int, int, int, float, float, float, bool]] = None
        self._stage_t = self._settle_s = self._dwell_s = self._div_s = 0.0
        self.deadline_t = self._best_d = self._last_pub = None

    def _finish(self, skill_id: int, state: int, faults: int = 0, dwell_ok: bool = False, urgent: bool = True) -> int:
        self.last_skill_id, self.skill_state = int(skill_id) & 0xFF, int(state) & 0x0F
        self.fault_flags, self.dwell_verified = int(faults) & 0xFE, bool(dwell_ok)
        if self.skill_state in TERMINAL_STATES:
            self._spec = self.deadline_t = None
        if urgent:
            self._burst, self._last_pub = (3 if self.skill_state in TERMINAL_STATES else 2), None
        return self.skill_state

    def start(self, skill_id: int, telemetry: Optional["TelemetryData"], now: float, rem=(0, 0, 0, 0), axes=None, v_max=None, settle_s: float = 0.0, is_final: bool = True, increment_seq: bool = True, urgent: bool = True) -> int:
        sp = SKILL_SPECS.get(int(skill_id) & 0xFF, (1, 0, 0, 50.0, 60.0, 0.35, False))
        ax = axes if axes is not None else sp[:3]
        self._spec = (ax[0], ax[1], ax[2], float(v_max) if v_max else sp[3], sp[4], sp[5], sp[6])
        self._is_final, self._stage_t, self._settle_s = is_final, now, settle_s
        self._dwell_s = self._div_s = 0.0
        self.deadline_t = self._best_d = None
        self.dwell_ms, self._rem = 0, [int(x) for x in rem]
        if increment_seq or self.action_seq == 0:
            self.action_seq = (self.action_seq % 255) + 1
            self._clip0 = _read_telem(telemetry)[12]
        if not urgent and not sp[6]:
            self._burst = 0
        self._finish(skill_id, P.NAV_STATE_RUNNING, 0, False, urgent)
        return self.action_seq

    def finish(self, skill_id: int, state: int, telemetry: Optional["TelemetryData"] = None, extra_faults: int = 0, dwell_ok: bool = False, increment_seq: bool = False) -> None:
        _, disarmed, hard_fs, *_r, low_agl, _, _ = _read_telem(telemetry)
        if increment_seq or self.action_seq == 0:
            self.action_seq = (self.action_seq % 255) + 1
        faults = extra_faults | (P.NAV_FAULT_FAILSAFE_OR_DISARM if (disarmed or hard_fs) else 0) | (P.NAV_FAULT_SONAR_LOW_AGL if low_agl else 0)
        self._finish(skill_id, state, faults, dwell_ok, True)

    def clear(self, reset_idle: bool = False) -> None:
        self._spec = self.deadline_t = None
        if reset_idle:
            self.skill_state, self.dwell_verified, self.dwell_ms = P.NAV_STATE_IDLE, False, 0

    def step(self, telemetry: Optional["TelemetryData"], now: float, dt: float, rx: float = 0.0, ry: float = 0.0, rz: float = 0.0, ryaw: float = 0.0, vel_braking: bool = False) -> Tuple[int, bool]:
        if self._spec is None:
            return self.skill_state, False
        m_xy, m_z, m_yaw, v_max, accel, dwell_req, is_vel = self._spec
        _, disarmed, hard_fs, vx, vy, vz, roll, pitch, gx, gy, gz, low_agl, clip, core_ok = _read_telem(telemetry)
        finite_ok = core_ok and all(_is_num(v) for v in (rx, ry, rz, ryaw))
        if not finite_ok:
            return self._finish(self.last_skill_id, P.NAV_STATE_SENSOR_DEGRADED, P.NAV_FAULT_FAILSAFE_OR_DISARM | (P.NAV_FAULT_SONAR_LOW_AGL if low_agl else 0), False), True
        self._rem = [int(round(rx)), int(round(ry)), int(round(rz)), int(round(ryaw * 10.0))]

        # 1. Normalized 6D state vector s(t) (< 1.0 pass, >= 1.0 exceed)
        in_settle = (now - self._stage_t) < self._settle_s
        s_pos = 0.0 if in_settle else max(m_xy * math.hypot(rx, ry) / 12.0, m_z * abs(rz) / 6.0)
        s_yaw = m_yaw * abs(ryaw) / 3.0
        s_vel = max(math.hypot(vx, vy) / 15.0, abs(vz) / 12.0, abs(gz) / 8.0)
        s_att = max(abs(roll) / 5.0, abs(pitch) / 5.0, abs(gx) / 15.0, abs(gy) / 15.0)
        is_ang = (m_xy == 0 and m_z == 0 and m_yaw == 1)
        d = abs(ryaw) if is_ang else (abs(rz) if (m_xy == 0 and m_z == 1) else math.sqrt((m_xy * rx) ** 2 + (m_xy * ry) ** 2 + (m_z * rz) ** 2))
        if not in_settle and not is_vel:
            self._best_d = d if (self._best_d is None or d < self._best_d) else self._best_d
            t_cand = now + 1.4 * trapezoidal_profile_time(d, v_max, accel) + 1.2
            self.deadline_t = t_cand if self.deadline_t is None else min(self.deadline_t, t_cand)
        elif is_vel and vel_braking and self.deadline_t is None:
            self.deadline_t = now + 0.6

        s_div = 0.0 if (in_settle or is_vel or self._best_d is None) else max(0.0, (d - self._best_d) / (20.0 if is_ang else 25.0))
        self._div_s = (self._div_s + dt) if (s_div > 1.0 and max(s_pos, s_yaw) > 1.0) else 0.0
        s_hw = 1.0 if (disarmed or hard_fs or clip > self._clip0) else 0.0
        e_arr = max(s_pos, s_yaw, s_vel, s_att)
        self._dwell_s = (self._dwell_s + dt) if (s_hw < 1.0 and not in_settle and (not is_vel or vel_braking) and e_arr <= 1.0) else 0.0
        self.dwell_ms = int(round(self._dwell_s * 1000.0))

        faults = (P.NAV_FAULT_FAILSAFE_OR_DISARM if (disarmed or hard_fs) else 0) | (P.NAV_FAULT_ACCEL_CLIPPED if clip > self._clip0 else 0) | (P.NAV_FAULT_VEL_HIGH if s_vel > 1.0 else 0) | (P.NAV_FAULT_ATT_TILTED if s_att > 1.0 else 0) | (P.NAV_FAULT_POS_DIVERGING if s_div > 1.0 else 0) | (P.NAV_FAULT_SONAR_LOW_AGL if low_agl else 0)
        self.fault_flags = faults

        # 2. 4x5 decision matrix argmax
        phi = (1.0, float(self._dwell_s >= dwell_req), float(self.deadline_t is not None and now >= self.deadline_t), float(s_hw >= 1.0 or self._div_s >= 0.6), float(s_att <= 1.0 and s_pos <= 2.5 and s_yaw <= 2.7))
        action = max(range(4), key=lambda r: sum(w * p for w, p in zip(DECISION_W[r], phi)))

        # 3. Unified exit
        if action == 0:
            return P.NAV_STATE_RUNNING, False
        if action == 1 and not self._is_final:
            return P.NAV_STATE_RUNNING, True
        if is_vel and s_hw < 1.0:
            self._rem = [0, 0, 0, 0]
            return self._finish(self.last_skill_id, P.NAV_STATE_ARRIVED, faults, action == 1), True
        if action == 1:
            return self._finish(self.last_skill_id, P.NAV_STATE_ARRIVED, faults, True), True
        if action == 2:
            return self._finish(self.last_skill_id, P.NAV_STATE_SETTLED_RESIDUAL, faults, False), True
        state = P.NAV_STATE_SENSOR_DEGRADED if s_hw >= 1.0 else (P.NAV_STATE_DIVERGING if self._div_s >= 0.6 else (P.NAV_STATE_STALLED_BLOCKED if s_att > 1.0 else P.NAV_STATE_TIMED_OUT))
        return self._finish(self.last_skill_id, state, faults | (P.NAV_FAULT_POS_STALLED if state == P.NAV_STATE_STALLED_BLOCKED else 0), False), True

    def is_urgent_due(self, now: float) -> bool:
        return self._burst > 0 and (self._last_pub is None or (now - self._last_pub) >= 0.050)

    def maybe_publish(self, now: float, telemetry: Optional["TelemetryData"], active: bool, push_fn) -> bool:
        if self.is_urgent_due(now):
            self._burst -= 1
        elif not (self.skill_state == P.NAV_STATE_RUNNING and active and (self._last_pub is None or (now - self._last_pub) >= 0.250)):
            return False
        self._last_pub = now
        armed, _, _, vx, vy, vz, *_r, low_agl, _, _ = _read_telem(telemetry)
        flags = (self.skill_state & 0x0F) | P.NAV_FLAG_EXT_V2_PRESENT | (P.NAV_FLAG_ARMED if armed else 0) | (P.NAV_FLAG_LOW_AGL if (self.shield.low_agl_active or low_agl) else 0) | (P.NAV_FLAG_DWELL_VERIFIED if self.dwell_verified else 0)
        try:
            push_fn(P.pack_nav_status(self.last_skill_id, flags, *self._rem, action_seq=self.action_seq, fault_flags=self.fault_flags, vx_body_cms=int(round(vx)), vy_body_cms=int(round(vy)), vz_body_cms=int(round(vz))))
            return True
        except Exception:
            return False
