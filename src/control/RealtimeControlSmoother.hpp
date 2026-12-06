#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <ctime>
#include <iostream>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <thread>

// ==============================================================================
// RealtimeControlSmoother (1000 Hz / 1 ms CLOCK_MONOTONIC + SCHED_FIFO)
//
// Decouples flight-controller velocity (`APMControllerSpeed`) and attitude
// (`APMControllerCBTRSet`) outputs from camera/Python frame rates.
//
// Since the host attitude loop runs at 4~8 kHz and copies setpoint variables
// raw (`PF._uORB_PID_*`), feeding it at 30~90 Hz causes Zero-Order-Hold (ZOH)
// staircase/sawtooth spikes in desired tilt angle & rate D-terms.
//
// This thread interpolates targets at 1000 Hz (dt = 1 ms) using exact analytical
// 2nd-order critically damped filters (C^1 continuous: both value and 1st
// derivative are continuous, zero overshoot), plus:
//   - Exact 0.0f snap on `yawdegs` so host `AF._flag_APHandle_YawHold` latches cleanly.
//   - Schmitt hysteresis quantization on `int x, y, z` (cm/s) to eliminate N<->N+1 chatter.
//   - Strict mode exclusivity & 100 ms watchdog auto-idle so Position/Takeoff/Disarm
//     are never overwritten.
// ==============================================================================
class RealtimeControlSmoother
{
public:
    using SpeedFn = void (*)(int, int, int, float);
    using CbtrFn = void (*)(float, float, float, float, float, float, float);

    // Exact closed-form matrix exponential of 2nd-order critically damped system:
    //   y'' + 2*wn*y' + wn^2*y = wn^2*target
    // Unconditionally stable for all dt > 0, zero overshoot, C^1 continuous.
    struct CriticallyDamped1D
    {
        float pos = 0.0f;
        float vel = 0.0f;

        void reset(float v = 0.0f)
        {
            pos = v;
            vel = 0.0f;
        }

        float step(float target, float wn, float dt)
        {
            if (dt <= 0.0f || wn <= 0.0f)
            {
                pos = target;
                vel = 0.0f;
                return pos;
            }
            const float e0 = pos - target;
            const float v0 = vel;
            const float c = v0 + wn * e0;
            const float expTerm = std::exp(-wn * dt);
            pos = target + (e0 + c * dt) * expTerm;
            vel = (v0 - wn * c * dt) * expTerm;
            return pos;
        }
    };

    RealtimeControlSmoother() = default;
    ~RealtimeControlSmoother()
    {
        stop();
    }

    void start()
    {
        bool expected = false;
        if (!m_running.compare_exchange_strong(expected, true))
        {
            return;
        }
        m_thread = std::thread(&RealtimeControlSmoother::threadLoop, this);
    }

    void stop()
    {
        bool expected = true;
        if (!m_running.compare_exchange_strong(expected, false))
        {
            return;
        }
        if (m_thread.joinable())
        {
            m_thread.join();
        }
    }

    void updateHostPointers(SpeedFn speedFn, CbtrFn cbtrFn, const bool *disarmFlagPtr,
                            int *bbxSlot6 = nullptr, int *bbxSlot7 = nullptr)
    {
        std::lock_guard<std::mutex> lock(m_mu);
        m_speedFn = speedFn;
        m_cbtrFn = cbtrFn;
        m_disarmFlagPtr = disarmFlagPtr;
        m_bbxSlot6 = bbxSlot6;
        m_bbxSlot7 = bbxSlot7;
    }

    bool isActive() const
    {
        std::lock_guard<std::mutex> lock(m_mu);
        return m_mode != Mode::Idle;
    }

    // Immediately cease 1 kHz Speed/CBTR streaming (called before arm, disarm, set_position, etc.)
    void cancelStreaming()
    {
        std::lock_guard<std::mutex> lock(m_mu);
        m_mode = Mode::Idle;
        resetFiltersLocked();
        writeBlackboxLocked(0, 0);
    }

    void setSpeedTarget(float vxCmS, float vyCmS, float vzCmS, float yawDegS)
    {
        std::lock_guard<std::mutex> lock(m_mu);
        const auto now = std::chrono::steady_clock::now();
        if (m_mode != Mode::Speed)
        {
            resetFiltersLocked();
            m_mode = Mode::Speed;
        }
        m_targetVx = vxCmS;
        m_targetVy = vyCmS;
        m_targetVz = vzCmS;
        m_targetYawRate = yawDegS;
        m_lastCmdTime = now;

        // If all 4 axes are explicitly zero and filters are already near zero, emit immediate zero once
        if (std::abs(vxCmS) < 1e-3f && std::abs(vyCmS) < 1e-3f &&
            std::abs(vzCmS) < 1e-3f && std::abs(yawDegS) < 1e-3f &&
            std::abs(m_filtVx.pos) < 0.35f && std::abs(m_filtVy.pos) < 0.35f &&
            std::abs(m_filtVz.pos) < 0.35f && std::abs(m_filtYawRate.pos) < 0.05f)
        {
            resetFiltersLocked();
            writeBlackboxLocked(0, 0);
            if (m_speedFn)
            {
                try { m_speedFn(0, 0, 0, 0.0f); } catch (...) {}
            }
        }
    }

    void setCbtrTarget(float ratePitch, float rateRoll, float rateYaw,
                       float anglePitch, float angleRoll, float angleYaw,
                       float throttle)
    {
        std::lock_guard<std::mutex> lock(m_mu);
        const auto now = std::chrono::steady_clock::now();
        if (m_mode != Mode::Cbtr)
        {
            resetFiltersLocked();
            // Initialize yaw & idle throttle directly on mode entry to avoid twist/dip transient
            m_filtCbtrYaw.reset(angleYaw);
            m_filtCbtrThrottle.reset(std::max(1000.0f, throttle));
            m_mode = Mode::Cbtr;
        }
        m_targetRatePitch = ratePitch;
        m_targetRateRoll = rateRoll;
        m_targetRateYaw = rateYaw;
        m_targetAnglePitch = anglePitch;
        m_targetAngleRoll = angleRoll;
        m_targetAngleYaw = angleYaw;
        m_targetThrottle = throttle;
        m_lastCmdTime = now;
    }

private:
    enum class Mode
    {
        Idle = 0,
        Speed = 1,
        Cbtr = 2,
    };

    static constexpr long LOOP_PERIOD_NS = 1000000L; // 1.0 ms = 1000 Hz
    static constexpr float SPEED_WN_RAD_S = 2.0f * 3.14159265f * 25.0f; // fc = 25 Hz
    static constexpr float CBTR_WN_RAD_S = 2.0f * 3.14159265f * 20.0f;  // fc = 20 Hz
    static constexpr int CMD_TIMEOUT_MS = 100;

    static int schmittQuantize(float val, int cur)
    {
        if (std::abs(val) < 0.35f)
        {
            return 0;
        }
        while (val >= static_cast<float>(cur) + 0.68f)
        {
            ++cur;
        }
        while (val <= static_cast<float>(cur) - 0.68f)
        {
            --cur;
        }
        return cur;
    }

    static float wrapDeg180(float deg)
    {
        float res = std::fmod(deg + 180.0f, 360.0f);
        if (res < 0.0f)
        {
            res += 360.0f;
        }
        return res - 180.0f;
    }

    void resetFiltersLocked()
    {
        m_filtVx.reset(0.0f);
        m_filtVy.reset(0.0f);
        m_filtVz.reset(0.0f);
        m_filtYawRate.reset(0.0f);
        m_quantX = 0;
        m_quantY = 0;
        m_quantZ = 0;

        m_filtCbtrPitch.reset(0.0f);
        m_filtCbtrRoll.reset(0.0f);
        m_filtCbtrYaw.reset(0.0f);
        m_filtCbtrRateYaw.reset(0.0f);
        m_filtCbtrThrottle.reset(1000.0f);
    }

    void writeBlackboxLocked(int v6, int v7)
    {
        if (m_bbxSlot6 != nullptr)
        {
            *m_bbxSlot6 = v6;
        }
        if (m_bbxSlot7 != nullptr)
        {
            *m_bbxSlot7 = v7;
        }
    }

    void configureRealtimeThread()
    {
        pthread_t self = pthread_self();
        pthread_setname_np(self, "uapp_rt1khz");

        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(2, &cpuset);
        pthread_setaffinity_np(self, sizeof(cpu_set_t), &cpuset);

        sched_param sch{};
        sch.sched_priority = 80; // Below CPU3 inner attitude loop (95-99), above normal tasks
        if (pthread_setschedparam(self, SCHED_FIFO, &sch) == 0)
        {
            std::cout << "[RealtimeControlSmoother] Started 1000 Hz smoother thread on CPU 2 (SCHED_FIFO prio 80)" << std::endl;
        }
        else
        {
            std::cout << "[RealtimeControlSmoother] Started 1000 Hz smoother thread on CPU 2 (SCHED_OTHER)" << std::endl;
        }
    }

    void threadLoop()
    {
        configureRealtimeThread();

        timespec nextWake{};
        clock_gettime(CLOCK_MONOTONIC, &nextWake);
        auto prevTick = std::chrono::steady_clock::now();

        while (m_running.load(std::memory_order_relaxed))
        {
            nextWake.tv_nsec += LOOP_PERIOD_NS;
            while (nextWake.tv_nsec >= 1000000000L)
            {
                nextWake.tv_nsec -= 1000000000L;
                nextWake.tv_sec += 1;
            }
            clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &nextWake, nullptr);

            const auto now = std::chrono::steady_clock::now();
            float dt = std::chrono::duration<float>(now - prevTick).count();
            prevTick = now;
            if (dt <= 0.0f || dt > 0.05f)
            {
                dt = 0.001f;
            }

            SpeedFn callSpeed = nullptr;
            int outX = 0, outY = 0, outZ = 0;
            float outYawRate = 0.0f;

            CbtrFn callCbtr = nullptr;
            float outRP = 0.0f, outRR = 0.0f, outRY = 0.0f;
            float outAP = 0.0f, outAR = 0.0f, outAY = 0.0f, outThr = 1000.0f;

            {
                std::lock_guard<std::mutex> lock(m_mu);
                if (m_mode == Mode::Idle)
                {
                    continue;
                }

                const auto ageMs = std::chrono::duration_cast<std::chrono::milliseconds>(now - m_lastCmdTime).count();

                if (m_mode == Mode::Speed)
                {
                    const bool timedOut = (ageMs > CMD_TIMEOUT_MS);
                    const float tgtX = timedOut ? 0.0f : m_targetVx;
                    const float tgtY = timedOut ? 0.0f : m_targetVy;
                    const float tgtZ = timedOut ? 0.0f : m_targetVz;
                    const float tgtYaw = timedOut ? 0.0f : m_targetYawRate;

                    const float fx = m_filtVx.step(tgtX, SPEED_WN_RAD_S, dt);
                    const float fy = m_filtVy.step(tgtY, SPEED_WN_RAD_S, dt);
                    const float fz = m_filtVz.step(tgtZ, SPEED_WN_RAD_S, dt);
                    float fyaw = m_filtYawRate.step(tgtYaw, SPEED_WN_RAD_S, dt);

                    // Exact IEEE-754 0.0f snap so host AF._flag_APHandle_YawHold = (yawdegs == 0) engages cleanly
                    if (std::abs(tgtYaw) < 1e-4f && std::abs(fyaw) < 0.05f && std::abs(m_filtYawRate.vel) < 0.5f)
                    {
                        m_filtYawRate.reset(0.0f);
                        fyaw = 0.0f;
                    }

                    m_quantX = schmittQuantize(fx, m_quantX);
                    m_quantY = schmittQuantize(fy, m_quantY);
                    m_quantZ = schmittQuantize(fz, m_quantZ);

                    callSpeed = m_speedFn;
                    outX = m_quantX;
                    outY = m_quantY;
                    outZ = m_quantZ;
                    outYawRate = fyaw;
                    writeBlackboxLocked(static_cast<int>(std::lround(fyaw * 100.0f)),
                                        static_cast<int>(std::lround(fy * 100.0f)));

                    if (timedOut && outX == 0 && outY == 0 && outZ == 0 && outYawRate == 0.0f)
                    {
                        m_mode = Mode::Idle;
                        resetFiltersLocked();
                        writeBlackboxLocked(0, 0);
                    }
                }
                else if (m_mode == Mode::Cbtr)
                {
                    const bool disarmed = (m_disarmFlagPtr != nullptr && (*m_disarmFlagPtr));
                    if (disarmed || ageMs > CMD_TIMEOUT_MS)
                    {
                        m_mode = Mode::Idle;
                        resetFiltersLocked();
                        writeBlackboxLocked(0, 0);
                        continue;
                    }

                    const float fp = m_filtCbtrPitch.step(m_targetAnglePitch, CBTR_WN_RAD_S, dt);
                    const float fr = m_filtCbtrRoll.step(m_targetAngleRoll, CBTR_WN_RAD_S, dt);
                    const float yawDiff = wrapDeg180(m_targetAngleYaw - m_filtCbtrYaw.pos);
                    const float fy = wrapDeg180(m_filtCbtrYaw.step(m_filtCbtrYaw.pos + yawDiff, CBTR_WN_RAD_S, dt));
                    float fry = m_filtCbtrRateYaw.step(m_targetRateYaw, CBTR_WN_RAD_S, dt);
                    // Exact IEEE-754 0.0f snap so host `AngleRate___Yaw == 0` cleanly switches to Angle___Yaw hold!
                    if (std::abs(m_targetRateYaw) < 1e-4f && std::abs(fry) < 0.05f && std::abs(m_filtCbtrRateYaw.vel) < 0.5f)
                    {
                        m_filtCbtrRateYaw.reset(0.0f);
                        fry = 0.0f;
                    }
                    const float fthr = m_filtCbtrThrottle.step(m_targetThrottle, CBTR_WN_RAD_S, dt);

                    callCbtr = m_cbtrFn;
                    outRP = m_targetRatePitch;
                    outRR = m_targetRateRoll;
                    outRY = fry;
                    outAP = fp;
                    outAR = fr;
                    outAY = fy;
                    outThr = fthr;
                    writeBlackboxLocked(static_cast<int>(std::lround(fry * 100.0f)),
                                        static_cast<int>(std::lround(fy * 100.0f)));
                }
            }

            if (callSpeed != nullptr)
            {
                try { callSpeed(outX, outY, outZ, outYawRate); } catch (...) {}
            }
            else if (callCbtr != nullptr)
            {
                try { callCbtr(outRP, outRR, outRY, outAP, outAR, outAY, outThr); } catch (...) {}
            }
        }
    }

private:
    std::atomic<bool> m_running{false};
    std::thread m_thread;
    mutable std::mutex m_mu;

    Mode m_mode = Mode::Idle;
    std::chrono::steady_clock::time_point m_lastCmdTime{};

    SpeedFn m_speedFn = nullptr;
    CbtrFn m_cbtrFn = nullptr;
    const bool *m_disarmFlagPtr = nullptr;
    int *m_bbxSlot6 = nullptr;
    int *m_bbxSlot7 = nullptr;

    float m_targetVx = 0.0f;
    float m_targetVy = 0.0f;
    float m_targetVz = 0.0f;
    float m_targetYawRate = 0.0f;

    CriticallyDamped1D m_filtVx;
    CriticallyDamped1D m_filtVy;
    CriticallyDamped1D m_filtVz;
    CriticallyDamped1D m_filtYawRate;
    int m_quantX = 0;
    int m_quantY = 0;
    int m_quantZ = 0;

    float m_targetRatePitch = 0.0f;
    float m_targetRateRoll = 0.0f;
    float m_targetRateYaw = 0.0f;
    float m_targetAnglePitch = 0.0f;
    float m_targetAngleRoll = 0.0f;
    float m_targetAngleYaw = 0.0f;
    float m_targetThrottle = 1000.0f;

    CriticallyDamped1D m_filtCbtrPitch;
    CriticallyDamped1D m_filtCbtrRoll;
    CriticallyDamped1D m_filtCbtrYaw;
    CriticallyDamped1D m_filtCbtrRateYaw;
    CriticallyDamped1D m_filtCbtrThrottle;
};
