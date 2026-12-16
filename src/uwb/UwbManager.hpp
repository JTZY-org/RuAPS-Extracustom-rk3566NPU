#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include "UwbMini5Parser.hpp"
#include "UwbTypes.hpp"

namespace uwb
{

class UwbManager
{
public:
    UwbManager();
    ~UwbManager();

    bool initialize(const std::string &configPath = "/etc/rknn/uwb_anchors.json", bool startThread = true);
    void shutdown();

    void setConfig(const UwbConfig &cfg);
    static bool loadConfigFile(const std::string &path, UwbConfig &outCfg);

    // Non-blocking altitude feed from host telemetry (meters, e.g. rangefinder/baro AGL)
    void updateAltitudeM(double z_m);

    // Core frame ingestion & timeout check (exposed for deterministic offline unit tests)
    void ingestFrame(const UwbRangeFrame &frame, uint64_t nowUs);
    void checkTimeout(uint64_t nowUs);

    UwbPosEstimate getLatestEstimate() const;

    static uint64_t steadyNowUs();

private:
    struct AnchorSlotState
    {
        bool hasRange = false;
        double rawRangeM = 0.0;
        uint64_t lastSeenUs = 0;
    };

    void workerLoop();
    static int openSerialPort(const char *device, int baudrate);
    void recomputeLocked(uint64_t nowUs);

    UwbConfig m_cfg{};
    std::array<AnchorSlotState, kMaxUwbAnchors> m_slots{};
    UwbPosEstimate m_latest{};
    mutable std::mutex m_mutex;

    std::atomic<bool> m_running{false};
    std::atomic<bool> m_hasExternalZ{false};
    std::atomic<double> m_externalZ{0.0};
    std::thread m_worker;
    uint64_t m_lastDebugLogUs = 0;
};

} // namespace uwb
