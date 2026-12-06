#pragma once

#include <Python.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "Public/PLGUserDefine.hpp"

// Set to 1 to enable Python dynamic hot-reload during development; set to 0 to disable in flight/production
#ifndef ENABLE_PYTHON_HOT_RELOAD
#define ENABLE_PYTHON_HOT_RELOAD 1
#endif

class PythonEngine
{
public:
    PythonEngine();
    ~PythonEngine();

    bool initialize(const V4L2Tools::V4l2Info &vinfo);
    void cleanup();

    // Non-blocking host-thread bridge: latches live APMData pointers, queues uplink packets,
    // and paces outgoing 0xFD packets (1 per host frame) without touching the Python GIL.
    void onHostFrame(const UserAppData &data,
                     const std::vector<std::vector<uint8_t>> &broadcastPackets,
                     const std::function<void(std::vector<uint8_t>)> &pushCallback);

    // Legacy synchronous entry kept for compatibility if ever needed
    bool execute(const UserAppData &data, const std::vector<std::vector<uint8_t>> &broadcastPackets);

    // Enqueue outgoing broadcast packet safely from the independent Python control thread
    static void enqueueTxBroadcast(std::vector<uint8_t> packet);

    // CPython wrapper helper functions (must be public for static linkage inside APMMethods array)
    static PyObject* apm_ARM(PyObject* self, PyObject* args);
    static PyObject* apm_DISARM(PyObject* self, PyObject* args);
    static PyObject* apm_Position(PyObject* self, PyObject* args);
    static PyObject* apm_GPSPosition(PyObject* self, PyObject* args);
    static PyObject* apm_Speed(PyObject* self, PyObject* args);
    static PyObject* apm_Servo(PyObject* self, PyObject* args);
    static PyObject* apm_CBTRSet(PyObject* self, PyObject* args, PyObject* kwargs);
    static PyObject* apm_PIDSet(PyObject* self, PyObject* args, PyObject* kwargs);
    static PyObject* apm_SetBlackbox(PyObject* self, PyObject* args);
    static PyObject* apm_PushBroadcast(PyObject* self, PyObject* args);

private:
    void controlThreadLoop();
    bool runSingleTick(const ControllerData &apmData,
                       int width, int height, unsigned int pixfmt,
                       const std::vector<uint8_t> &bgrFrame,
                       const std::vector<std::vector<uint8_t>> &rxPackets);

#if ENABLE_PYTHON_HOT_RELOAD
    bool checkAndReloadPython(const ControllerData &apmData);
    bool reloadModule();
    uint64_t getDirectoryFingerprint() const;
#endif

    static PyObject* packFloatArray(float* const* arr, int size);
    static PyObject* packIntArray(int* const* arr, int size);
    static PyObject* packDoubleArray(double* const* arr, int size);

    PyObject* buildTelemetryDict(const ControllerData &apmData, const std::vector<std::vector<uint8_t>> &broadcastPackets);

private:
    PyObject* m_pythonModule;
    PyObject* g_pythonInitFunc;
    PyObject* g_pythonExchangeFunc;
    PyThreadState* m_mainThreadState;
    mutable std::mutex m_mutex;
    bool m_initialized;
    bool m_affinitySet;

    std::atomic<bool> m_threadsRunning{false};
    std::thread m_controlThread;

    std::mutex m_ioMutex;
    bool m_hasHostContext{false};
    ControllerData m_latchedApmData{};
    int m_latchedWidth{1920};
    int m_latchedHeight{1080};
    unsigned int m_latchedPixFmt{0};
    std::vector<uint8_t> m_latchedBgrFrame;
    std::deque<std::vector<uint8_t>> m_rxBroadcastQueue;

#if ENABLE_PYTHON_HOT_RELOAD
    V4L2Tools::V4l2Info m_vinfo;
    std::string m_scriptPath;
    uint64_t m_lastFingerprint;
    uint64_t m_pendingFingerprint;
    std::chrono::steady_clock::time_point m_lastCheckTime;
    std::chrono::steady_clock::time_point m_pendingChangeTime;
    static constexpr int HOT_RELOAD_SETTLE_SECONDS = 5;
#endif
};
