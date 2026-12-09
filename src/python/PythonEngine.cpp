#include "PythonEngine.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <pthread.h>
#include <sched.h>
#include <sstream>
#include <sys/stat.h>
#include <vector>
#include "src/control/RealtimeControlSmoother.hpp"
#include "src/npu/ProtocolSerializer.hpp"
#include "src/npu/TrackFeedbackRelay.hpp"

namespace
{
    // Global function pointer references called by CPython bindings
    void (*g_apmControllerARM)(void) = nullptr;
    void (*g_apmControllerDISARM)(void) = nullptr;
    void (*g_apmControllerPosition)(int, int, int, float, bool) = nullptr;
    void (*g_apmControllerGPSPosition)(int, int, float, int) = nullptr;
    void (*g_apmControllerSpeed)(int, int, int, float) = nullptr;
    void (*g_apmControllerServo)(int, int) = nullptr;
    void (*g_apmControllerCBTRSet)(float, float, float, float, float, float, float) = nullptr;
    void (*g_apmControllerPIDSet)(float, float, float, float, float, float,
                                  float, float, float, float, float, float,
                                  float, float, float) = nullptr;

    // Validated host pointers for _UserBlackBox_Data[0..7] (Betaflight Blackbox userApp[0..7])
    std::mutex g_bbxPtrsMu;
    int *g_userBlackBoxPtrs[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};

    // 1000 Hz C++ critically-damped smoother feeding the 4~8 kHz host attitude/speed loop
    RealtimeControlSmoother g_rtSmoother;

    // Thread-safe outgoing broadcast queue drained on the host UserAppExChange thread
    // (1 0xFD packet popped per host frame so single-slot host buffers never overwrite!)
    std::mutex g_txBroadcastMu;
    std::deque<std::vector<uint8_t>> g_txBroadcastQueue;
    constexpr size_t MAX_TX_QUEUE_DEPTH = 16;
    constexpr size_t MAX_RX_QUEUE_DEPTH = 64;
    constexpr long PYTHON_LOOP_PERIOD_NS = 5000000L; // 5.0 ms = 200 Hz

    template <typename T>
    inline bool isValidPointer(T *ptr)
    {
        if (ptr == nullptr)
            return false;
        uintptr_t val = reinterpret_cast<uintptr_t>(ptr);

        if (val == static_cast<uintptr_t>(-1) || val == 0xffffffff)
            return false;
        if (val == 0xbebebebebebebebeULL || val == 0xbebebebeULL)
            return false;
        if (val == 0xccccccccccccccccULL || val == 0xccccccccULL)
            return false;
        if (val == 0xcdcdcdcdcdcdcdcdULL || val == 0xcdcdcdcdULL)
            return false;
        if (val == 0xddddddddddddddddULL || val == 0xddddddddULL)
            return false;
        if (val == 0xdeadbeefdeadbeefULL || val == 0xdeadbeefULL)
            return false;
        if (val < 0x1000 || val >= 0x0001000000000000ULL)
            return false;

        return true;
    }

    constexpr size_t MAX_FRAME_BYTES = 32 * 1024 * 1024;

    // CRASH-01 fix: NEVER call PyErr_Print() / PyErr_PrintEx(1) because SystemExit calls C exit() and kills RuAPM_Cli!
    void safePrintPythonError(const char *context)
    {
        if (!PyErr_Occurred())
        {
            return;
        }
        if (PyErr_ExceptionMatches(PyExc_SystemExit) || PyErr_ExceptionMatches(PyExc_KeyboardInterrupt))
        {
            static auto s_lastSysExitLog = std::chrono::steady_clock::time_point::min();
            auto now = std::chrono::steady_clock::now();
            if (s_lastSysExitLog == std::chrono::steady_clock::time_point::min() ||
                std::chrono::duration_cast<std::chrono::seconds>(now - s_lastSysExitLog).count() >= 5)
            {
                s_lastSysExitLog = now;
                std::cerr << "[PythonEngine] Blocked SystemExit/KeyboardInterrupt in "
                          << (context ? context : "unknown") << " (host process protected)" << std::endl;
            }
            PyErr_Clear();
            return;
        }
        PyErr_PrintEx(0);
        PyErr_Clear();
    }
}

void PythonEngine::enqueueTxBroadcast(std::vector<uint8_t> packet)
{
    if (packet.empty())
    {
        return;
    }
    std::lock_guard<std::mutex> lock(g_txBroadcastMu);
    // Deduplicate same 0xFD subtype in-place so 200 Hz loop never builds stale telemetry lag
    if (packet.size() >= 2 && packet[0] == 0xFD)
    {
        const uint8_t sub = packet[1];
        for (auto it = g_txBroadcastQueue.begin(); it != g_txBroadcastQueue.end(); ++it)
        {
            if (it->size() >= 2 && (*it)[0] == 0xFD && (*it)[1] == sub)
            {
                if (sub == 0x06 || sub == 0x07)
                {
                    // Urgent target lock (0xFD 0x06) & nav skill status (0xFD 0x07) jump to front of queue
                    g_txBroadcastQueue.erase(it);
                    g_txBroadcastQueue.push_front(std::move(packet));
                }
                else
                {
                    *it = std::move(packet);
                }
                return;
            }
        }
        if (sub == 0x06 || sub == 0x07)
        {
            if (g_txBroadcastQueue.size() >= MAX_TX_QUEUE_DEPTH)
            {
                g_txBroadcastQueue.pop_back();
            }
            g_txBroadcastQueue.push_front(std::move(packet));
            return;
        }
    }

    if (g_txBroadcastQueue.size() >= MAX_TX_QUEUE_DEPTH)
    {
        g_txBroadcastQueue.pop_front();
    }
    g_txBroadcastQueue.push_back(std::move(packet));
}

// CPython wrappers implementation
PyObject *PythonEngine::apm_ARM(PyObject *self, PyObject *args)
{
    g_rtSmoother.cancelStreaming();
    if (g_apmControllerARM)
    {
        try
        {
            g_apmControllerARM();
            Py_RETURN_NONE;
        }
        catch (const std::exception &e)
        {
            PyErr_SetString(PyExc_RuntimeError, e.what());
            return nullptr;
        }
        catch (...)
        {
            PyErr_SetString(PyExc_RuntimeError, "C++ exception in APMControllerARM");
            return nullptr;
        }
    }
    PyErr_SetString(PyExc_RuntimeError, "APMControllerARM pointer is null");
    return nullptr;
}

PyObject *PythonEngine::apm_DISARM(PyObject *self, PyObject *args)
{
    g_rtSmoother.cancelStreaming();
    if (g_apmControllerDISARM)
    {
        try
        {
            g_apmControllerDISARM();
            if (g_apmControllerSpeed)
            {
                g_apmControllerSpeed(0, 0, 0, 0.0f);
            }
            Py_RETURN_NONE;
        }
        catch (const std::exception &e)
        {
            PyErr_SetString(PyExc_RuntimeError, e.what());
            return nullptr;
        }
        catch (...)
        {
            PyErr_SetString(PyExc_RuntimeError, "C++ exception in APMControllerDISARM");
            return nullptr;
        }
    }
    PyErr_SetString(PyExc_RuntimeError, "APMControllerDISARM pointer is null");
    return nullptr;
}

PyObject *PythonEngine::apm_Position(PyObject *self, PyObject *args)
{
    int x, y, z;
    float yaw;
    PyObject *resetHomeObj;
    if (!PyArg_ParseTuple(args, "iiifO", &x, &y, &z, &yaw, &resetHomeObj))
    {
        return nullptr;
    }
    if (!std::isfinite(yaw))
    {
        PyErr_SetString(PyExc_ValueError, "set_position yaw must be finite");
        return nullptr;
    }
    bool resetHome = PyObject_IsTrue(resetHomeObj);
    g_rtSmoother.cancelStreaming();
    if (g_apmControllerPosition)
    {
        try
        {
            g_apmControllerPosition(x, y, z, yaw, resetHome);
            Py_RETURN_NONE;
        }
        catch (const std::exception &e)
        {
            PyErr_SetString(PyExc_RuntimeError, e.what());
            return nullptr;
        }
        catch (...)
        {
            PyErr_SetString(PyExc_RuntimeError, "C++ exception in APMControllerPosition");
            return nullptr;
        }
    }
    PyErr_SetString(PyExc_RuntimeError, "APMControllerPosition pointer is null");
    return nullptr;
}

PyObject *PythonEngine::apm_GPSPosition(PyObject *self, PyObject *args)
{
    int lat, lng, alt;
    float yaw;
    if (!PyArg_ParseTuple(args, "iifi", &lat, &lng, &yaw, &alt))
    {
        return nullptr;
    }
    if (!std::isfinite(yaw))
    {
        PyErr_SetString(PyExc_ValueError, "set_gps_position yaw must be finite");
        return nullptr;
    }
    g_rtSmoother.cancelStreaming();
    if (g_apmControllerGPSPosition)
    {
        try
        {
            g_apmControllerGPSPosition(lat, lng, yaw, alt);
            Py_RETURN_NONE;
        }
        catch (const std::exception &e)
        {
            PyErr_SetString(PyExc_RuntimeError, e.what());
            return nullptr;
        }
        catch (...)
        {
            PyErr_SetString(PyExc_RuntimeError, "C++ exception in APMControllerGPSPosition");
            return nullptr;
        }
    }
    PyErr_SetString(PyExc_RuntimeError, "APMControllerGPSPosition pointer is null");
    return nullptr;
}

PyObject *PythonEngine::apm_Speed(PyObject *self, PyObject *args)
{
    float x, y, z, yaw;
    if (!PyArg_ParseTuple(args, "ffff", &x, &y, &z, &yaw))
    {
        return nullptr;
    }
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || !std::isfinite(yaw))
    {
        PyErr_SetString(PyExc_ValueError, "set_speed arguments must be finite");
        return nullptr;
    }
    if (!g_apmControllerSpeed)
    {
        PyErr_SetString(PyExc_RuntimeError, "APMControllerSpeed pointer is null");
        return nullptr;
    }
    g_rtSmoother.setSpeedTarget(x, y, z, yaw);
    Py_RETURN_NONE;
}

PyObject *PythonEngine::apm_Servo(PyObject *self, PyObject *args)
{
    int pin, pwm;
    if (!PyArg_ParseTuple(args, "ii", &pin, &pwm))
    {
        return nullptr;
    }
    if (pwm < 500 || pwm > 2500)
    {
        PyErr_SetString(PyExc_ValueError, "set_servo pwm out of safe range [500, 2500]");
        return nullptr;
    }
    if (g_apmControllerServo)
    {
        try
        {
            g_apmControllerServo(pin, pwm);
            Py_RETURN_NONE;
        }
        catch (const std::exception &e)
        {
            PyErr_SetString(PyExc_RuntimeError, e.what());
            return nullptr;
        }
        catch (...)
        {
            PyErr_SetString(PyExc_RuntimeError, "C++ exception in APMControllerServo");
            return nullptr;
        }
    }
    PyErr_SetString(PyExc_RuntimeError, "APMControllerServo pointer is null");
    return nullptr;
}

PyObject *PythonEngine::apm_CBTRSet(PyObject *self, PyObject *args, PyObject *kwargs)
{
    float angleRatePitch, angleRateRoll, angleRateYaw;
    float anglePitch, angleRoll, angleYaw;
    float throttle;
    static char *kwlist[] = {
        const_cast<char *>("angle_rate_pitch"),
        const_cast<char *>("angle_rate_roll"),
        const_cast<char *>("angle_rate_yaw"),
        const_cast<char *>("angle_pitch"),
        const_cast<char *>("angle_roll"),
        const_cast<char *>("angle_yaw"),
        const_cast<char *>("throttle"),
        nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "fffffff", kwlist,
                                     &angleRatePitch, &angleRateRoll, &angleRateYaw,
                                     &anglePitch, &angleRoll, &angleYaw,
                                     &throttle))
    {
        return nullptr;
    }
    if (!std::isfinite(angleRatePitch) || !std::isfinite(angleRateRoll) || !std::isfinite(angleRateYaw) ||
        !std::isfinite(anglePitch) || !std::isfinite(angleRoll) || !std::isfinite(angleYaw) ||
        !std::isfinite(throttle))
    {
        PyErr_SetString(PyExc_ValueError, "set_cbtr arguments must be finite");
        return nullptr;
    }
    if (!g_apmControllerCBTRSet)
    {
        PyErr_SetString(PyExc_RuntimeError, "APMControllerCBTRSet pointer is null");
        return nullptr;
    }
    g_rtSmoother.setCbtrTarget(angleRatePitch, angleRateRoll, angleRateYaw,
                               anglePitch, angleRoll, angleYaw,
                               throttle);
    Py_RETURN_NONE;
}

PyObject *PythonEngine::apm_PIDSet(PyObject *self, PyObject *args, PyObject *kwargs)
{
    float angleLimGainPitch, angleLimGainRoll, angleLimGainYaw;
    float angleGainPitch, angleGainRoll, angleGainYaw;
    float pSetPitch, pSetRoll, pSetYaw;
    float iSetPitch, iSetRoll, iSetYaw;
    float dSetPitch, dSetRoll, dSetYaw;
    static char *kwlist[] = {
        const_cast<char *>("angle_lim_gain_pitch"),
        const_cast<char *>("angle_lim_gain_roll"),
        const_cast<char *>("angle_lim_gain_yaw"),
        const_cast<char *>("angle_gain_pitch"),
        const_cast<char *>("angle_gain_roll"),
        const_cast<char *>("angle_gain_yaw"),
        const_cast<char *>("p_set_pitch"),
        const_cast<char *>("p_set_roll"),
        const_cast<char *>("p_set_yaw"),
        const_cast<char *>("i_set_pitch"),
        const_cast<char *>("i_set_roll"),
        const_cast<char *>("i_set_yaw"),
        const_cast<char *>("d_set_pitch"),
        const_cast<char *>("d_set_roll"),
        const_cast<char *>("d_set_yaw"),
        nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "fffffffffffffff", kwlist,
                                     &angleLimGainPitch, &angleLimGainRoll, &angleLimGainYaw,
                                     &angleGainPitch, &angleGainRoll, &angleGainYaw,
                                     &pSetPitch, &pSetRoll, &pSetYaw,
                                     &iSetPitch, &iSetRoll, &iSetYaw,
                                     &dSetPitch, &dSetRoll, &dSetYaw))
    {
        return nullptr;
    }
    if (!std::isfinite(angleLimGainPitch) || !std::isfinite(angleLimGainRoll) || !std::isfinite(angleLimGainYaw) ||
        !std::isfinite(angleGainPitch) || !std::isfinite(angleGainRoll) || !std::isfinite(angleGainYaw) ||
        !std::isfinite(pSetPitch) || !std::isfinite(pSetRoll) || !std::isfinite(pSetYaw) ||
        !std::isfinite(iSetPitch) || !std::isfinite(iSetRoll) || !std::isfinite(iSetYaw) ||
        !std::isfinite(dSetPitch) || !std::isfinite(dSetRoll) || !std::isfinite(dSetYaw))
    {
        PyErr_SetString(PyExc_ValueError, "set_pid arguments must be finite");
        return nullptr;
    }
    if (g_apmControllerPIDSet)
    {
        try
        {
            g_apmControllerPIDSet(angleLimGainPitch, angleLimGainRoll, angleLimGainYaw,
                                  angleGainPitch, angleGainRoll, angleGainYaw,
                                  pSetPitch, pSetRoll, pSetYaw,
                                  iSetPitch, iSetRoll, iSetYaw,
                                  dSetPitch, dSetRoll, dSetYaw);
            Py_RETURN_NONE;
        }
        catch (const std::exception &e)
        {
            PyErr_SetString(PyExc_RuntimeError, e.what());
            return nullptr;
        }
        catch (...)
        {
            PyErr_SetString(PyExc_RuntimeError, "C++ exception in APMControllerPIDSet");
            return nullptr;
        }
    }
    PyErr_SetString(PyExc_RuntimeError, "APMControllerPIDSet pointer is null");
    return nullptr;
}

PyObject *PythonEngine::apm_SetBlackbox(PyObject *self, PyObject *args)
{
    Py_ssize_t nargs = PyTuple_Size(args);
    PyObject *seqObj = nullptr;
    int vals[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int count = 0;

    auto extractClampedInt = [](PyObject *item, int &out) -> bool
    {
        if (PyLong_Check(item))
        {
            long long v = PyLong_AsLongLong(item);
            if (PyErr_Occurred())
            {
                PyErr_Clear();
                return false;
            }
            if (v > 2147483647LL) v = 2147483647LL;
            if (v < -2147483648LL) v = -2147483648LL;
            out = static_cast<int>(v);
            return true;
        }
        if (PyFloat_Check(item))
        {
            double d = PyFloat_AsDouble(item);
            if (!std::isfinite(d))
            {
                out = 0;
                return true;
            }
            long long v = std::llround(d);
            if (v > 2147483647LL) v = 2147483647LL;
            if (v < -2147483648LL) v = -2147483648LL;
            out = static_cast<int>(v);
            return true;
        }
        return false;
    };

    if (nargs == 1 && (PyList_Check(PyTuple_GetItem(args, 0)) || PyTuple_Check(PyTuple_GetItem(args, 0))))
    {
        seqObj = PySequence_Fast(PyTuple_GetItem(args, 0), "set_blackbox sequence");
        if (!seqObj)
        {
            return nullptr;
        }
        Py_ssize_t slen = PySequence_Fast_GET_SIZE(seqObj);
        count = static_cast<int>(std::min<Py_ssize_t>(slen, 8));
        PyObject **items = PySequence_Fast_ITEMS(seqObj);
        for (int i = 0; i < count; ++i)
        {
            if (!extractClampedInt(items[i], vals[i]))
            {
                Py_DECREF(seqObj);
                PyErr_SetString(PyExc_TypeError, "set_blackbox elements must be int or float");
                return nullptr;
            }
        }
        Py_DECREF(seqObj);
    }
    else if (nargs >= 1 && nargs <= 8)
    {
        count = static_cast<int>(nargs);
        for (int i = 0; i < count; ++i)
        {
            if (!extractClampedInt(PyTuple_GetItem(args, i), vals[i]))
            {
                PyErr_SetString(PyExc_TypeError, "set_blackbox arguments must be int or float");
                return nullptr;
            }
        }
    }
    else
    {
        PyErr_SetString(PyExc_TypeError, "set_blackbox expects 1..8 numbers or a sequence of up to 8 numbers");
        return nullptr;
    }

    const bool rtActive = g_rtSmoother.isActive();
    std::lock_guard<std::mutex> bbxLock(g_bbxPtrsMu);
    const int limit = std::min(count, 6);
    for (int i = 0; i < limit; ++i)
    {
        if (g_userBlackBoxPtrs[i] != nullptr)
        {
            *g_userBlackBoxPtrs[i] = vals[i];
        }
    }
    if (!rtActive)
    {
        for (int i = 6; i < 8; ++i)
        {
            if (g_userBlackBoxPtrs[i] != nullptr)
            {
                *g_userBlackBoxPtrs[i] = (i < count) ? vals[i] : 0;
            }
        }
    }
    Py_RETURN_NONE;
}

PyObject *PythonEngine::apm_PushBroadcast(PyObject *self, PyObject *args)
{
    Py_buffer view;
    if (!PyArg_ParseTuple(args, "y*", &view))
    {
        return nullptr;
    }
    std::vector<uint8_t> vec((uint8_t *)view.buf, (uint8_t *)view.buf + view.len);
    PyBuffer_Release(&view);

    // Queue safely for paced host-thread transmission (never call host pushBroadcastData cross-thread!)
    TrackFeedbackRelay::noteFromPython(vec);
    enqueueTxBroadcast(std::move(vec));
    Py_RETURN_NONE;
}

static PyMethodDef APMMethods[] = {
    {"arm", PythonEngine::apm_ARM, METH_NOARGS, "Arm the flight controller (takes off to 50cm in UserAuto)"},
    {"disarm", PythonEngine::apm_DISARM, METH_NOARGS, "Disarm the flight controller immediately"},
    {"set_position", PythonEngine::apm_Position, METH_VARARGS, "Set flight controller target position in cm (x, y, z, yawdeg_+-180, resetHome)"},
    {"set_gps_position", PythonEngine::apm_GPSPosition, METH_VARARGS, "Set flight controller target GPS position (lat_1e-7, lng_1e-7, yawdeg_+-180, alt)"},
    {"set_speed", PythonEngine::apm_Speed, METH_VARARGS, "Set flight controller body-frame target speed (x_cm_s, y_cm_s, z_cm_s, yaw_rate_deg_s) smoothed at 1000 Hz"},
    {"set_servo", PythonEngine::apm_Servo, METH_VARARGS, "Set servo output (pin, pwm_1000_2000)"},
    {"set_cbtr", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)(void)>(PythonEngine::apm_CBTRSet)), METH_VARARGS | METH_KEYWORDS, "Set CBTR attitude/rate/throttle control smoothed at 1000 Hz"},
    {"set_pid", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)(void)>(PythonEngine::apm_PIDSet)), METH_VARARGS | METH_KEYWORDS, "Set flight controller PID gains"},
    {"set_blackbox", PythonEngine::apm_SetBlackbox, METH_VARARGS, "Write up to 8 int32 values to _UserBlackBox_Data (userApp[0..7])"},
    {"push_broadcast", PythonEngine::apm_PushBroadcast, METH_VARARGS, "Queue broadcast packet for host-thread TX"},
    {NULL, NULL, 0, NULL}};

static struct PyModuleDef apmmodule = {
    PyModuleDef_HEAD_INIT,
    "apm",
    "APM Flight Controller Module",
    -1,
    APMMethods};

PyMODINIT_FUNC PyInit_apm(void)
{
    return PyModule_Create(&apmmodule);
}

PythonEngine::PythonEngine()
    : m_pythonModule(nullptr), g_pythonInitFunc(nullptr), g_pythonExchangeFunc(nullptr),
      m_mainThreadState(nullptr), m_initialized(false), m_affinitySet(false)
#if ENABLE_PYTHON_HOT_RELOAD
      , m_lastFingerprint(0), m_pendingFingerprint(0), m_lastCheckTime(std::chrono::steady_clock::now()),
      m_pendingChangeTime(std::chrono::steady_clock::time_point::min())
#endif
{
#if ENABLE_PYTHON_HOT_RELOAD
    std::memset(&m_vinfo, 0, sizeof(m_vinfo));
#endif
}

PythonEngine::~PythonEngine()
{
    cleanup();
}

bool PythonEngine::initialize(const V4L2Tools::V4l2Info &vinfo)
{
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_initialized)
            return true;

#if ENABLE_PYTHON_HOT_RELOAD
        m_vinfo = vinfo;
#endif
        m_latchedWidth = vinfo.ImgWidth > 0 ? vinfo.ImgWidth : 1920;
        m_latchedHeight = vinfo.ImgHeight > 0 ? vinfo.ImgHeight : 1080;
        m_latchedPixFmt = vinfo.PixFormat;

        std::cout << "[PythonEngine] Registering APM module & Initializing Python..." << std::endl;
        bool initializedHere = false;
        PyGILState_STATE gstate = PyGILState_UNLOCKED;
        if (!Py_IsInitialized())
        {
            PyImport_AppendInittab("apm", PyInit_apm);
            Py_Initialize();
            initializedHere = true;
        }
        else
        {
            gstate = PyGILState_Ensure();
        }

        PyRun_SimpleString("import sys; sys.path.append('/etc/rknn'); sys.path.append('.')");

        m_pythonModule = PyImport_ImportModule("user_app");
        if (m_pythonModule != nullptr)
        {
            g_pythonInitFunc = PyObject_GetAttrString(m_pythonModule, "init");
            g_pythonExchangeFunc = PyObject_GetAttrString(m_pythonModule, "exchange");

            if (g_pythonInitFunc && PyCallable_Check(g_pythonInitFunc))
            {
                std::cout << "[PythonEngine] Calling Python init()..." << std::endl;
                PyObject *pArgs = Py_BuildValue("(iii)", vinfo.ImgWidth, vinfo.ImgHeight, vinfo.PixFormat);
                if (pArgs)
                {
                    PyObject *pValue = PyObject_CallObject(g_pythonInitFunc, pArgs);
                    if (!pValue)
                    {
                        safePrintPythonError("init");
                    }
                    Py_DECREF(pArgs);
                    Py_XDECREF(pValue);
                }
                else
                {
                    safePrintPythonError("init_args");
                }
            }

#if ENABLE_PYTHON_HOT_RELOAD
            PyObject *pFileObj = PyObject_GetAttrString(m_pythonModule, "__file__");
            if (pFileObj)
            {
                const char *pathStr = PyUnicode_AsUTF8(pFileObj);
                if (pathStr)
                {
                    m_scriptPath = pathStr;
                }
                Py_DECREF(pFileObj);
            }
            if (m_scriptPath.empty())
            {
                m_scriptPath = "/etc/rknn/user_app.py";
            }
            if (m_scriptPath.size() > 4 && m_scriptPath.substr(m_scriptPath.size() - 4) == ".pyc")
            {
                m_scriptPath = m_scriptPath.substr(0, m_scriptPath.size() - 1);
            }

            m_lastFingerprint = getDirectoryFingerprint();
            m_pendingFingerprint = 0;
            m_lastCheckTime = std::chrono::steady_clock::now();
            std::cout << "[PythonEngine] Monitoring Python scripts around: " << m_scriptPath
                      << " (initial fingerprint: 0x" << std::hex << m_lastFingerprint << std::dec << ")" << std::endl;
#endif

            m_initialized = true;
            if (initializedHere)
            {
                m_mainThreadState = PyEval_SaveThread(); // Release GIL for worker thread!
            }
            else
            {
                PyGILState_Release(gstate);
            }
        }
        else
        {
            safePrintPythonError("import user_app");
            std::cerr << "[PythonEngine] Failed to import Python module 'user_app'" << std::endl;
            if (initializedHere)
            {
                m_mainThreadState = PyEval_SaveThread();
            }
            else
            {
                PyGILState_Release(gstate);
            }
            return false;
        }
    }

    // Launch 1000 Hz C++ RT output smoother + 200 Hz independent Python control thread
    g_rtSmoother.start();
    m_threadsRunning.store(true, std::memory_order_release);
    m_controlThread = std::thread(&PythonEngine::controlThreadLoop, this);
    return true;
}

void PythonEngine::cleanup()
{
    // Stop worker threads BEFORE acquiring m_mutex so runSingleTick can never deadlock!
    m_threadsRunning.store(false, std::memory_order_release);
    if (m_controlThread.joinable())
    {
        m_controlThread.join();
    }
    g_rtSmoother.stop();

    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_initialized)
        return;

    PyGILState_STATE gstate = PyGILState_Ensure();

    Py_XDECREF(g_pythonInitFunc);
    Py_XDECREF(g_pythonExchangeFunc);
    Py_XDECREF(m_pythonModule);

    g_pythonInitFunc = nullptr;
    g_pythonExchangeFunc = nullptr;
    m_pythonModule = nullptr;

    PyGILState_Release(gstate);

    std::cout << "[PythonEngine] Cleaned up Python references & RT threads." << std::endl;
    m_initialized = false;
#if ENABLE_PYTHON_HOT_RELOAD
    m_scriptPath.clear();
    m_lastFingerprint = 0;
    m_pendingFingerprint = 0;
    m_pendingChangeTime = std::chrono::steady_clock::time_point::min();
#endif
}

void PythonEngine::onHostFrame(const UserAppData &data,
                               const std::vector<std::vector<uint8_t>> &broadcastPackets,
                               const std::function<void(std::vector<uint8_t>)> &pushCallback)
{
    // 1. Validate _UserBlackBox_Data[0..7] & update 1000 Hz C++ RT smoother host pointers
    const bool *disarmPtr = isValidPointer(data.APMData._SYS_DISARMFlag) ? data.APMData._SYS_DISARMFlag : nullptr;
    int *validBbx[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    for (int i = 0; i < 8; ++i)
    {
        if (isValidPointer(data.APMData._UserBlackBox_Data[i]))
        {
            validBbx[i] = data.APMData._UserBlackBox_Data[i];
        }
    }
    {
        std::lock_guard<std::mutex> bbxLock(g_bbxPtrsMu);
        for (int i = 0; i < 8; ++i)
        {
            g_userBlackBoxPtrs[i] = validBbx[i];
        }
    }
    g_rtSmoother.updateHostPointers(data.APMData.APMControllerSpeed,
                                    data.APMData.APMControllerCBTRSet,
                                    disarmPtr,
                                    validBbx[6],
                                    validBbx[7]);

    // 2. Latch live APMData pointers & incoming broadcast packets without touching Python GIL
    {
        std::lock_guard<std::mutex> lock(m_ioMutex);
        m_latchedApmData = data.APMData;
        m_latchedWidth = data.cameraFrame.width;
        m_latchedHeight = data.cameraFrame.height;
        m_latchedPixFmt = data.cameraFrame.pixfmt;
        if (data.cameraFrame.data != nullptr && data.cameraFrame.size > 0 && data.cameraFrame.size <= MAX_FRAME_BYTES)
        {
            m_latchedBgrFrame.assign(data.cameraFrame.data, data.cameraFrame.data + data.cameraFrame.size);
        }
        else if (!m_latchedBgrFrame.empty())
        {
            m_latchedBgrFrame.clear();
        }

        for (const auto &pkt : broadcastPackets)
        {
            if (m_rxBroadcastQueue.size() >= MAX_RX_QUEUE_DEPTH)
            {
                m_rxBroadcastQueue.pop_front();
            }
            m_rxBroadcastQueue.push_back(pkt);
        }
        m_hasHostContext = true;
    }

    // 3. Pop and transmit at most ONE queued 0xFD packet per host frame (prevents single-slot overwrite!)
    if (pushCallback)
    {
        std::vector<uint8_t> nextTx;
        {
            std::lock_guard<std::mutex> lock(g_txBroadcastMu);
            if (!g_txBroadcastQueue.empty())
            {
                nextTx = std::move(g_txBroadcastQueue.front());
                g_txBroadcastQueue.pop_front();
            }
        }
        if (!nextTx.empty())
        {
            pushCallback(std::move(nextTx));
        }
    }
}

void PythonEngine::controlThreadLoop()
{
    pthread_t self = pthread_self();
    pthread_setname_np(self, "uapp_py200hz");

    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(2, &cpuset);
    if (pthread_setaffinity_np(self, sizeof(cpu_set_t), &cpuset) == 0)
    {
        std::cout << "[PythonEngine] Bound 200 Hz independent Python control thread to CPU 2" << std::endl;
    }

    sched_param sch{};
    sch.sched_priority = 60; // Below 1000 Hz C++ smoother (prio 80) and CPU3 inner flight loop (95-99)
    if (pthread_setschedparam(self, SCHED_FIFO, &sch) == 0)
    {
        std::cout << "[PythonEngine] 200 Hz Python control thread running with SCHED_FIFO prio 60" << std::endl;
    }
    m_affinitySet = true;

    timespec nextWake{};
    clock_gettime(CLOCK_MONOTONIC, &nextWake);

    while (m_threadsRunning.load(std::memory_order_acquire))
    {
        nextWake.tv_nsec += PYTHON_LOOP_PERIOD_NS;
        while (nextWake.tv_nsec >= 1000000000L)
        {
            nextWake.tv_nsec -= 1000000000L;
            nextWake.tv_sec += 1;
        }
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &nextWake, nullptr);

        if (!m_threadsRunning.load(std::memory_order_relaxed))
        {
            break;
        }

        ControllerData apmSnap{};
        int width = 1920;
        int height = 1080;
        unsigned int pixfmt = 0;
        std::vector<uint8_t> bgrSnap;
        std::vector<std::vector<uint8_t>> rxPackets;
        bool ready = false;

        {
            std::lock_guard<std::mutex> lock(m_ioMutex);
            ready = m_hasHostContext;
            if (ready)
            {
                apmSnap = m_latchedApmData;
                width = m_latchedWidth;
                height = m_latchedHeight;
                pixfmt = m_latchedPixFmt;
                if (!m_latchedBgrFrame.empty())
                {
                    bgrSnap = m_latchedBgrFrame;
                }
                if (!m_rxBroadcastQueue.empty())
                {
                    rxPackets.assign(std::make_move_iterator(m_rxBroadcastQueue.begin()),
                                     std::make_move_iterator(m_rxBroadcastQueue.end()));
                    m_rxBroadcastQueue.clear();
                }
            }
        }

        if (!ready)
        {
            continue;
        }

        runSingleTick(apmSnap, width, height, pixfmt, bgrSnap, rxPackets);
    }
}

PyObject *PythonEngine::packFloatArray(float *const *arr, int size)
{
    PyObject *pList = PyList_New(size);
    if (!pList)
    {
        PyErr_Clear();
        return nullptr;
    }
    for (int i = 0; i < size; ++i)
    {
        if (isValidPointer(arr[i]))
        {
            PyObject *val = PyFloat_FromDouble(*arr[i]);
            if (val)
            {
                PyList_SetItem(pList, i, val);
                continue;
            }
            PyErr_Clear();
        }
        Py_INCREF(Py_None);
        PyList_SetItem(pList, i, Py_None);
    }
    return pList;
}

PyObject *PythonEngine::packIntArray(int *const *arr, int size)
{
    PyObject *pList = PyList_New(size);
    if (!pList)
    {
        PyErr_Clear();
        return nullptr;
    }
    for (int i = 0; i < size; ++i)
    {
        if (isValidPointer(arr[i]))
        {
            PyObject *val = PyLong_FromLong(*arr[i]);
            if (val)
            {
                PyList_SetItem(pList, i, val);
                continue;
            }
            PyErr_Clear();
        }
        Py_INCREF(Py_None);
        PyList_SetItem(pList, i, Py_None);
    }
    return pList;
}

PyObject *PythonEngine::packDoubleArray(double *const *arr, int size)
{
    PyObject *pList = PyList_New(size);
    if (!pList)
    {
        PyErr_Clear();
        return nullptr;
    }
    for (int i = 0; i < size; ++i)
    {
        if (isValidPointer(arr[i]))
        {
            PyObject *val = PyFloat_FromDouble(*arr[i]);
            if (val)
            {
                PyList_SetItem(pList, i, val);
                continue;
            }
            PyErr_Clear();
        }
        Py_INCREF(Py_None);
        PyList_SetItem(pList, i, Py_None);
    }
    return pList;
}

PyObject *PythonEngine::buildTelemetryDict(const ControllerData &apmData, const std::vector<std::vector<uint8_t>> &broadcastPackets)
{
    PyObject *pTelemetry = PyDict_New();
    if (!pTelemetry)
    {
        PyErr_Clear();
        return nullptr;
    }

    auto add_float = [&](const char *key, float *ptr)
    {
        if (isValidPointer(ptr))
        {
            PyObject *val = PyFloat_FromDouble(*ptr);
            if (val)
            {
                PyDict_SetItemString(pTelemetry, key, val);
                Py_DECREF(val);
            }
            else
            {
                PyErr_Clear();
            }
        }
    };
    auto add_double = [&](const char *key, double *ptr)
    {
        if (isValidPointer(ptr))
        {
            PyObject *val = PyFloat_FromDouble(*ptr);
            if (val)
            {
                PyDict_SetItemString(pTelemetry, key, val);
                Py_DECREF(val);
            }
            else
            {
                PyErr_Clear();
            }
        }
    };
    auto add_int = [&](const char *key, int *ptr)
    {
        if (isValidPointer(ptr))
        {
            PyObject *val = PyLong_FromLong(*ptr);
            if (val)
            {
                PyDict_SetItemString(pTelemetry, key, val);
                Py_DECREF(val);
            }
            else
            {
                PyErr_Clear();
            }
        }
    };
    auto add_uint16 = [&](const char *key, uint16_t *ptr)
    {
        if (isValidPointer(ptr))
        {
            PyObject *val = PyLong_FromLong(*ptr);
            if (val)
            {
                PyDict_SetItemString(pTelemetry, key, val);
                Py_DECREF(val);
            }
            else
            {
                PyErr_Clear();
            }
        }
    };
    auto add_bool = [&](const char *key, bool *ptr)
    {
        if (isValidPointer(ptr))
        {
            PyObject *val = PyBool_FromLong(*ptr ? 1 : 0);
            if (val)
            {
                PyDict_SetItemString(pTelemetry, key, val);
                Py_DECREF(val);
            }
            else
            {
                PyErr_Clear();
            }
        }
    };
    auto add_array = [&](const char *key, PyObject *listObj)
    {
        if (listObj)
        {
            PyDict_SetItemString(pTelemetry, key, listObj);
            Py_DECREF(listObj);
        }
    };

    // Populate live real-time host telemetry values
    add_int("accel_clipped_times", apmData._Accel_ClippedTimes);
    add_float("accel_gforce", apmData._Accel_GForce);
    add_float("baro_temp", apmData._Baro_Temp);
    add_float("baro_pressure_hpa", apmData._Baro_PressureHPA);
    add_float("baro_agl_altitude_cm", apmData._Baro_AGLAltitudeCM);
    add_double("rangefinder_agl_alt_cm", apmData._RangeFinder_AGLAltCM);
    add_bool("sys_disarm_flag", apmData._SYS_DISARMFlag);
    add_uint16("sys_pre_arm_flag", apmData._SYS_PreARMFlag);
    add_uint16("sys_failsafe_flag", apmData._SYS_FailSafeFlag);
    add_int("sys_apm_status", apmData._SYS_APMStatus);
    add_float("att_euler_angle_yaw_v", apmData._ATT_EulerAngleYawV);
    add_float("nav_relative_head", apmData._NAV_Relative_Head);
    add_float("nav_global_head", apmData._NAV_Global_Head);
    add_int("nav_global_sat_count", apmData._NAV_Global_SATCount);
    add_int("nav_gps_hdop", apmData._NAV_GPS_HDOP);
    add_int("sen_flow_quality", apmData._SEN_FLOW_Quality);
    add_float("gyro_cycle_time", apmData._GYRO_CYCLE_TIME);
    add_float("battery_voltage", apmData._Battery_Voltage);
    add_float("battery_voltage_single", apmData._Battery_Voltage_Single);
    add_double("cpu_temp", apmData._CPU_Core_Temp);

    add_array("accel_acceleration", packFloatArray(apmData._Accel_Accelration, 3));
    add_array("accel_vibe", packFloatArray(apmData._Accel_VIBE, 3));
    add_array("accel_raw_g", packIntArray(apmData._Accel_RawG, 3));
    add_array("att_quaternion", packFloatArray(apmData._ATT_Quaterion, 4));
    add_array("att_euler_angle", packFloatArray(apmData._ATT_EulerAngle, 3));
    add_array("gyro_angle_rate", packFloatArray(apmData._Gyro_AngleRate, 3));
    add_array("mag_raw_l", packIntArray(apmData._Mag_RawL, 3));
    add_array("sys_time_info", packIntArray(apmData._SYS_TimeInfo, 10));
    add_array("nav_speed", packDoubleArray(apmData._NAV_Speed, 3));
    add_array("nav_global_speed", packDoubleArray(apmData._NAV_Global_Speed, 2));
    add_array("nav_global_pos", packIntArray(apmData._NAV_Global_Pos, 3));
    add_array("nav_global_home", packIntArray(apmData._NAV_Global_HOME, 2));
    add_array("nav_relative_pos", packDoubleArray(apmData._NAV_Relative_Pos, 3));
    add_array("rc_channel_raw", packIntArray(apmData._RC_Channel_Raw, 16));
    add_array("ef_channel_raw", packIntArray(apmData._EF_Channel_Raw, 16));
    add_array("user_blackbox", packIntArray(apmData._UserBlackBox_Data, 8));

    PyObject *pList = PyList_New(broadcastPackets.size());
    if (pList)
    {
        for (size_t i = 0; i < broadcastPackets.size(); ++i)
        {
            PyObject *pBytes = broadcastPackets[i].empty()
                ? PyBytes_FromStringAndSize("", 0)
                : PyBytes_FromStringAndSize((const char *)broadcastPackets[i].data(),
                                            static_cast<Py_ssize_t>(broadcastPackets[i].size()));
            if (!pBytes)
            {
                PyErr_Clear();
                Py_INCREF(Py_None);
                pBytes = Py_None;
            }
            PyList_SetItem(pList, i, pBytes);
        }
        PyDict_SetItemString(pTelemetry, "BroadcastRecv", pList);
        Py_DECREF(pList);
    }
    else
    {
        PyErr_Clear();
    }

    std::vector<TrackedBox> latestDets = ProtocolSerializer::getLatestDetections();
    PyObject *pDetsList = PyList_New(latestDets.size());
    if (pDetsList)
    {
        for (size_t i = 0; i < latestDets.size(); ++i)
        {
            PyObject *pDetDict = PyDict_New();
            if (!pDetDict)
            {
                PyErr_Clear();
                Py_INCREF(Py_None);
                PyList_SetItem(pDetsList, i, Py_None);
                continue;
            }

            PyObject *pTrackId = PyLong_FromLong(latestDets[i].track_id);
            PyObject *pClassId = PyLong_FromLong(latestDets[i].class_id);
            PyObject *pConf = PyFloat_FromDouble(latestDets[i].confidence);
            PyObject *pBox = PyList_New(4);
            if (pBox)
            {
                PyObject *b0 = PyLong_FromLong(latestDets[i].x1);
                PyObject *b1 = PyLong_FromLong(latestDets[i].y1);
                PyObject *b2 = PyLong_FromLong(latestDets[i].x2);
                PyObject *b3 = PyLong_FromLong(latestDets[i].y2);
                PyList_SetItem(pBox, 0, b0 ? b0 : (Py_INCREF(Py_None), Py_None));
                PyList_SetItem(pBox, 1, b1 ? b1 : (Py_INCREF(Py_None), Py_None));
                PyList_SetItem(pBox, 2, b2 ? b2 : (Py_INCREF(Py_None), Py_None));
                PyList_SetItem(pBox, 3, b3 ? b3 : (Py_INCREF(Py_None), Py_None));
                PyDict_SetItemString(pDetDict, "box", pBox);
                Py_DECREF(pBox);
            }
            if (pTrackId) { PyDict_SetItemString(pDetDict, "track_id", pTrackId); Py_DECREF(pTrackId); }
            if (pClassId) { PyDict_SetItemString(pDetDict, "class_id", pClassId); Py_DECREF(pClassId); }
            if (pConf) { PyDict_SetItemString(pDetDict, "confidence", pConf); Py_DECREF(pConf); }
            PyErr_Clear();

            PyList_SetItem(pDetsList, i, pDetDict);
        }
        PyDict_SetItemString(pTelemetry, "detections", pDetsList);
        Py_DECREF(pDetsList);
    }
    else
    {
        PyErr_Clear();
    }

    return pTelemetry;
}

#if ENABLE_PYTHON_HOT_RELOAD
uint64_t PythonEngine::getDirectoryFingerprint() const
{
    uint64_t hash = 14695981039346656037ULL;
    try
    {
        std::filesystem::path p(m_scriptPath);
        if (std::filesystem::exists(p))
        {
            std::filesystem::path dir = p.parent_path();
            if (dir.empty())
            {
                dir = ".";
            }
            std::vector<std::string> pyFiles;
            for (const auto &entry : std::filesystem::directory_iterator(dir))
            {
                if (entry.is_regular_file() && entry.path().extension() == ".py")
                {
                    pyFiles.push_back(entry.path().string());
                }
            }
            std::sort(pyFiles.begin(), pyFiles.end());

            for (const auto &filePath : pyFiles)
            {
                struct stat st;
                if (stat(filePath.c_str(), &st) == 0)
                {
                    for (char c : filePath)
                    {
                        hash ^= static_cast<uint64_t>(c);
                        hash *= 1099511628211ULL;
                    }
                    hash ^= static_cast<uint64_t>(st.st_mtime);
                    hash *= 1099511628211ULL;
                    hash ^= static_cast<uint64_t>(st.st_size);
                    hash *= 1099511628211ULL;
                    hash ^= static_cast<uint64_t>(st.st_ino);
                    hash *= 1099511628211ULL;
                }
            }
        }
    }
    catch (const std::exception &)
    {
        struct stat st;
        if (stat(m_scriptPath.c_str(), &st) == 0)
        {
            hash ^= static_cast<uint64_t>(st.st_mtime);
            hash ^= static_cast<uint64_t>(st.st_size);
            hash ^= static_cast<uint64_t>(st.st_ino);
        }
    }
    return hash;
}

bool PythonEngine::checkAndReloadPython(const ControllerData &apmData)
{
    if (!isValidPointer(apmData._SYS_DISARMFlag) || !(*apmData._SYS_DISARMFlag))
    {
        return false;
    }

    auto now = std::chrono::steady_clock::now();
    if (std::chrono::duration_cast<std::chrono::milliseconds>(now - m_lastCheckTime).count() < 500)
    {
        return false;
    }
    m_lastCheckTime = now;

    if (m_scriptPath.empty())
        return false;

    uint64_t currentFingerprint = getDirectoryFingerprint();
    if (currentFingerprint == 0)
    {
        return false;
    }

    if (currentFingerprint == m_lastFingerprint)
    {
        m_pendingFingerprint = 0;
        return false;
    }

    if (currentFingerprint != m_pendingFingerprint)
    {
        m_pendingFingerprint = currentFingerprint;
        m_pendingChangeTime = now;
        std::cout << "[PythonEngine] Detected script modification (fingerprint changed: 0x"
                  << std::hex << currentFingerprint << std::dec
                  << "). Waiting " << HOT_RELOAD_SETTLE_SECONDS
                  << "s for writes/transfers to settle..." << std::endl;
        return false;
    }

    auto elapsedSec = std::chrono::duration_cast<std::chrono::seconds>(now - m_pendingChangeTime).count();
    if (elapsedSec < HOT_RELOAD_SETTLE_SECONDS)
    {
        return false;
    }

    struct stat st;
    if (stat(m_scriptPath.c_str(), &st) != 0 || st.st_size <= 0)
    {
        std::cerr << "[PythonEngine] Warning: Script file size is 0 or inaccessible, waiting..." << std::endl;
        m_pendingChangeTime = now;
        return false;
    }

    std::cout << "[PythonEngine] Settle period (" << HOT_RELOAD_SETTLE_SECONDS
              << "s) passed. Performing safe hot-reload..." << std::endl;

    g_rtSmoother.cancelStreaming();
    bool success = reloadModule();
    if (success)
    {
        m_lastFingerprint = m_pendingFingerprint;
        m_pendingFingerprint = 0;
        std::cout << "[PythonEngine] Python scripts hot-reload completed successfully." << std::endl;
    }
    else
    {
        std::cerr << "[PythonEngine] Python scripts hot-reload failed. Existing instance preserved. Will retry in "
                  << HOT_RELOAD_SETTLE_SECONDS << "s..." << std::endl;
        m_pendingChangeTime = now;
    }

    return success;
}

bool PythonEngine::reloadModule()
{
    PyGILState_STATE gstate = PyGILState_Ensure();

    std::ifstream file(m_scriptPath);
    if (!file.is_open())
    {
        std::cerr << "[PythonEngine] Cannot open file for syntax check: " << m_scriptPath << std::endl;
        PyGILState_Release(gstate);
        return false;
    }
    std::string code((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    file.close();

    PyObject *compiledCode = Py_CompileString(code.c_str(), m_scriptPath.c_str(), Py_file_input);
    if (!compiledCode)
    {
        std::cerr << "[PythonEngine] Syntax check failed on " << m_scriptPath << "! Reload aborted:" << std::endl;
        safePrintPythonError("reload_compile");
        PyGILState_Release(gstate);
        return false;
    }
    Py_DECREF(compiledCode);

    if (m_pythonModule)
    {
        PyObject *pCleanup = PyObject_GetAttrString(m_pythonModule, "cleanup");
        if (pCleanup && PyCallable_Check(pCleanup))
        {
            PyObject *res = PyObject_CallObject(pCleanup, nullptr);
            Py_XDECREF(res);
        }
        Py_XDECREF(pCleanup);
        PyErr_Clear();
    }

    Py_XDECREF(g_pythonInitFunc);
    Py_XDECREF(g_pythonExchangeFunc);
    g_pythonInitFunc = nullptr;
    g_pythonExchangeFunc = nullptr;

    try
    {
        std::filesystem::path scriptP(m_scriptPath);
        std::string projectDir = scriptP.parent_path().string();
        if (projectDir.empty())
        {
            projectDir = ".";
        }
        std::string projectDirWithSlash = projectDir;
        if (projectDirWithSlash.back() != '/' && projectDirWithSlash.back() != '\\')
        {
            projectDirWithSlash += '/';
        }

        PyObject *modulesDict = PyImport_GetModuleDict();
        if (modulesDict && PyDict_Check(modulesDict))
        {
            std::vector<std::string> submodulesToEvict;
            PyObject *key = nullptr, *value = nullptr;
            Py_ssize_t pos = 0;
            while (PyDict_Next(modulesDict, &pos, &key, &value))
            {
                if (!key || !value || !PyUnicode_Check(key))
                    continue;
                const char *modName = PyUnicode_AsUTF8(key);
                if (!modName || std::strcmp(modName, "user_app") == 0 || std::strcmp(modName, "apm") == 0)
                    continue;

                PyObject *fileAttr = PyObject_GetAttrString(value, "__file__");
                if (fileAttr)
                {
                    if (PyUnicode_Check(fileAttr))
                    {
                        const char *modFilePath = PyUnicode_AsUTF8(fileAttr);
                        if (modFilePath && std::string(modFilePath).rfind(projectDirWithSlash, 0) == 0)
                        {
                            submodulesToEvict.push_back(modName);
                        }
                    }
                    Py_DECREF(fileAttr);
                }
                PyErr_Clear();
            }
            for (const auto &name : submodulesToEvict)
            {
                std::cout << "[PythonEngine] Evicting submodule from sys.modules: " << name << std::endl;
                if (PyDict_DelItemString(modulesDict, name.c_str()) != 0)
                {
                    PyErr_Clear();
                }
            }
        }
    }
    catch (const std::exception &e)
    {
        std::cerr << "[PythonEngine] Warning during submodule eviction: " << e.what() << std::endl;
    }

    PyErr_Clear();

    PyObject *reloaded = PyImport_ReloadModule(m_pythonModule);
    if (!reloaded)
    {
        std::cerr << "[PythonEngine] PyImport_ReloadModule failed:" << std::endl;
        safePrintPythonError("reload_module");
        if (m_pythonModule)
        {
            g_pythonInitFunc = PyObject_GetAttrString(m_pythonModule, "init");
            g_pythonExchangeFunc = PyObject_GetAttrString(m_pythonModule, "exchange");
        }
        PyGILState_Release(gstate);
        return false;
    }

    Py_XDECREF(m_pythonModule);
    m_pythonModule = reloaded;

    g_pythonInitFunc = PyObject_GetAttrString(m_pythonModule, "init");
    g_pythonExchangeFunc = PyObject_GetAttrString(m_pythonModule, "exchange");

    if (g_pythonInitFunc && PyCallable_Check(g_pythonInitFunc))
    {
        std::cout << "[PythonEngine] Calling reloaded Python init()..." << std::endl;
        PyObject *pArgs = Py_BuildValue("(iii)", m_vinfo.ImgWidth, m_vinfo.ImgHeight, m_vinfo.PixFormat);
        PyObject *pValue = PyObject_CallObject(g_pythonInitFunc, pArgs);
        Py_XDECREF(pArgs);
        Py_XDECREF(pValue);
    }

    PyGILState_Release(gstate);
    return (g_pythonExchangeFunc != nullptr && PyCallable_Check(g_pythonExchangeFunc));
}
#endif

bool PythonEngine::runSingleTick(const ControllerData &apmData,
                                 int width, int height, unsigned int pixfmt,
                                 const std::vector<uint8_t> &bgrFrame,
                                 const std::vector<std::vector<uint8_t>> &rxPackets)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_initialized)
    {
        return false;
    }

#if ENABLE_PYTHON_HOT_RELOAD
    checkAndReloadPython(apmData);
#endif

    if (!g_pythonExchangeFunc || !PyCallable_Check(g_pythonExchangeFunc))
    {
        return false;
    }

    g_apmControllerARM = apmData.APMControllerARM;
    g_apmControllerDISARM = apmData.APMControllerDISARM;
    g_apmControllerPosition = apmData.APMControllerPosition;
    g_apmControllerGPSPosition = apmData.APMControllerGPSPosition;
    g_apmControllerSpeed = apmData.APMControllerSpeed;
    g_apmControllerServo = apmData.APMControllerServo;
    g_apmControllerCBTRSet = apmData.APMControllerCBTRSet;
    g_apmControllerPIDSet = apmData.APMControllerPIDSet;

    PyGILState_STATE gstate = PyGILState_Ensure();

    PyObject *pTelemetry = buildTelemetryDict(apmData, rxPackets);
    PyObject *pFrameBytes = (!bgrFrame.empty() && bgrFrame.size() <= MAX_FRAME_BYTES)
        ? PyBytes_FromStringAndSize((const char *)bgrFrame.data(), static_cast<Py_ssize_t>(bgrFrame.size()))
        : PyBytes_FromStringAndSize("", 0);

    if (!pTelemetry || !pFrameBytes)
    {
        Py_XDECREF(pFrameBytes);
        Py_XDECREF(pTelemetry);
        PyErr_Clear();
        PyGILState_Release(gstate);
        return false;
    }

    PyObject *pArgs = Py_BuildValue("(OiiiO)", pFrameBytes, width, height, static_cast<int>(pixfmt), pTelemetry);
    PyObject *pValue = nullptr;
    if (pArgs)
    {
        pValue = PyObject_CallObject(g_pythonExchangeFunc, pArgs);
        if (!pValue)
        {
            static auto s_lastErrPrint = std::chrono::steady_clock::time_point::min();
            auto now = std::chrono::steady_clock::now();
            if (s_lastErrPrint == std::chrono::steady_clock::time_point::min() ||
                std::chrono::duration_cast<std::chrono::seconds>(now - s_lastErrPrint).count() >= 5)
            {
                s_lastErrPrint = now;
                safePrintPythonError("execute");
            }
            else
            {
                PyErr_Clear();
            }
        }
    }
    else
    {
        PyErr_Clear();
    }

    Py_XDECREF(pFrameBytes);
    Py_XDECREF(pTelemetry);
    Py_XDECREF(pArgs);
    Py_XDECREF(pValue);

    PyGILState_Release(gstate);
    return (pValue != nullptr);
}

bool PythonEngine::execute(const UserAppData &data, const std::vector<std::vector<uint8_t>> &broadcastPackets)
{
    onHostFrame(data, broadcastPackets, data.pushBroadcastData);
    return true;
}
