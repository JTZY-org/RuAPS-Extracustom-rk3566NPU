#include "UserApp.hpp"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iostream>
#include <unistd.h>
#include <vector>
#include "src/config.hpp"
#include "src/image/RgaProcessor.hpp"
#include "src/npu/ProtocolSerializer.hpp"
#include "src/npu/YoloEngine.hpp"
#include "src/python/PythonEngine.hpp"
#include "src/uwb/UwbManager.hpp"

namespace
{
    YoloEngine g_yoloEngine;
    RgaProcessor g_rgaProcessor;
    PythonEngine g_pythonEngine;
    uwb::UwbManager g_uwbManager;
    unsigned int g_initPixFmt = 0;

    template <typename FnPtr>
    inline bool isValidHostCallback(FnPtr fn)
    {
        if (fn == nullptr)
        {
            return false;
        }
        uintptr_t addr = reinterpret_cast<uintptr_t>(fn);
        if (addr < 0x1000ULL || addr >= 0x0001000000000000ULL || (addr & 0x3ULL) != 0)
        {
            return false;
        }
        return true;
    }

    int getFlipAngle()
    {
        static int cachedAngle = -1;
        static int frameCounter = 0;

        if (frameCounter++ % 30 == 0)
        {
            int newAngle = 0; // Raw camera is upright (0 deg); override via /etc/rknn/flip90|180|270 if needed
            if (access("/etc/rknn/flip90", F_OK) == 0)
            {
                newAngle = 90;
            }
            else if (access("/etc/rknn/flip180", F_OK) == 0)
            {
                newAngle = 180;
            }
            else if (access("/etc/rknn/flip270", F_OK) == 0)
            {
                newAngle = 270;
            }
            else if (access("/etc/rknn/flip0", F_OK) == 0)
            {
                newAngle = 0;
            }
            else
            {
                for (const std::string &path : {"/etc/rknn/flipxxx", "/etc/rknn/flip"})
                {
                    if (access(path.c_str(), F_OK) == 0)
                    {
                        std::ifstream ifs(path);
                        if (ifs.is_open())
                        {
                            int val = -1;
                            if (ifs >> val && (val == 90 || val == 180 || val == 270 || val == 0))
                            {
                                newAngle = val;
                                break;
                            }
                        }
                    }
                }
            }

            if (newAngle != cachedAngle)
            {
                std::cout << "[UserApp] RGA2 rotation configuration updated: " << newAngle << " degrees" << std::endl;
                cachedAngle = newAngle;
            }
        }
        return cachedAngle;
    }

    bool isPythonBgrEnabled()
    {
        static bool cachedEnabled = false;
        static int checkCounter = 0;
        if (checkCounter++ % 30 == 0)
        {
            cachedEnabled = (access("/etc/rknn/enable_python_bgr", F_OK) == 0);
        }
        return cachedEnabled;
    }

    int getNpuMaxFps()
    {
        static int cachedMaxFps = -1;
        static int checkCounter = 0;
        if (checkCounter++ % 30 == 0)
        {
            int newMaxFps = 0; // 0 = unlimited (default)
            if (access("/etc/rknn/npu_max_fps", F_OK) == 0)
            {
                std::ifstream ifs("/etc/rknn/npu_max_fps");
                int val = 0;
                if (ifs.is_open() && (ifs >> val) && val > 0)
                {
                    if (val > 90)
                        val = 90;
                    newMaxFps = val;
                }
            }
            if (newMaxFps != cachedMaxFps)
            {
                std::cout << "[UserApp] NPU max FPS limit updated: "
                          << (newMaxFps > 0 ? std::to_string(newMaxFps) + " FPS" : "unlimited")
                          << std::endl;
                cachedMaxFps = newMaxFps;
            }
        }
        return cachedMaxFps > 0 ? cachedMaxFps : 0;
    }
}

extern "C" void UserAppInit(V4L2Tools::V4l2Info vinfo)
{
    try
    {
        g_initPixFmt = vinfo.PixFormat;
        g_yoloEngine.initialize();
        g_rgaProcessor.initialize(vinfo.ImgWidth, vinfo.ImgHeight, vinfo.PixFormat);
        g_pythonEngine.initialize(vinfo);
        g_uwbManager.initialize("/etc/rknn/uwb_anchors.json");
    }
    catch (const std::exception &e)
    {
        std::cerr << "[UserApp] Exception in UserAppInit: " << e.what() << std::endl;
    }
    catch (...)
    {
        std::cerr << "[UserApp] Unknown exception in UserAppInit" << std::endl;
    }
}

extern "C" void UserAppExChange(UserAppData data)
{
    try
    {
        // Guard against host RuAPM_Cli struct layout (ABI) mismatch
        // Note: cameraFrame.width==0 && height==0 means no camera frame (camera offline/lag), NOT ABI mismatch.
        if ((g_initPixFmt != 0 && data.cameraFrame.width == static_cast<int>(g_initPixFmt)) ||
            data.cameraFrame.width < 0 || data.cameraFrame.width > 4096 ||
            data.cameraFrame.height < 0 || data.cameraFrame.height > 4096 ||
            (data.pushBroadcastData != nullptr && !isValidHostCallback(data.pushBroadcastData)) ||
            (data.getBroadcastRecv != nullptr && !isValidHostCallback(data.getBroadcastRecv)) ||
            (data.APMData.APMControllerUserTrackIn != nullptr && !isValidHostCallback(data.APMData.APMControllerUserTrackIn)))
        {
            static bool s_abiWarned = false;
            if (!s_abiWarned)
            {
                s_abiWarned = true;
                std::cerr << "[UserApp] ERROR: Host RuAPM_Cli ABI mismatch detected! "
                          << "(cameraFrame.width=" << data.cameraFrame.width
                          << ", height=" << data.cameraFrame.height
                          << "). UserAppExChange disabled to prevent crash; please deploy matching RuAPM_Cli."
                          << std::endl;
            }
            return;
        }

        const bool hasCameraFrame = (data.cameraFrame.width > 0 &&
                                     data.cameraFrame.height > 0 &&
                                     data.cameraFrame.data != nullptr);

        static bool s_abiLogged = false;
        if (!s_abiLogged)
        {
            s_abiLogged = true;
            std::cout << "[UserApp] ABI OK: cameraFrame=" << data.cameraFrame.width << "x" << data.cameraFrame.height
                      << " (hasFrame=" << (hasCameraFrame ? 1 : 0) << ")"
                      << ", pushBroadcast=" << (data.pushBroadcastData != nullptr ? "OK" : "null")
                      << ", getBroadcast=" << (data.getBroadcastRecv != nullptr ? "OK" : "null")
                      << ", UserTrackIn=" << (data.APMData.APMControllerUserTrackIn != nullptr ? "OK" : "null")
                      << std::endl;
        }

        std::vector<std::vector<uint8_t>> broadcastPackets;
        if (isValidHostCallback(data.getBroadcastRecv))
        {
            auto recvQueue = data.getBroadcastRecv();
            for (auto &packet : recvQueue)
            {
                broadcastPackets.push_back(std::move(packet));
            }
        }

        // Feed current AGL altitude (meters) to UWB height-compensated trilateration (lock-free atomic)
        if (data.APMData._RangeFinder_AGLAltCM != nullptr && std::isfinite(*data.APMData._RangeFinder_AGLAltCM))
        {
            g_uwbManager.updateAltitudeM(*data.APMData._RangeFinder_AGLAltCM * 0.01);
        }
        else if (data.APMData._Baro_AGLAltitudeCM != nullptr && std::isfinite(*data.APMData._Baro_AGLAltitudeCM))
        {
            g_uwbManager.updateAltitudeM(static_cast<double>(*data.APMData._Baro_AGLAltitudeCM) * 0.01);
        }

        // 1. Hardware RGA2 preprocessing (<4GB DMA-BUF pipeline; zero NPU software rotation)
        uint8_t *rotatedFrame = nullptr;
        int finalWidth = 0;
        int finalHeight = 0;
        size_t rotatedSize = 0;
        if (hasCameraFrame)
        {
            const size_t rawNv12Size = data.cameraFrame.size;
            const int rawDmabufFd = data.cameraFrame.dmabufFD;
            const int rawWidth = data.cameraFrame.width;
            const int rawHeight = data.cameraFrame.height;
            const int currentAngle = getFlipAngle();
            const bool swapWh = (currentAngle == 90 || currentAngle == 270);

            rotatedFrame = g_rgaProcessor.rotateFrame(data.cameraFrame, currentAngle);
            const bool isRgaRotated = (currentAngle == 0) || (rotatedFrame == g_rgaProcessor.getFrameBuffer());
            finalWidth = (isRgaRotated && swapWh) ? rawHeight : rawWidth;
            finalHeight = (isRgaRotated && swapWh) ? rawWidth : rawHeight;
            rotatedSize = (rotatedFrame == g_rgaProcessor.getFrameBuffer()) ? g_rgaProcessor.getBufferSize() : rawNv12Size;

            const int bgrSrcFd = (rotatedFrame == data.cameraFrame.data) ? rawDmabufFd : -1;
            const bool wantPyBgr = isPythonBgrEnabled();
            const bool bgrConverted = (wantPyBgr && isRgaRotated && rotatedFrame != nullptr &&
                                       g_rgaProcessor.convertToBgr24(rotatedFrame, bgrSrcFd, true));
            if (wantPyBgr && bgrConverted)
            {
                data.cameraFrame.data = g_rgaProcessor.getBgrBuffer();
                data.cameraFrame.size = g_rgaProcessor.getBgrBufferSize();
                data.cameraFrame.width = finalWidth;
                data.cameraFrame.height = finalHeight;
            }
            else
            {
                data.cameraFrame.data = nullptr;
                data.cameraFrame.size = 0;
                data.cameraFrame.width = finalWidth;
                data.cameraFrame.height = finalHeight;
            }
        }
        else
        {
            data.cameraFrame.data = nullptr;
            data.cameraFrame.size = 0;
        }

        // 2. Flush completed NPU 0xFE packets on this host thread first
        const auto validPushCallback = isValidHostCallback(data.pushBroadcastData) ? data.pushBroadcastData : nullptr;
        if (validPushCallback != nullptr)
        {
            ProtocolSerializer::flushPendingOnHostThread(validPushCallback);
        }

        // 3. Non-blocking bridge to independent 200 Hz Python control thread & 1000 Hz C++ RT smoother
        g_pythonEngine.onHostFrame(data, broadcastPackets, validPushCallback);

        // 4. Submit upright frame to NPU async pipeline (optional rate cap via /etc/rknn/npu_max_fps)
        if (hasCameraFrame && rotatedFrame != nullptr &&
            finalWidth >= 2 && finalHeight >= 2 &&
            (finalWidth % 2 == 0) && (finalHeight % 2 == 0) &&
            finalWidth <= 4096 && finalHeight <= 4096)
        {
            const size_t neededBytes = static_cast<size_t>(finalWidth) * static_cast<size_t>(finalHeight) * 3 / 2;
            if (rotatedSize >= neededBytes)
            {
                const int maxFps = getNpuMaxFps();
                bool allowSubmit = true;
                static auto s_lastNpuSubmit = std::chrono::steady_clock::time_point::min();
                auto now = std::chrono::steady_clock::now();
                if (maxFps > 0 && s_lastNpuSubmit != std::chrono::steady_clock::time_point::min())
                {
                    const auto minIntervalUs = std::chrono::microseconds(1000000 / maxFps);
                    if (std::chrono::duration_cast<std::chrono::microseconds>(now - s_lastNpuSubmit) < minIntervalUs)
                    {
                        allowSubmit = false;
                    }
                }
                if (allowSubmit &&
                    g_yoloEngine.detectAsync(
                        rotatedFrame, rotatedSize, finalWidth, finalHeight,
                        [pushCallback = validPushCallback](const yolo_image_info_t &info)
                        {
                            try
                            {
                                ProtocolSerializer::broadcast(info, pushCallback, g_yoloEngine);
                            }
                            catch (...)
                            {
                            }
                        }))
                {
                    s_lastNpuSubmit = now;
                }
            }
        }
    }
    catch (const std::exception &e)
    {
        static auto s_lastErr = std::chrono::steady_clock::time_point::min();
        auto now = std::chrono::steady_clock::now();
        if (s_lastErr == std::chrono::steady_clock::time_point::min() ||
            std::chrono::duration_cast<std::chrono::seconds>(now - s_lastErr).count() >= 5)
        {
            s_lastErr = now;
            std::cerr << "[UserApp] Exception in UserAppExChange: " << e.what() << std::endl;
        }
    }
    catch (...)
    {
        static auto s_lastErr = std::chrono::steady_clock::time_point::min();
        auto now = std::chrono::steady_clock::now();
        if (s_lastErr == std::chrono::steady_clock::time_point::min() ||
            std::chrono::duration_cast<std::chrono::seconds>(now - s_lastErr).count() >= 5)
        {
            s_lastErr = now;
            std::cerr << "[UserApp] Unknown exception in UserAppExChange" << std::endl;
        }
    }
}
