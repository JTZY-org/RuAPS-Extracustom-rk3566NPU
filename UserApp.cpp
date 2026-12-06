#include "UserApp.hpp"
#include <chrono>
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

namespace
{
    YoloEngine g_yoloEngine;
    RgaProcessor g_rgaProcessor;
    PythonEngine g_pythonEngine;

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
}

extern "C" void UserAppInit(V4L2Tools::V4l2Info vinfo)
{
    try
    {
        g_yoloEngine.initialize();
        g_rgaProcessor.initialize(vinfo.ImgWidth, vinfo.ImgHeight, vinfo.PixFormat);
        g_pythonEngine.initialize(vinfo);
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
        std::vector<std::vector<uint8_t>> broadcastPackets;
        if (data.getBroadcastRecv != nullptr)
        {
            auto recvQueue = data.getBroadcastRecv();
            for (auto &packet : recvQueue)
            {
                broadcastPackets.push_back(std::move(packet));
            }
        }

        // 1. Hardware RGA2 preprocessing (<4GB DMA-BUF pipeline; zero NPU software rotation)
        const size_t rawNv12Size = data.cameraFrame.size;
        const int rawDmabufFd = data.cameraFrame.dmabufFD;
        const int rawWidth = data.cameraFrame.width;
        const int rawHeight = data.cameraFrame.height;
        const int currentAngle = getFlipAngle();
        const bool swapWh = (currentAngle == 90 || currentAngle == 270);

        uint8_t *rotatedFrame = g_rgaProcessor.rotateFrame(data.cameraFrame, currentAngle);
        const bool isRgaRotated = (currentAngle == 0) || (rotatedFrame == g_rgaProcessor.getFrameBuffer());
        const int finalWidth = (isRgaRotated && swapWh) ? rawHeight : rawWidth;
        const int finalHeight = (isRgaRotated && swapWh) ? rawWidth : rawHeight;
        const size_t rotatedSize = (rotatedFrame == g_rgaProcessor.getFrameBuffer()) ? g_rgaProcessor.getBufferSize() : rawNv12Size;

        const int bgrSrcFd = (rotatedFrame == data.cameraFrame.data) ? rawDmabufFd : -1;
        const bool wantPyBgr = isPythonBgrEnabled();
        const bool bgrConverted = (isRgaRotated && rotatedFrame != nullptr &&
                                   g_rgaProcessor.convertToBgr24(rotatedFrame, bgrSrcFd, wantPyBgr));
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

        // 2. Flush completed NPU 0xFE packets on this host thread first
        size_t flushedFeCount = 0;
        if (data.pushBroadcastData != nullptr)
        {
            flushedFeCount = ProtocolSerializer::flushPendingOnHostThread(data.pushBroadcastData);
        }

        g_pythonEngine.execute(data, broadcastPackets);

        if (flushedFeCount > 0 && data.pushBroadcastData != nullptr)
        {
            TrackFeedbackRelay::replayAfterDetections(data.pushBroadcastData);
        }

        // 3. Submit upright frame to NPU async pipeline
        if (rotatedFrame != nullptr &&
            finalWidth >= 2 && finalHeight >= 2 &&
            (finalWidth % 2 == 0) && (finalHeight % 2 == 0) &&
            finalWidth <= 4096 && finalHeight <= 4096)
        {
            const size_t neededBytes = static_cast<size_t>(finalWidth) * static_cast<size_t>(finalHeight) * 3 / 2;
            if (rotatedSize >= neededBytes)
            {
                g_yoloEngine.detectAsync(
                    rotatedFrame, rotatedSize, finalWidth, finalHeight,
                    [pushCallback = data.pushBroadcastData](const yolo_image_info_t &info)
                    {
                        try
                        {
                            ProtocolSerializer::broadcast(info, pushCallback, g_yoloEngine);
                        }
                        catch (...)
                        {
                        }
                    });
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
