#include "UserApp.hpp"
#include <deque>
#include <vector>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <unistd.h>
#include <chrono>
#include "src/config.hpp"
#include "src/image/RgaProcessor.hpp"
#include "src/npu/YoloEngine.hpp"
#include "src/npu/ProtocolSerializer.hpp"
#include "src/python/PythonEngine.hpp"

namespace
{
    RgaProcessor g_rgaProcessor;
    YoloEngine g_yoloEngine;
    PythonEngine g_pythonEngine;

    int getFlipAngle()
    {
        static int cachedAngle = -1; // Initialize to -1 to trigger initial print
        static int frameCounter = 0;

        if (frameCounter++ % 30 == 0)
        {
            int newAngle = 180; // default fallback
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
                bool found = false;
                for (const std::string &path : {"/etc/rknn/flipxxx", "/etc/rknn/flip"})
                {
                    if (access(path.c_str(), F_OK) == 0)
                    {
                        std::ifstream ifs(path);
                        if (ifs.is_open())
                        {
                            int val = -1;
                            if (ifs >> val)
                            {
                                if (val == 90 || val == 180 || val == 270 || val == 0)
                                {
                                    newAngle = val;
                                    found = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (!found)
                {
                    newAngle = 180; // default fallback
                }
            }

            if (newAngle != cachedAngle)
            {
                std::cout << "[UserApp] Flip configuration detected/updated: " << newAngle << " degrees" << std::endl;
                cachedAngle = newAngle;
            }
        }
        return cachedAngle;
    }
}

extern "C" void UserAppInit(V4L2Tools::V4l2Info vinfo)
{
    try
    {
        g_rgaProcessor.initialize(vinfo.ImgWidth, vinfo.ImgHeight, vinfo.PixFormat);
        g_yoloEngine.initialize();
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

        // 1. Image Preprocessing (RGA Hardware Rotation)
        const size_t origFrameSize = data.cameraFrame.size;
        int currentAngle = getFlipAngle();
        uint8_t *rotatedFrame = g_rgaProcessor.rotateFrame(data.cameraFrame, currentAngle);

        bool isActuallyRotated = (rotatedFrame == g_rgaProcessor.getFrameBuffer() && currentAngle != 0);
        int finalWidth = (isActuallyRotated && (currentAngle == 90 || currentAngle == 270)) ? g_rgaProcessor.getHeight() : g_rgaProcessor.getWidth();
        int finalHeight = (isActuallyRotated && (currentAngle == 90 || currentAngle == 270)) ? g_rgaProcessor.getWidth() : g_rgaProcessor.getHeight();
        size_t rotatedSize = (rotatedFrame == g_rgaProcessor.getFrameBuffer()) ? g_rgaProcessor.getBufferSize() : origFrameSize;

        // Convert rotated NV12 frame to BGR24 using RGA hardware for Python OpenCV
        if (rotatedFrame != nullptr && g_rgaProcessor.convertToBgr24(rotatedFrame))
        {
            data.cameraFrame.data = g_rgaProcessor.getBgrBuffer();
            data.cameraFrame.size = g_rgaProcessor.getBgrBufferSize();
            data.cameraFrame.width = finalWidth;
            data.cameraFrame.height = finalHeight;
        }

        // 2. Flush any completed NPU 0xFE packets FIRST on this host thread (never from NPU worker threads!),
        //    then run Python (which may push fresh 0xFD packets), then replay pending 0xFD if 0xFE was flushed.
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

        // 3. NPU async detect (computes tracks & queues 0xFE in memory; zero cross-thread host callbacks).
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
