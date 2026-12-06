#pragma once

#include <vector>
#include <cstdint>
#include <functional>
#include <iostream>
#include "yolo_npu.h"
#include "YoloEngine.hpp"
#include "src/config.hpp"

#include <mutex>
#include "SortTracker.hpp"
#include "TrackFeedbackRelay.hpp"

struct TrackedBox
{
    int track_id;
    int class_id;
    float confidence;
    int x1;
    int y1;
    int x2;
    int y2;
};

struct DetectionBox
{
    uint16_t id;
    uint16_t type;
    uint16_t confidence;
    uint16_t x1;
    uint16_t y1;
    uint16_t x2;
    uint16_t y2;
    uint16_t track_id;
};

class ProtocolSerializer
{
private:
    inline static std::vector<TrackedBox> s_latestDetections;
    inline static std::mutex s_detectionsMutex;
    inline static std::vector<std::vector<uint8_t>> s_pendingFePackets;
    inline static std::mutex s_fePacketsMutex;

public:
    inline static std::vector<TrackedBox> getLatestDetections()
    {
        std::lock_guard<std::mutex> lock(s_detectionsMutex);
        return s_latestDetections;
    }

    inline static void setLatestDetections(const std::vector<TrackedBox>& dets)
    {
        std::lock_guard<std::mutex> lock(s_detectionsMutex);
        s_latestDetections = dets;
    }

    // Drain queued 0xFE packets on the host UserAppExChange thread so pushBroadcastData
    // is NEVER called concurrently from background NPU worker threads!
    inline static size_t flushPendingOnHostThread(const std::function<void(std::vector<uint8_t>)> &pushCallback)
    {
        std::vector<std::vector<uint8_t>> batch;
        {
            std::lock_guard<std::mutex> lock(s_fePacketsMutex);
            if (s_pendingFePackets.empty())
            {
                return 0;
            }
            batch.swap(s_pendingFePackets);
        }
        if (!pushCallback)
        {
            return 0;
        }
        for (auto &pkt : batch)
        {
            pushCallback(std::move(pkt));
        }
        return batch.size();
    }

    inline static std::vector<uint8_t> serialize(const DetectionBox &det)
    {
        auto appendUint16 = [](std::vector<uint8_t> &vec, uint16_t val)
        {
            vec.push_back(static_cast<uint8_t>((val >> 0) & 0xFF));
            vec.push_back(static_cast<uint8_t>((val >> 8) & 0xFF));
        };

        std::vector<uint8_t> broadcastData;
        broadcastData.reserve(17);
        broadcastData.push_back(0xFE);

        appendUint16(broadcastData, det.id);
        appendUint16(broadcastData, det.type);
        appendUint16(broadcastData, det.confidence);
        appendUint16(broadcastData, det.x1);
        appendUint16(broadcastData, det.y1);
        appendUint16(broadcastData, det.x2);
        appendUint16(broadcastData, det.y2);
        appendUint16(broadcastData, det.track_id);

        return broadcastData;
    }

    inline static void broadcast(const yolo_image_info_t &info,
                                 const std::function<void(std::vector<uint8_t>)> &pushCallback,
                                 const YoloEngine &yoloEngine)
    {
        static SortTracker tracker(30, 3, 0.20f);
        static std::mutex trackerMutex;

        std::vector<yolo_det_t> currentDets;
        for (int i = 0; i < info.count; ++i)
        {
            currentDets.push_back(info.detections[i]);
        }

        std::vector<std::pair<int, yolo_det_t>> trackedObjs;
        {
            std::lock_guard<std::mutex> lock(trackerMutex);
            trackedObjs = tracker.update(currentDets, info.data, info.width, info.height);
        }

        std::vector<TrackedBox> currentTracks;
        std::vector<std::vector<uint8_t>> feBatch;
        feBatch.reserve(trackedObjs.size());
        for (size_t i = 0; i < trackedObjs.size(); ++i)
        {
            int trackId = trackedObjs[i].first;
            const yolo_det_t &det = trackedObjs[i].second;

            LOG_EXCH << "[ProtocolSerializer] TrackID=" << trackId
                     << " Class=" << yoloEngine.getLabel(det.cls_id)
                     << " Conf=" << det.prob
                     << " Box=(" << det.x1 << "," << det.y1 << ")-(" << det.x2 << "," << det.y2 << ")"
                     << std::endl;

            auto clampU16 = [](int v) -> uint16_t
            {
                if (v < 0) return 0;
                if (v > 65535) return 65535;
                return static_cast<uint16_t>(v);
            };
            float confClamped = det.prob;
            if (confClamped < 0.0f) confClamped = 0.0f;
            if (confClamped > 1.0f) confClamped = 1.0f;

            DetectionBox boxDet;
            boxDet.id = clampU16(static_cast<int>(i + 1));
            boxDet.type = clampU16(det.cls_id);
            boxDet.confidence = clampU16(static_cast<int>(confClamped * 100.0f));
            boxDet.x1 = clampU16(det.x1);
            boxDet.y1 = clampU16(det.y1);
            boxDet.x2 = clampU16(det.x2);
            boxDet.y2 = clampU16(det.y2);
            boxDet.track_id = clampU16(trackId);

            std::vector<uint8_t> broadcastData = serialize(boxDet);
            feBatch.push_back(std::move(broadcastData));

            TrackedBox tb;
            tb.track_id = trackId;
            tb.class_id = det.cls_id;
            tb.confidence = det.prob;
            tb.x1 = det.x1;
            tb.y1 = det.y1;
            tb.x2 = det.x2;
            tb.y2 = det.y2;
            currentTracks.push_back(tb);
        }
        setLatestDetections(currentTracks);

        // Store latest frame's 0xFE batch for synchronous flushing on UserAppExChange thread.
        // Do NOT call host pushCallback here on NPU worker threads (prevents std::vector race / std::bad_alloc)!
        (void)pushCallback;
        {
            std::lock_guard<std::mutex> lock(s_fePacketsMutex);
            s_pendingFePackets = std::move(feBatch);
        }
    }
};
