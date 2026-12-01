#pragma once

#include <cstdint>
#include <functional>
#include <mutex>
#include <vector>

// Person-track feedback is a fixed 11-byte packet: 0xFD 0x01.
// Real-time motor status telemetry is a variable-length packet: 0xFD 0x04 (4 + 2*N bytes, N <= 16).
// UserAppExChange runs Python first; YOLO callbacks push 0xFE later.
// If the host pushBroadcastData keeps only the last packet, an FD pushed
// from Python is overwritten by a later FE and the ground station stays
// stuck waiting for feedback.
// Here we remember the latest 0xFD 0x01 (replayed while tracking is on, once on stop)
// and the latest 0xFD 0x04 (one-shot replay per Python emit at ~8 Hz so it lands last
// without starving 0xFE or 0xFD 0x01 on intervening frames).
class TrackFeedbackRelay
{
public:
    // Serialize all calls into host pushBroadcastData across Python and YOLO worker threads.
    template <typename Callback>
    static void pushBroadcastSafe(Callback &&pushCallback, std::vector<uint8_t> packet)
    {
        if (!pushCallback)
        {
            return;
        }
        std::lock_guard<std::mutex> lock(pushMutex());
        pushCallback(std::move(packet));
    }

    static void noteFromPython(const std::vector<uint8_t> &packet)
    {
        if (packet.size() == 11 && packet[0] == 0xFD && packet[1] == 0x01)
        {
            State &s = state();
            std::lock_guard<std::mutex> lock(s.mu);
            s.latest = packet;
            s.pending = true;
            return;
        }
        if (packet.size() >= 4 && packet.size() <= 36 && packet[0] == 0xFD && packet[1] == 0x04)
        {
            const size_t motorCount = static_cast<size_t>(packet[3]);
            if (motorCount <= 16 && packet.size() == 4 + 2 * motorCount)
            {
                State &s = state();
                std::lock_guard<std::mutex> lock(s.mu);
                s.motorLatest = packet;
                s.motorPending = true;
            }
        }
    }

    static void replayAfterDetections(const std::function<void(std::vector<uint8_t>)> &pushCallback)
    {
        if (!pushCallback)
        {
            return;
        }

        std::vector<uint8_t> trackCopy;
        std::vector<uint8_t> motorCopy;
        {
            State &s = state();
            std::lock_guard<std::mutex> lock(s.mu);
            if (s.pending && s.latest.size() == 11)
            {
                trackCopy = s.latest;
                // Byte2 bit0 = tracking on. While on, every YOLO callback re-pushes
                // after FE so the next FE cannot bury the latest FD. Stop frames
                // have bit0 clear and are re-pushed only once.
                const bool trackingOn = (trackCopy[2] & 0x01) != 0;
                if (!trackingOn)
                {
                    s.pending = false;
                }
            }
            if (s.motorPending && s.motorLatest.size() >= 4)
            {
                // One-shot replay: Python emits 0xFD 0x04 at ~8 Hz (~1 of every 3-4 frames),
                // so replaying once guarantees delivery without starving 0xFE or 0xFD 0x01.
                motorCopy = s.motorLatest;
                s.motorPending = false;
            }
        }
        if (!trackCopy.empty())
        {
            pushBroadcastSafe(pushCallback, std::move(trackCopy));
        }
        if (!motorCopy.empty())
        {
            pushBroadcastSafe(pushCallback, std::move(motorCopy));
        }
    }

private:
    static std::mutex &pushMutex()
    {
        static std::mutex m;
        return m;
    }

    struct State
    {
        std::mutex mu;
        std::vector<uint8_t> latest;
        bool pending = false;
        std::vector<uint8_t> motorLatest;
        bool motorPending = false;
    };

    static State &state()
    {
        static State s;
        return s;
    }
};
