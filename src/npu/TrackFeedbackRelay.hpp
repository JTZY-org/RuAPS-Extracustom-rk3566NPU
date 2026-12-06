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
            return;
        }
        if (packet.size() == 18 && packet[0] == 0xFD && packet[1] == 0x05)
        {
            State &s = state();
            std::lock_guard<std::mutex> lock(s.mu);
            s.boxLatest = packet;
            s.boxPending = true;
            return;
        }
        if (packet.size() == 8 && packet[0] == 0xFD && packet[1] == 0x06)
        {
            State &s = state();
            std::lock_guard<std::mutex> lock(s.mu);
            s.lockLatest = packet;
            s.lockPending = true;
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
        std::vector<uint8_t> boxCopy;
        std::vector<uint8_t> lockCopy;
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
            if (s.boxPending && s.boxLatest.size() == 18)
            {
                // One-shot replay for 0xFD 0x05 Box Mode status (~8 Hz while active)
                boxCopy = s.boxLatest;
                s.boxPending = false;
            }
            if (s.lockPending && s.lockLatest.size() == 8)
            {
                // One-shot replay for 0xFD 0x06 Target Lock status (~8 Hz + immediate D6 ACK)
                lockCopy = s.lockLatest;
                s.lockPending = false;
            }
        }
        if (!trackCopy.empty())
        {
            pushCallback(std::move(trackCopy));
        }
        if (!motorCopy.empty())
        {
            pushCallback(std::move(motorCopy));
        }
        if (!boxCopy.empty())
        {
            pushCallback(std::move(boxCopy));
        }
        if (!lockCopy.empty())
        {
            pushCallback(std::move(lockCopy));
        }
    }

private:
    struct State
    {
        std::mutex mu;
        std::vector<uint8_t> latest;
        bool pending = false;
        std::vector<uint8_t> motorLatest;
        bool motorPending = false;
        std::vector<uint8_t> boxLatest;
        bool boxPending = false;
        std::vector<uint8_t> lockLatest;
        bool lockPending = false;
    };

    static State &state()
    {
        static State s;
        return s;
    }
};
