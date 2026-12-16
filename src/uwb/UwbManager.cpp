#include "UwbManager.hpp"
#include "UwbTrilaterator.hpp"
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <poll.h>
#include <pthread.h>
#include <sstream>
#include <sys/resource.h>
#include <termios.h>
#include <unistd.h>

namespace uwb
{

namespace
{

bool findJsonValuePos(const std::string &src, const std::string &key, size_t startPos, size_t endPos, size_t &valPos)
{
    const std::string needle = "\"" + key + "\"";
    size_t pos = src.find(needle, startPos);
    if (pos == std::string::npos || pos >= endPos)
    {
        return false;
    }
    pos = src.find(':', pos + needle.size());
    if (pos == std::string::npos || pos >= endPos)
    {
        return false;
    }
    ++pos;
    while (pos < endPos && std::isspace(static_cast<unsigned char>(src[pos])))
    {
        ++pos;
    }
    if (pos >= endPos)
    {
        return false;
    }
    valPos = pos;
    return true;
}

bool extractJsonString(const std::string &src, const std::string &key, size_t startPos, size_t endPos, char *out, size_t outSize)
{
    size_t p = 0;
    if (!findJsonValuePos(src, key, startPos, endPos, p) || src[p] != '"')
    {
        return false;
    }
    size_t q = src.find('"', p + 1);
    if (q == std::string::npos || q >= endPos)
    {
        return false;
    }
    const size_t n = std::min(outSize - 1, q - (p + 1));
    std::memcpy(out, src.data() + p + 1, n);
    out[n] = '\0';
    return true;
}

bool extractJsonDouble(const std::string &src, const std::string &key, size_t startPos, size_t endPos, double &out)
{
    size_t p = 0;
    if (!findJsonValuePos(src, key, startPos, endPos, p))
    {
        return false;
    }
    char *endPtr = nullptr;
    double v = std::strtod(src.c_str() + p, &endPtr);
    if (endPtr == src.c_str() + p || !std::isfinite(v))
    {
        return false;
    }
    out = v;
    return true;
}

bool extractJsonInt(const std::string &src, const std::string &key, size_t startPos, size_t endPos, int &out)
{
    double v = 0.0;
    if (!extractJsonDouble(src, key, startPos, endPos, v))
    {
        return false;
    }
    out = static_cast<int>(std::llround(v));
    return true;
}

bool extractJsonBool(const std::string &src, const std::string &key, size_t startPos, size_t endPos, bool &out)
{
    size_t p = 0;
    if (!findJsonValuePos(src, key, startPos, endPos, p))
    {
        return false;
    }
    if (src.compare(p, 4, "true") == 0)
    {
        out = true;
        return true;
    }
    if (src.compare(p, 5, "false") == 0)
    {
        out = false;
        return true;
    }
    return false;
}

speed_t toTermiosBaud(int baudrate)
{
    switch (baudrate)
    {
    case 9600:
        return B9600;
    case 57600:
        return B57600;
    case 115200:
        return B115200;
    case 230400:
        return B230400;
    case 460800:
        return B460800;
    case 921600:
        return B921600;
    default:
        return B115200;
    }
}

} // namespace

UwbManager::UwbManager() = default;

UwbManager::~UwbManager()
{
    shutdown();
}

uint64_t UwbManager::steadyNowUs()
{
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(now).count());
}

bool UwbManager::loadConfigFile(const std::string &path, UwbConfig &outCfg)
{
    std::ifstream ifs(path);
    if (!ifs.is_open())
    {
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string text = oss.str();
    if (text.empty())
    {
        return false;
    }

    UwbConfig cfg{};
    const size_t anchorsKeyPos = text.find("\"anchors\"");
    const size_t topEnd = (anchorsKeyPos == std::string::npos) ? text.size() : anchorsKeyPos;

    extractJsonInt(text, "version", 0, topEnd, cfg.version);
    extractJsonString(text, "device", 0, topEnd, cfg.device, sizeof(cfg.device));
    extractJsonInt(text, "baudrate", 0, topEnd, cfg.baudrate);
    extractJsonInt(text, "tag_id", 0, topEnd, cfg.tag_id);
    extractJsonInt(text, "timeout_ms", 0, topEnd, cfg.timeout_ms);
    extractJsonDouble(text, "default_dz_m", 0, topEnd, cfg.default_dz_m);
    extractJsonInt(text, "two_anchor_side", 0, topEnd, cfg.two_anchor_side);
    extractJsonDouble(text, "max_rmse_m", 0, topEnd, cfg.max_rmse_m);

    if (anchorsKeyPos != std::string::npos)
    {
        size_t arrStart = text.find('[', anchorsKeyPos);
        size_t arrEnd = (arrStart != std::string::npos) ? text.find(']', arrStart) : std::string::npos;
        if (arrStart != std::string::npos && arrEnd != std::string::npos)
        {
            size_t pos = arrStart + 1;
            while (pos < arrEnd && cfg.anchor_count < kMaxUwbAnchors)
            {
                size_t objStart = text.find('{', pos);
                if (objStart == std::string::npos || objStart >= arrEnd)
                {
                    break;
                }
                size_t objEnd = text.find('}', objStart);
                if (objEnd == std::string::npos || objEnd > arrEnd)
                {
                    break;
                }
                UwbAnchorConfig a{};
                a.enabled = true;
                if (extractJsonInt(text, "id", objStart, objEnd, a.id))
                {
                    extractJsonString(text, "label", objStart, objEnd, a.label, sizeof(a.label));
                    extractJsonDouble(text, "x_m", objStart, objEnd, a.x_m);
                    extractJsonDouble(text, "y_m", objStart, objEnd, a.y_m);
                    extractJsonDouble(text, "z_m", objStart, objEnd, a.z_m);
                    extractJsonDouble(text, "offset_m", objStart, objEnd, a.offset_m);
                    extractJsonBool(text, "enabled", objStart, objEnd, a.enabled);
                    cfg.anchors[cfg.anchor_count++] = a;
                }
                pos = objEnd + 1;
            }
        }
    }

    if (cfg.timeout_ms < 100)
    {
        cfg.timeout_ms = 2500;
    }
    if (cfg.max_rmse_m <= 0.0)
    {
        cfg.max_rmse_m = 0.50;
    }
    outCfg = cfg;
    return true;
}

void UwbManager::setConfig(const UwbConfig &cfg)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    m_cfg = cfg;
    m_slots = {};
    m_latest = UwbPosEstimate{};
}

bool UwbManager::initialize(const std::string &configPath, bool startThread)
{
    shutdown();

    UwbConfig cfg{};
    if (!loadConfigFile(configPath, cfg))
    {
        // Keep safe defaults (/dev/ttyS2, 115200) if config file not present yet
        cfg.anchor_count = 0;
    }
    setConfig(cfg);

    if (startThread)
    {
        m_running.store(true, std::memory_order_release);
        m_worker = std::thread(&UwbManager::workerLoop, this);
    }
    return true;
}

void UwbManager::shutdown()
{
    m_running.store(false, std::memory_order_release);
    if (m_worker.joinable())
    {
        m_worker.join();
    }
}

void UwbManager::updateAltitudeM(double z_m)
{
    if (std::isfinite(z_m) && z_m >= -5.0 && z_m <= 100.0)
    {
        m_externalZ.store(z_m, std::memory_order_relaxed);
        m_hasExternalZ.store(true, std::memory_order_release);
    }
}

void UwbManager::ingestFrame(const UwbRangeFrame &frame, uint64_t nowUs)
{
    // MASK=00 => valid syntax, no valid range update; never overwrite last valid range
    if (!frame.has_valid_range || frame.role != 'a')
    {
        return;
    }

    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_cfg.tag_id >= 0 && frame.peer_id != m_cfg.tag_id)
    {
        return;
    }

    int matchedIdx = -1;
    for (size_t i = 0; i < m_cfg.anchor_count && i < kMaxUwbAnchors; ++i)
    {
        if (m_cfg.anchors[i].enabled && m_cfg.anchors[i].id == frame.node_id)
        {
            matchedIdx = static_cast<int>(i);
            break;
        }
    }
    if (matchedIdx < 0)
    {
        return;
    }

    m_slots[static_cast<size_t>(matchedIdx)].hasRange = true;
    m_slots[static_cast<size_t>(matchedIdx)].rawRangeM = frame.range_m;
    m_slots[static_cast<size_t>(matchedIdx)].lastSeenUs = nowUs;

    recomputeLocked(nowUs);
}

void UwbManager::checkTimeout(uint64_t nowUs)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    const uint64_t timeoutUs = static_cast<uint64_t>(m_cfg.timeout_ms) * 1000ULL;
    size_t freshCount = 0;
    for (size_t i = 0; i < m_cfg.anchor_count && i < kMaxUwbAnchors; ++i)
    {
        if (m_cfg.anchors[i].enabled && m_slots[i].hasRange &&
            nowUs >= m_slots[i].lastSeenUs &&
            (nowUs - m_slots[i].lastSeenUs) <= timeoutUs)
        {
            ++freshCount;
        }
    }
    if (freshCount < 2 && m_latest.valid)
    {
        m_latest.valid = false;
        m_latest.anchor_count = static_cast<uint8_t>(freshCount);
        m_latest.anchor_mask = 0;
    }
}

void UwbManager::recomputeLocked(uint64_t nowUs)
{
    const uint64_t timeoutUs = static_cast<uint64_t>(m_cfg.timeout_ms) * 1000ULL;
    std::array<UwbMeasurement, kMaxUwbAnchors> meas{};
    size_t n = 0;
    uint16_t mask = 0;

    UwbPosEstimate est{};
    est.timestamp_us = nowUs;
    const double curZ = m_hasExternalZ.load(std::memory_order_acquire)
                            ? m_externalZ.load(std::memory_order_relaxed)
                            : m_cfg.default_dz_m;
    est.z_m = curZ;

    for (size_t i = 0; i < m_cfg.anchor_count && i < kMaxUwbAnchors; ++i)
    {
        if (!m_cfg.anchors[i].enabled || !m_slots[i].hasRange)
        {
            continue;
        }
        if (nowUs < m_slots[i].lastSeenUs || (nowUs - m_slots[i].lastSeenUs) > timeoutUs)
        {
            continue;
        }
        meas[n].x_m = m_cfg.anchors[i].x_m;
        meas[n].y_m = m_cfg.anchors[i].y_m;
        meas[n].z_m = m_cfg.anchors[i].z_m;
        meas[n].offset_m = m_cfg.anchors[i].offset_m;
        meas[n].raw_range_m = m_slots[i].rawRangeM;
        est.raw_ranges_m[i] = m_slots[i].rawRangeM;
        mask |= static_cast<uint16_t>(1U << i);
        ++n;
    }

    est.anchor_mask = mask;
    est.anchor_count = static_cast<uint8_t>(n);

    if (n >= 2)
    {
        const UwbSolveResult sol = UwbTrilaterator::solve2D(
            meas.data(), n, curZ, m_cfg.two_anchor_side, m_cfg.max_rmse_m);
        est.valid = sol.valid;
        est.x_m = sol.x_m;
        est.y_m = sol.y_m;
        est.rmse_m = sol.rmse_m;
    }

    m_latest = est;

    if (access("/tmp/uwb_debug", F_OK) == 0 && (nowUs - m_lastDebugLogUs) >= 1000000ULL)
    {
        m_lastDebugLogUs = nowUs;
        std::printf("[UwbManager] valid=%d anchors=%u mask=0x%04x pos=(%.3f, %.3f, %.3f)m rmse=%.4fm\n",
                    est.valid ? 1 : 0,
                    static_cast<unsigned>(est.anchor_count),
                    static_cast<unsigned>(est.anchor_mask),
                    est.x_m, est.y_m, est.z_m, est.rmse_m);
        std::fflush(stdout);
    }
}

UwbPosEstimate UwbManager::getLatestEstimate() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_latest;
}

int UwbManager::openSerialPort(const char *device, int baudrate)
{
    if (!device || device[0] == '\0')
    {
        return -1;
    }
    int fd = ::open(device, O_RDWR | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0)
    {
        return -1;
    }

    struct termios tio{};
    if (tcgetattr(fd, &tio) != 0)
    {
        ::close(fd);
        return -1;
    }
    cfmakeraw(&tio);
    const speed_t spd = toTermiosBaud(baudrate);
    cfsetispeed(&tio, spd);
    cfsetospeed(&tio, spd);
    tio.c_cflag = (tio.c_cflag & ~CSIZE) | CS8;
    tio.c_cflag |= (CLOCAL | CREAD);
    tio.c_cflag &= ~(PARENB | PARODD | CSTOPB | CRTSCTS);
    tio.c_iflag &= ~(IXON | IXOFF | IXANY);
    tio.c_cc[VMIN] = 0;
    tio.c_cc[VTIME] = 0;

    if (tcsetattr(fd, TCSANOW, &tio) != 0)
    {
        ::close(fd);
        return -1;
    }
    tcflush(fd, TCIFLUSH);
    return fd;
}

void UwbManager::workerLoop()
{
    setpriority(PRIO_PROCESS, 0, 10);
    pthread_setname_np(pthread_self(), "uapp_uwb");

    UwbMini5Parser parser;
    int fd = -1;
    char rxBuf[256];

    while (m_running.load(std::memory_order_acquire))
    {
        if (fd < 0)
        {
            char devCopy[64];
            int baudCopy = 115200;
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                std::strncpy(devCopy, m_cfg.device, sizeof(devCopy) - 1);
                devCopy[sizeof(devCopy) - 1] = '\0';
                baudCopy = m_cfg.baudrate;
            }
            fd = openSerialPort(devCopy, baudCopy);
            if (fd < 0)
            {
                checkTimeout(steadyNowUs());
                for (int s = 0; s < 20 && m_running.load(std::memory_order_acquire); ++s)
                {
                    usleep(100000); // 2.0s silent backoff when UART device unavailable
                }
                continue;
            }
            parser.reset();
        }

        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        const int prc = ::poll(&pfd, 1, 250);
        const uint64_t nowUs = steadyNowUs();

        if (prc > 0 && (pfd.revents & POLLIN) != 0)
        {
            const ssize_t n = ::read(fd, rxBuf, sizeof(rxBuf));
            if (n > 0)
            {
                parser.feed(rxBuf, static_cast<size_t>(n), [this, nowUs](const UwbRangeFrame &frame) {
                    ingestFrame(frame, nowUs);
                });
            }
            else if (n == 0)
            {
                ::close(fd);
                fd = -1;
            }
        }
        else if (prc < 0 && errno != EINTR)
        {
            ::close(fd);
            fd = -1;
        }

        checkTimeout(nowUs);
    }

    if (fd >= 0)
    {
        ::close(fd);
    }
}

} // namespace uwb
