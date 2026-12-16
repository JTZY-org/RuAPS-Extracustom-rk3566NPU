#include "UwbMini5Parser.hpp"
#include <cctype>
#include <cstdlib>
#include <cstring>

namespace uwb
{

namespace
{

bool parseHexU32(const char *tok, uint32_t &out)
{
    if (!tok || *tok == '\0')
    {
        return false;
    }
    char *end = nullptr;
    unsigned long v = std::strtoul(tok, &end, 16);
    if (end == tok || *end != '\0')
    {
        return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

bool parseNodePeer(const char *tok, char &role, int &nodeId, int &peerId)
{
    if (!tok || !std::isalpha(static_cast<unsigned char>(tok[0])))
    {
        return false;
    }
    role = tok[0];
    const char *p = tok + 1;
    char *end1 = nullptr;
    long n = std::strtol(p, &end1, 10);
    if (end1 == p || *end1 != ':')
    {
        return false;
    }
    const char *p2 = end1 + 1;
    char *end2 = nullptr;
    long peer = std::strtol(p2, &end2, 10);
    if (end2 == p2 || *end2 != '\0')
    {
        return false;
    }
    nodeId = static_cast<int>(n);
    peerId = static_cast<int>(peer);
    return true;
}

} // namespace

void UwbMini5Parser::reset()
{
    m_lineLen = 0;
    m_overflow = false;
}

void UwbMini5Parser::feed(const char *data, size_t len, const FrameCallback &cb)
{
    if (!data || len == 0)
    {
        return;
    }
    for (size_t i = 0; i < len; ++i)
    {
        const char ch = data[i];
        if (ch == '\r' || ch == '\n')
        {
            if (!m_overflow && m_lineLen > 0)
            {
                m_lineBuf[m_lineLen] = '\0';
                UwbRangeFrame frame{};
                if (parseLine(m_lineBuf, frame) && cb)
                {
                    cb(frame);
                }
            }
            m_lineLen = 0;
            m_overflow = false;
        }
        else if (!m_overflow)
        {
            if (m_lineLen < kMaxLineLen)
            {
                m_lineBuf[m_lineLen++] = ch;
            }
            else
            {
                m_overflow = true;
            }
        }
    }
}

bool UwbMini5Parser::parseLine(const char *line, UwbRangeFrame &out)
{
    if (!line || *line == '\0')
    {
        return false;
    }

    char buf[kMaxLineLen + 1];
    std::strncpy(buf, line, kMaxLineLen);
    buf[kMaxLineLen] = '\0';

    const char *tokens[10] = {};
    int ntok = 0;
    char *p = buf;
    while (*p != '\0' && ntok < 10)
    {
        while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p)))
        {
            ++p;
        }
        if (*p == '\0')
        {
            break;
        }
        tokens[ntok++] = p;
        while (*p != '\0' && !std::isspace(static_cast<unsigned char>(*p)))
        {
            ++p;
        }
        if (*p != '\0')
        {
            *p++ = '\0';
        }
    }
    if (ntok != 10)
    {
        return false;
    }

    // MID: mc / mr / ma
    if (std::strcmp(tokens[0], "mc") != 0 &&
        std::strcmp(tokens[0], "mr") != 0 &&
        std::strcmp(tokens[0], "ma") != 0)
    {
        return false;
    }

    out = UwbRangeFrame{};
    std::strncpy(out.mid, tokens[0], sizeof(out.mid) - 1);

    uint32_t mask32 = 0;
    if (!parseHexU32(tokens[1], mask32))
    {
        return false;
    }
    out.mask = static_cast<uint8_t>(mask32 & 0xFFU);

    for (int i = 0; i < 4; ++i)
    {
        if (!parseHexU32(tokens[2 + i], out.ranges_mm[i]))
        {
            return false;
        }
    }
    if (!parseHexU32(tokens[6], out.nranges) ||
        !parseHexU32(tokens[7], out.rseq) ||
        !parseHexU32(tokens[8], out.time_ms))
    {
        return false;
    }
    if (!parseNodePeer(tokens[9], out.role, out.node_id, out.peer_id))
    {
        return false;
    }

    out.has_valid_range = false;
    out.range_m = 0.0;
    for (int i = 0; i < 4; ++i)
    {
        if (((out.mask & (1U << i)) != 0U) && out.ranges_mm[i] > 0U)
        {
            out.has_valid_range = true;
            out.range_m = static_cast<double>(out.ranges_mm[i]) * 0.001;
            break;
        }
    }
    return true;
}

} // namespace uwb
