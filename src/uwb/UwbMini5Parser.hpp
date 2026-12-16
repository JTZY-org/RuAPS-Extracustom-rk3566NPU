#pragma once

#include <cstddef>
#include <functional>
#include "UwbTypes.hpp"

namespace uwb
{

class UwbMini5Parser
{
public:
    using FrameCallback = std::function<void(const UwbRangeFrame &)>;

    void reset();
    void feed(const char *data, size_t len, const FrameCallback &cb);

    static bool parseLine(const char *line, UwbRangeFrame &out);

private:
    static constexpr size_t kMaxLineLen = 255;
    char m_lineBuf[kMaxLineLen + 1] = {};
    size_t m_lineLen = 0;
    bool m_overflow = false;
};

} // namespace uwb
