#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace uwb
{

constexpr size_t kMaxUwbAnchors = 16;

struct UwbAnchorConfig
{
    int id = -1;
    char label[16] = {};
    double x_m = 0.0;
    double y_m = 0.0;
    double z_m = 0.0;
    double offset_m = 0.0;
    bool enabled = false;
};

struct UwbConfig
{
    int version = 1;
    char device[64] = "/dev/ttyS2";
    int baudrate = 115200;
    int tag_id = 0;
    int timeout_ms = 2500;
    double default_dz_m = 0.0;
    int two_anchor_side = 1;
    double max_rmse_m = 0.50;
    size_t anchor_count = 0;
    std::array<UwbAnchorConfig, kMaxUwbAnchors> anchors{};
};

struct UwbRangeFrame
{
    char mid[4] = {};
    uint8_t mask = 0;
    uint32_t ranges_mm[4] = {0, 0, 0, 0};
    uint32_t nranges = 0;
    uint32_t rseq = 0;
    uint32_t time_ms = 0;
    char role = '\0';
    int node_id = -1;
    int peer_id = -1;
    bool has_valid_range = false;
    double range_m = 0.0;
};

struct UwbPosEstimate
{
    bool valid = false;
    uint64_t timestamp_us = 0;
    double x_m = 0.0;
    double y_m = 0.0;
    double z_m = 0.0;
    double rmse_m = 0.0;
    uint16_t anchor_mask = 0;
    uint8_t anchor_count = 0;
    std::array<double, kMaxUwbAnchors> raw_ranges_m{};
};

} // namespace uwb
