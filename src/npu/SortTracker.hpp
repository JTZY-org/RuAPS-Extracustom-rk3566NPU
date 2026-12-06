#pragma once

#include <vector>
#include <cmath>
#include <algorithm>
#include <iostream>
#include "yolo_npu.h"

// HSV Color structure
struct HSV {
    float h = 0.0f; // Hue (0 - 360)
    float s = 0.0f; // Saturation (0 - 1)
    float v = 0.0f; // Value (0 - 1)
};

// Convert RGB to HSV
inline HSV rgb2hsv(uint8_t r, uint8_t g, uint8_t b) {
    float rf = r / 255.0f;
    float gf = g / 255.0f;
    float bf = b / 255.0f;

    float maxVal = std::max({rf, gf, bf});
    float minVal = std::min({rf, gf, bf});
    float delta = maxVal - minVal;

    HSV hsv;
    hsv.v = maxVal;
    hsv.s = (maxVal > 0.0f) ? (delta / maxVal) : 0.0f;

    if (delta == 0.0f) {
        hsv.h = 0.0f;
    } else {
        if (maxVal == rf) {
            hsv.h = 60.0f * (std::fmod(((gf - bf) / delta), 6.0f));
        } else if (maxVal == gf) {
            hsv.h = 60.0f * (((bf - rf) / delta) + 2.0f);
        } else if (maxVal == bf) {
            hsv.h = 60.0f * (((rf - gf) / delta) + 4.0f);
        }
        if (hsv.h < 0.0f) hsv.h += 360.0f;
    }
    return hsv;
}

// Convert NV12 YUV pixel to RGB
inline void nv12_to_rgb(uint8_t y_val, uint8_t u_val, uint8_t v_val, uint8_t &r, uint8_t &g, uint8_t &b) {
    int c = y_val - 16;
    int d = u_val - 128;
    int e = v_val - 128;

    int r_temp = (298 * c + 409 * e + 128) >> 8;
    int g_temp = (298 * c - 100 * d - 208 * e + 128) >> 8;
    int b_temp = (298 * c + 516 * d + 128) >> 8;

    r = std::clamp(r_temp, 0, 255);
    g = std::clamp(g_temp, 0, 255);
    b = std::clamp(b_temp, 0, 255);
}

// Extract circular chroma-weighted average HSV of a bounding box's inner torso region
inline HSV get_box_average_hsv(const yolo_det_t& box, const uint8_t* nv12_data, int img_w, int img_h) {
    if (!nv12_data || img_w < 2 || img_h < 2) return {0, 0, 0};

    int x1 = std::max(0, box.x1);
    int y1 = std::max(0, box.y1);
    int x2 = std::min(img_w - 1, box.x2);
    int y2 = std::min(img_h - 1, box.y2);

    if (x1 > x2 || y1 > y2) return {0, 0, 0};

    int box_w = x2 - x1;
    int box_h = y2 - y1;

    // Sample inner 40% horizontal x 50% vertical core to reduce background curtain/wall bleed
    int sx1 = x1 + static_cast<int>(box_w * 0.30f);
    int sy1 = y1 + static_cast<int>(box_h * 0.25f);
    int sx2 = x2 - static_cast<int>(box_w * 0.30f);
    int sy2 = y2 - static_cast<int>(box_h * 0.25f);

    if (sx2 < sx1) std::swap(sx1, sx2);
    if (sy2 < sy1) std::swap(sy1, sy2);

    constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;
    constexpr float kRadToDeg = 180.0f / 3.14159265358979323846f;

    float sumCos = 0.0f, sumSin = 0.0f, sumChromaWeight = 0.0f;
    float sumS = 0.0f, sumV = 0.0f;
    int count = 0;

    int step_x = std::max(1, (sx2 - sx1) / 5);
    int step_y = std::max(1, (sy2 - sy1) / 5);

    const size_t y_plane_size = static_cast<size_t>(img_w) * static_cast<size_t>(img_h);
    const size_t total_nv12_bytes = y_plane_size * 3 / 2;

    for (int y = sy1; y <= sy2; y += step_y) {
        for (int x = sx1; x <= sx2; x += step_x) {
            const size_t y_index = static_cast<size_t>(y) * static_cast<size_t>(img_w) + static_cast<size_t>(x);
            const size_t uv_index = y_plane_size + static_cast<size_t>(y / 2) * static_cast<size_t>(img_w) + static_cast<size_t>(x / 2) * 2;
            if (y_index >= y_plane_size || uv_index + 1 >= total_nv12_bytes) {
                continue;
            }

            uint8_t y_val = nv12_data[y_index];
            uint8_t u_val = nv12_data[uv_index];
            uint8_t v_val = nv12_data[uv_index + 1];

            uint8_t r, g, b;
            nv12_to_rgb(y_val, u_val, v_val, r, g, b);

            HSV hsv = rgb2hsv(r, g, b);
            // Circular vector mean prevents 0/360 degree red/pink wraparound corruption
            float w = hsv.s * hsv.v;
            float rad = hsv.h * kDegToRad;
            sumCos += std::cos(rad) * w;
            sumSin += std::sin(rad) * w;
            sumChromaWeight += w;
            sumS += hsv.s;
            sumV += hsv.v;
            count++;
        }
    }

    HSV avg;
    if (count > 0) {
        avg.s = sumS / count;
        avg.v = sumV / count;
        if (sumChromaWeight > 1e-4f) {
            float deg = std::atan2(sumSin, sumCos) * kRadToDeg;
            if (deg < 0.0f) deg += 360.0f;
            avg.h = deg;
        }
    }
    return avg;
}

// Responsive 1D Kalman Filter with velocity damping support during missed detections
struct Kalman1D {
    float p = 0.0f; // Position
    float v = 0.0f; // Velocity

    float p00 = 4.0f;
    float p01 = 0.0f;
    float p11 = 4.0f;

    float q00 = 4.0f;  // Higher process noise -> responsive tracking (~0.72 gain, minimal lag)
    float q11 = 0.4f;
    float r   = 2.0f;  // Lower measurement noise -> trusts real YOLO box closely

    Kalman1D() = default;
    Kalman1D(float q_pos, float q_vel, float r_meas)
        : q00(q_pos), q11(q_vel), r(r_meas) {}

    void predict(float vel_damping = 1.0f) {
        v *= vel_damping;
        p = p + v;
        float p00_pred = p00 + 2.0f * p01 + p11 + q00;
        float p01_pred = p01 + p11;
        float p11_pred = p11 + q11;

        p00 = p00_pred;
        p01 = p01_pred;
        p11 = p11_pred;
    }

    void update(float z) {
        float y = z - p;
        float s = p00 + r;
        if (std::abs(s) < 1e-6f) return;

        float k0 = p00 / s;
        float k1 = p01 / s;

        p = p + k0 * y;
        v = v + k1 * y;

        float p00_new = (1.0f - k0) * p00;
        float p01_new = (1.0f - k0) * p01;
        float p11_new = -k1 * p01 + p11;

        p00 = p00_new;
        p01 = p01_new;
        p11 = p11_new;
    }
};

// Represents a tracked object in the upgraded 2-stage Cascade SORT tracker
class KalmanBoxTracker {
public:
    int id = -1; // -1 while tentative (does not consume permanent ID until min_hits confirmed!)
    int cls_id = 0;
    float prob = 0.0f;
    int age = 0;
    int time_since_update = 0;
    int hits = 1;
    int hit_streak = 1;

    Kalman1D kx{4.0f, 0.5f, 2.0f}; // Fast center tracking (minimal lag)
    Kalman1D ky{4.0f, 0.5f, 2.0f};
    Kalman1D kw{2.0f, 0.1f, 4.0f}; // Smooth box size
    Kalman1D kh{2.0f, 0.1f, 4.0f};

    HSV avg_hsv;
    bool has_color = false;

    KalmanBoxTracker(const yolo_det_t& det, const uint8_t* nv12_data, int img_w, int img_h) {
        cls_id = det.cls_id;
        prob = det.prob;

        float cx = (det.x1 + det.x2) * 0.5f;
        float cy = (det.y1 + det.y2) * 0.5f;
        float w = std::max(1.0f, static_cast<float>(det.x2 - det.x1));
        float h = std::max(1.0f, static_cast<float>(det.y2 - det.y1));

        kx.p = cx;
        ky.p = cy;
        kw.p = w;
        kh.p = h;

        if (nv12_data) {
            avg_hsv = get_box_average_hsv(det, nv12_data, img_w, img_h);
            has_color = true;
        }
    }

    bool is_confirmed() const {
        return id > 0;
    }

    void predict() {
        if (time_since_update > 0) {
            hit_streak = 0;
        }
        // Apply velocity damping while coasting (missed detection) so predicted box never flies off-screen
        const float pos_damping = (time_since_update == 0) ? 0.90f : 0.60f;
        const float size_damping = (time_since_update == 0) ? 0.70f : 0.25f;
        kx.predict(pos_damping);
        ky.predict(pos_damping);
        kw.predict(size_damping);
        kh.predict(size_damping);
        kw.p = std::max(4.0f, kw.p);
        kh.p = std::max(4.0f, kh.p);

        age++;
        time_since_update++;
    }

    void update(const yolo_det_t& det, const uint8_t* nv12_data, int img_w, int img_h) {
        float cx = (det.x1 + det.x2) * 0.5f;
        float cy = (det.y1 + det.y2) * 0.5f;
        float w = std::max(1.0f, static_cast<float>(det.x2 - det.x1));
        float h = std::max(1.0f, static_cast<float>(det.y2 - det.y1));

        // After >=2 missed frames (re-acquisition), snap directly to avoid velocity slingshot
        if (time_since_update >= 2) {
            kx.p = cx;
            ky.p = cy;
            kx.v = 0.0f;
            ky.v = 0.0f;
            kw.p = w;
            kh.p = h;
            kw.v = 0.0f;
            kh.v = 0.0f;
        } else {
            kx.update(cx);
            ky.update(cy);
            kw.update(w);
            kh.update(h);
        }

        cls_id = det.cls_id;
        prob = det.prob;
        time_since_update = 0;
        hits++;
        hit_streak++;

        if (nv12_data) {
            HSV new_hsv = get_box_average_hsv(det, nv12_data, img_w, img_h);
            if (!has_color) {
                avg_hsv = new_hsv;
                has_color = true;
            } else {
                float alpha = 0.15f;
                float diff = new_hsv.h - avg_hsv.h;
                if (diff > 180.0f) diff -= 360.0f;
                else if (diff < -180.0f) diff += 360.0f;

                avg_hsv.h += alpha * diff;
                if (avg_hsv.h < 0.0f) avg_hsv.h += 360.0f;
                if (avg_hsv.h >= 360.0f) avg_hsv.h -= 360.0f;

                avg_hsv.s = (1.0f - alpha) * avg_hsv.s + alpha * new_hsv.s;
                avg_hsv.v = (1.0f - alpha) * avg_hsv.v + alpha * new_hsv.v;
            }
        }
    }

    yolo_det_t get_state() const {
        yolo_det_t det;
        det.cls_id = cls_id;
        det.prob = prob;

        float cx = kx.p;
        float cy = ky.p;
        float w = std::max(1.0f, kw.p);
        float h = std::max(1.0f, kh.p);

        det.x1 = static_cast<int>(cx - w * 0.5f);
        det.y1 = static_cast<int>(cy - h * 0.5f);
        det.x2 = static_cast<int>(cx + w * 0.5f);
        det.y2 = static_cast<int>(cy + h * 0.5f);

        return det;
    }
};

// 2-Stage Cascade Tracker (IoU Stage 1 + Center/Scale Re-ID Stage 2 + Lazy Permanent ID Allocation)
class SortTracker {
private:
    std::vector<KalmanBoxTracker> trackers;
    int next_id = 1;
    int max_age;
    int min_hits;
    float iou_threshold;

    static float calculate_iou(const yolo_det_t& box1, const yolo_det_t& box2) {
        float x1 = std::max(static_cast<float>(box1.x1), static_cast<float>(box2.x1));
        float y1 = std::max(static_cast<float>(box1.y1), static_cast<float>(box2.y1));
        float x2 = std::min(static_cast<float>(box1.x2), static_cast<float>(box2.x2));
        float y2 = std::min(static_cast<float>(box1.y2), static_cast<float>(box2.y2));

        float w = std::max(0.0f, x2 - x1);
        float h = std::max(0.0f, y2 - y1);
        float intersection = w * h;

        float area1 = std::max(0.0f, static_cast<float>(box1.x2 - box1.x1)) *
                      std::max(0.0f, static_cast<float>(box1.y2 - box1.y1));
        float area2 = std::max(0.0f, static_cast<float>(box2.x2 - box2.x1)) *
                      std::max(0.0f, static_cast<float>(box2.y2 - box2.y1));
        float union_area = area1 + area2 - intersection;

        if (union_area <= 0.0f) return 0.0f;
        return intersection / union_area;
    }

    // Soft appearance penalty in [0.0, 0.15] — breaks ties when two people cross, never hard-kills a valid track
    static float compute_color_penalty(const KalmanBoxTracker& trk, const HSV& d_hsv, bool has_img) {
        if (!has_img || !trk.has_color) return 0.0f;
        const HSV& t_hsv = trk.avg_hsv;
        if (t_hsv.s > 0.20f && t_hsv.v > 0.18f && d_hsv.s > 0.20f && d_hsv.v > 0.18f) {
            float h_diff = std::abs(t_hsv.h - d_hsv.h);
            if (h_diff > 180.0f) h_diff = 360.0f - h_diff;
            return (h_diff / 180.0f) * 0.15f;
        }
        return 0.0f;
    }

public:
    SortTracker(int max_age = 30, int min_hits = 3, float iou_threshold = 0.20f)
        : max_age(max_age), min_hits(min_hits), iou_threshold(iou_threshold) {}

    std::vector<std::pair<int, yolo_det_t>> update(const std::vector<yolo_det_t>& detections,
                                                   const uint8_t* nv12_data = nullptr,
                                                   int img_w = 0, int img_h = 0) {
        // 1. Predict all existing trackers (with velocity damping on coasting tracks)
        for (auto& trk : trackers) {
            trk.predict();
        }

        // 2. Extract circular-averaged HSV features for incoming detections
        const bool has_img = (nv12_data != nullptr && img_w >= 2 && img_h >= 2);
        std::vector<HSV> det_hsvs;
        if (has_img) {
            det_hsvs.reserve(detections.size());
            for (const auto& det : detections) {
                det_hsvs.push_back(get_box_average_hsv(det, nv12_data, img_w, img_h));
            }
        }

        std::vector<bool> matched_detections(detections.size(), false);
        std::vector<bool> matched_trackers(trackers.size(), false);
        std::vector<std::pair<int, int>> matches;

        struct CandidatePair {
            int trk_idx;
            int det_idx;
            float score;
        };

        // 3A. Stage 1: IoU + soft color matching (prioritizing confirmed tracks)
        if (!trackers.empty() && !detections.empty()) {
            std::vector<CandidatePair> stage1_pairs;
            for (size_t t = 0; t < trackers.size(); ++t) {
                const yolo_det_t trk_box = trackers[t].get_state();
                for (size_t d = 0; d < detections.size(); ++d) {
                    if (trackers[t].cls_id != detections[d].cls_id) continue;
                    float iou = calculate_iou(trk_box, detections[d]);
                    if (iou >= iou_threshold) {
                        float penalty = has_img ? compute_color_penalty(trackers[t], det_hsvs[d], true) : 0.0f;
                        float confirmed_bonus = trackers[t].is_confirmed() ? 0.05f : 0.0f;
                        stage1_pairs.push_back({static_cast<int>(t), static_cast<int>(d), iou - penalty + confirmed_bonus});
                    }
                }
            }

            std::sort(stage1_pairs.begin(), stage1_pairs.end(), [](const CandidatePair& a, const CandidatePair& b) {
                return a.score > b.score;
            });

            for (const auto& pair : stage1_pairs) {
                if (!matched_trackers[pair.trk_idx] && !matched_detections[pair.det_idx]) {
                    matched_trackers[pair.trk_idx] = true;
                    matched_detections[pair.det_idx] = true;
                    matches.push_back({pair.trk_idx, pair.det_idx});
                }
            }

            // 3B. Stage 2: Center-distance + size-similarity fallback for fast close-up motion / brief occlusion
            std::vector<CandidatePair> stage2_pairs;
            const float max_screen_jump = (img_w > 0) ? (0.40f * static_cast<float>(img_w)) : 768.0f;
            for (size_t t = 0; t < trackers.size(); ++t) {
                if (matched_trackers[t]) continue;
                // Only perform wide distance re-association for confirmed tracks or fresh 1-frame tentative tracks
                if (!trackers[t].is_confirmed() && trackers[t].time_since_update > 2) continue;

                const yolo_det_t tb = trackers[t].get_state();
                const float t_cx = (tb.x1 + tb.x2) * 0.5f;
                const float t_cy = (tb.y1 + tb.y2) * 0.5f;
                const float t_w = std::max(1.0f, static_cast<float>(tb.x2 - tb.x1));
                const float t_h = std::max(1.0f, static_cast<float>(tb.y2 - tb.y1));
                const float t_diag = std::hypot(t_w, t_h);

                for (size_t d = 0; d < detections.size(); ++d) {
                    if (matched_detections[d]) continue;
                    if (trackers[t].cls_id != detections[d].cls_id) continue;

                    const yolo_det_t& db = detections[d];
                    const float d_cx = (db.x1 + db.x2) * 0.5f;
                    const float d_cy = (db.y1 + db.y2) * 0.5f;
                    const float d_w = std::max(1.0f, static_cast<float>(db.x2 - db.x1));
                    const float d_h = std::max(1.0f, static_cast<float>(db.y2 - db.y1));
                    const float d_diag = std::hypot(d_w, d_h);

                    const float w_ratio = std::min(t_w, d_w) / std::max(t_w, d_w);
                    const float h_ratio = std::min(t_h, d_h) / std::max(t_h, d_h);
                    if (w_ratio < 0.28f || h_ratio < 0.28f) continue;

                    const float ref_diag = std::max({t_diag, d_diag, 120.0f});
                    const float allowed_dist = std::min(max_screen_jump, 0.85f * ref_diag);
                    const float dist = std::hypot(t_cx - d_cx, t_cy - d_cy);
                    if (dist > allowed_dist) continue;

                    float penalty = has_img ? compute_color_penalty(trackers[t], det_hsvs[d], true) : 0.0f;
                    float dist_score = 1.0f - (dist / std::max(1.0f, allowed_dist));
                    float size_score = 0.5f * (w_ratio + h_ratio);
                    float confirmed_bonus = trackers[t].is_confirmed() ? 0.15f : 0.0f;
                    stage2_pairs.push_back({static_cast<int>(t), static_cast<int>(d),
                                            0.6f * dist_score + 0.4f * size_score - penalty + confirmed_bonus});
                }
            }

            std::sort(stage2_pairs.begin(), stage2_pairs.end(), [](const CandidatePair& a, const CandidatePair& b) {
                return a.score > b.score;
            });

            for (const auto& pair : stage2_pairs) {
                if (!matched_trackers[pair.trk_idx] && !matched_detections[pair.det_idx]) {
                    matched_trackers[pair.trk_idx] = true;
                    matched_detections[pair.det_idx] = true;
                    matches.push_back({pair.trk_idx, pair.det_idx});
                }
            }
        }

        // 4. Update matched trackers and promote tentative tracks reaching min_hits to permanent IDs
        for (const auto& match : matches) {
            auto& trk = trackers[match.first];
            trk.update(detections[match.second], nv12_data, img_w, img_h);
            if (!trk.is_confirmed() && trk.hits >= min_hits) {
                trk.id = next_id++;
                if (next_id > 65535) next_id = 1;
            }
        }

        // 5. Create tentative trackers for unmatched detections (id=-1 until confirmed!)
        for (size_t d = 0; d < detections.size(); ++d) {
            if (!matched_detections[d]) {
                KalmanBoxTracker new_trk(detections[d], nv12_data, img_w, img_h);
                if (min_hits <= 1) {
                    new_trk.id = next_id++;
                    if (next_id > 65535) next_id = 1;
                }
                trackers.push_back(std::move(new_trk));
            }
        }

        // 6. Prune expired tracks and emit confirmed active tracks
        std::vector<std::pair<int, yolo_det_t>> active_tracks;
        auto it = trackers.begin();
        while (it != trackers.end()) {
            const int expire_limit = it->is_confirmed() ? max_age : 2;
            if (it->time_since_update > expire_limit) {
                it = trackers.erase(it);
            } else {
                // Emit confirmed tracks when updated this frame (or 1-frame anti-blink hold on mature tracks)
                if (it->is_confirmed() &&
                    (it->time_since_update == 0 || (it->time_since_update == 1 && it->hits >= 6))) {
                    active_tracks.push_back({it->id, it->get_state()});
                }
                ++it;
            }
        }

        return active_tracks;
    }
};
