// Copyright (c) 2023 by Rockchip Electronics Co., Ltd. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <chrono>
#include <atomic>
#include <unistd.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <algorithm>

#include "im2d.hpp"
#include "yolov8.h"
#include "common.h"
#include "file_utils.h"
#include "image_utils.h"

namespace {
inline uint8_t clampByte(int v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

// Cache-coherent NV12 -> RGB888 letterbox (~1.0 ms on Cortex-A55).
// Bypasses RK3566's 32-bit RGA2 MMU (<4GB physical address limit on 4GB boards) and
// performs 2x2 luma anti-aliasing directly into the NPU zero-copy input buffer.
int nv12LetterboxToRgb888(const uint8_t *src_nv12, int raw_w, int raw_h,
                          uint8_t *dst_rgb, int dst_w, int dst_h, uint8_t bg_color,
                          letterbox_t *out_lb) {
    if (!src_nv12 || !dst_rgb || raw_w < 2 || raw_h < 2 || dst_w < 2 || dst_h < 2) {
        return -1;
    }

    const float scale_w = static_cast<float>(dst_w) / static_cast<float>(raw_w);
    const float scale_h = static_cast<float>(dst_h) / static_cast<float>(raw_h);
    const float scale = (scale_w < scale_h) ? scale_w : scale_h;

    int resize_w = (scale_w < scale_h) ? dst_w : (static_cast<int>(raw_w * scale) & ~3);
    int resize_h = (scale_w < scale_h) ? (static_cast<int>(raw_h * scale) & ~1) : dst_h;
    if (resize_w < 2) resize_w = 2;
    if (resize_h < 2) resize_h = 2;

    const int x_pad = (scale_w < scale_h) ? 0 : (((dst_w - resize_w) / 2) & ~1);
    const int y_pad = (scale_w < scale_h) ? (((dst_h - resize_h) / 2) & ~1) : 0;

    if (out_lb) {
        out_lb->scale = scale;
        out_lb->x_pad = x_pad;
        out_lb->y_pad = y_pad;
    }

    if (y_pad > 0) {
        memset(dst_rgb, bg_color, static_cast<size_t>(y_pad) * static_cast<size_t>(dst_w) * 3);
    }
    const int bottom_start = y_pad + resize_h;
    if (bottom_start < dst_h) {
        memset(dst_rgb + static_cast<size_t>(bottom_start) * static_cast<size_t>(dst_w) * 3,
               bg_color,
               static_cast<size_t>(dst_h - bottom_start) * static_cast<size_t>(dst_w) * 3);
    }

    const uint8_t *src_y = src_nv12;
    const uint8_t *src_uv = src_nv12 + static_cast<size_t>(raw_w) * static_cast<size_t>(raw_h);
    const float inv_scale = 1.0f / scale;

    std::vector<int> raw_x0_tab(resize_w);
    std::vector<int> raw_x1_tab(resize_w);
    for (int dx = 0; dx < resize_w; ++dx) {
        int rx = static_cast<int>((dx + 0.5f) * inv_scale);
        if (rx < 0) rx = 0;
        if (rx >= raw_w) rx = raw_w - 1;
        raw_x0_tab[dx] = rx;
        raw_x1_tab[dx] = (rx + 1 < raw_w) ? (rx + 1) : (raw_w - 1);
    }

    for (int dy = 0; dy < resize_h; ++dy) {
        int y0 = static_cast<int>((dy + 0.5f) * inv_scale);
        if (y0 < 0) y0 = 0;
        if (y0 >= raw_h) y0 = raw_h - 1;
        const int y1 = (y0 + 1 < raw_h) ? (y0 + 1) : (raw_h - 1);

        const uint8_t *y_row0 = src_y + static_cast<size_t>(y0) * static_cast<size_t>(raw_w);
        const uint8_t *y_row1 = src_y + static_cast<size_t>(y1) * static_cast<size_t>(raw_w);
        const uint8_t *uv_row = src_uv + static_cast<size_t>(y0 >> 1) * static_cast<size_t>(raw_w);

        uint8_t *dst_row_base = dst_rgb + static_cast<size_t>(y_pad + dy) * static_cast<size_t>(dst_w) * 3;
        if (x_pad > 0) {
            memset(dst_row_base, bg_color, static_cast<size_t>(x_pad) * 3);
        }
        const int right_pad = dst_w - (x_pad + resize_w);
        if (right_pad > 0) {
            memset(dst_row_base + static_cast<size_t>(x_pad + resize_w) * 3, bg_color, static_cast<size_t>(right_pad) * 3);
        }

        uint8_t *out = dst_row_base + static_cast<size_t>(x_pad) * 3;
        const int *x0p = raw_x0_tab.data();
        const int *x1p = raw_x1_tab.data();
        for (int dx = 0; dx < resize_w; ++dx) {
            const int x0 = x0p[dx];
            const int x1 = x1p[dx];
            const int Y = (static_cast<int>(y_row0[x0]) + static_cast<int>(y_row0[x1]) +
                           static_cast<int>(y_row1[x0]) + static_cast<int>(y_row1[x1]) + 2) >> 2;
            const int uv_idx = x0 & ~1;
            const int D = static_cast<int>(uv_row[uv_idx]) - 128;
            const int E = static_cast<int>(uv_row[uv_idx + 1]) - 128;
            const int C = Y - 16;

            out[0] = clampByte((298 * C + 409 * E + 128) >> 8);
            out[1] = clampByte((298 * C - 100 * D - 208 * E + 128) >> 8);
            out[2] = clampByte((298 * C + 516 * D + 128) >> 8);
            out += 3;
        }
    }
    return 0;
}

inline void syncDmaBuf(int fd, uint64_t flags) {
    if (fd >= 0) {
        struct dma_buf_sync sync = { flags };
        ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);
    }
}

// Allocate physically contiguous <4GB CPU-cacheable DMA-BUF from /dev/dma_heap/default-cma.
// NEVER fall back to /dev/dma_heap/system for non-IOMMU RKNPU (scattered SG pages would corrupt memory!).
bool allocCmaCacheableDmaBuf(size_t req_size, int *out_fd, void **out_virt, size_t *out_aligned_size) {
    *out_fd = -1;
    *out_virt = nullptr;
    *out_aligned_size = 0;
    if (req_size == 0) {
        return false;
    }

    const size_t aligned_size = (req_size + 4095ULL) & ~4095ULL;
    int heap_fd = open("/dev/dma_heap/default-cma", O_RDWR | O_CLOEXEC);
    if (heap_fd < 0) {
        return false;
    }

    struct dma_heap_allocation_data alloc_data;
    memset(&alloc_data, 0, sizeof(alloc_data));
    alloc_data.len = aligned_size;
    alloc_data.fd_flags = O_RDWR | O_CLOEXEC;

    int rc = ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &alloc_data);
    close(heap_fd);
    if (rc != 0 || alloc_data.fd < 0) {
        return false;
    }

    int buf_fd = static_cast<int>(alloc_data.fd);
    void *virt = mmap(nullptr, aligned_size, PROT_READ | PROT_WRITE, MAP_SHARED, buf_fd, 0);
    if (virt == MAP_FAILED || virt == nullptr) {
        close(buf_fd);
        return false;
    }

    *out_fd = buf_fd;
    *out_virt = virt;
    *out_aligned_size = aligned_size;
    return true;
}
} // namespace

int init_yolov8_model(const char *model_path, rknn_app_context_t *app_ctx) {
    int ret;
    int model_len = 0;
    char *model;
    rknn_context ctx = 0;

    // Load RKNN Model
    model_len = read_data_from_file(model_path, &model);
    if (model == NULL) {
        printf("load_model fail!\n");
        return -1;
    }

    ret = rknn_init(&ctx, model, model_len, 0, NULL);
    free(model);
    if (ret < 0) {
        printf("rknn_init fail! ret=%d\n", ret);
        return -1;
    }

    // Get Model Input Output Number
    rknn_input_output_num io_num;
    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC) {
        printf("rknn_query fail! ret=%d\n", ret);
        return -1;
    }
    // Get Model Input Info
    rknn_tensor_attr input_native_attrs[io_num.n_input];
    memset(input_native_attrs, 0, sizeof(input_native_attrs));
    for (int i = 0; i < io_num.n_input; i++) {
        input_native_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_NATIVE_INPUT_ATTR, &(input_native_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            printf("rknn_query fail! ret=%d\n", ret);
            return -1;
        }
    }

    // default input type is int8 (normalize and quantize need compute in outside)
    // if set uint8, will fuse normalize and quantize to npu
    input_native_attrs[0].type = RKNN_TENSOR_UINT8;
    app_ctx->input_mems[0] = rknn_create_mem(ctx, input_native_attrs[0].size_with_stride);

    // Set input tensor memory
    ret = rknn_set_io_mem(ctx, app_ctx->input_mems[0], &input_native_attrs[0]);
    if (ret < 0) {
        printf("input_mems rknn_set_io_mem fail! ret=%d\n", ret);
        return -1;
    }
    app_ctx->input_rga_handle = 0;
    if (app_ctx->input_mems[0] != nullptr && app_ctx->input_mems[0]->fd > 0) {
        rga_buffer_handle_t h = importbuffer_fd(
            app_ctx->input_mems[0]->fd, static_cast<int>(input_native_attrs[0].size_with_stride));
        if (h != 0) {
            app_ctx->input_rga_handle = static_cast<unsigned int>(h);
        }
    }

    // Get Model Output Info
    rknn_tensor_attr output_native_attrs[io_num.n_output];
    memset(output_native_attrs, 0, sizeof(output_native_attrs));
    for (int i = 0; i < io_num.n_output; i++) {
        output_native_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_NATIVE_OUTPUT_ATTR, &(output_native_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            printf("rknn_query fail! ret=%d\n", ret);
            return -1;
        }
    }

    // Set output tensor memory: prefer /dev/dma_heap/default-cma (physically contiguous <4GB + CPU cacheable)
    // so post_process reads native NC1HWC2 outputs directly without 17-21ms uncached memcpy.
    for (int i = 0; i < 9; ++i) {
        app_ctx->output_cma_fds[i] = -1;
        app_ctx->output_cma_virts[i] = nullptr;
        app_ctx->output_cma_sizes[i] = 0;
    }
    uint32_t cma_out_cnt = 0;
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
        bool bound_cma = false;
        if (i < 9) {
            int cma_fd = -1;
            void *cma_virt = nullptr;
            size_t cma_size = 0;
            if (allocCmaCacheableDmaBuf(output_native_attrs[i].size_with_stride, &cma_fd, &cma_virt, &cma_size)) {
                rknn_tensor_mem *mem = rknn_create_mem_from_fd(
                    ctx, cma_fd, cma_virt, output_native_attrs[i].size_with_stride, 0);
                if (mem != nullptr) {
                    ret = rknn_set_io_mem(ctx, mem, &output_native_attrs[i]);
                    if (ret >= 0) {
                        app_ctx->output_mems[i] = mem;
                        app_ctx->output_cma_fds[i] = cma_fd;
                        app_ctx->output_cma_virts[i] = cma_virt;
                        app_ctx->output_cma_sizes[i] = cma_size;
                        // Flush any initial zero-fill dirty cache lines now that rknpu attachment is mapped
                        syncDmaBuf(cma_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
                        syncDmaBuf(cma_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
                        bound_cma = true;
                        cma_out_cnt++;
                    } else {
                        rknn_destroy_mem(ctx, mem);
                    }
                }
                if (!bound_cma) {
                    munmap(cma_virt, cma_size);
                    close(cma_fd);
                }
            }
        }
        if (!bound_cma) {
            app_ctx->output_mems[i] = rknn_create_mem(ctx, output_native_attrs[i].size_with_stride);
            ret = rknn_set_io_mem(ctx, app_ctx->output_mems[i], &output_native_attrs[i]);
            if (ret < 0) {
                printf("output_mems rknn_set_io_mem fail! ret=%d\n", ret);
                return -1;
            }
        }
    }
    printf("[yolov8_zero_copy] output_mems: %u/%u using /dev/dma_heap/default-cma (cacheable <4G)\n",
           cma_out_cnt, io_num.n_output);

    // Set to context
    app_ctx->rknn_ctx = ctx;

    // TODO
    if (output_native_attrs[0].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && output_native_attrs[0].type == RKNN_TENSOR_INT8) {
        app_ctx->is_quant = true;
    } else {
        app_ctx->is_quant = false;
    }

    rknn_tensor_attr input_attrs[io_num.n_input];
    memset(input_attrs, 0, sizeof(input_attrs));
    for (int i = 0; i < io_num.n_input; i++) {
        input_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &(input_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            printf("rknn_query fail! ret=%d\n", ret);
            return -1;
        }
    }

    rknn_tensor_attr output_attrs[io_num.n_output];
    memset(output_attrs, 0, sizeof(output_attrs));
    for (int i = 0; i < io_num.n_output; i++) {
        output_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &(output_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            printf("rknn_query fail! ret=%d\n", ret);
            return -1;
        }
    }

    app_ctx->io_num = io_num;
    app_ctx->input_attrs = (rknn_tensor_attr *)malloc(io_num.n_input * sizeof(rknn_tensor_attr));
    app_ctx->output_attrs = (rknn_tensor_attr *)malloc(io_num.n_output * sizeof(rknn_tensor_attr));
    app_ctx->input_native_attrs = (rknn_tensor_attr *)malloc(io_num.n_input * sizeof(rknn_tensor_attr));
    app_ctx->output_native_attrs = (rknn_tensor_attr *)malloc(io_num.n_output * sizeof(rknn_tensor_attr));
    if (!app_ctx->input_attrs || !app_ctx->output_attrs ||
        !app_ctx->input_native_attrs || !app_ctx->output_native_attrs) {
        printf("malloc tensor attrs fail!\n");
        free(app_ctx->input_attrs);
        free(app_ctx->output_attrs);
        free(app_ctx->input_native_attrs);
        free(app_ctx->output_native_attrs);
        app_ctx->input_attrs = NULL;
        app_ctx->output_attrs = NULL;
        app_ctx->input_native_attrs = NULL;
        app_ctx->output_native_attrs = NULL;
        return -1;
    }
    memcpy(app_ctx->input_attrs, input_attrs, io_num.n_input * sizeof(rknn_tensor_attr));
    memcpy(app_ctx->output_attrs, output_attrs, io_num.n_output * sizeof(rknn_tensor_attr));
    memcpy(app_ctx->input_native_attrs, input_native_attrs, io_num.n_input * sizeof(rknn_tensor_attr));
    memcpy(app_ctx->output_native_attrs, output_native_attrs, io_num.n_output * sizeof(rknn_tensor_attr));

    if (input_attrs[0].fmt == RKNN_TENSOR_NCHW) {
        app_ctx->model_channel = input_attrs[0].dims[1];
        app_ctx->model_height = input_attrs[0].dims[2];
        app_ctx->model_width = input_attrs[0].dims[3];
    } else {
        app_ctx->model_height = input_attrs[0].dims[1];
        app_ctx->model_width = input_attrs[0].dims[2];
        app_ctx->model_channel = input_attrs[0].dims[3];
    }

    return 0;
}

int NC1HWC2_i8_to_NCHW_i8(const int8_t *src, int8_t *dst, int *dims, int channel, int h, int w, int zp, float scale) {
    (void)zp;
    (void)scale;
    int batch  = dims[0];
    int C1     = dims[1];
    int C2     = dims[4];
    int hw_src = dims[2] * dims[3];
    int hw_dst = h * w;

    for (int i = 0; i < batch; i++) {
        const int8_t *src_b = src + i * C1 * hw_src * C2;
        int8_t       *dst_b = dst + i * channel * hw_dst;

        for (int plane = 0; plane < C1; ++plane) {
            const int8_t *src_plane = src_b + plane * hw_src * C2;
            int c_base = plane * C2;
            int c_valid = channel - c_base;
            if (c_valid <= 0) break;
            if (c_valid > C2) c_valid = C2;

            // Tiled 16-element transpose: sequential reads from src_plane and 16-byte sequential writes to dst_b
            constexpr int BLK = 16;
            int8_t tile[32][BLK];
            int cur_hw = 0;
            if (C2 <= 32) {
                for (; cur_hw + BLK <= hw_dst; cur_hw += BLK) {
                    const int8_t *sp = src_plane + cur_hw * C2;
                    for (int k = 0; k < BLK; ++k) {
                        const int8_t *row = sp + k * C2;
                        for (int c = 0; c < c_valid; ++c) {
                            tile[c][k] = row[c];
                        }
                    }
                    for (int c = 0; c < c_valid; ++c) {
                        memcpy(dst_b + (c_base + c) * hw_dst + cur_hw, tile[c], BLK);
                    }
                }
            }
            for (; cur_hw < hw_dst; ++cur_hw) {
                const int8_t *row = src_plane + cur_hw * C2;
                for (int c = 0; c < c_valid; ++c) {
                    dst_b[(c_base + c) * hw_dst + cur_hw] = row[c];
                }
            }
        }
    }

    return 0;
}

int release_yolov8_model(rknn_app_context_t *app_ctx) {
    int ret;
    if (app_ctx->input_attrs != NULL) {
        free(app_ctx->input_attrs);
        app_ctx->input_attrs = NULL;
    }
    if (app_ctx->output_attrs != NULL) {
        free(app_ctx->output_attrs);
        app_ctx->output_attrs = NULL;
    }
    if (app_ctx->input_native_attrs != NULL) {
        free(app_ctx->input_native_attrs);
        app_ctx->input_native_attrs = NULL;
    }
    if (app_ctx->output_native_attrs != NULL) {
        free(app_ctx->output_native_attrs);
        app_ctx->output_native_attrs = NULL;
    }

    if (app_ctx->input_rga_handle != 0) {
        releasebuffer_handle(static_cast<rga_buffer_handle_t>(app_ctx->input_rga_handle));
        app_ctx->input_rga_handle = 0;
    }
    for (int i = 0; i < app_ctx->io_num.n_input; i++) {
        if (app_ctx->input_mems[i] != NULL) {
            ret = rknn_destroy_mem(app_ctx->rknn_ctx, app_ctx->input_mems[i]);
            if (ret != RKNN_SUCC) {
                printf("rknn_destroy_mem fail! ret=%d\n", ret);
                return -1;
            }
        }
    }
    for (int i = 0; i < app_ctx->io_num.n_output; i++) {
        if (app_ctx->output_mems[i] != NULL) {
            ret = rknn_destroy_mem(app_ctx->rknn_ctx, app_ctx->output_mems[i]);
            app_ctx->output_mems[i] = NULL;
            if (ret != RKNN_SUCC) {
                printf("rknn_destroy_mem fail! ret=%d\n", ret);
            }
        }
        if (i < 9) {
            if (app_ctx->output_cma_virts[i] != NULL && app_ctx->output_cma_sizes[i] > 0) {
                munmap(app_ctx->output_cma_virts[i], app_ctx->output_cma_sizes[i]);
                app_ctx->output_cma_virts[i] = NULL;
                app_ctx->output_cma_sizes[i] = 0;
            }
            if (app_ctx->output_cma_fds[i] >= 0) {
                close(app_ctx->output_cma_fds[i]);
                app_ctx->output_cma_fds[i] = -1;
            }
        }
    }
    if (app_ctx->rknn_ctx != 0) {
        ret = rknn_destroy(app_ctx->rknn_ctx);
        if (ret != RKNN_SUCC) {
            printf("rknn_destroy fail! ret=%d\n", ret);
            return -1;
        }
        app_ctx->rknn_ctx = 0;

    }
    return 0;
}

int inference_yolov8_model(rknn_app_context_t *app_ctx, image_buffer_t *img, object_detect_result_list *od_results) {
    int ret = 0;
    using prof_clock = std::chrono::steady_clock;
    auto prof_t0 = prof_clock::now();
    prof_clock::time_point prof_t1 = prof_t0, prof_t2 = prof_t0, prof_t3 = prof_t0, prof_t4 = prof_t0;
    letterbox_t letter_box;
    const float nms_threshold = NMS_THRESH;
    const float box_conf_threshold = BOX_THRESH;
    int bg_color = 114;

    if ((!app_ctx) || !(img) || (!od_results) || !app_ctx->input_mems[0] || !app_ctx->input_mems[0]->virt_addr) {
        return -1;
    }

    memset(od_results, 0x00, sizeof(*od_results));
    memset(&letter_box, 0, sizeof(letterbox_t));

    // Pre-process: prefer hardware RGA2 directly into NPU DMA-BUF fd; fallback to CPU letterbox if RGA2 fails
    {
        image_buffer_t dst_img;
        memset(&dst_img, 0, sizeof(image_buffer_t));
        dst_img.width = app_ctx->model_width;
        dst_img.height = app_ctx->model_height;
        dst_img.format = IMAGE_FORMAT_RGB888;
        dst_img.size = get_image_size(&dst_img);

        const bool direct_npu_dma = (app_ctx->input_mems[0]->fd > 0 &&
                                     app_ctx->input_mems[0]->size >= static_cast<uint32_t>(dst_img.size) &&
                                     app_ctx->input_native_attrs[0].w_stride == static_cast<uint32_t>(app_ctx->model_width));
        if (direct_npu_dma) {
            dst_img.fd = app_ctx->input_mems[0]->fd;
            dst_img.rga_handle = app_ctx->input_rga_handle;
            dst_img.virt_addr = static_cast<unsigned char *>(app_ctx->input_mems[0]->virt_addr);
            ret = convert_image_with_letterbox(img, &dst_img, &letter_box, bg_color);
            // Note: RGA2 hardware writes directly via DMA into uncached input_mems[0]
            // (and initial 114 border fill already synced in convert_image_rga); no per-frame CPU cache clean needed.
        } else {
            ret = -1;
        }

        if (ret < 0) {
            const size_t rgb_bytes = static_cast<size_t>(app_ctx->model_width) * static_cast<size_t>(app_ctx->model_height) * 3;
            thread_local std::vector<uint8_t> cached_rgb;
            if (cached_rgb.size() < rgb_bytes) {
                cached_rgb.resize(rgb_bytes);
            }
            if (img->format == IMAGE_FORMAT_YUV420SP_NV12 &&
                app_ctx->input_native_attrs[0].w_stride == static_cast<uint32_t>(app_ctx->model_width)) {
                ret = nv12LetterboxToRgb888(
                    static_cast<const uint8_t *>(img->virt_addr),
                    img->width,
                    img->height,
                    cached_rgb.data(),
                    app_ctx->model_width,
                    app_ctx->model_height,
                    static_cast<uint8_t>(bg_color),
                    &letter_box);
                if (ret < 0) return -1;
                memcpy(app_ctx->input_mems[0]->virt_addr, cached_rgb.data(), rgb_bytes);
                rknn_mem_sync(app_ctx->rknn_ctx, app_ctx->input_mems[0], RKNN_MEMORY_SYNC_TO_DEVICE);
            } else {
                dst_img.fd = -1;
                dst_img.virt_addr = cached_rgb.data();
                ret = convert_image_with_letterbox(img, &dst_img, &letter_box, bg_color);
                if (ret < 0) return -1;
                memcpy(app_ctx->input_mems[0]->virt_addr, dst_img.virt_addr, dst_img.size);
                rknn_mem_sync(app_ctx->rknn_ctx, app_ctx->input_mems[0], RKNN_MEMORY_SYNC_TO_DEVICE);
            }
        }
    }

    prof_t1 = prof_clock::now();
    // Run
    ret = rknn_run(app_ctx->rknn_ctx, nullptr);
    prof_t2 = prof_clock::now();
    if (ret < 0) {
        printf("rknn_run fail! ret=%d\n", ret);
        return -1;
    }

    // Zero-copy output:
    // - Cacheable /dev/dma_heap/default-cma buffers: DMA_BUF_SYNC_START|READ invalidates ARM64 D-cache,
    //   then post_process reads native NC1HWC2 directly with zero memcpy.
    // - Fallback (rknn_create_mem uncached): skip box_tensor memcpy, block-memcpy score/score_sum into RAM.
    rknn_output outputs[app_ctx->io_num.n_output];
    memset(outputs, 0, sizeof(outputs));
    thread_local std::vector<std::vector<int8_t>> tl_out_bufs;
    if (tl_out_bufs.size() < app_ctx->io_num.n_output) {
        tl_out_bufs.resize(app_ctx->io_num.n_output);
    }
    const uint32_t n_out = app_ctx->io_num.n_output;
    const uint32_t out_per_branch = (n_out > 0 && (n_out % 3 == 0)) ? (n_out / 3) : 0;
    for (uint32_t i = 0; i < n_out; i++) {
        if (app_ctx->is_quant) {
            outputs[i].size = app_ctx->output_native_attrs[i].n_elems * sizeof(int8_t);
            const bool is_cma_cacheable = (i < 9 && app_ctx->output_cma_fds[i] >= 0);
            if (is_cma_cacheable) {
                syncDmaBuf(app_ctx->output_cma_fds[i], DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
                outputs[i].buf = app_ctx->output_mems[i]->virt_addr;
            } else {
                rknn_mem_sync(app_ctx->rknn_ctx, app_ctx->output_mems[i], RKNN_MEMORY_SYNC_FROM_DEVICE);
                const bool is_nc1hwc2 = (app_ctx->output_native_attrs[i].fmt == RKNN_TENSOR_NC1HWC2);
                const uint32_t sub = (out_per_branch > 0) ? (i % out_per_branch) : 99;
                const bool skip_memcpy = is_nc1hwc2 && (sub == 0);
                if (skip_memcpy) {
                    outputs[i].buf = app_ctx->output_mems[i]->virt_addr;
                } else {
                    if (tl_out_bufs[i].size() < outputs[i].size) {
                        tl_out_bufs[i].resize(outputs[i].size);
                    }
                    memcpy(tl_out_bufs[i].data(), app_ctx->output_mems[i]->virt_addr, outputs[i].size);
                    outputs[i].buf = tl_out_bufs[i].data();
                }
            }
        } else {
            printf("Currently zero copy does not support fp16!\n");
            ret = -1;
            goto out;
        }
    }
    prof_t3 = prof_clock::now();
    // Post Process
    post_process(app_ctx, outputs, &letter_box, box_conf_threshold, nms_threshold, od_results);
    for (uint32_t i = 0; i < n_out && i < 9; i++) {
        if (app_ctx->output_cma_fds[i] >= 0) {
            syncDmaBuf(app_ctx->output_cma_fds[i], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
        }
    }
    {
        prof_t4 = prof_clock::now();
        static std::atomic<int> s_prof_cnt{0};
        if ((s_prof_cnt.fetch_add(1) % 100) == 0 && access("/tmp/yolo_prof", F_OK) == 0) {
            auto ms = [](prof_clock::time_point a, prof_clock::time_point b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            printf("[YoloProf] letterbox+sync=%.2f rknn_run=%.2f layout_cvt=%.2f post=%.2f total=%.2f ms\n",
                   ms(prof_t0, prof_t1), ms(prof_t1, prof_t2), ms(prof_t2, prof_t3), ms(prof_t3, prof_t4), ms(prof_t0, prof_t4));
            fflush(stdout);
        }
    }

out:
    return ret;
}