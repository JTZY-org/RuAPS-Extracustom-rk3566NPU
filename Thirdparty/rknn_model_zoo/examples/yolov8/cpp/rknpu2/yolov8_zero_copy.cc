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
#include <algorithm>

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

    // Set output tensor memory
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
        app_ctx->output_mems[i] = rknn_create_mem(ctx, output_native_attrs[i].size_with_stride);
        ret = rknn_set_io_mem(ctx, app_ctx->output_mems[i], &output_native_attrs[i]);
        if (ret < 0) {
            printf("output_mems rknn_set_io_mem fail! ret=%d\n", ret);
            return -1;
        }
    }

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
    int batch  = dims[0];
    int C1     = dims[1];
    int C2     = dims[4];
    int hw_src = dims[2] * dims[3];
    int hw_dst = h * w;
    
    for (int i = 0; i < batch; i++) {
        const int8_t *src_b = src + i * C1 * hw_src * C2;
        int8_t        *dst_b = dst + i * channel * hw_dst;
        
        for (int plane = 0; plane < C1; ++plane) {
            const int8_t *src_plane = src_b + plane * hw_src * C2;
            int c_base = plane * C2;
            
            for (int offset = 0; offset < C2; ++offset) {
                int c = c_base + offset;
                if (c >= channel) {
                    continue;
                }
                
                const int8_t *src_bc = src_plane + offset;
                int8_t *dst_bc = dst_b + c * hw_dst;
                
                for (int cur_hw = 0; cur_hw < hw_dst; ++cur_hw) {
                    dst_bc[cur_hw] = src_bc[C2 * cur_hw];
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
            if (ret != RKNN_SUCC) {
                printf("rknn_destroy_mem fail! ret=%d\n", ret);
                return -1;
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
    letterbox_t letter_box;
    const float nms_threshold = NMS_THRESH;
    const float box_conf_threshold = BOX_THRESH;
    int bg_color = 114;

    if ((!app_ctx) || !(img) || (!od_results) || !app_ctx->input_mems[0] || !app_ctx->input_mems[0]->virt_addr) {
        return -1;
    }

    memset(od_results, 0x00, sizeof(*od_results));
    memset(&letter_box, 0, sizeof(letterbox_t));

    if (img->format == IMAGE_FORMAT_YUV420SP_NV12 &&
        app_ctx->input_native_attrs[0].w_stride == static_cast<uint32_t>(app_ctx->model_width)) {
        ret = nv12LetterboxToRgb888(
            static_cast<const uint8_t *>(img->virt_addr),
            img->width,
            img->height,
            static_cast<uint8_t *>(app_ctx->input_mems[0]->virt_addr),
            app_ctx->model_width,
            app_ctx->model_height,
            static_cast<uint8_t>(bg_color),
            &letter_box);
        if (ret < 0) {
            return -1;
        }
        rknn_mem_sync(app_ctx->rknn_ctx, app_ctx->input_mems[0], RKNN_MEMORY_SYNC_TO_DEVICE);
    } else {
        image_buffer_t dst_img;
        memset(&dst_img, 0, sizeof(image_buffer_t));
        dst_img.width = app_ctx->model_width;
        dst_img.height = app_ctx->model_height;
        dst_img.format = IMAGE_FORMAT_RGB888;
        dst_img.size = get_image_size(&dst_img);
        dst_img.fd = -1;
        dst_img.virt_addr = static_cast<unsigned char *>(malloc(dst_img.size));
        if (dst_img.virt_addr == NULL) {
            return -1;
        }
        ret = convert_image_with_letterbox(img, &dst_img, &letter_box, bg_color);
        if (ret < 0) {
            free(dst_img.virt_addr);
            return -1;
        }
        memcpy(app_ctx->input_mems[0]->virt_addr, dst_img.virt_addr, dst_img.size);
        rknn_mem_sync(app_ctx->rknn_ctx, app_ctx->input_mems[0], RKNN_MEMORY_SYNC_TO_DEVICE);
        free(dst_img.virt_addr);
    }

    // Run
    ret = rknn_run(app_ctx->rknn_ctx, nullptr);
    if (ret < 0) {
        printf("rknn_run fail! ret=%d\n", ret);
        return -1;
    }

    //NC1HWC2 to NCHW
    rknn_output outputs[app_ctx->io_num.n_output];
    memset(outputs, 0, sizeof(outputs));
    for (uint32_t i = 0; i < app_ctx->io_num.n_output; i++) {
        int   channel = app_ctx->output_attrs[i].dims[1];
        int   h       = app_ctx->output_attrs[i].n_dims > 2 ? app_ctx->output_attrs[i].dims[2] : 1;
        int   w       = app_ctx->output_attrs[i].n_dims > 3 ? app_ctx->output_attrs[i].dims[3] : 1;
        int   hw      = h * w;
        int   zp      = app_ctx->output_native_attrs[i].zp;
        float scale   = app_ctx->output_native_attrs[i].scale;
        if (app_ctx->is_quant) {
            rknn_mem_sync(app_ctx->rknn_ctx, app_ctx->output_mems[i], RKNN_MEMORY_SYNC_FROM_DEVICE);
            outputs[i].size = app_ctx->output_native_attrs[i].n_elems * sizeof(int8_t);
            outputs[i].buf = (int8_t *)malloc(outputs[i].size);
            if (outputs[i].buf == NULL) {
                printf("malloc output buffer %u fail!\n", i);
                ret = -1;
                goto out;
            }
            if (app_ctx->output_native_attrs[i].fmt == RKNN_TENSOR_NC1HWC2) {
                // NPU memory is uncached. Copying it to a cacheable CPU memory first via block memcpy
                // avoids massive CPU cache-miss stalls when reading strided NC1HWC2 bytes.
                int8_t *cached_temp = (int8_t *)malloc(outputs[i].size);
                if (cached_temp == NULL) {
                    printf("malloc cached_temp %u fail!\n", i);
                    ret = -1;
                    goto out;
                }
                memcpy(cached_temp, app_ctx->output_mems[i]->virt_addr, outputs[i].size);
                
                NC1HWC2_i8_to_NCHW_i8(cached_temp, (int8_t *)outputs[i].buf,
                                      (int *)app_ctx->output_native_attrs[i].dims, channel, h, w, zp, scale);
                
                free(cached_temp);
            } else {
                memcpy(outputs[i].buf, app_ctx->output_mems[i]->virt_addr, outputs[i].size);
            }
        } else {
            printf("Currently zero copy does not support fp16!\n");
            ret = -1;
            goto out;
        }
    }
    // Post Process
    post_process(app_ctx, outputs, &letter_box, box_conf_threshold, nms_threshold, od_results);

out:
    for (uint32_t i = 0; i < app_ctx->io_num.n_output; i++) {
        if (outputs[i].buf != NULL) {
            free(outputs[i].buf);
            outputs[i].buf = NULL;
        }
    }

    return ret;
}