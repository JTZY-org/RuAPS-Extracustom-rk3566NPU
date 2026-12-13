// RKNN YOLOv8 推理库

#include <cctype>
#include <cerrno>
#include <chrono>
#include <sys/resource.h>
#include <pthread.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include <unistd.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <algorithm>

#include "im2d.hpp"
#include "yolov8.h"
#include "postprocess.h"
#include "yolo_npu.h"

extern "C" {
#include "image_drawing.h"
#include "image_utils.h"
}

struct YoloNpuHandle {
    rknn_app_context_t rknn_ctx[2];
    std::thread worker_threads[2];
    bool worker_busy[2];
    bool worker_running[2];
    int worker_buffer_idx[2];
    uint64_t worker_frame_seq[2];
    uint64_t next_frame_seq;
    uint64_t last_delivered_seq;
    yolo_npu_callback_t worker_callbacks[2];
    std::mutex state_mutex;
    std::mutex callback_mutex;
    std::condition_variable worker_cv[2];

    uint8_t* frame_buffers[3];
    int frame_fds[3];
    size_t frame_alloc_sizes[3];
    rga_buffer_handle_t frame_rga_handles[3];
    bool frame_is_dmabuf[3];
    size_t frame_buffer_size;
    int frame_width;
    int frame_height;
    int write_buffer_idx;

    static void syncDmaBufWriteStart(int fd) {
        if (fd >= 0) {
            struct dma_buf_sync sync = { DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE };
            ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);
        }
    }

    static void syncDmaBufWriteEnd(int fd) {
        if (fd >= 0) {
            struct dma_buf_sync sync = { DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE };
            ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);
        }
    }

    void freeFrameBuffer(int idx) {
        if (idx < 0 || idx >= 3) return;
        if (frame_rga_handles[idx] != 0) {
            releasebuffer_handle(frame_rga_handles[idx]);
            frame_rga_handles[idx] = 0;
        }
        if (frame_is_dmabuf[idx]) {
            if (frame_buffers[idx] != nullptr && frame_alloc_sizes[idx] > 0) {
                munmap(frame_buffers[idx], frame_alloc_sizes[idx]);
            }
            if (frame_fds[idx] >= 0) {
                close(frame_fds[idx]);
            }
        } else if (frame_buffers[idx] != nullptr) {
            free(frame_buffers[idx]);
        }
        frame_buffers[idx] = nullptr;
        frame_fds[idx] = -1;
        frame_alloc_sizes[idx] = 0;
        frame_is_dmabuf[idx] = false;
    }

    bool allocFrameBufferUnder4G(int idx, size_t size) {
        freeFrameBuffer(idx);
        const size_t aligned_size = (size + 4095ULL) & ~4095ULL;
        // Prefer /dev/dma_heap/system (<4GB via kernel __GFP_DMA, CPU-cacheable, RGA2 MMU supports SG pages, zero CMA usage),
        // then fall back to /dev/dma_heap/default-cma, and finally posix_memalign.
        const char* heaps[] = {
            "/dev/dma_heap/system",
            "/dev/dma_heap/default-cma",
        };
        for (const char* heapPath : heaps) {
            int heapFd = open(heapPath, O_RDWR | O_CLOEXEC);
            if (heapFd < 0) {
                continue;
            }
            struct dma_heap_allocation_data allocData;
            std::memset(&allocData, 0, sizeof(allocData));
            allocData.len = aligned_size;
            allocData.fd_flags = O_RDWR | O_CLOEXEC;
            int rc = ioctl(heapFd, DMA_HEAP_IOCTL_ALLOC, &allocData);
            close(heapFd);
            if (rc != 0 || allocData.fd < 0) {
                continue;
            }
            int bufFd = static_cast<int>(allocData.fd);
            void* virt = mmap(nullptr, aligned_size, PROT_READ | PROT_WRITE, MAP_SHARED, bufFd, 0);
            if (virt == MAP_FAILED || virt == nullptr) {
                close(bufFd);
                continue;
            }
            // Keep a persistent RGA import handle so the dma-buf attachment remains mapped
            // and DMA_BUF_IOCTL_SYNC(END|WRITE) reliably triggers dcache_clean_poc() before RGA DMA.
            rga_buffer_handle_t rgaHandle = importbuffer_fd(bufFd, static_cast<int>(size));
            if (rgaHandle == 0) {
                munmap(virt, aligned_size);
                close(bufFd);
                continue;
            }
            frame_buffers[idx] = static_cast<uint8_t*>(virt);
            frame_fds[idx] = bufFd;
            frame_alloc_sizes[idx] = aligned_size;
            frame_rga_handles[idx] = rgaHandle;
            frame_is_dmabuf[idx] = true;
            return true;
        }

        if (posix_memalign(reinterpret_cast<void**>(&frame_buffers[idx]), 4096, size) == 0 &&
            frame_buffers[idx] != nullptr) {
            frame_fds[idx] = -1;
            frame_alloc_sizes[idx] = size;
            frame_rga_handles[idx] = 0;
            frame_is_dmabuf[idx] = false;
            return true;
        }
        frame_buffers[idx] = nullptr;
        return false;
    }

    void worker_thread_func(int id) {
        // Drop CFS priority below host mpp_h264e (nice 0) so NPU/postprocess never starves 90Hz encoding
        setpriority(PRIO_PROCESS, 0, 10);
        pthread_setname_np(pthread_self(), id == 0 ? "uapp_yolo0" : "uapp_yolo1");
        while (true) {
            int bufIdx = -1;
            int bufFd = -1;
            rga_buffer_handle_t bufRgaHandle = 0;
            uint8_t* bufPtr = nullptr;
            int localWidth = 0;
            int localHeight = 0;
            uint64_t localSeq = 0;
            size_t localBufSize = 0;
            yolo_npu_callback_t callback;

            {
                std::unique_lock<std::mutex> lock(state_mutex);
                worker_cv[id].wait(lock, [this, id] { return worker_busy[id] || !worker_running[id]; });
                if (!worker_running[id]) {
                    break;
                }
                bufIdx = worker_buffer_idx[id];
                if (bufIdx >= 0 && bufIdx < 3) {
                    bufPtr = frame_buffers[bufIdx];
                    bufFd = frame_fds[bufIdx];
                    bufRgaHandle = frame_rga_handles[bufIdx];
                }
                localWidth = frame_width;
                localHeight = frame_height;
                localSeq = worker_frame_seq[id];
                localBufSize = frame_buffer_size;
                callback = std::move(worker_callbacks[id]);
            }

            // RAII guard ensures worker_busy[id] is ALWAYS reset even if an exception is thrown
            struct BusyResetGuard {
                YoloNpuHandle* self;
                int wid;
                ~BusyResetGuard() {
                    std::lock_guard<std::mutex> lock(self->state_mutex);
                    self->worker_busy[wid] = false;
                }
            } busyGuard{this, id};

            try {
                if (bufPtr != nullptr && localWidth >= 2 && localHeight >= 2 && localBufSize > 0) {
                    image_buffer_t img {};
                    img.width = localWidth;
                    img.height = localHeight;
                    img.height_stride = localHeight;
                    img.format = IMAGE_FORMAT_YUV420SP_NV12;
                    img.size = static_cast<int>(localBufSize);
                    img.fd = bufFd;
                    img.rga_handle = static_cast<unsigned int>(bufRgaHandle);
                    img.virt_addr = bufPtr;
                    img.width_stride = localWidth;

                    object_detect_result_list od_results {};
                    if (inference_yolov8_model(&rknn_ctx[id], &img, &od_results) == 0) {
                        if (callback) {
                            yolo_image_info_t info;
                            std::memset(&info, 0, sizeof(info));
                            info.data = bufPtr;
                            info.width = localWidth;
                            info.height = localHeight;
                            info.count = od_results.count;
                            if (info.count < 0) info.count = 0;
                            if (info.count > 128) info.count = 128;

                            for (int i = 0; i < info.count; i++) {
                                object_detect_result* det = &od_results.results[i];
                                info.detections[i].x1 = det->box.left;
                                info.detections[i].y1 = det->box.top;
                                info.detections[i].x2 = det->box.right;
                                info.detections[i].y2 = det->box.bottom;
                                info.detections[i].cls_id = det->cls_id;
                                info.detections[i].prob = det->prop;
                            }
                            // Guarantee strictly monotonic frame order so dual NPU workers never invert Kalman velocity
                            std::lock_guard<std::mutex> cbLock(callback_mutex);
                            if (localSeq > last_delivered_seq) {
                                last_delivered_seq = localSeq;
                                callback(info);
                            }
                        }
                    } else {
                        static std::chrono::steady_clock::time_point s_lastDetectErr = std::chrono::steady_clock::time_point::min();
                        auto now = std::chrono::steady_clock::now();
                        if (s_lastDetectErr == std::chrono::steady_clock::time_point::min() ||
                            std::chrono::duration_cast<std::chrono::seconds>(now - s_lastDetectErr).count() >= 5) {
                            s_lastDetectErr = now;
                            std::cerr << "[yolo_npu] Worker " << id << " YOLO detect failed" << std::endl;
                        }
                    }
                }
            } catch (const std::exception& e) {
                static std::chrono::steady_clock::time_point s_lastExcErr = std::chrono::steady_clock::time_point::min();
                auto now = std::chrono::steady_clock::now();
                if (s_lastExcErr == std::chrono::steady_clock::time_point::min() ||
                    std::chrono::duration_cast<std::chrono::seconds>(now - s_lastExcErr).count() >= 5) {
                    s_lastExcErr = now;
                    std::cerr << "[yolo_npu] Worker " << id << " exception: " << e.what() << std::endl;
                }
            } catch (...) {
                static std::chrono::steady_clock::time_point s_lastUnkErr = std::chrono::steady_clock::time_point::min();
                auto now = std::chrono::steady_clock::now();
                if (s_lastUnkErr == std::chrono::steady_clock::time_point::min() ||
                    std::chrono::duration_cast<std::chrono::seconds>(now - s_lastUnkErr).count() >= 5) {
                    s_lastUnkErr = now;
                    std::cerr << "[yolo_npu] Worker " << id << " unknown exception" << std::endl;
                }
            }
        }
    }
};

extern "C" YOLO_NPU_API const char* yolo_npu_api_version(void) {
    return "3";
}

extern "C" YOLO_NPU_API void* yolo_npu_create(const char* model_path, const char* labels_path) {
    if (!model_path) {
        return nullptr;
    }
    if (init_post_process(labels_path) != 0) {
        std::cerr << "yolo_npu_create: 标签文件加载失败，推理仍继续（画框文字可能显示 null）\n";
    }
    auto* h = new YoloNpuHandle();
    
    // Initialize NPU contexts
    for (int i = 0; i < 2; i++) {
        std::memset(&h->rknn_ctx[i], 0, sizeof(h->rknn_ctx[i]));
        if (init_yolov8_model(model_path, &h->rknn_ctx[i]) != 0) {
            std::cerr << "yolo_npu_create: init_yolov8_model " << i << " 失败\n";
            // Clean up already initialized contexts
            for (int j = 0; j < i; j++) {
                release_yolov8_model(&h->rknn_ctx[j]);
            }
            deinit_post_process();
            delete h;
            return nullptr;
        }
    }

    // Initialize state
    h->frame_buffer_size = 0;
    h->frame_width = 0;
    h->frame_height = 0;
    h->write_buffer_idx = 2;
    h->worker_buffer_idx[0] = 0;
    h->worker_buffer_idx[1] = 1;
    h->worker_frame_seq[0] = 0;
    h->worker_frame_seq[1] = 0;
    h->next_frame_seq = 0;
    h->last_delivered_seq = 0;
    for (int i = 0; i < 3; i++) {
        h->frame_buffers[i] = nullptr;
        h->frame_fds[i] = -1;
        h->frame_alloc_sizes[i] = 0;
        h->frame_rga_handles[i] = 0;
        h->frame_is_dmabuf[i] = false;
    }

    // Start background threads
    for (int i = 0; i < 2; i++) {
        h->worker_busy[i] = false;
        h->worker_running[i] = true;
        h->worker_threads[i] = std::thread(&YoloNpuHandle::worker_thread_func, h, i);
    }

    return h;
}

extern "C" YOLO_NPU_API void yolo_npu_destroy(void* handle) {
    if (!handle) {
        return;
    }
    auto* h = static_cast<YoloNpuHandle*>(handle);

    // Stop threads cleanly under unified state_mutex (eliminates lost wakeups)
    {
        std::lock_guard<std::mutex> lock(h->state_mutex);
        for (int i = 0; i < 2; i++) {
            h->worker_running[i] = false;
        }
    }
    for (int i = 0; i < 2; i++) {
        h->worker_cv[i].notify_all();
    }
    for (int i = 0; i < 2; i++) {
        if (h->worker_threads[i].joinable()) {
            h->worker_threads[i].join();
        }
    }

    // Free frame buffers
    for (int i = 0; i < 3; i++) {
        h->freeFrameBuffer(i);
    }

    // Release NPU models
    for (int i = 0; i < 2; i++) {
        release_yolov8_model(&h->rknn_ctx[i]);
    }
    deinit_post_process();

    delete h;
}

extern "C" YOLO_NPU_API int yolo_npu_detect(void* handle, uint8_t* nv12_data, int width, int height, yolo_image_info_t* out_info) {
    if (!handle || !nv12_data || width < 2 || height < 2 || !out_info) {
        return -1;
    }
    auto* h = static_cast<YoloNpuHandle*>(handle);
    const uint32_t cap_w = static_cast<uint32_t>(width);
    const uint32_t cap_h = static_cast<uint32_t>(height);
    const size_t frame_bytes = static_cast<size_t>(cap_w) * cap_h * 3 / 2;

    image_buffer_t img {};
    img.width = static_cast<int>(cap_w);
    img.height = static_cast<int>(cap_h);
    img.height_stride = img.height;
    img.format = IMAGE_FORMAT_YUV420SP_NV12;
    img.size = static_cast<int>(frame_bytes);
    img.fd = -1;
    img.virt_addr = nv12_data;
    img.width_stride = static_cast<int>(cap_w);

    object_detect_result_list od_results {};
    if (inference_yolov8_model(&h->rknn_ctx[0], &img, &od_results) != 0) {
        return -1;
    }

    // 填充结构化信息
    out_info->data = nv12_data;
    out_info->width = width;
    out_info->height = height;
    out_info->count = od_results.count;
    if (out_info->count > 128) out_info->count = 128;

    for (int i = 0; i < out_info->count; i++) {
        object_detect_result* det = &od_results.results[i];
        out_info->detections[i].x1 = det->box.left;
        out_info->detections[i].y1 = det->box.top;
        out_info->detections[i].x2 = det->box.right;
        out_info->detections[i].y2 = det->box.bottom;
        out_info->detections[i].cls_id = det->cls_id;
        out_info->detections[i].prob = det->prop;
    }

    return 0;
}

YOLO_NPU_API int yolo_npu_detect_async_checked(void* handle, uint8_t* nv12_data, size_t data_size, int width, int height, yolo_npu_callback_t callback) {
    if (!handle || !nv12_data || width < 2 || height < 2 ||
        (width % 2 != 0) || (height % 2 != 0) ||
        width > 4096 || height > 4096) {
        return -1;
    }
    auto* h = static_cast<YoloNpuHandle*>(handle);

    const size_t needed_size = static_cast<size_t>(width) * static_cast<size_t>(height) * 3 / 2;
    if (data_size < needed_size) {
        return -1;
    }

    // 1. Acquire state_mutex to check resolution, reallocate safely, and reserve a worker
    int target_worker = -1;
    uint8_t* write_buf = nullptr;
    int write_fd = -1;
    {
        std::lock_guard<std::mutex> lock(h->state_mutex);
        if (h->frame_width != width || h->frame_height != height) {
            // CRASH-03 fix: NEVER free frame_buffers while any worker thread is reading them!
            if (h->worker_busy[0] || h->worker_busy[1]) {
                return 0;
            }
            for (int i = 0; i < 3; i++) {
                h->freeFrameBuffer(i);
            }
            h->frame_width = width;
            h->frame_height = height;
            h->frame_buffer_size = needed_size;

            bool success = true;
            int dmabuf_cnt = 0;
            for (int i = 0; i < 3; i++) {
                if (!h->allocFrameBufferUnder4G(i, h->frame_buffer_size)) {
                    success = false;
                } else if (h->frame_is_dmabuf[i]) {
                    dmabuf_cnt++;
                }
            }
            if (!success) {
                for (int i = 0; i < 3; i++) {
                    h->freeFrameBuffer(i);
                }
                h->frame_buffer_size = 0;
                h->frame_width = 0;
                h->frame_height = 0;
                static std::chrono::steady_clock::time_point s_lastAllocErr = std::chrono::steady_clock::time_point::min();
                auto now = std::chrono::steady_clock::now();
                if (s_lastAllocErr == std::chrono::steady_clock::time_point::min() ||
                    std::chrono::duration_cast<std::chrono::seconds>(now - s_lastAllocErr).count() >= 5) {
                    s_lastAllocErr = now;
                    std::cerr << "[yolo_npu] Failed to allocate buffers" << std::endl;
                }
                return -1;
            }
            std::cout << "[yolo_npu] Allocated 3 input frame buffers (" << width << "x" << height
                      << "): " << dmabuf_cnt << "/3 <4GB DMA-BUF" << std::endl;
            h->write_buffer_idx = 2;
            h->worker_buffer_idx[0] = 0;
            h->worker_buffer_idx[1] = 1;
        }

        // Find an idle worker
        for (int i = 0; i < 2; i++) {
            if (h->worker_running[i] && !h->worker_busy[i]) {
                target_worker = i;
                break;
            }
        }
        if (target_worker == -1) {
            return 0;
        }

        write_buf = h->frame_buffers[h->write_buffer_idx];
        write_fd = h->frame_fds[h->write_buffer_idx];
        if (write_buf == nullptr) {
            return -1;
        }
    }

    // 2. Copy input frame into exclusively owned <4GB cacheable buffer and clean D-cache for RGA2 DMA (outside lock)
    if (write_fd >= 0) {
        YoloNpuHandle::syncDmaBufWriteStart(write_fd);
        std::memcpy(write_buf, nv12_data, needed_size);
        YoloNpuHandle::syncDmaBufWriteEnd(write_fd);
    } else {
        std::memcpy(write_buf, nv12_data, needed_size);
    }

    // 3. Swap buffer, assign monotonic frame sequence, mark worker busy, and wake under unified state_mutex
    {
        std::lock_guard<std::mutex> lock(h->state_mutex);
        if (!h->worker_running[target_worker] || h->worker_busy[target_worker]) {
            return 0;
        }
        std::swap(h->write_buffer_idx, h->worker_buffer_idx[target_worker]);
        h->worker_frame_seq[target_worker] = ++h->next_frame_seq;
        h->worker_callbacks[target_worker] = std::move(callback);
        h->worker_busy[target_worker] = true;
    }
    h->worker_cv[target_worker].notify_one();

    return 0;
}

YOLO_NPU_API int yolo_npu_detect_async(void* handle, uint8_t* nv12_data, int width, int height, yolo_npu_callback_t callback) {
    if (width < 2 || height < 2) {
        return -1;
    }
    const size_t assumed_size = static_cast<size_t>(width) * static_cast<size_t>(height) * 3 / 2;
    return yolo_npu_detect_async_checked(handle, nv12_data, assumed_size, width, height, std::move(callback));
}

YOLO_NPU_API bool yolo_npu_is_busy(void* handle) {
    if (!handle) return true;
    auto* h = static_cast<YoloNpuHandle*>(handle);
    std::lock_guard<std::mutex> lock(h->state_mutex);
    return h->worker_busy[0] && h->worker_busy[1];
}

extern "C" YOLO_NPU_API int yolo_npu_get_result(yolo_image_info_t* info, int index, yolo_det_t* out_det) {
    if (!info || !out_det || index < 0 || index >= info->count) {
        return -1;
    }
    *out_det = info->detections[index];
    return 0;
}

extern "C" YOLO_NPU_API int yolo_npu_run_buffer(const char* model_path, uint8_t* data, size_t size, int width, int height, const char* out_path, int save_flag, int append_flag, int draw_flag, yolo_image_info_t* out_info) {
    if (!model_path || !data || width < 2 || height < 2 || size == 0) {
        std::cerr << "yolo_npu_run_buffer: 参数无效:"
                  << " model_path=" << (model_path ? model_path : "(null)")
                  << " data=" << static_cast<const void*>(data)
                  << " size=" << size
                  << " width=" << width
                  << " height=" << height << "\n";
        if (!model_path) {
            std::cerr << "  -> model_path 为空\n";
        }
        if (!data) {
            std::cerr << "  -> data 为空，请确认 conInYOLOdata.data 已赋值\n";
        }
        if (width < 2 || height < 2) {
            std::cerr << "  -> width/height 未设置或为 0，请确认 conInYOLOdata.width/height\n";
        }
        if (size == 0) {
            std::cerr << "  -> size 为 0\n";
        }
        std::cerr << "  -> 若以上看起来正常，请检查 dlsym 函数指针类型是否与 yolo_npu.h 完全一致(含 draw_flag、size_t)\n";
        return -1;
    }

    if (out_info) {
        std::memset(out_info, 0, sizeof(*out_info));
    }

    void* handle = yolo_npu_create(model_path, nullptr);
    if (!handle) {
        std::cerr << "yolo_npu_run_buffer: yolo_npu_create 失败, model=" << model_path << "\n";
        return -1;
    }

    FILE* fp = nullptr;
    if (save_flag && out_path) {
        fp = std::fopen(out_path, append_flag ? "ab" : "wb");
        if (!fp) {
            std::cerr << "yolo_npu_run_buffer: 无法打开输出文件 " << out_path
                      << " (" << std::strerror(errno) << ")\n";
            yolo_npu_destroy(handle);
            return -1;
        }
    } else if (save_flag) {
        std::cerr << "yolo_npu_run_buffer: save_flag=1 但 out_path 为空\n";
    }

    const size_t frame_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 3 / 2;
    if (frame_bytes == 0 || size < frame_bytes) {
        std::cerr << "yolo_npu_run_buffer: 缓冲区过小 size=" << size
                  << " 需要至少 NV12 一帧 " << frame_bytes
                  << " (width=" << width << " height=" << height << ")\n";
        if (fp) {
            std::fclose(fp);
        }
        yolo_npu_destroy(handle);
        return -1;
    }

    const size_t n_frames = size / frame_bytes;
    if (size % frame_bytes != 0) {
        std::cerr << "yolo_npu_run_buffer: 警告 size=" << size
                  << " 不是帧大小 " << frame_bytes << " 的整数倍，仅处理前 " << n_frames << " 帧\n";
    }
    int ret = 0;

    for (size_t i = 0; i < n_frames; i++) {
        uint8_t* frame_ptr = data + i * frame_bytes;
        yolo_image_info_t info;
        if (yolo_npu_detect(handle, frame_ptr, width, height, &info) != 0) {
            ret = -1;
            break;
        }

        // 如果外部需要结构体信息，将最后一帧的结果拷贝出去
        if (out_info) {
            *out_info = info;
        }

        if (draw_flag) {
            image_buffer_t img {};
            img.width = width;
            img.height = height;
            img.height_stride = height;
            img.format = IMAGE_FORMAT_YUV420SP_NV12;
            img.size = static_cast<int>(frame_bytes);
            img.fd = -1;
            img.virt_addr = frame_ptr;
            img.width_stride = width;

            char text[256];
            for (int j = 0; j < info.count; j++) {
                yolo_det_t* det = &info.detections[j];
                draw_rectangle(&img, det->x1, det->y1, det->x2 - det->x1, det->y2 - det->y1, COLOR_BLUE, 2);
                std::snprintf(text, sizeof(text), "%s %.0f%%", coco_cls_to_name(det->cls_id), det->prob * 100.f);
                draw_text(&img, text, det->x1, det->y1 - 12, COLOR_RED, 10);
            }
        }

        if (save_flag && fp) {
            if (std::fwrite(frame_ptr, 1, frame_bytes, fp) != frame_bytes) {
                ret = -1;
                break;
            }
        }
    }

    if (fp) std::fclose(fp);
    yolo_npu_destroy(handle);
    return ret;
}
