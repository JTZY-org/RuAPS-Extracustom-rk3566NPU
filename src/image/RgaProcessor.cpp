#include "RgaProcessor.hpp"
#include "src/config.hpp"
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>

RgaProcessor::RgaProcessor()
    : m_width(0),
      m_height(0),
      m_pixFormat(0),
      m_directSrcDmabufSupported(true),
      m_srcStagingFd(-1),
      m_srcStagingBuffer(nullptr),
      m_srcStagingRgaHandle(0),
      m_frameBufferSize(0),
      m_frameDmaFd(-1),
      m_frameBuffer(nullptr),
      m_dstRgaHandle(0),
      m_bgrBufferSize(0),
      m_bgrDmaFd(-1),
      m_bgrBuffer(nullptr),
      m_bgrRgaHandle(0),
      m_lastRotationAngle(180)
{
}

RgaProcessor::~RgaProcessor()
{
    cleanup();
}

void RgaProcessor::syncDmaBufWriteStart(int fd)
{
    if (fd >= 0)
    {
        struct dma_buf_sync sync = {DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE};
        ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);
    }
}

void RgaProcessor::syncDmaBufWriteEnd(int fd)
{
    if (fd >= 0)
    {
        struct dma_buf_sync sync = {DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE};
        ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);
    }
}

void RgaProcessor::syncDmaBufRead(int fd)
{
    if (fd >= 0)
    {
        struct dma_buf_sync syncStart = {DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ};
        struct dma_buf_sync syncEnd = {DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ};
        ioctl(fd, DMA_BUF_IOCTL_SYNC, &syncStart);
        ioctl(fd, DMA_BUF_IOCTL_SYNC, &syncEnd);
    }
}

bool RgaProcessor::allocDmaBufUnder4G(size_t size, int &outFd, uint8_t *&outVirt, rga_buffer_handle_t &outHandle)
{
    outFd = -1;
    outVirt = nullptr;
    outHandle = 0;

    const size_t alignedSize = (size + 4095ULL) & ~4095ULL;
    // Try default-cma first (physically contiguous @ 0xe8000000 <4GB), then ZONE_DMA-patched system heaps
    const char *heaps[] = {
        "/dev/dma_heap/default-cma",
        "/dev/dma_heap/system",
        "/dev/dma_heap/system-uncached",
    };

    for (const char *heapPath : heaps)
    {
        int heapFd = open(heapPath, O_RDWR | O_CLOEXEC);
        if (heapFd < 0)
        {
            continue;
        }

        struct dma_heap_allocation_data allocData;
        std::memset(&allocData, 0, sizeof(allocData));
        allocData.len = alignedSize;
        allocData.fd_flags = O_RDWR | O_CLOEXEC;

        int rc = ioctl(heapFd, DMA_HEAP_IOCTL_ALLOC, &allocData);
        close(heapFd);
        if (rc != 0 || allocData.fd < 0)
        {
            continue;
        }

        int bufFd = static_cast<int>(allocData.fd);
        void *mapPtr = mmap(nullptr, alignedSize, PROT_READ | PROT_WRITE, MAP_SHARED, bufFd, 0);
        if (mapPtr == MAP_FAILED || mapPtr == nullptr)
        {
            close(bufFd);
            continue;
        }

        rga_buffer_handle_t rgaHandle = importbuffer_fd(bufFd, static_cast<int>(size));
        if (rgaHandle == 0)
        {
            munmap(mapPtr, alignedSize);
            close(bufFd);
            continue;
        }

        outFd = bufFd;
        outVirt = static_cast<uint8_t *>(mapPtr);
        outHandle = rgaHandle;
        return true;
    }

    return false;
}

void RgaProcessor::freeDmaBuf(int &fd, uint8_t *&virt, size_t size, rga_buffer_handle_t &handle)
{
    if (handle != 0)
    {
        releasebuffer_handle(handle);
        handle = 0;
    }
    if (virt != nullptr && size > 0)
    {
        const size_t alignedSize = (size + 4095ULL) & ~4095ULL;
        munmap(virt, alignedSize);
        virt = nullptr;
    }
    if (fd >= 0)
    {
        close(fd);
        fd = -1;
    }
}

bool RgaProcessor::initialize(int width, int height, unsigned int pixFormat)
{
    cleanup();

    if (width < 2 || height < 2 || (width % 2 != 0) || (height % 2 != 0) || width > 4096 || height > 4096)
    {
        return false;
    }

    m_width = width;
    m_height = height;
    m_pixFormat = pixFormat;
    m_directSrcDmabufSupported = true;

    m_frameBufferSize = static_cast<size_t>(m_width) * static_cast<size_t>(m_height) * 3 / 2;
    m_bgrBufferSize = static_cast<size_t>(m_width) * static_cast<size_t>(m_height) * 3;

    if (!allocDmaBufUnder4G(m_frameBufferSize, m_srcStagingFd, m_srcStagingBuffer, m_srcStagingRgaHandle) ||
        !allocDmaBufUnder4G(m_frameBufferSize, m_frameDmaFd, m_frameBuffer, m_dstRgaHandle) ||
        !allocDmaBufUnder4G(m_bgrBufferSize, m_bgrDmaFd, m_bgrBuffer, m_bgrRgaHandle))
    {
        std::cerr << "[RgaProcessor] Failed to allocate <4GB DMA-BUF pools for RGA2!" << std::endl;
        cleanup();
        return false;
    }

    std::cout << "[RgaProcessor] Initialized <4GB DMA-BUF RGA2 pipeline (" << m_width << "x" << m_height << ")" << std::endl;
    return true;
}

void RgaProcessor::cleanup()
{
    freeDmaBuf(m_bgrDmaFd, m_bgrBuffer, m_bgrBufferSize, m_bgrRgaHandle);
    m_bgrBufferSize = 0;

    freeDmaBuf(m_frameDmaFd, m_frameBuffer, m_frameBufferSize, m_dstRgaHandle);
    freeDmaBuf(m_srcStagingFd, m_srcStagingBuffer, m_frameBufferSize, m_srcStagingRgaHandle);
    m_frameBufferSize = 0;
}

uint8_t *RgaProcessor::rotate180(const V4L2Tools::V4l2Data &srcFrame)
{
    return rotateFrame(srcFrame, 180);
}

uint8_t *RgaProcessor::rotateFrame(const V4L2Tools::V4l2Data &srcFrame, int angle)
{
    m_lastRotationAngle = angle;

    if (!config::ENABLE_RGA_ROTATION || srcFrame.data == nullptr || srcFrame.size < m_frameBufferSize || m_frameBuffer == nullptr || angle == 0)
    {
        return const_cast<uint8_t *>(srcFrame.data);
    }

    if (m_dstRgaHandle == 0)
    {
        return const_cast<uint8_t *>(srcFrame.data);
    }

    rga_buffer_handle_t temp_src_handle = 0;
    rga_buffer_handle_t active_src_handle = 0;

    // Probe V4L2 dmabufFD once; if isp-reserved is mapped >4GB, permanently switch to <4GB staging DMA-BUF (zero dmesg spam!)
    if (m_directSrcDmabufSupported && srcFrame.dmabufFD >= 0)
    {
        temp_src_handle = importbuffer_fd(srcFrame.dmabufFD, static_cast<int>(m_frameBufferSize));
        if (temp_src_handle != 0)
        {
            active_src_handle = temp_src_handle;
        }
        else
        {
            m_directSrcDmabufSupported = false;
        }
    }

    if (active_src_handle == 0 && m_srcStagingRgaHandle != 0 && m_srcStagingBuffer != nullptr)
    {
        syncDmaBufWriteStart(m_srcStagingFd);
        std::memcpy(m_srcStagingBuffer, srcFrame.data, m_frameBufferSize);
        syncDmaBufWriteEnd(m_srcStagingFd);
        active_src_handle = m_srcStagingRgaHandle;
    }

    if (active_src_handle == 0)
    {
        return const_cast<uint8_t *>(srcFrame.data);
    }

    int dst_w = m_width;
    int dst_h = m_height;
    int rotation_flag = IM_HAL_TRANSFORM_ROT_180;

    if (angle == 90)
    {
        dst_w = m_height;
        dst_h = m_width;
        rotation_flag = IM_HAL_TRANSFORM_ROT_90;
    }
    else if (angle == 270)
    {
        dst_w = m_height;
        dst_h = m_width;
        rotation_flag = IM_HAL_TRANSFORM_ROT_270;
    }

    rga_buffer_t src_img = wrapbuffer_handle(active_src_handle, m_width, m_height, RK_FORMAT_YCbCr_420_SP);
    rga_buffer_t dst_img = wrapbuffer_handle(m_dstRgaHandle, dst_w, dst_h, RK_FORMAT_YCbCr_420_SP);

    IM_STATUS ret = imrotate(src_img, dst_img, rotation_flag);

    if (ret != IM_STATUS_SUCCESS && temp_src_handle != 0 && m_srcStagingRgaHandle != 0 && m_srcStagingBuffer != nullptr)
    {
        m_directSrcDmabufSupported = false;
        releasebuffer_handle(temp_src_handle);
        temp_src_handle = 0;
        syncDmaBufWriteStart(m_srcStagingFd);
        std::memcpy(m_srcStagingBuffer, srcFrame.data, m_frameBufferSize);
        syncDmaBufWriteEnd(m_srcStagingFd);
        src_img = wrapbuffer_handle(m_srcStagingRgaHandle, m_width, m_height, RK_FORMAT_YCbCr_420_SP);
        ret = imrotate(src_img, dst_img, rotation_flag);
    }

    if (temp_src_handle != 0)
    {
        releasebuffer_handle(temp_src_handle);
    }

    if (ret != IM_STATUS_SUCCESS)
    {
        return const_cast<uint8_t *>(srcFrame.data);
    }

    syncDmaBufRead(m_frameDmaFd);
    return m_frameBuffer;
}

bool RgaProcessor::convertToBgr24(const uint8_t *srcNv12Data, int srcDmabufFd, bool syncForCpuRead)
{
    if (srcNv12Data == nullptr || m_bgrBuffer == nullptr || m_bgrRgaHandle == 0)
    {
        return false;
    }

    rga_buffer_handle_t temp_src_handle = 0;
    rga_buffer_handle_t active_src_handle = 0;
    if (srcNv12Data == m_frameBuffer)
    {
        active_src_handle = m_dstRgaHandle;
    }
    else if (m_directSrcDmabufSupported && srcDmabufFd >= 0)
    {
        temp_src_handle = importbuffer_fd(srcDmabufFd, static_cast<int>(m_frameBufferSize));
        if (temp_src_handle != 0)
        {
            active_src_handle = temp_src_handle;
        }
        else
        {
            m_directSrcDmabufSupported = false;
        }
    }

    if (active_src_handle == 0 && m_srcStagingRgaHandle != 0 && m_srcStagingBuffer != nullptr)
    {
        syncDmaBufWriteStart(m_srcStagingFd);
        std::memcpy(m_srcStagingBuffer, srcNv12Data, m_frameBufferSize);
        syncDmaBufWriteEnd(m_srcStagingFd);
        active_src_handle = m_srcStagingRgaHandle;
    }

    if (active_src_handle == 0)
    {
        return false;
    }

    int w = m_width;
    int h = m_height;
    if (srcNv12Data == m_frameBuffer && (m_lastRotationAngle == 90 || m_lastRotationAngle == 270))
    {
        w = m_height;
        h = m_width;
    }

    rga_buffer_t src_img = wrapbuffer_handle(active_src_handle, w, h, RK_FORMAT_YCbCr_420_SP);
    rga_buffer_t dst_img = wrapbuffer_handle(m_bgrRgaHandle, w, h, RK_FORMAT_BGR_888);

    IM_STATUS ret = imcopy(src_img, dst_img);
    if (temp_src_handle != 0)
    {
        releasebuffer_handle(temp_src_handle);
    }
    if (ret == IM_STATUS_SUCCESS)
    {
        if (syncForCpuRead)
        {
            syncDmaBufRead(m_bgrDmaFd);
        }
        return true;
    }
    return false;
}
