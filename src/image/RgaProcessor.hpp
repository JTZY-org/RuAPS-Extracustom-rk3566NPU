#pragma once

#include <cstdint>
#include <cstddef>
#include "im2d.hpp"
#include "Public/PLGUserDefine.hpp"

class RgaProcessor
{
public:
    RgaProcessor();
    ~RgaProcessor();

    bool initialize(int width, int height, unsigned int pixFormat);
    void cleanup();

    // Rotates the frame using RGA2 hardware into a <4GB DMA-BUF cache-synced buffer
    uint8_t *rotate180(const V4L2Tools::V4l2Data &srcFrame);
    uint8_t *rotateFrame(const V4L2Tools::V4l2Data &srcFrame, int angle);

    // Converts NV12 frame to BGR24 using RGA2 hardware acceleration
    bool convertToBgr24(const uint8_t *srcNv12Data, int srcDmabufFd = -1, bool syncForCpuRead = true);

    int getWidth() const { return m_width; }
    int getHeight() const { return m_height; }
    size_t getBufferSize() const { return m_frameBufferSize; }
    uint8_t *getFrameBuffer() const { return m_frameBuffer; }
    uint8_t *getBgrBuffer() const { return m_bgrBuffer; }
    size_t getBgrBufferSize() const { return m_bgrBufferSize; }

private:
    bool allocDmaBufUnder4G(size_t size, int &outFd, uint8_t *&outVirt, rga_buffer_handle_t &outHandle);
    void freeDmaBuf(int &fd, uint8_t *&virt, size_t size, rga_buffer_handle_t &handle);
    static void syncDmaBufWriteStart(int fd);
    static void syncDmaBufWriteEnd(int fd);
    static void syncDmaBufRead(int fd);

    int m_width;
    int m_height;
    unsigned int m_pixFormat;

    bool m_directSrcDmabufSupported;

    int m_srcStagingFd;
    uint8_t *m_srcStagingBuffer;
    rga_buffer_handle_t m_srcStagingRgaHandle;

    size_t m_frameBufferSize;
    int m_frameDmaFd;
    uint8_t *m_frameBuffer;
    rga_buffer_handle_t m_dstRgaHandle;

    size_t m_bgrBufferSize;
    int m_bgrDmaFd;
    uint8_t *m_bgrBuffer;
    rga_buffer_handle_t m_bgrRgaHandle;

    int m_lastRotationAngle;
};
