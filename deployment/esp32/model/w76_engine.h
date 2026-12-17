// ==============================================================================
// ESP32 High-Performance Dual-Core & ESP-DSP Neural Engine
// Target Architecture: Ext_Mel40_StridedStem_W76 (12 Classes, 95.0% Accuracy)
//
// Optimizations (Bit-Accurate FP32):
// 1. ESP-DSP Xtensa LX6 Assembly 512-pt Packed Real FFT (replaces 49K trig calls)
// 2. DRAM-Resident Feature & Filterbank Tables (zero Flash stalls on Mel/FFT)
// 3. Incremental Sliding-Window Mel Cache (computes only new frames on hops)
// 4. HWC (Channel-Last) Activation Layout + Transposed Depthwise Kernels
// 5. Dual-Core FreeRTOS Parallelism (Core 0 + Core 1) with 2x4 FPU Register Blocking
// ==============================================================================

#ifndef W76_ENGINE_H
#define W76_ENGINE_H

#ifdef ARDUINO
  #include <Arduino.h>
#else
  #include <stdint.h>
  #include <stddef.h>
  #include <stdlib.h>
  #include <string.h>
  #include <math.h>
#endif

#if defined(ARDUINO_ARCH_ESP32) || defined(ESP_PLATFORM)
  #include "esp_dsp.h"
  #include "esp_heap_caps.h"
  #include "freertos/FreeRTOS.h"
  #include "freertos/task.h"
  #define W76_USE_ESP32_ACCEL 1
#else
  #define W76_USE_ESP32_ACCEL 0
#endif

#ifndef PROGMEM
  #define PROGMEM
#endif
#ifndef pgm_read_float
  #define pgm_read_float(addr) (*(const float *)(addr))
#endif
#ifndef pgm_read_word
  #define pgm_read_word(addr) (*(const uint16_t *)(addr))
#endif

#include "w76_mel_table.h"
#include "w76_weights.h"
#include "model_config.h"

#if W76_USE_ESP32_ACCEL
  #pragma GCC push_options
  #pragma GCC optimize("O3", "unroll-loops")
#endif

// ------------------------------------------------------------------------------
// Memory Arenas & Precomputed DRAM Tables
// ------------------------------------------------------------------------------
static float* s_w76_buf_A = nullptr;          // [12000] floats (48 KB) HWC tensor A
static float* s_w76_buf_B = nullptr;          // [9500]  floats (38 KB) HWC tensor B
static float* s_w76_spectrogram = nullptr;    // [49 * 40] floats (7.8 KB)
static float* s_fft_data_c0 = nullptr;        // [1024]  floats (4 KB) Core 0 FFT work
static float* s_fft_data_c1 = nullptr;        // [1024]  floats (4 KB) Core 1 FFT work
static float* s_fft_pow_c0 = nullptr;         // [513]   floats (2 KB) Core 0 power
static float* s_fft_pow_c1 = nullptr;         // [513]   floats (2 KB) Core 1 power

// DRAM DSP Tables (eliminates SPI Flash stalls in hot loops)
static float* s_hanning_i16_dram = nullptr;   // [640] (hanning[i] / 32768.0f)
static float* s_hanning_f32_dram = nullptr;   // [640] raw hanning[i]
static float* s_unpack_cos_dram = nullptr;    // [256] cos(2*pi*k/1024)
static float* s_unpack_sin_dram = nullptr;    // [256] sin(2*pi*k/1024)
static float* s_mel_weights_dram = nullptr;   // [W76_MEL_TOTAL_WEIGHTS]
static uint16_t* s_mel_starts_dram = nullptr; // [40]
static uint16_t* s_mel_lens_dram = nullptr;   // [40]

// DRAM Layer Weights (transposed DW [9][C] + Conv1 + staging buffer for 1x1 PW)
static float* s_conv1_w_dram = nullptr;       // [48 * 20] (3.84 KB)
static float* s_conv1_b_dram = nullptr;       // [48]
static float* s_stem_dw_w_dram = nullptr;     // [9 * 48] (1.73 KB)
static float* s_stem_dw_b_dram = nullptr;     // [48]
static float* s_blk_dw_w_dram[4] = {nullptr, nullptr, nullptr, nullptr}; // 4 * [9 * 76] (10.9 KB)
static float* s_blk_dw_b_dram[4] = {nullptr, nullptr, nullptr, nullptr}; // 4 * [76]
static float* s_pw_w_stage = nullptr;         // [76 * 76] (23.1 KB) reusable layer stage
static float* s_pw_b_stage = nullptr;         // [76]

static bool s_w76_initialized = false;

static void* w76_alloc_internal(size_t bytes) {
    size_t aligned_sz = (bytes + 15U) & ~15U;
#if W76_USE_ESP32_ACCEL
    return heap_caps_aligned_alloc(16, aligned_sz, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
#else
    return malloc(aligned_sz);
#endif
}

// ------------------------------------------------------------------------------
// Dual-Core FreeRTOS Parallel Job Coordinator
// ------------------------------------------------------------------------------
#if W76_USE_ESP32_ACCEL
enum W76JobType {
    W76_JOB_NONE = 0,
    W76_JOB_FFT_SPEC_I16,
    W76_JOB_FFT_SPEC_F32,
    W76_JOB_CONV1,
    W76_JOB_DW,
    W76_JOB_PW
};

struct W76ParallelJob {
    volatile int job_type;
    const void* audio_ptr;
    int start_frame;
    int end_frame;
    const float* in_ptr;
    float* out_ptr;
    const float* w_ptr;
    const float* b_ptr;
    int in_h;
    int in_w;
    int out_h;
    int out_w;
    int stride_w;
    int channels;
    int sp_count;
    int in_ch;
    int out_ch;
    int range_start;
    int range_end;
};

static TaskHandle_t s_c0_worker_handle = nullptr;
static volatile TaskHandle_t s_caller_handle = nullptr;
static W76ParallelJob s_c0_job;

struct W76LayerProfile {
    uint32_t conv1_us;
    uint32_t stem_dw_us;
    uint32_t stem_pw_us;
    uint32_t skip_us;
    uint32_t blk_dw_us;
    uint32_t blk_pw_us;
    uint32_t pw_copy_us;
    uint32_t tail_us;
};
static W76LayerProfile g_w76_prof = {0};
#endif

// Forward declarations for kernels shared between Core 0 and Core 1
static inline void w76_compute_spec_frames_i16(const int16_t* audio_16k, int start_f, int end_f, float* fft_buf, float* pow_buf);
static inline void w76_compute_spec_frames_f32(const float* audio_16k, int start_f, int end_f, float* fft_buf, float* pow_buf);
static void w76_conv1_slice(int oh_start, int oh_end);
static void w76_dw_slice(const float* in_ptr, float* out_ptr, const float* w_t9c, const float* bias,
                         int in_h, int in_w, int out_w, int stride_w, int channels, int oh_start, int oh_end);
static void w76_pw_slice(const float* in_ptr, float* out_ptr, const float* w_ptr, const float* b_ptr,
                         int sp_count, int in_ch, int out_ch, int oc_start, int oc_end);

#if W76_USE_ESP32_ACCEL
static void w76_core0_worker_task(void* arg) {
    (void)arg;
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        switch (s_c0_job.job_type) {
            case W76_JOB_FFT_SPEC_I16:
                w76_compute_spec_frames_i16((const int16_t*)s_c0_job.audio_ptr,
                                            s_c0_job.start_frame, s_c0_job.end_frame,
                                            s_fft_data_c0, s_fft_pow_c0);
                break;
            case W76_JOB_FFT_SPEC_F32:
                w76_compute_spec_frames_f32((const float*)s_c0_job.audio_ptr,
                                            s_c0_job.start_frame, s_c0_job.end_frame,
                                            s_fft_data_c0, s_fft_pow_c0);
                break;
            case W76_JOB_CONV1:
                w76_conv1_slice(s_c0_job.range_start, s_c0_job.range_end);
                break;
            case W76_JOB_DW:
                w76_dw_slice(s_c0_job.in_ptr, s_c0_job.out_ptr, s_c0_job.w_ptr, s_c0_job.b_ptr,
                             s_c0_job.in_h, s_c0_job.in_w, s_c0_job.out_w, s_c0_job.stride_w,
                             s_c0_job.channels, s_c0_job.range_start, s_c0_job.range_end);
                break;
            case W76_JOB_PW:
                w76_pw_slice(s_c0_job.in_ptr, s_c0_job.out_ptr, s_c0_job.w_ptr, s_c0_job.b_ptr,
                             s_c0_job.sp_count, s_c0_job.in_ch, s_c0_job.out_ch,
                             s_c0_job.range_start, s_c0_job.range_end);
                break;
            default:
                break;
        }
        TaskHandle_t caller = s_caller_handle;
        if (caller != nullptr) {
            xTaskNotifyGive(caller);
        }
    }
}

static inline void w76_dispatch_core0(int job_type) {
    s_caller_handle = xTaskGetCurrentTaskHandle();
    s_c0_job.job_type = job_type;
    __sync_synchronize();
    xTaskNotifyGive(s_c0_worker_handle);
}

static inline void w76_wait_core0() {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
}
#endif

// ------------------------------------------------------------------------------
// Engine Initialization (Allocate SRAM & Preload Fast DRAM Lookup Tables)
// ------------------------------------------------------------------------------
static bool w76_init_engine() {
    if (s_w76_initialized) return true;

    if (!s_w76_buf_A)       s_w76_buf_A       = (float*)w76_alloc_internal(12000 * sizeof(float));
    if (!s_w76_buf_B)       s_w76_buf_B       = (float*)w76_alloc_internal(9500 * sizeof(float));
    if (!s_w76_spectrogram) s_w76_spectrogram = (float*)w76_alloc_internal(49 * 40 * sizeof(float));
    if (!s_fft_data_c0)     s_fft_data_c0     = (float*)w76_alloc_internal(1024 * sizeof(float));
    if (!s_fft_data_c1)     s_fft_data_c1     = (float*)w76_alloc_internal(1024 * sizeof(float));
    if (!s_fft_pow_c0)      s_fft_pow_c0      = (float*)w76_alloc_internal(513 * sizeof(float));
    if (!s_fft_pow_c1)      s_fft_pow_c1      = (float*)w76_alloc_internal(513 * sizeof(float));

    if (!s_hanning_i16_dram) s_hanning_i16_dram = (float*)w76_alloc_internal(640 * sizeof(float));
    if (!s_hanning_f32_dram) s_hanning_f32_dram = (float*)w76_alloc_internal(640 * sizeof(float));
    if (!s_unpack_cos_dram)  s_unpack_cos_dram  = (float*)w76_alloc_internal(256 * sizeof(float));
    if (!s_unpack_sin_dram)  s_unpack_sin_dram  = (float*)w76_alloc_internal(256 * sizeof(float));
    if (!s_mel_weights_dram) s_mel_weights_dram = (float*)w76_alloc_internal(W76_MEL_TOTAL_WEIGHTS * sizeof(float));
    if (!s_mel_starts_dram)  s_mel_starts_dram  = (uint16_t*)w76_alloc_internal(40 * sizeof(uint16_t));
    if (!s_mel_lens_dram)    s_mel_lens_dram    = (uint16_t*)w76_alloc_internal(40 * sizeof(uint16_t));

    if (!s_conv1_w_dram)     s_conv1_w_dram     = (float*)w76_alloc_internal(48 * 20 * sizeof(float));
    if (!s_conv1_b_dram)     s_conv1_b_dram     = (float*)w76_alloc_internal(48 * sizeof(float));
    if (!s_stem_dw_w_dram)   s_stem_dw_w_dram   = (float*)w76_alloc_internal(9 * 48 * sizeof(float));
    if (!s_stem_dw_b_dram)   s_stem_dw_b_dram   = (float*)w76_alloc_internal(48 * sizeof(float));
    if (!s_pw_w_stage)       s_pw_w_stage       = (float*)w76_alloc_internal(76 * 76 * sizeof(float));
    if (!s_pw_b_stage)       s_pw_b_stage       = (float*)w76_alloc_internal(76 * sizeof(float));

    for (int b = 0; b < 4; b++) {
        if (!s_blk_dw_w_dram[b]) s_blk_dw_w_dram[b] = (float*)w76_alloc_internal(9 * 76 * sizeof(float));
        if (!s_blk_dw_b_dram[b]) s_blk_dw_b_dram[b] = (float*)w76_alloc_internal(76 * sizeof(float));
    }

    if (!s_w76_buf_A || !s_w76_buf_B || !s_w76_spectrogram ||
        !s_fft_data_c0 || !s_fft_data_c1 || !s_fft_pow_c0 || !s_fft_pow_c1 ||
        !s_hanning_i16_dram || !s_hanning_f32_dram || !s_unpack_cos_dram || !s_unpack_sin_dram ||
        !s_mel_weights_dram || !s_mel_starts_dram || !s_mel_lens_dram ||
        !s_conv1_w_dram || !s_conv1_b_dram || !s_stem_dw_w_dram || !s_stem_dw_b_dram ||
        !s_pw_w_stage || !s_pw_b_stage ||
        !s_blk_dw_w_dram[0] || !s_blk_dw_w_dram[1] || !s_blk_dw_w_dram[2] || !s_blk_dw_w_dram[3] ||
        !s_blk_dw_b_dram[0] || !s_blk_dw_b_dram[1] || !s_blk_dw_b_dram[2] || !s_blk_dw_b_dram[3]) {
        return false;
    }

    // Populate DRAM Hanning windows
    for (int i = 0; i < 640; i++) {
        float h = pgm_read_float(&W76_HANNING_WINDOW[i]);
        s_hanning_f32_dram[i] = h;
        s_hanning_i16_dram[i] = h * (1.0f / 32768.0f);
    }

    // Precompute real-FFT unpack sin/cos LUT
    for (int k = 0; k < 256; k++) {
        float angle = (2.0f * 3.14159265358979323846f * (float)k) / 1024.0f;
        s_unpack_cos_dram[k] = cosf(angle);
        s_unpack_sin_dram[k] = sinf(angle);
    }

    // Copy sparse Mel filterbank into contiguous DRAM
    for (int m = 0; m < 40; m++) {
        s_mel_starts_dram[m] = pgm_read_word(&W76_MEL_STARTS[m]);
        s_mel_lens_dram[m]   = pgm_read_word(&W76_MEL_LENS[m]);
    }
    for (int i = 0; i < W76_MEL_TOTAL_WEIGHTS; i++) {
        s_mel_weights_dram[i] = pgm_read_float(&W76_MEL_WEIGHTS[i]);
    }

    // Preload Conv1 weights into DRAM
    for (int i = 0; i < 48 * 20; i++) s_conv1_w_dram[i] = pgm_read_float(&W76_CONV1_W[i]);
    for (int i = 0; i < 48; i++)      s_conv1_b_dram[i] = pgm_read_float(&W76_CONV1_B[i]);

    // Preload and transpose Stem DW weights from [48][9] -> [9][48] for SIMD-like channel vectorization
    for (int c = 0; c < 48; c++) {
        s_stem_dw_b_dram[c] = pgm_read_float(&W76_STEM_DW_B[c]);
        for (int tap = 0; tap < 9; tap++) {
            s_stem_dw_w_dram[tap * 48 + c] = pgm_read_float(&W76_STEM_DW_W[c * 9 + tap]);
        }
    }

    // Preload and transpose all 4 Block DW weights from [76][9] -> [9][76]
    const float* const dw_w_ptrs[4] = { W76_BLK0_DW_W, W76_BLK1_DW_W, W76_BLK2_DW_W, W76_BLK3_DW_W };
    const float* const dw_b_ptrs[4] = { W76_BLK0_DW_B, W76_BLK1_DW_B, W76_BLK2_DW_B, W76_BLK3_DW_B };
    for (int b = 0; b < 4; b++) {
        for (int c = 0; c < 76; c++) {
            s_blk_dw_b_dram[b][c] = pgm_read_float(&dw_b_ptrs[b][c]);
            for (int tap = 0; tap < 9; tap++) {
                s_blk_dw_w_dram[b][tap * 76 + c] = pgm_read_float(&dw_w_ptrs[b][c * 9 + tap]);
            }
        }
    }

#if W76_USE_ESP32_ACCEL
    if (!dsps_fft2r_initialized) {
        esp_err_t ret = dsps_fft2r_init_fc32(NULL, 512);
        if (ret != ESP_OK && ret != ESP_ERR_DSP_REINITIALIZED) {
            return false;
        }
    }
    if (s_c0_worker_handle == nullptr) {
        BaseType_t ok = xTaskCreatePinnedToCore(
            w76_core0_worker_task,
            "w76_nn_c0",
            8192,
            nullptr,
            2, // Below audioCaptureTask (prio 3), above IDLE0 (prio 0)
            &s_c0_worker_handle,
            0  // Pinned to Core 0 (PRO_CPU)
        );
        if (ok != pdPASS) return false;
    }
#endif

    s_w76_initialized = true;
    return true;
}

// ==============================================================================
// 1. 1024-PT REAL-TO-COMPLEX FFT VIA ESP-DSP 512-PT ASSEMBLY RADIX-2 FFT
// ==============================================================================
#if !W76_USE_ESP32_ACCEL
static void w76_fft512_fallback(float* data) {
    const int N = 512;
    for (int step = N >> 1; step >= 1; step >>= 1) {
        int jump = step << 1;
        float d_angle = -3.14159265358979323846f / (float)step;
        for (int m = 0; m < step; m++) {
            float angle = d_angle * (float)m;
            float w_re = cosf(angle);
            float w_im = sinf(angle);
            for (int i = m; i < N; i += jump) {
                int ip = i + step;
                float u_r = data[2 * i], u_i = data[2 * i + 1];
                float v_r = data[2 * ip], v_i = data[2 * ip + 1];
                data[2 * i]      = u_r + v_r;
                data[2 * i + 1]  = u_i + v_i;
                float diff_r = u_r - v_r;
                float diff_i = u_i - v_i;
                data[2 * ip]     = diff_r * w_re - diff_i * w_im;
                data[2 * ip + 1] = diff_r * w_im + diff_i * w_re;
            }
        }
    }
}
#endif

static inline void w76_real_fft1024_power(float* fft_data, float* power_out) {
#if W76_USE_ESP32_ACCEL
    dsps_fft2r_fc32_ae32(fft_data, 512);
    dsps_bit_rev_lookup_fc32_ae32(fft_data, bitrev2r_table_512_fc32_size, (uint16_t*)bitrev2r_table_512_fc32);
#else
    w76_fft512_fallback(fft_data);
    // Bit-reversal swap on fallback
    int j = 0;
    for (int i = 0; i < 511; i++) {
        if (i < j) {
            float tr = fft_data[2 * i];     fft_data[2 * i]     = fft_data[2 * j];     fft_data[2 * j]     = tr;
            float ti = fft_data[2 * i + 1]; fft_data[2 * i + 1] = fft_data[2 * j + 1]; fft_data[2 * j + 1] = ti;
        }
        int k = 256;
        while (k <= j) { j -= k; k >>= 1; }
        j += k;
    }
#endif

    // Unpack 512 complex bins into 513 unique real FFT power bins
    float z0_r = fft_data[0], z0_i = fft_data[1];
    float dc   = z0_r + z0_i;
    float nyq  = z0_r - z0_i;
    power_out[0]   = dc * dc;
    power_out[512] = nyq * nyq;

    float z256_r = fft_data[512], z256_i = fft_data[513];
    power_out[256] = z256_r * z256_r + z256_i * z256_i;

    for (int k = 1; k < 256; k++) {
        int mk = 512 - k;
        float zr_k  = fft_data[2 * k],     zi_k  = fft_data[2 * k + 1];
        float zr_mk = fft_data[2 * mk],    zi_mk = fft_data[2 * mk + 1];

        float A = 0.5f * (zr_k + zr_mk);
        float B = 0.5f * (zi_k - zi_mk);
        float C = 0.5f * (zi_k + zi_mk);
        float D = 0.5f * (zr_mk - zr_k);

        float ck = s_unpack_cos_dram[k];
        float sk = s_unpack_sin_dram[k];
        float p = ck * C + sk * D;
        float q = ck * D - sk * C;

        float re_k  = A + p;
        float im_k  = B + q;
        float re_mk = A - p;
        float im_mk = B - q;

        power_out[k]       = re_k * re_k + im_k * im_k;
        power_out[512 - k] = re_mk * re_mk + im_mk * im_mk;
    }
}

static inline void w76_power_to_logmel(const float* pow_buf, float* mel_out_row) {
    const float* w_ptr = s_mel_weights_dram;
    for (int m = 0; m < 40; m++) {
        uint16_t start = s_mel_starts_dram[m];
        uint16_t len   = s_mel_lens_dram[m];
        const float* p_ptr = &pow_buf[start];

        float mel_energy = 0.0f;
#if W76_USE_ESP32_ACCEL
        if (len >= 16) {
            dsps_dotprod_f32_ae32(p_ptr, w_ptr, &mel_energy, len);
        } else {
            for (uint16_t j = 0; j < len; j++) {
                mel_energy += p_ptr[j] * w_ptr[j];
            }
        }
#else
        for (uint16_t j = 0; j < len; j++) {
            mel_energy += p_ptr[j] * w_ptr[j];
        }
#endif
        w_ptr += len;
        mel_out_row[m] = logf(fmaxf(mel_energy, 1e-6f));
    }
}

// ==============================================================================
// 2. FEATURE EXTRACTION (BOTH COLD FULL-FRAME & STREAMING INCREMENTAL MODES)
// ==============================================================================
static inline void w76_compute_spec_frames_i16(const int16_t* audio_16k, int start_f, int end_f, float* fft_buf, float* pow_buf) {
    const float* han = s_hanning_i16_dram;
    for (int f = start_f; f < end_f; f++) {
        const int16_t* src = &audio_16k[f * 320];
        for (int i = 0; i < 640; i++) {
            fft_buf[i] = (float)src[i] * han[i];
        }
        memset(&fft_buf[640], 0, 384 * sizeof(float));
        w76_real_fft1024_power(fft_buf, pow_buf);
        w76_power_to_logmel(pow_buf, &s_w76_spectrogram[f * 40]);
    }
}

static inline void w76_compute_spec_frames_f32(const float* audio_16k, int start_f, int end_f, float* fft_buf, float* pow_buf) {
    const float* han = s_hanning_f32_dram;
    for (int f = start_f; f < end_f; f++) {
        const float* src = &audio_16k[f * 320];
        for (int i = 0; i < 640; i++) {
            fft_buf[i] = src[i] * han[i];
        }
        memset(&fft_buf[640], 0, 384 * sizeof(float));
        w76_real_fft1024_power(fft_buf, pow_buf);
        w76_power_to_logmel(pow_buf, &s_w76_spectrogram[f * 40]);
    }
}

static void w76_extract_features(const int16_t* audio_16k) {
#if W76_USE_ESP32_ACCEL
    s_c0_job.audio_ptr   = audio_16k;
    s_c0_job.start_frame = 0;
    s_c0_job.end_frame   = 23; // 23 frames on Core 0 (while Core 0 also services ~0.1ms I2S)
    w76_dispatch_core0(W76_JOB_FFT_SPEC_I16);
    w76_compute_spec_frames_i16(audio_16k, 23, 49, s_fft_data_c1, s_fft_pow_c1);
    w76_wait_core0();
#else
    w76_compute_spec_frames_i16(audio_16k, 0, 49, s_fft_data_c1, s_fft_pow_c1);
#endif
}

static void w76_extract_features(const float* audio_16k) {
#if W76_USE_ESP32_ACCEL
    s_c0_job.audio_ptr   = audio_16k;
    s_c0_job.start_frame = 0;
    s_c0_job.end_frame   = 23;
    w76_dispatch_core0(W76_JOB_FFT_SPEC_F32);
    w76_compute_spec_frames_f32(audio_16k, 23, 49, s_fft_data_c1, s_fft_pow_c1);
    w76_wait_core0();
#else
    w76_compute_spec_frames_f32(audio_16k, 0, 49, s_fft_data_c1, s_fft_pow_c1);
#endif
}

// Incremental Mel Spectrogram update for fixed 320-sample (20ms) frame hops
static void w76_extract_features_streaming(const int16_t* audio_16k, int new_frames) {
    if (new_frames <= 0) {
        return;
    }
    if (new_frames >= 49) {
        w76_extract_features(audio_16k);
        return;
    }
    int keep_frames = 49 - new_frames;
    memmove(&s_w76_spectrogram[0],
            &s_w76_spectrogram[new_frames * 40],
            keep_frames * 40 * sizeof(float));

    int start_f = keep_frames;
#if W76_USE_ESP32_ACCEL
    if (new_frames >= 4) {
        int mid = start_f + (new_frames / 2);
        s_c0_job.audio_ptr   = audio_16k;
        s_c0_job.start_frame = start_f;
        s_c0_job.end_frame   = mid;
        w76_dispatch_core0(W76_JOB_FFT_SPEC_I16);
        w76_compute_spec_frames_i16(audio_16k, mid, 49, s_fft_data_c1, s_fft_pow_c1);
        w76_wait_core0();
        return;
    }
#endif
    w76_compute_spec_frames_i16(audio_16k, start_f, 49, s_fft_data_c1, s_fft_pow_c1);
}

// ==============================================================================
// 3. HIGH-THROUGHPUT HWC DUAL-CORE NEURAL KERNELS
// ==============================================================================

// Conv1: Spectrogram [49][40] -> buf_A [25][10][48] HWC (k=5x4, s=(2,4), pad=(2,0))
static void w76_conv1_slice(int oh_start, int oh_end) {
    const float* spec = s_w76_spectrogram;
    const float* W = s_conv1_w_dram;
    const float* B = s_conv1_b_dram;
    float* out = s_w76_buf_A;

    for (int oh = oh_start; oh < oh_end; oh++) {
        int ih_base = oh * 2 - 2;
        for (int ow = 0; ow < 10; ow++) {
            int iw_base = ow * 4;
            // Gather 5x4 = 20 inputs once into contiguous local vector
            float patch[20];
            for (int kh = 0; kh < 5; kh++) {
                int ih = ih_base + kh;
                int p_off = kh * 4;
                if (ih >= 0 && ih < 49) {
                    const float* row = &spec[ih * 40 + iw_base];
                    patch[p_off + 0] = row[0];
                    patch[p_off + 1] = row[1];
                    patch[p_off + 2] = row[2];
                    patch[p_off + 3] = row[3];
                } else {
                    patch[p_off + 0] = 0.0f;
                    patch[p_off + 1] = 0.0f;
                    patch[p_off + 2] = 0.0f;
                    patch[p_off + 3] = 0.0f;
                }
            }

            float* dst = &out[(oh * 10 + ow) * 48];
            for (int oc = 0; oc < 48; oc += 4) {
                const float* w0 = &W[(oc + 0) * 20];
                const float* w1 = &W[(oc + 1) * 20];
                const float* w2 = &W[(oc + 2) * 20];
                const float* w3 = &W[(oc + 3) * 20];

                float a0 = B[oc + 0], a1 = B[oc + 1], a2 = B[oc + 2], a3 = B[oc + 3];
                for (int k = 0; k < 20; k++) {
                    float p = patch[k];
                    a0 += p * w0[k];
                    a1 += p * w1[k];
                    a2 += p * w2[k];
                    a3 += p * w3[k];
                }
                dst[oc + 0] = (a0 > 0.0f) ? a0 : 0.0f;
                dst[oc + 1] = (a1 > 0.0f) ? a1 : 0.0f;
                dst[oc + 2] = (a2 > 0.0f) ? a2 : 0.0f;
                dst[oc + 3] = (a3 > 0.0f) ? a3 : 0.0f;
            }
        }
    }
}

// Depthwise 3x3 HWC: Register-accumulated 4 channels at a time across valid taps
static void w76_dw_slice(const float* __restrict__ in_ptr, float* __restrict__ out_ptr,
                         const float* __restrict__ w_t9c, const float* __restrict__ bias,
                         int in_h, int in_w, int out_w, int stride_w, int channels, int oh_start, int oh_end) {
    const float* x_ptrs[9];
    const float* w_ptrs[9];

    for (int oh = oh_start; oh < oh_end; oh++) {
        int ih_base = oh - 1;
        for (int ow = 0; ow < out_w; ow++) {
            int iw_base = ow * stride_w - 1;

            int n_valid = 0;
            for (int kh = 0; kh < 3; kh++) {
                int ih = ih_base + kh;
                if (ih < 0 || ih >= in_h) continue;
                int row_off = ih * in_w;
                for (int kw = 0; kw < 3; kw++) {
                    int iw = iw_base + kw;
                    if (iw < 0 || iw >= in_w) continue;
                    x_ptrs[n_valid] = &in_ptr[(row_off + iw) * channels];
                    w_ptrs[n_valid] = &w_t9c[(kh * 3 + kw) * channels];
                    n_valid++;
                }
            }

            float* __restrict__ dst = &out_ptr[(oh * out_w + ow) * channels];
            for (int c = 0; c < channels; c += 4) {
                float a0 = bias[c + 0];
                float a1 = bias[c + 1];
                float a2 = bias[c + 2];
                float a3 = bias[c + 3];

                for (int t = 0; t < n_valid; t++) {
                    const float* __restrict__ xp = x_ptrs[t] + c;
                    const float* __restrict__ wp = w_ptrs[t] + c;
                    a0 += xp[0] * wp[0];
                    a1 += xp[1] * wp[1];
                    a2 += xp[2] * wp[2];
                    a3 += xp[3] * wp[3];
                }

                dst[c + 0] = (a0 > 0.0f) ? a0 : 0.0f;
                dst[c + 1] = (a1 > 0.0f) ? a1 : 0.0f;
                dst[c + 2] = (a2 > 0.0f) ? a2 : 0.0f;
                dst[c + 3] = (a3 > 0.0f) ? a3 : 0.0f;
            }
        }
    }
}

// Pointwise 1x1 HWC: 2x4 FPU Register-Blocked + 4x Unrolled Immediate Loads
static void w76_pw_slice(const float* __restrict__ in_ptr, float* __restrict__ out_ptr,
                         const float* __restrict__ w_ptr, const float* __restrict__ b_ptr,
                         int sp_count, int in_ch, int out_ch, int oc_start, int oc_end) {
    for (int oc = oc_start; oc + 3 < oc_end; oc += 4) {
        const float* __restrict__ w0 = &w_ptr[(oc + 0) * in_ch];
        const float* __restrict__ w1 = &w_ptr[(oc + 1) * in_ch];
        const float* __restrict__ w2 = &w_ptr[(oc + 2) * in_ch];
        const float* __restrict__ w3 = &w_ptr[(oc + 3) * in_ch];

        float b0 = b_ptr[oc + 0];
        float b1 = b_ptr[oc + 1];
        float b2 = b_ptr[oc + 2];
        float b3 = b_ptr[oc + 3];

        int sp = 0;
        for (; sp + 1 < sp_count; sp += 2) {
            const float* __restrict__ x0 = &in_ptr[sp * in_ch];
            const float* __restrict__ x1 = &in_ptr[(sp + 1) * in_ch];

            float a00 = b0, a01 = b1, a02 = b2, a03 = b3;
            float a10 = b0, a11 = b1, a12 = b2, a13 = b3;

            int ic = 0;
            for (; ic + 3 < in_ch; ic += 4) {
                #define W76_STEP_IC(OFF) { \
                    float vx0 = x0[ic + (OFF)]; \
                    float vx1 = x1[ic + (OFF)]; \
                    float u0  = w0[ic + (OFF)]; \
                    float u1  = w1[ic + (OFF)]; \
                    float u2  = w2[ic + (OFF)]; \
                    float u3  = w3[ic + (OFF)]; \
                    a00 += vx0 * u0; a01 += vx0 * u1; a02 += vx0 * u2; a03 += vx0 * u3; \
                    a10 += vx1 * u0; a11 += vx1 * u1; a12 += vx1 * u2; a13 += vx1 * u3; \
                }
                W76_STEP_IC(0);
                W76_STEP_IC(1);
                W76_STEP_IC(2);
                W76_STEP_IC(3);
                #undef W76_STEP_IC
            }
            for (; ic < in_ch; ic++) {
                float vx0 = x0[ic];
                float vx1 = x1[ic];
                float u0  = w0[ic];
                float u1  = w1[ic];
                float u2  = w2[ic];
                float u3  = w3[ic];
                a00 += vx0 * u0; a01 += vx0 * u1; a02 += vx0 * u2; a03 += vx0 * u3;
                a10 += vx1 * u0; a11 += vx1 * u1; a12 += vx1 * u2; a13 += vx1 * u3;
            }

            float* __restrict__ y0 = &out_ptr[sp * out_ch + oc];
            float* __restrict__ y1 = &out_ptr[(sp + 1) * out_ch + oc];
            y0[0] = (a00 > 0.0f) ? a00 : 0.0f;
            y0[1] = (a01 > 0.0f) ? a01 : 0.0f;
            y0[2] = (a02 > 0.0f) ? a02 : 0.0f;
            y0[3] = (a03 > 0.0f) ? a03 : 0.0f;

            y1[0] = (a10 > 0.0f) ? a10 : 0.0f;
            y1[1] = (a11 > 0.0f) ? a11 : 0.0f;
            y1[2] = (a12 > 0.0f) ? a12 : 0.0f;
            y1[3] = (a13 > 0.0f) ? a13 : 0.0f;
        }

        // Epilogue for final odd spatial position (sp = 124)
        for (; sp < sp_count; sp++) {
            const float* __restrict__ x0 = &in_ptr[sp * in_ch];
            float a0 = b0, a1 = b1, a2 = b2, a3 = b3;
            for (int ic = 0; ic < in_ch; ic++) {
                float vx = x0[ic];
                a0 += vx * w0[ic];
                a1 += vx * w1[ic];
                a2 += vx * w2[ic];
                a3 += vx * w3[ic];
            }
            float* __restrict__ y0 = &out_ptr[sp * out_ch + oc];
            y0[0] = (a0 > 0.0f) ? a0 : 0.0f;
            y0[1] = (a1 > 0.0f) ? a1 : 0.0f;
            y0[2] = (a2 > 0.0f) ? a2 : 0.0f;
            y0[3] = (a3 > 0.0f) ? a3 : 0.0f;
        }
    }
}

// ==============================================================================
// 4. COMPLETE W76 DUAL-CORE NEURAL FORWARD PASS
// ==============================================================================
static void w76_run_pw_stage(const float* in_ptr, float* out_ptr,
                             const float* flash_w, const float* flash_b,
                             int sp_count, int in_ch, int out_ch, uint32_t* copy_acc_us = nullptr) {
    // Stage layer PW weights from Flash into 1-cycle internal DRAM ONCE
#if W76_USE_ESP32_ACCEL
    uint32_t tc0 = micros();
#endif
    int w_count = in_ch * out_ch;
    memcpy(s_pw_w_stage, flash_w, w_count * sizeof(float));
    memcpy(s_pw_b_stage, flash_b, out_ch * sizeof(float));
#if W76_USE_ESP32_ACCEL
    if (copy_acc_us) *copy_acc_us += (micros() - tc0);
#endif

#if W76_USE_ESP32_ACCEL
    int split_oc = 36; // Core 0 computes 0..35 (36 ch), Core 1 computes 36..75 (40 ch)
    s_c0_job.in_ptr      = in_ptr;
    s_c0_job.out_ptr     = out_ptr;
    s_c0_job.w_ptr       = s_pw_w_stage;
    s_c0_job.b_ptr       = s_pw_b_stage;
    s_c0_job.sp_count    = sp_count;
    s_c0_job.in_ch       = in_ch;
    s_c0_job.out_ch      = out_ch;
    s_c0_job.range_start = 0;
    s_c0_job.range_end   = split_oc;
    w76_dispatch_core0(W76_JOB_PW);

    w76_pw_slice(in_ptr, out_ptr, s_pw_w_stage, s_pw_b_stage, sp_count, in_ch, out_ch, split_oc, out_ch);
    w76_wait_core0();
#else
    w76_pw_slice(in_ptr, out_ptr, s_pw_w_stage, s_pw_b_stage, sp_count, in_ch, out_ch, 0, out_ch);
#endif
}

static void w76_run_dw_stage(const float* in_ptr, float* out_ptr,
                             const float* w_t9c, const float* bias,
                             int in_h, int in_w, int out_w, int stride_w, int channels) {
#if W76_USE_ESP32_ACCEL
    s_c0_job.in_ptr      = in_ptr;
    s_c0_job.out_ptr     = out_ptr;
    s_c0_job.w_ptr       = w_t9c;
    s_c0_job.b_ptr       = bias;
    s_c0_job.in_h        = in_h;
    s_c0_job.in_w        = in_w;
    s_c0_job.out_w       = out_w;
    s_c0_job.stride_w    = stride_w;
    s_c0_job.channels    = channels;
    s_c0_job.range_start = 0;
    s_c0_job.range_end   = 12;
    w76_dispatch_core0(W76_JOB_DW);

    w76_dw_slice(in_ptr, out_ptr, w_t9c, bias, in_h, in_w, out_w, stride_w, channels, 12, 25);
    w76_wait_core0();
#else
    w76_dw_slice(in_ptr, out_ptr, w_t9c, bias, in_h, in_w, out_w, stride_w, channels, 0, 25);
#endif
}

static int w76_forward(float* out_probs, float* out_logits) {
#if W76_USE_ESP32_ACCEL
    uint32_t t0 = micros(), tp;
    g_w76_prof = {0, 0, 0, 0, 0, 0, 0, 0};
#endif

    // 1. Conv1: [49][40] -> buf_A [25][10][48]
#if W76_USE_ESP32_ACCEL
    s_c0_job.range_start = 0;
    s_c0_job.range_end   = 12;
    w76_dispatch_core0(W76_JOB_CONV1);
    w76_conv1_slice(12, 25);
    w76_wait_core0();
    tp = micros(); g_w76_prof.conv1_us = tp - t0; t0 = tp;
#else
    w76_conv1_slice(0, 25);
#endif

    // 2. Stem DW: buf_A [25][10][48] -> buf_B [25][5][48]
    w76_run_dw_stage(s_w76_buf_A, s_w76_buf_B, s_stem_dw_w_dram, s_stem_dw_b_dram,
                     25, 10, 5, 2, 48);
#if W76_USE_ESP32_ACCEL
    tp = micros(); g_w76_prof.stem_dw_us = tp - t0; t0 = tp;
#endif

    // 3. Stem PW: buf_B [125][48] -> buf_A [125][76]
    w76_run_pw_stage(s_w76_buf_B, s_w76_buf_A, W76_STEM_PW_W, W76_STEM_PW_B, 125, 48, 76,
#if W76_USE_ESP32_ACCEL
                     &g_w76_prof.pw_copy_us
#else
                     nullptr
#endif
    );
#if W76_USE_ESP32_ACCEL
    tp = micros(); g_w76_prof.stem_pw_us = tp - t0; t0 = tp;
#endif

    // 4. Skip Projection (GAP on buf_A [125][76] -> Linear(76, 76))
    float skip_gap[76];
    for (int c = 0; c < 76; c++) skip_gap[c] = 0.0f;
    for (int sp = 0; sp < 125; sp++) {
        const float* p = &s_w76_buf_A[sp * 76];
        for (int c = 0; c < 76; c++) skip_gap[c] += p[c];
    }
    const float inv_125 = 1.0f / 125.0f;
    for (int c = 0; c < 76; c++) skip_gap[c] *= inv_125;

    float skip_proj[76];
    for (int i = 0; i < 76; i++) {
        float sum = 0.0f;
        int w_offset = i * 76;
        for (int j = 0; j < 76; j++) sum += skip_gap[j] * pgm_read_float(&W76_SKIP_PROJ_W[w_offset + j]);
        skip_proj[i] = sum;
    }
#if W76_USE_ESP32_ACCEL
    tp = micros(); g_w76_prof.skip_us = tp - t0; t0 = tp;
#endif

    // 5. 4 Residual Depthwise-Separable Blocks
    const float* const block_pw_w_ptrs[4] = { W76_BLK0_PW_W, W76_BLK1_PW_W, W76_BLK2_PW_W, W76_BLK3_PW_W };
    const float* const block_pw_b_ptrs[4] = { W76_BLK0_PW_B, W76_BLK1_PW_B, W76_BLK2_PW_B, W76_BLK3_PW_B };

    for (int b_idx = 0; b_idx < 4; b_idx++) {
        w76_run_dw_stage(s_w76_buf_A, s_w76_buf_B, s_blk_dw_w_dram[b_idx], s_blk_dw_b_dram[b_idx],
                         25, 5, 5, 1, 76);
#if W76_USE_ESP32_ACCEL
        tp = micros(); g_w76_prof.blk_dw_us += tp - t0; t0 = tp;
#endif
        w76_run_pw_stage(s_w76_buf_B, s_w76_buf_A, block_pw_w_ptrs[b_idx], block_pw_b_ptrs[b_idx],
                         125, 76, 76,
#if W76_USE_ESP32_ACCEL
                         &g_w76_prof.pw_copy_us
#else
                         nullptr
#endif
        );
#if W76_USE_ESP32_ACCEL
        tp = micros(); g_w76_prof.blk_pw_us += tp - t0; t0 = tp;
#endif
    }

    // 6. Global Average Pooling + Skip Projection
    float fused[76];
    for (int c = 0; c < 76; c++) fused[c] = 0.0f;
    for (int sp = 0; sp < 125; sp++) {
        const float* p = &s_w76_buf_A[sp * 76];
        for (int c = 0; c < 76; c++) fused[c] += p[c];
    }
    for (int c = 0; c < 76; c++) {
        fused[c] = (fused[c] * inv_125) + skip_proj[c];
    }

    // 7. Linear Classifier (76 -> 12) + Softmax
    float max_logit = -1e9f;
    for (int k = 0; k < 12; k++) {
        float sum = pgm_read_float(&W76_CLASSIFIER_B[k]);
        int w_offset = k * 76;
        for (int c = 0; c < 76; c++) {
            sum += fused[c] * pgm_read_float(&W76_CLASSIFIER_W[w_offset + c]);
        }
        out_logits[k] = sum;
        if (sum > max_logit) max_logit = sum;
    }

    float sum_exp = 0.0f;
    for (int k = 0; k < 12; k++) {
        out_probs[k] = expf(out_logits[k] - max_logit);
        sum_exp += out_probs[k];
    }

    int best_class = 0;
    float best_prob = 0.0f;
    for (int k = 0; k < 12; k++) {
        out_probs[k] /= sum_exp;
        if (out_probs[k] > best_prob) {
            best_prob = out_probs[k];
            best_class = k;
        }
    }
#if W76_USE_ESP32_ACCEL
    g_w76_prof.tail_us = micros() - t0;
#endif
    return best_class;
}

// ==============================================================================
// 5. TOP-LEVEL PUBLIC APIS (STANDARD & STREAMING INCREMENTAL)
// ==============================================================================
template<typename TSample>
static int w76_predict_audio_impl(const TSample* audio_16k, float* out_confidence, float* out_logits = nullptr) {
    if (!w76_init_engine()) return -1;
    w76_extract_features(audio_16k);
    float probs[12];
    float logits[12];
    int cls = w76_forward(probs, logits);
    if (out_confidence != nullptr) *out_confidence = probs[cls];
    if (out_logits != nullptr) {
        for (int i = 0; i < 12; i++) out_logits[i] = logits[i];
    }
    return cls;
}

static int w76_predict_audio(const float* audio_16k, float* out_confidence, float* out_logits = nullptr) {
    return w76_predict_audio_impl<float>(audio_16k, out_confidence, out_logits);
}

static int w76_predict_audio(const int16_t* audio_16k, float* out_confidence, float* out_logits = nullptr) {
    return w76_predict_audio_impl<int16_t>(audio_16k, out_confidence, out_logits);
}

static int w76_predict_audio_streaming(const int16_t* audio_16k, int new_frames,
                                       float* out_confidence, float* out_logits = nullptr) {
    if (!w76_init_engine()) return -1;
    w76_extract_features_streaming(audio_16k, new_frames);
    float probs[12];
    float logits[12];
    int cls = w76_forward(probs, logits);
    if (out_confidence != nullptr) *out_confidence = probs[cls];
    if (out_logits != nullptr) {
        for (int i = 0; i < 12; i++) out_logits[i] = logits[i];
    }
    return cls;
}

#if W76_USE_ESP32_ACCEL
  #pragma GCC pop_options
#endif

#endif // W76_ENGINE_H
