/*
 * ==============================================================================
 * ESP32 Autonomous Real-Time Keyword Spotting (KWS) Firmware
 * ==============================================================================
 *
 * Hardware Target: Classic ESP32 DevKit (Xtensa Dual-Core 240 MHz)
 * Microphone:      INMP441 Digital I2S MEMS Microphone
 * Display:         0.96-inch 128x64 SSD1306 I2C OLED Display
 * Model:           Ext_Mel40_StridedStem_W76 (12 Classes, 95.0% Accuracy)
 *
 * Low-Latency Dual-Core Architecture:
 * - Core 0 (Priority 3): Continuous I2S DMA audio capture (exact 20ms / 320-sample
 *   Mel hops, 160ms DMA FIFO -> zero dropped audio frames).
 * - Core 0 + Core 1: Parallel ESP-DSP 512-pt Real FFT + HWC 2x4 Register-Blocked
 *   W76 CNN Inference + Incremental Sliding Mel Cache (~10-20ms latency).
 * - Non-blocking LED & OLED state machine (never stalls speech detection).
 *
 * Hardware Pinout Configuration:
 *   [INMP441 Microphone]
 *     - VDD       -> ESP32 3.3V (Do NOT connect to 5V)
 *     - GND       -> ESP32 GND
 *     - SCK/BCLK  -> ESP32 GPIO 26  (I2S Serial Bit Clock)
 *     - WS/LRCLK  -> ESP32 GPIO 25  (I2S Word Select / Left-Right Clock)
 *     - SD/DATA   -> ESP32 GPIO 33  (I2S Serial Data Out)
 *     - L/R       -> ESP32 GND      (Crucial: ties mic to Left Channel)
 *
 *   [SSD1306 128x64 I2C OLED]
 *     - VCC       -> ESP32 3.3V
 *     - GND       -> ESP32 GND
 *     - SCL       -> ESP32 GPIO 22  (I2C Clock)
 *     - SDA       -> ESP32 GPIO 21  (I2C Data)
 *
 *   [Actuator Outputs]
 *     - STATUS LED  -> ESP32 GPIO 2 (Built-in Blue LED)
 *     - RELAY / MOT -> ESP32 GPIO 4 (External Motor/Relay Trigger)
 *
 * ==============================================================================
 */

#include <Arduino.h>
#include <driver/i2s.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <math.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"

// Include auto-generated model metadata and dual-core neural inference engine
#if __has_include("w76_engine.h")
  #include "model_config.h"
  #include "w76_engine.h"
#elif __has_include("../../model/w76_engine.h")
  #include "../../model/model_config.h"
  #include "../../model/w76_engine.h"
#elif __has_include("../model/w76_engine.h")
  #include "../model/model_config.h"
  #include "../model/w76_engine.h"
#endif

// ==============================================================================
// 1. HARDWARE PIN DEFINITIONS (MATCHING PHYSICAL DEV-KIT CIRCUIT)
// ==============================================================================
#define I2S_SCK_PIN         26  // INMP441 SCK / BCLK (Bit Clock)
#define I2S_WS_PIN          25  // INMP441 WS / LRCLK (Word Select)
#define I2S_SD_PIN          33  // INMP441 SD / DATA (Serial Data)
#define I2S_PORT            I2S_NUM_0

#define OLED_SDA_PIN        21  // SSD1306 OLED I2C Data
#define OLED_SCL_PIN        22  // SSD1306 OLED I2C Clock
#define OLED_SCREEN_WIDTH   128
#define OLED_SCREEN_HEIGHT  64
#define OLED_RESET_PIN      -1  // Reset pin (-1 sharing Arduino reset)
#define OLED_I2C_ADDRESS    0x3C // Primary I2C address (fallback 0x3D)

#define PIN_STATUS_LED      2   // Built-in status LED
#define PIN_RELAY_OUTPUT    4   // GPIO trigger for actuator / relay

// ==============================================================================
// 2. DETECTION & TIMING TUNING
// ==============================================================================
#define DETECTION_THRESHOLD  0.65f   // Minimum neural probability (65% for actionable keywords)
#define DEBOUNCE_COOLDOWN_MS 1000    // 1.0s cooldown between consecutive keyword triggers
#define OLED_DISPLAY_HOLD_MS 2000    // Auto-revert OLED to LISTENING after 2 seconds

// State tracking for auto-reverting OLED
static unsigned long last_trigger_time = 0;
static unsigned long detection_display_start = 0;
static bool showing_detection_on_oled = false;

// Non-blocking status LED blink state machine
static int g_led_toggles_remaining = 0;
static uint32_t g_led_toggle_interval_ms = 60;
static unsigned long g_led_next_toggle_ms = 0;
static int g_led_current_level = LOW;
static int g_led_rest_level = LOW;

// ==============================================================================
// 3. EXACT-FRAME AUDIO RING BUFFER & DEDICATED CORE-0 STREAMING VAD
// ==============================================================================
// Exact 320 samples = 20.0 ms = 1 Mel frame hop (eliminates fractional frame drift)
#define DMA_BUFFER_SAMPLES      320
#define DMA_BUFFER_COUNT        8      // 8 * 20ms = 160 ms DMA FIFO headroom
#define RING_BUFFER_SAMPLES     16000  // Exact 1.0 second @ 16 kHz (50 x 320-sample frames)
#define INFERENCE_HOP_SAMPLES   960    // Evaluate every 60 ms (3 Mel frames) during active speech
#define HANGOVER_CHUNKS         15     // 15 * 20 ms = 300 ms trailing window alignment

// INMP441 sends 24-bit audio inside 32-bit I2S slots
static int32_t dma_read_buffer[DMA_BUFFER_SAMPLES];

// Continuous circular ring buffer (16,000 samples @ 16-bit PCM: 32 KB)
static int16_t audio_ring_buffer[RING_BUFFER_SAMPLES];
static int16_t clean_chunk_s16[DMA_BUFFER_SAMPLES];
static int ring_buffer_write_idx = 0;
static volatile uint32_t g_total_dma_frames = 0;
static uint32_t s_last_infer_frame_id = 0;

// Aligned 1.0s inference buffer passed to W76 neural engine (32 KB)
static int16_t inference_audio_window[RING_BUFFER_SAMPLES];

// Thread-safe FreeRTOS synchronization between Core 0 audio task and Core 1 loop
static SemaphoreHandle_t s_ring_mutex = nullptr;
static TaskHandle_t s_audio_task_handle = nullptr;
static TaskHandle_t s_main_loop_task = nullptr;

// Streaming VAD & telemetry shared state
static float dc_filter_prev_in = 0.0f;
static float dc_filter_prev_out = 0.0f;
static float ambient_noise_floor = 0.0f;
static uint32_t s_vad_calib_chunks = 0;
static uint32_t s_continuous_active_chunks = 0;
static volatile int voice_consecutive_chunks = 0;
static volatile int silence_consecutive_chunks = 0;
static volatile int speech_samples_accumulated = 0;
static volatile float g_latest_chunk_rms = 0.0f;
static volatile float g_latest_chunk_peak = 0.0f;
static volatile bool g_infer_pending = false;

// Copies the exact continuous, chronological 1.0-second slice + frame index atomically
uint32_t copyLatest1SecondAudio(int16_t* dest) {
    uint32_t snap_frame = 0;
    if (s_ring_mutex) xSemaphoreTake(s_ring_mutex, portMAX_DELAY);

    int w_idx = ring_buffer_write_idx;
    snap_frame = g_total_dma_frames;
    int first_chunk_len = RING_BUFFER_SAMPLES - w_idx;
    memcpy(dest, &audio_ring_buffer[w_idx], first_chunk_len * sizeof(int16_t));
    if (w_idx > 0) {
        memcpy(&dest[first_chunk_len], &audio_ring_buffer[0], w_idx * sizeof(int16_t));
    }

    if (s_ring_mutex) xSemaphoreGive(s_ring_mutex);
    return snap_frame;
}

// ==============================================================================
// 4. OLED DISPLAY UI MODULE & NON-BLOCKING LED CONTROLLER
// ==============================================================================
Adafruit_SSD1306 oled(OLED_SCREEN_WIDTH, OLED_SCREEN_HEIGHT, &Wire, OLED_RESET_PIN);
bool oled_available = false;

void startNonBlockingBlink(int blinks, uint32_t half_period_ms, int rest_level) {
    g_led_rest_level = rest_level;
    g_led_toggle_interval_ms = half_period_ms;
    g_led_toggles_remaining = blinks * 2;
    g_led_current_level = HIGH;
    digitalWrite(PIN_STATUS_LED, HIGH);
    g_led_next_toggle_ms = millis() + half_period_ms;
    if (g_led_toggles_remaining > 0) {
        g_led_toggles_remaining--;
    }
}

void updateNonBlockingLED() {
    if (g_led_toggles_remaining > 0 && (long)(millis() - g_led_next_toggle_ms) >= 0) {
        g_led_current_level = (g_led_current_level == HIGH) ? LOW : HIGH;
        digitalWrite(PIN_STATUS_LED, g_led_current_level);
        g_led_toggles_remaining--;
        g_led_next_toggle_ms = millis() + g_led_toggle_interval_ms;
        if (g_led_toggles_remaining == 0) {
            digitalWrite(PIN_STATUS_LED, g_led_rest_level);
        }
    }
}

bool setupOLED() {
    Wire.begin(OLED_SDA_PIN, OLED_SCL_PIN);
    Wire.setClock(400000); // Fast 400 kHz I2C
    if (!oled.begin(SSD1306_SWITCHCAPVCC, OLED_I2C_ADDRESS)) {
        if (!oled.begin(SSD1306_SWITCHCAPVCC, 0x3D)) {
            Serial.println("[WARN] SSD1306 OLED not found at 0x3C or 0x3D. Running headless.");
            oled_available = false;
            return false;
        }
    }
    oled_available = true;
    oled.clearDisplay();
    oled.setTextColor(SSD1306_WHITE);
    oled.setTextSize(1);
    return true;
}

void oledShowBoot() {
    if (!oled_available) return;
    oled.clearDisplay();
    oled.drawRect(0, 0, 128, 64, SSD1306_WHITE);
    oled.setCursor(8, 6);
    oled.setTextSize(1);
    oled.println("ESP32 TinyML KWS");
    oled.drawLine(6, 17, 122, 17, SSD1306_WHITE);
    oled.setCursor(8, 22);
    oled.println("Model: W76 DualCore");
    oled.setCursor(8, 34);
    oled.println("Accuracy: 95.0% FP32");
    oled.setCursor(8, 48);
    oled.println("Status: READY...");
    oled.display();
}

void oledShowListening(float rms = 0.0f, bool is_voice = false) {
    if (!oled_available) return;
    oled.clearDisplay();
    oled.drawRect(0, 0, 128, 64, SSD1306_WHITE);
    oled.setCursor(8, 5);
    oled.setTextSize(1);
    oled.println("KWS: W76 (12-Class)");
    oled.drawLine(4, 15, 124, 15, SSD1306_WHITE);

    if (is_voice) {
        oled.setCursor(14, 22);
        oled.setTextSize(2);
        oled.println("HEARING...");
    } else {
        oled.setCursor(12, 22);
        oled.setTextSize(2);
        oled.println("LISTENING");
    }

    // Live Real-Time Audio Level VU Meter
    oled.drawRect(8, 46, 112, 12, SSD1306_WHITE);
    int bar_w = (int)((rms / 300.0f) * 108.0f);
    if (bar_w > 108) bar_w = 108;
    if (bar_w > 0) {
        oled.fillRect(10, 48, bar_w, 8, SSD1306_WHITE);
    }
    oled.display();
}

void oledShowDetection(const char* keyword, float confidence, uint32_t latency_us) {
    if (!oled_available) return;
    oled.clearDisplay();
    oled.fillRoundRect(0, 0, 128, 64, 4, SSD1306_WHITE);
    oled.setTextColor(SSD1306_BLACK, SSD1306_WHITE);
    oled.setCursor(8, 4);
    oled.setTextSize(1);
    oled.printf("DETECTED: %.1f%%\n", confidence * 100.0f);
    oled.setCursor(8, 18);
    oled.setTextSize(3);
    oled.println(keyword);
    oled.setTextSize(1);
    oled.setCursor(8, 48);
    oled.printf("Latency: %.1f ms", latency_us / 1000.0f);
    oled.setTextColor(SSD1306_WHITE);
    oled.display();
}

void oledShowError(const char* title, const char* msg) {
    if (!oled_available) return;
    oled.clearDisplay();
    oled.drawRect(0, 0, 128, 64, SSD1306_WHITE);
    oled.setCursor(6, 6);
    oled.setTextSize(1);
    oled.printf("[ERROR] %s\n", title);
    oled.drawLine(4, 17, 124, 17, SSD1306_WHITE);
    oled.setCursor(6, 26);
    oled.println(msg);
    oled.setCursor(6, 48);
    oled.println("Check hardware pins!");
    oled.display();
}

// ==============================================================================
// 5. ACTION DISPATCHER & HARDWARE ACTUATION (NON-BLOCKING)
// ==============================================================================
void onKeywordDetected(const char* keyword, float confidence, uint32_t latency_us) {
    showing_detection_on_oled = true;
    detection_display_start = millis();

    Serial.printf("\n========================================================\n");
    Serial.printf(">>> [KEYWORD DETECTED]: %-8s (%.1f%%) | Latency: %.2f ms <<<\n",
                  keyword, confidence * 100.0f, latency_us / 1000.0f);
    Serial.printf("========================================================\n");

    // Update OLED status display
    oledShowDetection(keyword, confidence, latency_us);

    // Non-blocking hardware actions based on vocabulary
    if (strcmp(keyword, "GO") == 0 || strcmp(keyword, "ON") == 0) {
        g_led_toggles_remaining = 0;
        g_led_rest_level = HIGH;
        digitalWrite(PIN_STATUS_LED, HIGH);
        digitalWrite(PIN_RELAY_OUTPUT, HIGH);
        Serial.println("  -> Action: MOTOR ACTIVATED / RELAY ON / LED HIGH");
    }
    else if (strcmp(keyword, "STOP") == 0 || strcmp(keyword, "OFF") == 0) {
        g_led_toggles_remaining = 0;
        g_led_rest_level = LOW;
        digitalWrite(PIN_STATUS_LED, LOW);
        digitalWrite(PIN_RELAY_OUTPUT, LOW);
        Serial.println("  -> Action: MOTOR HALTED / RELAY OFF / LED LOW");
    }
    else if (strcmp(keyword, "LEFT") == 0) {
        startNonBlockingBlink(2, 65, digitalRead(PIN_RELAY_OUTPUT));
        Serial.println("  -> Action: STEERING LEFT (2x Blink)");
    }
    else if (strcmp(keyword, "RIGHT") == 0) {
        startNonBlockingBlink(4, 45, digitalRead(PIN_RELAY_OUTPUT));
        Serial.println("  -> Action: STEERING RIGHT (4x Blink)");
    }
    else {
        startNonBlockingBlink(1, 120, digitalRead(PIN_RELAY_OUTPUT));
        Serial.printf("  -> Action: COMMAND ACKNOWLEDGED (%s)\n", keyword);
    }
}

// ==============================================================================
// 6. INMP441 I2S MICROPHONE DRIVER & CORE-0 CAPTURE TASK
// ==============================================================================
void audioCaptureTask(void* arg) {
    (void)arg;
    for (;;) {
        size_t bytes_read = 0;
        esp_err_t res = i2s_read(I2S_PORT, dma_read_buffer, sizeof(dma_read_buffer), &bytes_read, portMAX_DELAY);

        if (res == ESP_OK && bytes_read > 0) {
            int samples_read = bytes_read / sizeof(int32_t);
            if (samples_read > DMA_BUFFER_SAMPLES) samples_read = DMA_BUFFER_SAMPLES;

            float chunk_sum_sq = 0.0f;
            float chunk_max_val = 0.0f;

            for (int i = 0; i < samples_read; i++) {
                float raw_val = (float)(dma_read_buffer[i] >> 14);
                // IIR high-pass filter: removes INMP441 hardware DC bias
                float clean_val = raw_val - dc_filter_prev_in + 0.995f * dc_filter_prev_out;
                dc_filter_prev_in = raw_val;
                dc_filter_prev_out = clean_val;

                clean_chunk_s16[i] = (int16_t)fmaxf(-32768.0f, fminf(32767.0f, clean_val));
                chunk_sum_sq += clean_val * clean_val;
                float av = fabsf(clean_val);
                if (av > chunk_max_val) chunk_max_val = av;
            }

            // Atomically commit 20ms frame chunk to circular ring buffer
            if (s_ring_mutex) xSemaphoreTake(s_ring_mutex, portMAX_DELAY);
            int tail = RING_BUFFER_SAMPLES - ring_buffer_write_idx;
            if (samples_read <= tail) {
                memcpy(&audio_ring_buffer[ring_buffer_write_idx], clean_chunk_s16, samples_read * sizeof(int16_t));
            } else {
                memcpy(&audio_ring_buffer[ring_buffer_write_idx], clean_chunk_s16, tail * sizeof(int16_t));
                memcpy(&audio_ring_buffer[0], &clean_chunk_s16[tail], (samples_read - tail) * sizeof(int16_t));
            }
            ring_buffer_write_idx = (ring_buffer_write_idx + samples_read) % RING_BUFFER_SAMPLES;
            if (samples_read == DMA_BUFFER_SAMPLES) {
                g_total_dma_frames++;
            } else {
                // Force full refresh if partial read ever occurred
                g_total_dma_frames += 50;
            }
            if (s_ring_mutex) xSemaphoreGive(s_ring_mutex);

            // Real-time RMS energy & self-calibrating adaptive room noise floor
            float chunk_rms = sqrtf(chunk_sum_sq / (float)samples_read);
            g_latest_chunk_rms = chunk_rms;
            g_latest_chunk_peak = chunk_max_val;

            // Skip initial 200ms I2S DC filter settling (first 10 chunks), then calibrate mean baseline over 400ms
            s_vad_calib_chunks++;
            if (s_vad_calib_chunks <= 10) {
                continue;
            }
            if (s_vad_calib_chunks <= 30) {
                ambient_noise_floor += chunk_rms * (1.0f / 20.0f);
                continue;
            }

            float speech_threshold = fmaxf(120.0f, ambient_noise_floor * 2.3f);
            bool is_speech = (chunk_rms >= speech_threshold);

            if (!is_speech) {
                // Smoothly track all non-speech chunks (no dead zone)
                if (chunk_rms <= ambient_noise_floor) {
                    ambient_noise_floor = ambient_noise_floor * 0.92f + chunk_rms * 0.08f;
                } else {
                    ambient_noise_floor = ambient_noise_floor * 0.96f + chunk_rms * 0.04f;
                }
            } else if (s_continuous_active_chunks > 100) {
                // Auto re-calibrate within ~2s if ambient background noise shifts upward
                ambient_noise_floor = ambient_noise_floor * 0.94f + chunk_rms * 0.06f;
            }
            ambient_noise_floor = fmaxf(15.0f, fminf(3500.0f, ambient_noise_floor));

            bool should_trigger = false;
            if (is_speech) {
                voice_consecutive_chunks++;
                s_continuous_active_chunks++;
                silence_consecutive_chunks = 0;
                speech_samples_accumulated += samples_read;

                // Require >= 2 consecutive chunks (40ms) to ignore single-sample electrical pops
                if (voice_consecutive_chunks >= 2 && speech_samples_accumulated >= INFERENCE_HOP_SAMPLES) {
                    speech_samples_accumulated = 0;
                    should_trigger = true;
                }
            } else {
                s_continuous_active_chunks = 0;
                silence_consecutive_chunks++;
                if (voice_consecutive_chunks >= 2 && silence_consecutive_chunks <= HANGOVER_CHUNKS) {
                    speech_samples_accumulated += samples_read;
                    if (speech_samples_accumulated >= INFERENCE_HOP_SAMPLES) {
                        speech_samples_accumulated = 0;
                        should_trigger = true;
                    }
                } else if (silence_consecutive_chunks > HANGOVER_CHUNKS) {
                    voice_consecutive_chunks = 0;
                    speech_samples_accumulated = 0;
                }
            }

            if (should_trigger) {
                g_infer_pending = true;
                if (s_main_loop_task) {
                    xTaskNotifyGive(s_main_loop_task);
                }
            }
        }
    }
}

bool setupI2SMicrophone() {
    i2s_config_t i2s_config = {
        .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
        .sample_rate = KWS_SAMPLE_RATE,
        .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT, // INMP441 transmits 24-bit in 32-bit frame
        .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,   // L/R pin tied to GND selects Left
        .communication_format = I2S_COMM_FORMAT_STAND_I2S,
        .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
        .dma_buf_count = DMA_BUFFER_COUNT,
        .dma_buf_len = DMA_BUFFER_SAMPLES,
        .use_apll = false,
        .tx_desc_auto_clear = false,
        .fixed_mclk = 0
    };

    i2s_pin_config_t pin_config = {
        .bck_io_num = I2S_SCK_PIN, // GPIO 26
        .ws_io_num = I2S_WS_PIN,   // GPIO 25
        .data_out_num = I2S_PIN_NO_CHANGE,
        .data_in_num = I2S_SD_PIN  // GPIO 33
    };

    esp_err_t err = i2s_driver_install(I2S_PORT, &i2s_config, 0, NULL);
    if (err != ESP_OK) {
        Serial.printf("[FAIL] i2s_driver_install failed: 0x%X\n", err);
        oledShowError("I2S DRIVER", "Install failed");
        return false;
    }

    err = i2s_set_pin(I2S_PORT, &pin_config);
    if (err != ESP_OK) {
        Serial.printf("[FAIL] i2s_set_pin failed: 0x%X\n", err);
        oledShowError("I2S PINS", "Set pins failed");
        return false;
    }

    i2s_zero_dma_buffer(I2S_PORT);
    s_ring_mutex = xSemaphoreCreateMutex();
    xTaskCreatePinnedToCore(
        audioCaptureTask,
        "kws_audio_c0",
        4096,
        nullptr,
        3, // Highest app priority on Core 0 so DMA never drops a sample
        &s_audio_task_handle,
        0
    );

    Serial.printf("[OK] INMP441 Microphone Initialized on SCK=26, WS=25, SD=33 (16 kHz, Core-0 DMA Task)\n");
    return true;
}

// ==============================================================================
// 7. REAL HARDWARE BENCHMARK & TIMING INSTRUMENTATION
// ==============================================================================
void runTestInferenceBenchmark() {
    Serial.println("\n[TEST C] Running W76 Dual-Core Inference Benchmark on ESP32...");

    for (int i = 0; i < RING_BUFFER_SAMPLES; i++) {
        inference_audio_window[i] = (int16_t)(sinf(2.0f * 3.14159f * 440.0f * (float)i / 16000.0f) * 1500.0f);
    }

    // 1. Cold full 49-frame benchmark
    uint32_t t_feat_start = micros();
    w76_extract_features(inference_audio_window);
    uint32_t feat_cold_us = micros() - t_feat_start;

    uint32_t t_infer_start = micros();
    float probs[12];
    float logits[12];
    int cls = w76_forward(probs, logits);
    uint32_t infer_us = micros() - t_infer_start;
    uint32_t total_cold_us = feat_cold_us + infer_us;

    // 2. Streaming incremental 3-frame (60ms hop) benchmark
    uint32_t t_stream_feat_start = micros();
    w76_extract_features_streaming(inference_audio_window, 3);
    uint32_t feat_stream_us = micros() - t_stream_feat_start;

    uint32_t t_stream_nn_start = micros();
    cls = w76_forward(probs, logits);
    uint32_t stream_nn_us = micros() - t_stream_nn_start;
    uint32_t total_stream_us = feat_stream_us + stream_nn_us;

    // Force next live mic hop to rebuild full 49 frames cleanly
    s_last_infer_frame_id = 0;

    Serial.println("\n========================================================");
    Serial.println("  PHYSICAL ESP32 HARDWARE MEASUREMENTS (LIVE TIMING)");
    Serial.println("========================================================");
    Serial.printf("  Target Microcontroller : Classic ESP32 DevKit (Dual-Core Xtensa LX6)\n");
    Serial.printf("  Actual CPU Frequency   : %u MHz [PHYSICAL ESP32 MEASUREMENT]\n", ESP.getCpuFreqMHz());
    Serial.printf("  Free Heap Memory       : %u bytes (%u KB) [PHYSICAL ESP32 MEASUREMENT]\n",
                  ESP.getFreeHeap(), ESP.getFreeHeap() / 1024);
    Serial.printf("  Minimum Free Heap      : %u bytes (%u KB) [PHYSICAL ESP32 MEASUREMENT]\n",
                  ESP.getMinFreeHeap(), ESP.getMinFreeHeap() / 1024);
    Serial.printf("  Flash Chip Size        : %u bytes (%u MB) [PHYSICAL ESP32 MEASUREMENT]\n",
                  ESP.getFlashChipSize(), ESP.getFlashChipSize() / (1024 * 1024));
    Serial.printf("  Model Architecture     : %s (Dual-Core + ESP-DSP)\n", KWS_MODEL_NAME);
    Serial.printf("  Total Parameters       : %d (12 classes)\n", KWS_TOTAL_PARAMETERS);
    Serial.println("--------------------------------------------------------");
    Serial.printf("  Cold Feat (49 frames)  : %.2f ms (%u us) [PHYSICAL ESP32 MEASUREMENT]\n",
                  feat_cold_us / 1000.0f, feat_cold_us);
    Serial.printf("  Stream Feat (3 frames) : %.2f ms (%u us) [PHYSICAL ESP32 MEASUREMENT]\n",
                  feat_stream_us / 1000.0f, feat_stream_us);
    Serial.printf("  W76 Neural Inference   : %.2f ms (%u us) [PHYSICAL ESP32 MEASUREMENT]\n",
                  infer_us / 1000.0f, infer_us);
    Serial.printf("  Cold Total Latency     : %.2f ms (%u us) [PHYSICAL ESP32 MEASUREMENT]\n",
                  total_cold_us / 1000.0f, total_cold_us);
    Serial.printf("  Streaming Total Latency: %.2f ms (%u us) [PHYSICAL ESP32 MEASUREMENT]\n",
                  total_stream_us / 1000.0f, total_stream_us);
    Serial.printf("  NN Layer Breakdown     : Conv1=%.2fms StemDW=%.2fms StemPW=%.2fms Skip=%.2fms 4xBlkDW=%.2fms 4xBlkPW=%.2fms (PW_FlashCopy=%.2fms) Tail=%.2fms\n",
                  g_w76_prof.conv1_us / 1000.0f, g_w76_prof.stem_dw_us / 1000.0f, g_w76_prof.stem_pw_us / 1000.0f,
                  g_w76_prof.skip_us / 1000.0f, g_w76_prof.blk_dw_us / 1000.0f, g_w76_prof.blk_pw_us / 1000.0f,
                  g_w76_prof.pw_copy_us / 1000.0f, g_w76_prof.tail_us / 1000.0f);
    Serial.printf("  Calibrated Noise Floor : %.1f | Speech Threshold: %.1f\n",
                  ambient_noise_floor, fmaxf(120.0f, ambient_noise_floor * 2.3f));
    Serial.printf("  Real-Time Audio Frame  : 1000.00 ms (60ms sliding hop)\n");
    Serial.printf("  Benchmark Prediction   : %s (%.1f%%)\n", KWS_CLASS_LABELS[cls], probs[cls] * 100.0f);
    Serial.printf("  Logits [0..5]          : %.3f, %.3f, %.3f, %.3f, %.3f, %.3f\n",
                  logits[0], logits[1], logits[2], logits[3], logits[4], logits[5]);
    Serial.println("========================================================\n");
    Serial.println("[PASS] W76 Dual-Core Inference Benchmark Completed.");
}

// ==============================================================================
// 8. INTERACTIVE HARDWARE DIAGNOSTICS (TEST MODES)
// ==============================================================================
void runTestOLED() {
    Serial.println("\n[TEST A] Running OLED SSD1306 Display Diagnostics...");
    if (!oled_available) {
        Serial.println("[FAIL] OLED not available. Verify 3.3V, GND, SDA=21, SCL=22.");
        return;
    }
    oled.clearDisplay();
    oled.drawRect(0, 0, 128, 64, SSD1306_WHITE);
    oled.setCursor(14, 8);
    oled.setTextSize(1);
    oled.println("OLED TEST: PASS");
    oled.drawLine(10, 22, 118, 22, SSD1306_WHITE);
    oled.setCursor(14, 28);
    oled.println("SDA: GPIO 21");
    oled.setCursor(14, 40);
    oled.println("SCL: GPIO 22");
    oled.setCursor(14, 52);
    oled.println("128x64 SSD1306 OK");
    oled.display();
    delay(2000);
    oledShowListening();
    Serial.println("[PASS] OLED Display Test Completed.");
}

void runTestMicrophone(int duration_seconds = 5) {
    Serial.printf("\n[TEST B] Running INMP441 Microphone Test for %d seconds...\n", duration_seconds);
    Serial.println("  Speak or tap near the microphone to observe live audio levels:");
    Serial.println("  -------------------------------------------------------------");

    unsigned long start_time = millis();
    while (millis() - start_time < (unsigned long)(duration_seconds * 1000)) {
        float rms = g_latest_chunk_rms;
        float max_val = g_latest_chunk_peak;

        int bars = (int)(rms / 300.0f);
        if (bars > 30) bars = 30;

        Serial.printf("  RMS: %6.1f | Peak: %6.1f | [", rms, max_val);
        for (int b = 0; b < 30; b++) {
            Serial.print(b < bars ? "#" : " ");
        }
        Serial.println("]");

        if (oled_available) {
            oled.clearDisplay();
            oled.setCursor(8, 4);
            oled.println("MIC VU METER");
            oled.drawLine(4, 16, 124, 16, SSD1306_WHITE);
            oled.setCursor(8, 22);
            oled.printf("RMS:  %.0f\n", rms);
            oled.setCursor(8, 34);
            oled.printf("Peak: %.0f\n", max_val);
            oled.drawRect(8, 48, 112, 12, SSD1306_WHITE);
            int fill_w = (int)((rms / 4000.0f) * 108.0f);
            if (fill_w > 108) fill_w = 108;
            oled.fillRect(10, 50, fill_w, 8, SSD1306_WHITE);
            oled.display();
        }
        delay(80);
    }

    s_last_infer_frame_id = 0;
    Serial.println("  -------------------------------------------------------------");
    Serial.println("[PASS] INMP441 Microphone Test Completed.");
    oledShowListening();
}

// ==============================================================================
// 9. INSTANT STREAMING NEURAL INFERENCE (SLIDING INCREMENTAL WINDOW)
// ==============================================================================
bool runStreamingInference() {
    uint32_t t_start = micros();

    // 1. Capture atomic chronological 1.0 second window + current frame sequence ID
    uint32_t snap_frame = copyLatest1SecondAudio(inference_audio_window);
    int delta_frames = (s_last_infer_frame_id == 0) ? 49 : (int)(snap_frame - s_last_infer_frame_id);
    if (delta_frames < 0 || delta_frames > 49) delta_frames = 49;

    // 2. Run Incremental Mel + Dual-Core HWC W76 Neural Forward Pass
    float confidence = 0.0f;
    float logits[12];
    int best_cls = w76_predict_audio_streaming(inference_audio_window, delta_frames, &confidence, logits);
    s_last_infer_frame_id = snap_frame;
    uint32_t latency_us = micros() - t_start;

    const char* detected_label = KWS_CLASS_LABELS[best_cls];
    Serial.printf("[INFER] Top: %-8s (%.1f%%) | Latency: %.2f ms (new=%df)\n",
                  detected_label, confidence * 100.0f, latency_us / 1000.0f, delta_frames);

    unsigned long now = millis();
    if (best_cls >= 2 && confidence >= DETECTION_THRESHOLD && (now - last_trigger_time > DEBOUNCE_COOLDOWN_MS)) {
        last_trigger_time = now;
        onKeywordDetected(detected_label, confidence, latency_us);
        return true;
    }

    return false;
}

// ==============================================================================
// 10. ARDUINO SETUP ROUTINE
// ==============================================================================
void setup() {
    Serial.begin(115200);
    delay(400);

    s_main_loop_task = xTaskGetCurrentTaskHandle();

    Serial.println("\n========================================================");
    Serial.println("  ESP32 Autonomous Real-Time Keyword Spotting System");
    Serial.printf("  Model Architecture   : %s (12 Classes)\n", KWS_MODEL_NAME);
    Serial.printf("  Parameters Flash     : 156.5 KB (%d parameters)\n", KWS_TOTAL_PARAMETERS);
    Serial.printf("  Target Audio Sample  : %d Hz (Dual-Core + ESP-DSP)\n", KWS_SAMPLE_RATE);
    Serial.println("--------------------------------------------------------");
    Serial.printf("  INMP441 Pinout       : SCK=GPIO26, WS=GPIO25, SD=GPIO33, L/R=GND\n");
    Serial.printf("  SSD1306 OLED Pinout  : SDA=GPIO21, SCL=GPIO22, VCC=3.3V\n");
    Serial.println("========================================================");

    pinMode(PIN_STATUS_LED, OUTPUT);
    pinMode(PIN_RELAY_OUTPUT, OUTPUT);
    digitalWrite(PIN_STATUS_LED, LOW);
    digitalWrite(PIN_RELAY_OUTPUT, LOW);

    // Boot LED 3-blink signal
    for (int i = 0; i < 3; i++) {
        digitalWrite(PIN_STATUS_LED, HIGH); delay(80);
        digitalWrite(PIN_STATUS_LED, LOW);  delay(80);
    }

    // 1. Initialize Dual-Core Neural Inference Engine & DRAM Tables
    if (!w76_init_engine()) {
        Serial.println("[ERROR] Failed to allocate W76 engine heap memory!");
        oledShowError("W76 HEAP", "Malloc failed");
    } else {
        Serial.printf("[OK] W76 Dual-Core + ESP-DSP Engine Initialized (Free Heap: %u KB)\n",
                      ESP.getFreeHeap() / 1024);
    }

    // 2. Initialize OLED Display
    bool oled_ok = setupOLED();
    if (oled_ok) {
        oledShowBoot();
        delay(600);
    }

    // 3. Initialize INMP441 Microphone + Core 0 Capture Task
    bool mic_ok = setupI2SMicrophone();
    if (!mic_ok) {
        Serial.println("[ERROR] Failed to start microphone. Please verify wiring!");
    } else {
        oledShowListening();
    }

    Serial.print("\n[READY] Listening for voice commands: ");
    for (int i = 2; i < KWS_NUM_CLASSES; i++) {
        Serial.printf("%s%s", KWS_CLASS_LABELS[i], (i == KWS_NUM_CLASSES - 1) ? "\n" : ", ");
    }
    Serial.println("\n[INTERACTIVE TEST COMMANDS]");
    Serial.println("  Type '1' or 'oled'  -> Run OLED Hardware Test");
    Serial.println("  Type '2' or 'mic'   -> Run INMP441 Microphone VU Meter Test");
    Serial.println("  Type '3' or 'bench' -> Run W76 Dual-Core Inference Benchmark");
    Serial.println("  Type 'go', 'stop', 'left', 'right', 'yes', 'no' -> Test Action Handler\n");
}

// ==============================================================================
// 11. ARDUINO MAIN LOOP (EVENT-DRIVEN CORE-1 INFERENCE + NON-BLOCKING UI)
// ==============================================================================
static unsigned long last_oled_update_time = 0;

void loop() {
    // Wait up to 20ms for immediate wakeup from Core-0 VAD when 60ms hop completes
    ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(20));

    // 1. Run low-latency sliding inference immediately when signaled
    if (g_infer_pending) {
        g_infer_pending = false;
        bool triggered = runStreamingInference();
        if (triggered) {
            voice_consecutive_chunks = 0;
            silence_consecutive_chunks = HANGOVER_CHUNKS + 1;
            speech_samples_accumulated = 0;
        }
    }

    // 2. Advance non-blocking LED blink state
    updateNonBlockingLED();

    // 3. OLED Live VU Meter & Auto-Revert Timer (never delays pending inference)
    if (showing_detection_on_oled) {
        if (millis() - detection_display_start > OLED_DISPLAY_HOLD_MS) {
            showing_detection_on_oled = false;
        }
    } else if (!g_infer_pending) {
        if (millis() - last_oled_update_time > 100) {
            last_oled_update_time = millis();
            bool is_voice = (voice_consecutive_chunks > 0);
            oledShowListening(g_latest_chunk_rms, is_voice);
        }
    }

    // 4. Interactive Serial Companion
    if (Serial.available() > 0) {
        String input = Serial.readStringUntil('\n');
        input.trim();

        if (input.equalsIgnoreCase("1") || input.equalsIgnoreCase("oled")) {
            runTestOLED();
        }
        else if (input.equalsIgnoreCase("2") || input.equalsIgnoreCase("mic")) {
            runTestMicrophone(5);
        }
        else if (input.equalsIgnoreCase("3") || input.equalsIgnoreCase("bench") || input.equalsIgnoreCase("infer")) {
            runTestInferenceBenchmark();
        }
        else if (input.equalsIgnoreCase("?") || input.equalsIgnoreCase("help")) {
            Serial.println("\n--- Available Commands ---");
            Serial.println("  1 / oled  : Test OLED display");
            Serial.println("  2 / mic   : Test INMP441 microphone (5 sec VU meter)");
            Serial.println("  3 / bench : Measure physical latency, free heap, flash");
            Serial.println("  Or type any vocabulary word: YES, NO, GO, STOP, LEFT, RIGHT, etc.");
        }
        else if (input.length() > 0) {
            bool matched = false;
            for (int c = 0; c < KWS_NUM_CLASSES; c++) {
                if (input.equalsIgnoreCase(KWS_CLASS_LABELS[c])) {
                    onKeywordDetected(KWS_CLASS_LABELS[c], 0.95f, 12000);
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                Serial.printf("[UNKNOWN] '%s' is not in model vocabulary. Type 'help' for options.\n", input.c_str());
            }
        }
    }
}
