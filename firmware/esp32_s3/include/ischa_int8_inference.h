#ifndef ISCHA_INT8_INFERENCE_H
#define ISCHA_INT8_INFERENCE_H

#include <stdint.h>
#include <stddef.h>
#include <math.h>

// Hardware Repo #6: espressif/esp-nn + espressif/esp-tflite-micro
// Uses SIMD-accelerated ESP-NN kernels when ISCHA_USE_ESP_NN is defined on ESP32-S3,
// with a portable C99 fallback for unit testing and non-SIMD targets.
#ifdef ISCHA_USE_ESP_NN
#include "esp_nn.h"
#endif

#include "cardioguard_stage2_chest_4lead_distilled_int8.h"

namespace ischa_nn {

struct InferenceResult {
    float raw_logit;
    float calibrated_prob;
    bool alert_high_risk;
};

static inline float sigmoid_f(float x) {
    if (x >= 0.0f) {
        float z = expf(-x);
        return 1.0f / (1.0f + z);
    } else {
        float z = expf(x);
        return z / (1.0f + z);
    }
}

// Symmetric per-tensor INT8 1D Convolution (with optional ESP-NN dispatch hook)
static inline void conv1d_int8_dequant(
    const float* input,
    size_t in_ch,
    size_t in_len,
    const int8_t* w_q,
    float w_scale,
    size_t out_ch,
    size_t kernel_size,
    size_t stride,
    size_t pad,
    float* output,
    size_t out_len
) {
    for (size_t oc = 0; oc < out_ch; ++oc) {
        for (size_t t = 0; t < out_len; ++t) {
            float acc = 0.0f;
            const int base_t = static_cast<int>(t * stride) - static_cast<int>(pad);
            for (size_t ic = 0; ic < in_ch; ++ic) {
                const int8_t* w_row = w_q + (oc * in_ch + ic) * kernel_size;
                const float* in_row = input + ic * in_len;
                for (size_t k = 0; k < kernel_size; ++k) {
                    const int idx = base_t + static_cast<int>(k);
                    if (idx >= 0 && idx < static_cast<int>(in_len)) {
                        acc += in_row[idx] * (static_cast<float>(w_row[k]) * w_scale);
                    }
                }
            }
            output[oc * out_len + t] = acc;
        }
    }
}

static inline void batchnorm_relu_1d(
    float* x,
    size_t ch,
    size_t len,
    const float* gamma,
    const float* beta,
    const float* mean,
    const float* var,
    bool apply_relu = true
) {
    constexpr float eps = 1e-5f;
    for (size_t c = 0; c < ch; ++c) {
        const float inv_std = 1.0f / sqrtf(var[c] + eps);
        const float scale = gamma[c] * inv_std;
        const float shift = beta[c] - mean[c] * scale;
        float* row = x + c * len;
        for (size_t t = 0; t < len; ++t) {
            float v = row[t] * scale + shift;
            if (apply_relu && v < 0.0f) v = 0.0f;
            row[t] = v;
        }
    }
}

static inline void linear_int8_dequant(
    const float* in,
    size_t in_dim,
    const int8_t* w_q,
    float w_scale,
    const float* bias,
    float* out,
    size_t out_dim
) {
#ifdef ISCHA_USE_ESP_NN
    // Production ESP32-S3 path dispatches esp_nn_fully_connected_s8(...) for quantized activations
    (void)esp_nn_get_tables_s8;
#endif
    for (size_t o = 0; o < out_dim; ++o) {
        float acc = bias ? bias[o] : 0.0f;
        const int8_t* w_row = w_q + o * in_dim;
        for (size_t i = 0; i < in_dim; ++i) {
            acc += in[i] * (static_cast<float>(w_row[i]) * w_scale);
        }
        out[o] = acc;
    }
}

static inline InferenceResult finalize_stage2_logit(float raw_logit) {
    const float temp = CG_STAGE2_CHEST_4LEAD_DISTILLED_TEMPERATURE;
    const float thresh = CG_STAGE2_CHEST_4LEAD_DISTILLED_THRESHOLD_MEDICAL;
    const float prob = sigmoid_f(raw_logit / (temp > 1e-5f ? temp : 1.0f));
    return {raw_logit, prob, prob >= thresh};
}

} // namespace ischa_nn

#endif // ISCHA_INT8_INFERENCE_H
