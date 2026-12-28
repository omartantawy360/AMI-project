/* Ischa v4 (CardioGuard Band) — Complete Pure C99 INT8 Inference Engine
 *
 * Zero-malloc, header-only C99 implementation matching PyTorch exactly for:
 *   1. Stage2-4L EdgeStudentResNetSE (4x5000 -> 128-d embedding + logit)
 *   2. Personal Baseline Delta Head v4 (128+128 -> logit + temp-scaled prob)
 *   3. Conformal Uncertainty Gate alpha=0.02 ([0.2365, 0.7398])
 *   4. Culprit Artery + VF/VT multi-task head (9.5 KB INT8)
 *   5. Arrhythmia Co-Screen multi-task head (9.5 KB INT8)
 *   6. Dynamic Triage (ST-Trend dST/dt + Severity Grade 0-3)
 *
 * Buffer sizing (caller-supplied, zero heap allocation inside engine):
 *   buf_a:    ISCHA_STAGE2_SCRATCH_LEN floats (80,000 = max 32*2500)
 *   buf_b:    ISCHA_STAGE2_SCRATCH_LEN floats (80,000 = max 32*2500)
 *   buf_skip: ISCHA_STAGE2_SCRATCH_LEN floats (split into two 40,000 halves for
 *             tmp_main and tmp_skip; max ResSE output is 64*313 = 20,032 floats)
 *
 * Optional ESP-DSP acceleration:
 *   Define ISCHA_USE_ESP_DSP when compiling with espressif/esp-dsp on ESP32-S3.
 */
#ifndef ISCHA_INFERENCE_V4_H
#define ISCHA_INFERENCE_V4_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "cardioguard_stage2_chest_4lead_v4_int8.h"
#include "ischa_personal_delta_v3_int8.h"
#include "ischa_conformal_gate_v4.h"
#include "ischa_culprit_artery_v4_int8.h"
#include "ischa_arrhythmia_coscreen_v4_int8.h"
#include "ischa_dynamic_triage_v4.h"

#ifdef ISCHA_USE_ESP_DSP
#include "esp_dsp.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define ISCHA_STAGE2_IN_CH           4
#define ISCHA_STAGE2_SEQ_LEN         5000
#define ISCHA_STAGE2_EMB_DIM         128
#define ISCHA_STAGE2_HEAD_HID        48
#define ISCHA_STAGE2_SCRATCH_LEN     80000
#define ISCHA_STAGE2_SKIP_HALF       40000
#define ISCHA_PERSONAL_DELTA_V4_TEMP 1.373191f

typedef struct {
    float emb_curr[ISCHA_STAGE2_EMB_DIM];
    float stage2_logit;
    float delta_logit;
    float delta_prob;
    int conformal_status;
    float culprit_probs[ISCHA_CULPRIT_V4_NUM_OUT];
    float arrhythmia_probs[ISCHA_ARRHYTHMIA_V4_NUM_OUT];
    IschaDynamicTriageResult triage;
} IschaV4ScreenResult;

static inline float ischa_sigmoidf(float z) {
    if (z > 30.0f) return 1.0f;
    if (z < -30.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-z));
}

static inline float ischa_reluf(float v) {
    return v > 0.0f ? v : 0.0f;
}

static inline float ischa_dotprod_f32(const float *a, const float *b, int len) {
#ifdef ISCHA_USE_ESP_DSP
    float res = 0.0f;
    dsps_dotprod_f32(a, b, &res, len);
    return res;
#else
    float acc = 0.0f;
    for (int i = 0; i < len; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
#endif
}

/* Conv1d (INT8 symmetric weights) + BatchNorm1d (inference) + optional ReLU.
 * Layout: in [in_ch, in_len], out [out_ch, out_len], w_q [out_ch, in_ch, k].
 */
static inline void ischa_conv1d_bn_i8(
    const float *in, int in_ch, int in_len,
    float *out, int out_ch,
    int k, int stride, int pad,
    const int8_t *w_q, float w_scale,
    const float *bn_w, const float *bn_b,
    const float *bn_mean, const float *bn_var,
    int apply_relu
) {
    const int out_len = (in_len + 2 * pad - k) / stride + 1;
    const float eps = 1e-5f;

    for (int oc = 0; oc < out_ch; ++oc) {
        const float inv_std = 1.0f / sqrtf(bn_var[oc] + eps);
        const float g = bn_w[oc] * inv_std;
        const float b = bn_b[oc] - bn_mean[oc] * g;
        const int8_t *w_oc = w_q + (size_t)oc * (size_t)in_ch * (size_t)k;
        float *out_oc = out + (size_t)oc * (size_t)out_len;

        for (int t = 0; t < out_len; ++t) {
            const int in_base = t * stride - pad;
            float acc = 0.0f;
            for (int ic = 0; ic < in_ch; ++ic) {
                const float *in_ic = in + (size_t)ic * (size_t)in_len;
                const int8_t *w_ic = w_oc + (size_t)ic * (size_t)k;
                for (int ki = 0; ki < k; ++ki) {
                    const int pos = in_base + ki;
                    if (pos >= 0 && pos < in_len) {
                        acc += in_ic[pos] * (float)w_ic[ki];
                    }
                }
            }
            float y = (acc * w_scale) * g + b;
            out_oc[t] = apply_relu ? ischa_reluf(y) : y;
        }
    }
}

/* PyTorch-matching MaxPool1d (only compares valid in-bounds indices). */
static inline void ischa_maxpool1d(
    const float *in, int ch, int in_len,
    float *out, int k, int stride, int pad
) {
    const int out_len = (in_len + 2 * pad - k) / stride + 1;
    for (int c = 0; c < ch; ++c) {
        const float *in_c = in + (size_t)c * (size_t)in_len;
        float *out_c = out + (size_t)c * (size_t)out_len;
        for (int t = 0; t < out_len; ++t) {
            const int in_base = t * stride - pad;
            float m = -1e30f;
            for (int ki = 0; ki < k; ++ki) {
                const int pos = in_base + ki;
                if (pos >= 0 && pos < in_len) {
                    float v = in_c[pos];
                    if (v > m) m = v;
                }
            }
            out_c[t] = m;
        }
    }
}

/* Squeeze-and-Excitation channel attention in-place on buf [ch, len]. */
static inline void ischa_se_block_i8(
    float *buf, int ch, int len, int mid_ch,
    const int8_t *fc1_q, float fc1_scale, const float *fc1_b,
    const int8_t *fc2_q, float fc2_scale, const float *fc2_b
) {
    float avg[128];
    float hid[32];
    const float inv_len = 1.0f / (float)len;

    for (int c = 0; c < ch; ++c) {
        const float *row = buf + (size_t)c * (size_t)len;
        float s = 0.0f;
        for (int t = 0; t < len; ++t) s += row[t];
        avg[c] = s * inv_len;
    }

    for (int m = 0; m < mid_ch; ++m) {
        const int8_t *w_row = fc1_q + (size_t)m * (size_t)ch;
        float acc = 0.0f;
        for (int c = 0; c < ch; ++c) acc += avg[c] * (float)w_row[c];
        hid[m] = ischa_reluf(acc * fc1_scale + fc1_b[m]);
    }

    for (int c = 0; c < ch; ++c) {
        const int8_t *w_row = fc2_q + (size_t)c * (size_t)mid_ch;
        float acc = 0.0f;
        for (int m = 0; m < mid_ch; ++m) acc += hid[m] * (float)w_row[m];
        const float gate = ischa_sigmoidf(acc * fc2_scale + fc2_b[c]);
        float *row = buf + (size_t)c * (size_t)len;
        for (int t = 0; t < len; ++t) row[t] *= gate;
    }
}

/* ResSEBlock1D with stride=2 downsample shortcut.
 * All 4 pointers (in_buf, out_buf, tmp_main, tmp_skip) must be non-aliasing.
 */
static inline int ischa_resse_block_i8(
    const float *in_buf, int in_ch, int in_len,
    float *out_buf, float *tmp_main, float *tmp_skip,
    int out_ch, int k, int stride,
    const int8_t *c1_q, float c1_s,
    const float *bn1_w, const float *bn1_b, const float *bn1_m, const float *bn1_v,
    const int8_t *c2_q, float c2_s,
    const float *bn2_w, const float *bn2_b, const float *bn2_m, const float *bn2_v,
    int se_mid,
    const int8_t *se1_q, float se1_s, const float *se1_b,
    const int8_t *se2_q, float se2_s, const float *se2_b,
    const int8_t *ds_q, float ds_s,
    const float *ds_w, const float *ds_b, const float *ds_m, const float *ds_v
) {
    const int pad = k / 2;
    const int out_len = (in_len + 2 * pad - k) / stride + 1;

    ischa_conv1d_bn_i8(in_buf, in_ch, in_len, tmp_main, out_ch, k, stride, pad, c1_q, c1_s, bn1_w, bn1_b, bn1_m, bn1_v, 1);
    ischa_conv1d_bn_i8(tmp_main, out_ch, out_len, out_buf, out_ch, k, 1, pad, c2_q, c2_s, bn2_w, bn2_b, bn2_m, bn2_v, 0);
    ischa_se_block_i8(out_buf, out_ch, out_len, se_mid, se1_q, se1_s, se1_b, se2_q, se2_s, se2_b);

    ischa_conv1d_bn_i8(in_buf, in_ch, in_len, tmp_skip, out_ch, 1, stride, 0, ds_q, ds_s, ds_w, ds_b, ds_m, ds_v, 0);

    const int total = out_ch * out_len;
    for (int i = 0; i < total; ++i) {
        out_buf[i] = ischa_reluf(out_buf[i] + tmp_skip[i]);
    }
    return out_len;
}

/* Forward pass of Stage2-4L EdgeStudentResNetSE (4x5000).
 * Writes 128-d embedding to `out_emb` and raw pre-sigmoid logit to `*out_logit`.
 */
static inline void ischa_stage2_4l_forward(
    const float *ecg_4x5000,
    float out_emb[ISCHA_STAGE2_EMB_DIM],
    float *out_logit,
    float *buf_a,
    float *buf_b,
    float *buf_skip
) {
    float *tmp_main = buf_skip;
    float *tmp_skip = buf_skip + ISCHA_STAGE2_SKIP_HALF;

    /* Stem: Conv1d(4->32, k=13, s=2, p=6) + BN + ReLU -> 32x2500 */
    ischa_conv1d_bn_i8(
        ecg_4x5000, 4, 5000, buf_a, 32, 13, 2, 6,
        cg_stage2_chest_4lead_v4_stem_0_weight__q,
        cg_stage2_chest_4lead_v4_stem_0_weight__scale[0],
        cg_stage2_chest_4lead_v4_stem_1_weight,
        cg_stage2_chest_4lead_v4_stem_1_bias,
        cg_stage2_chest_4lead_v4_stem_1_running_mean,
        cg_stage2_chest_4lead_v4_stem_1_running_var,
        1
    );
    /* MaxPool1d(k=3, s=2, p=1) -> 32x1250 */
    ischa_maxpool1d(buf_a, 32, 2500, buf_b, 3, 2, 1);

    /* Layer 1: buf_b (32x1250) -> buf_a (32x625) */
    const int l1 = ischa_resse_block_i8(
        buf_b, 32, 1250, buf_a, tmp_main, tmp_skip,
        32, 7, 2,
        cg_stage2_chest_4lead_v4_layer1_conv1_weight__q, cg_stage2_chest_4lead_v4_layer1_conv1_weight__scale[0],
        cg_stage2_chest_4lead_v4_layer1_bn1_weight, cg_stage2_chest_4lead_v4_layer1_bn1_bias,
        cg_stage2_chest_4lead_v4_layer1_bn1_running_mean, cg_stage2_chest_4lead_v4_layer1_bn1_running_var,
        cg_stage2_chest_4lead_v4_layer1_conv2_weight__q, cg_stage2_chest_4lead_v4_layer1_conv2_weight__scale[0],
        cg_stage2_chest_4lead_v4_layer1_bn2_weight, cg_stage2_chest_4lead_v4_layer1_bn2_bias,
        cg_stage2_chest_4lead_v4_layer1_bn2_running_mean, cg_stage2_chest_4lead_v4_layer1_bn2_running_var,
        4,
        cg_stage2_chest_4lead_v4_layer1_se_fc_2_weight__q, cg_stage2_chest_4lead_v4_layer1_se_fc_2_weight__scale[0], cg_stage2_chest_4lead_v4_layer1_se_fc_2_bias,
        cg_stage2_chest_4lead_v4_layer1_se_fc_4_weight__q, cg_stage2_chest_4lead_v4_layer1_se_fc_4_weight__scale[0], cg_stage2_chest_4lead_v4_layer1_se_fc_4_bias,
        cg_stage2_chest_4lead_v4_layer1_downsample_0_weight__q, cg_stage2_chest_4lead_v4_layer1_downsample_0_weight__scale[0],
        cg_stage2_chest_4lead_v4_layer1_downsample_1_weight, cg_stage2_chest_4lead_v4_layer1_downsample_1_bias,
        cg_stage2_chest_4lead_v4_layer1_downsample_1_running_mean, cg_stage2_chest_4lead_v4_layer1_downsample_1_running_var
    );

    /* Layer 2: buf_a (32x625) -> buf_b (64x313) */
    const int l2 = ischa_resse_block_i8(
        buf_a, 32, l1, buf_b, tmp_main, tmp_skip,
        64, 7, 2,
        cg_stage2_chest_4lead_v4_layer2_conv1_weight__q, cg_stage2_chest_4lead_v4_layer2_conv1_weight__scale[0],
        cg_stage2_chest_4lead_v4_layer2_bn1_weight, cg_stage2_chest_4lead_v4_layer2_bn1_bias,
        cg_stage2_chest_4lead_v4_layer2_bn1_running_mean, cg_stage2_chest_4lead_v4_layer2_bn1_running_var,
        cg_stage2_chest_4lead_v4_layer2_conv2_weight__q, cg_stage2_chest_4lead_v4_layer2_conv2_weight__scale[0],
        cg_stage2_chest_4lead_v4_layer2_bn2_weight, cg_stage2_chest_4lead_v4_layer2_bn2_bias,
        cg_stage2_chest_4lead_v4_layer2_bn2_running_mean, cg_stage2_chest_4lead_v4_layer2_bn2_running_var,
        8,
        cg_stage2_chest_4lead_v4_layer2_se_fc_2_weight__q, cg_stage2_chest_4lead_v4_layer2_se_fc_2_weight__scale[0], cg_stage2_chest_4lead_v4_layer2_se_fc_2_bias,
        cg_stage2_chest_4lead_v4_layer2_se_fc_4_weight__q, cg_stage2_chest_4lead_v4_layer2_se_fc_4_weight__scale[0], cg_stage2_chest_4lead_v4_layer2_se_fc_4_bias,
        cg_stage2_chest_4lead_v4_layer2_downsample_0_weight__q, cg_stage2_chest_4lead_v4_layer2_downsample_0_weight__scale[0],
        cg_stage2_chest_4lead_v4_layer2_downsample_1_weight, cg_stage2_chest_4lead_v4_layer2_downsample_1_bias,
        cg_stage2_chest_4lead_v4_layer2_downsample_1_running_mean, cg_stage2_chest_4lead_v4_layer2_downsample_1_running_var
    );

    /* Layer 3: buf_b (64x313) -> buf_a (96x157) */
    const int l3 = ischa_resse_block_i8(
        buf_b, 64, l2, buf_a, tmp_main, tmp_skip,
        96, 5, 2,
        cg_stage2_chest_4lead_v4_layer3_conv1_weight__q, cg_stage2_chest_4lead_v4_layer3_conv1_weight__scale[0],
        cg_stage2_chest_4lead_v4_layer3_bn1_weight, cg_stage2_chest_4lead_v4_layer3_bn1_bias,
        cg_stage2_chest_4lead_v4_layer3_bn1_running_mean, cg_stage2_chest_4lead_v4_layer3_bn1_running_var,
        cg_stage2_chest_4lead_v4_layer3_conv2_weight__q, cg_stage2_chest_4lead_v4_layer3_conv2_weight__scale[0],
        cg_stage2_chest_4lead_v4_layer3_bn2_weight, cg_stage2_chest_4lead_v4_layer3_bn2_bias,
        cg_stage2_chest_4lead_v4_layer3_bn2_running_mean, cg_stage2_chest_4lead_v4_layer3_bn2_running_var,
        12,
        cg_stage2_chest_4lead_v4_layer3_se_fc_2_weight__q, cg_stage2_chest_4lead_v4_layer3_se_fc_2_weight__scale[0], cg_stage2_chest_4lead_v4_layer3_se_fc_2_bias,
        cg_stage2_chest_4lead_v4_layer3_se_fc_4_weight__q, cg_stage2_chest_4lead_v4_layer3_se_fc_4_weight__scale[0], cg_stage2_chest_4lead_v4_layer3_se_fc_4_bias,
        cg_stage2_chest_4lead_v4_layer3_downsample_0_weight__q, cg_stage2_chest_4lead_v4_layer3_downsample_0_weight__scale[0],
        cg_stage2_chest_4lead_v4_layer3_downsample_1_weight, cg_stage2_chest_4lead_v4_layer3_downsample_1_bias,
        cg_stage2_chest_4lead_v4_layer3_downsample_1_running_mean, cg_stage2_chest_4lead_v4_layer3_downsample_1_running_var
    );

    /* Layer 4: buf_a (96x157) -> buf_b (128x79) */
    const int l4 = ischa_resse_block_i8(
        buf_a, 96, l3, buf_b, tmp_main, tmp_skip,
        128, 5, 2,
        cg_stage2_chest_4lead_v4_layer4_conv1_weight__q, cg_stage2_chest_4lead_v4_layer4_conv1_weight__scale[0],
        cg_stage2_chest_4lead_v4_layer4_bn1_weight, cg_stage2_chest_4lead_v4_layer4_bn1_bias,
        cg_stage2_chest_4lead_v4_layer4_bn1_running_mean, cg_stage2_chest_4lead_v4_layer4_bn1_running_var,
        cg_stage2_chest_4lead_v4_layer4_conv2_weight__q, cg_stage2_chest_4lead_v4_layer4_conv2_weight__scale[0],
        cg_stage2_chest_4lead_v4_layer4_bn2_weight, cg_stage2_chest_4lead_v4_layer4_bn2_bias,
        cg_stage2_chest_4lead_v4_layer4_bn2_running_mean, cg_stage2_chest_4lead_v4_layer4_bn2_running_var,
        16,
        cg_stage2_chest_4lead_v4_layer4_se_fc_2_weight__q, cg_stage2_chest_4lead_v4_layer4_se_fc_2_weight__scale[0], cg_stage2_chest_4lead_v4_layer4_se_fc_2_bias,
        cg_stage2_chest_4lead_v4_layer4_se_fc_4_weight__q, cg_stage2_chest_4lead_v4_layer4_se_fc_4_weight__scale[0], cg_stage2_chest_4lead_v4_layer4_se_fc_4_bias,
        cg_stage2_chest_4lead_v4_layer4_downsample_0_weight__q, cg_stage2_chest_4lead_v4_layer4_downsample_0_weight__scale[0],
        cg_stage2_chest_4lead_v4_layer4_downsample_1_weight, cg_stage2_chest_4lead_v4_layer4_downsample_1_bias,
        cg_stage2_chest_4lead_v4_layer4_downsample_1_running_mean, cg_stage2_chest_4lead_v4_layer4_downsample_1_running_var
    );

    /* Global AdaptiveAvgPool1d(1) -> 128-d embedding */
    const float inv_l4 = 1.0f / (float)l4;
    for (int c = 0; c < ISCHA_STAGE2_EMB_DIM; ++c) {
        const float *row = buf_b + (size_t)c * (size_t)l4;
        float s = 0.0f;
        for (int t = 0; t < l4; ++t) s += row[t];
        out_emb[c] = s * inv_l4;
    }

    /* Classification head: Linear(128->48) + ReLU + Linear(48->1) */
    if (out_logit != NULL) {
        float hid[ISCHA_STAGE2_HEAD_HID];
        const float h0_s = cg_stage2_chest_4lead_v4_head_0_weight__scale[0];
        for (int j = 0; j < ISCHA_STAGE2_HEAD_HID; ++j) {
            const int8_t *w_row = cg_stage2_chest_4lead_v4_head_0_weight__q + (size_t)j * ISCHA_STAGE2_EMB_DIM;
            float acc = 0.0f;
            for (int i = 0; i < ISCHA_STAGE2_EMB_DIM; ++i) {
                acc += out_emb[i] * (float)w_row[i];
            }
            hid[j] = ischa_reluf(acc * h0_s + cg_stage2_chest_4lead_v4_head_0_bias[j]);
        }
        const float h3_s = cg_stage2_chest_4lead_v4_head_3_weight__scale[0];
        float acc = 0.0f;
        for (int j = 0; j < ISCHA_STAGE2_HEAD_HID; ++j) {
            acc += hid[j] * (float)cg_stage2_chest_4lead_v4_head_3_weight__q[j];
        }
        *out_logit = acc * h3_s + cg_stage2_chest_4lead_v4_head_3_bias[0];
    }
}

/* Personal Baseline Delta Head v4 (INT8 weights AND INT8 biases).
 * Returns temperature-scaled AMI probability; optionally writes raw logit.
 */
static inline float ischa_personal_delta_v3_predict(
    const float emb_curr[ISCHA_PERSONAL_DELTA_V3_EMB_DIM],
    const float emb_base[ISCHA_PERSONAL_DELTA_V3_EMB_DIM],
    float temperature,
    float *out_logit
) {
    float fused[ISCHA_PERSONAL_DELTA_V3_EMB_DIM * 4];
    for (int i = 0; i < ISCHA_PERSONAL_DELTA_V3_EMB_DIM; ++i) {
        const float d = emb_curr[i] - emb_base[i];
        fused[i] = emb_curr[i];
        fused[ISCHA_PERSONAL_DELTA_V3_EMB_DIM + i] = d;
        fused[ISCHA_PERSONAL_DELTA_V3_EMB_DIM * 2 + i] = fabsf(d);
        fused[ISCHA_PERSONAL_DELTA_V3_EMB_DIM * 3 + i] = emb_curr[i] * emb_base[i];
    }

    const int in_dim = ISCHA_PERSONAL_DELTA_V3_EMB_DIM * 4;
    float hid[ISCHA_PERSONAL_DELTA_V3_HIDDEN_DIM];
    for (int j = 0; j < ISCHA_PERSONAL_DELTA_V3_HIDDEN_DIM; ++j) {
        const int8_t *w_row = ischa_personal_delta_v3_net_0_weight + (size_t)j * (size_t)in_dim;
        float acc = 0.0f;
        for (int i = 0; i < in_dim; ++i) {
            acc += fused[i] * (float)w_row[i];
        }
        const float b = (float)ischa_personal_delta_v3_net_0_bias[j] * ischa_personal_delta_v3_net_0_bias_scale;
        hid[j] = ischa_reluf(acc * ischa_personal_delta_v3_net_0_weight_scale + b);
    }

    float acc = 0.0f;
    for (int j = 0; j < ISCHA_PERSONAL_DELTA_V3_HIDDEN_DIM; ++j) {
        acc += hid[j] * (float)ischa_personal_delta_v3_net_3_weight[j];
    }
    const float b_out = (float)ischa_personal_delta_v3_net_3_bias[0] * ischa_personal_delta_v3_net_3_bias_scale;
    const float logit = acc * ischa_personal_delta_v3_net_3_weight_scale + b_out;
    if (out_logit != NULL) *out_logit = logit;
    const float safe_t = (temperature > 1e-4f) ? temperature : 1.0f;
    return ischa_sigmoidf(logit / safe_t);
}

/* Complete end-to-end Ischa v4 screening call on a single 4x5000 ECG window. */
static inline void ischa_full_v4_screen(
    const float *ecg_4x5000,
    const float emb_base[ISCHA_STAGE2_EMB_DIM],
    IschaStTrendState *trend_state,
    float st60_mv,
    float t_to_r_ratio,
    float j_to_r_ratio,
    float timestamp_sec,
    float *buf_a,
    float *buf_b,
    float *buf_skip,
    IschaV4ScreenResult *out
) {
    ischa_stage2_4l_forward(ecg_4x5000, out->emb_curr, &out->stage2_logit, buf_a, buf_b, buf_skip);
    out->delta_prob = ischa_personal_delta_v3_predict(
        out->emb_curr, emb_base, ISCHA_PERSONAL_DELTA_V4_TEMP, &out->delta_logit
    );
    out->conformal_status = ischa_conformal_v4_classify(out->delta_prob);
    ischa_culprit_v4_predict(out->emb_curr, out->culprit_probs);
    ischa_arrhythmia_v4_predict(out->emb_curr, out->arrhythmia_probs);
    ischa_st_trend_push(trend_state, st60_mv, timestamp_sec);
    out->triage = ischa_dynamic_triage_eval(trend_state, st60_mv, t_to_r_ratio, j_to_r_ratio, 1);
}

#ifdef __cplusplus
}
#endif

#endif /* ISCHA_INFERENCE_V4_H */
