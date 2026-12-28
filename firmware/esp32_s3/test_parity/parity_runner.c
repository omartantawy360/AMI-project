/* Host C99 Parity Test Runner for Ischa v4 INT8 Inference Engine
 *
 * Compile (Linux/CI or MinGW):
 *   gcc -std=c99 -O2 -Wall -Wextra \
 *       -Iexports/esp32_s3 -Ifirmware/esp32_s3/main \
 *       firmware/esp32_s3/test_parity/parity_runner.c -lm -o parity_runner
 *
 * Usage:
 *   ./parity_runner <input_bin> <output_bin>
 *
 * Binary format:
 *   Input:  int32 N, then N * (float32 curr[4*5000], float32 base[4*5000])
 *   Output: int32 N, then N * (
 *             float32 emb_curr[128],
 *             float32 stage2_logit,
 *             float32 delta_logit,
 *             float32 delta_prob,
 *             float32 conformal_status,
 *             float32 culprit_probs[4],
 *             float32 arrhythmia_probs[4]
 *           )
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "ischa_inference_v4.h"

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <input_bin> <output_bin>\n", argv[0]);
        return 2;
    }

    FILE *fin = fopen(argv[1], "rb");
    if (!fin) {
        perror("fopen input");
        return 1;
    }
    FILE *fout = fopen(argv[2], "wb");
    if (!fout) {
        perror("fopen output");
        fclose(fin);
        return 1;
    }

    int32_t n = 0;
    if (fread(&n, sizeof(int32_t), 1, fin) != 1 || n <= 0) {
        fprintf(stderr, "Invalid sample count in input file\n");
        fclose(fin);
        fclose(fout);
        return 1;
    }
    fwrite(&n, sizeof(int32_t), 1, fout);

    const size_t ecg_elems = (size_t)ISCHA_STAGE2_IN_CH * (size_t)ISCHA_STAGE2_SEQ_LEN;
    float *curr = (float *)malloc(ecg_elems * sizeof(float));
    float *base = (float *)malloc(ecg_elems * sizeof(float));
    float *buf_a = (float *)malloc((size_t)ISCHA_STAGE2_SCRATCH_LEN * sizeof(float));
    float *buf_b = (float *)malloc((size_t)ISCHA_STAGE2_SCRATCH_LEN * sizeof(float));
    float *buf_skip = (float *)malloc((size_t)ISCHA_STAGE2_SCRATCH_LEN * sizeof(float));
    if (!curr || !base || !buf_a || !buf_b || !buf_skip) {
        fprintf(stderr, "Out of memory allocating buffers\n");
        return 1;
    }

    for (int32_t i = 0; i < n; ++i) {
        if (fread(curr, sizeof(float), ecg_elems, fin) != ecg_elems ||
            fread(base, sizeof(float), ecg_elems, fin) != ecg_elems) {
            fprintf(stderr, "Truncated input at sample %d\n", (int)i);
            return 1;
        }

        float emb_curr[ISCHA_STAGE2_EMB_DIM];
        float emb_base[ISCHA_STAGE2_EMB_DIM];
        float stage2_logit = 0.0f;
        float delta_logit = 0.0f;

        ischa_stage2_4l_forward(curr, emb_curr, &stage2_logit, buf_a, buf_b, buf_skip);
        ischa_stage2_4l_forward(base, emb_base, NULL, buf_a, buf_b, buf_skip);

        float delta_prob = ischa_personal_delta_v3_predict(
            emb_curr, emb_base, ISCHA_PERSONAL_DELTA_V4_TEMP, &delta_logit
        );
        float conf_status = (float)ischa_conformal_v4_classify(delta_prob);

        float culprit_probs[ISCHA_CULPRIT_V4_NUM_OUT];
        float arr_probs[ISCHA_ARRHYTHMIA_V4_NUM_OUT];
        ischa_culprit_v4_predict(emb_curr, culprit_probs);
        ischa_arrhythmia_v4_predict(emb_curr, arr_probs);

        fwrite(emb_curr, sizeof(float), ISCHA_STAGE2_EMB_DIM, fout);
        fwrite(&stage2_logit, sizeof(float), 1, fout);
        fwrite(&delta_logit, sizeof(float), 1, fout);
        fwrite(&delta_prob, sizeof(float), 1, fout);
        fwrite(&conf_status, sizeof(float), 1, fout);
        fwrite(culprit_probs, sizeof(float), ISCHA_CULPRIT_V4_NUM_OUT, fout);
        fwrite(arr_probs, sizeof(float), ISCHA_ARRHYTHMIA_V4_NUM_OUT, fout);
    }

    free(curr);
    free(base);
    free(buf_a);
    free(buf_b);
    free(buf_skip);
    fclose(fin);
    fclose(fout);
    return 0;
}
