/* One-worker resident controls on the original Qwen BF16 tensor.
 * Build with -O3 -mcpu=native and Accelerate (macOS) or OpenBLAS (Linux). */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
#include <arm_neon.h>
#endif

enum { M = 3584, K = 18944, BAND = 32, REPEATS = 21 };

static void *read_values(const char *path, size_t count, size_t width) {
  FILE *fp = fopen(path, "rb");
  void *data = malloc(count * width);
  if (!fp || !data || fread(data, width, count, fp) != count || fgetc(fp) != EOF) exit(1);
  fclose(fp);
  return data;
}

static float widen(uint16_t word) {
  uint32_t bits = (uint32_t)word << 16;
  float f;
  memcpy(&f, &bits, sizeof(f));
  return f;
}

#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
static float dot(const uint16_t *row, const uint16_t *x) {
  float32x4_t sums[4] = {0};
  for (int k = 0; k < K; k += 32) {
    for (int j = 0; j < 4; ++j) {
      sums[j] = vbfdotq_f32(sums[j], vreinterpretq_bf16_u16(vld1q_u16(row + k + 8 * j)),
                            vreinterpretq_bf16_u16(vld1q_u16(x + k + 8 * j)));
    }
  }
  return vaddvq_f32(vaddq_f32(vaddq_f32(sums[0], sums[1]), vaddq_f32(sums[2], sums[3])));
}
#endif

static int order(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
static double now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

int main(int argc, char **argv) {
  if (argc != 5) {
    fprintf(stderr, "usage: bf16_controls bfdot|band weights.bf16 x.bin ref.bin\n");
    return 2;
  }
  int band = !strcmp(argv[1], "band");
  if (!band && strcmp(argv[1], "bfdot")) return 2;
  uint16_t *a = read_values(argv[2], (size_t)M * K, 2), *x = read_values(argv[3], K, 2);
  double *ref = read_values(argv[4], M, 8), times[REPEATS];
  float *scratch = malloc(BAND * K * sizeof(float)), *xf = malloc(K * sizeof(float)), y[M];
  if (!scratch || !xf) return 1;
  for (int k = 0; k < K; ++k)
    xf[k] = widen(x[k]);
  for (int sample = -1; sample < REPEATS; ++sample) {
    double start = now();
    if (band) {
      for (int m = 0; m < M; m += BAND) {
        for (int i = 0; i < BAND * K; ++i)
          scratch[i] = widen(a[(size_t)m * K + i]);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, BAND, K, 1, scratch, K, xf, 1, 0, y + m, 1);
      }
    } else {
#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
      for (int m = 0; m < M; ++m)
        y[m] = dot(a + (size_t)m * K, x);
#else
      fprintf(stderr, "compiler target lacks Arm BF16 dot\n");
      return 2;
#endif
    }
    double ms = (now() - start) * 1000;
    for (int m = 0; m < M; ++m)
      if (!(fabs(y[m] - ref[m]) <= 0.0003 * fabs(ref[m]) + 0.001)) return 1;
    if (sample >= 0) times[sample] = ms;
  }
  qsort(times, REPEATS, sizeof(double), order);
  printf("%s %.4f ms\n", argv[1], times[REPEATS / 2]);
  free(a);
  free(x);
  free(ref);
  free(xf);
  free(scratch);
  return 0;
}
