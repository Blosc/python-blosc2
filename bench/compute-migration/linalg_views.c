/* Standalone replay of linalg_views.py fixtures; no Python or numerical callbacks. */
#define _DARWIN_C_SOURCE

#define _POSIX_C_SOURCE 200809L
#include "b2nd_matmul.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)
#define ND B2ND_MATMUL_MAX_DIM

typedef struct {
  b2nd_matmul_view view;
  int64_t header[90];
  void *bytes;
  b2nd_context_t *context;
  blosc2_dparams *dparams;
  char *urlpath;
} fixture;

static fixture read_fixture(const char *directory, int index, int threads, bool persistent) {
  fixture f = {0};
  char path[4096];
  REQUIRE(snprintf(path, sizeof(path), "%s/%d.bin", directory, index) < (int)sizeof(path));
  FILE *fp = fopen(path, "rb"); REQUIRE(fp);
  REQUIRE(fread(f.header, sizeof(f.header), 1, fp) == 1);
  int64_t *h = f.header;
  REQUIRE((h[0] == 4 || h[0] == 8) && h[1] >= 2 && h[1] <= ND && h[2] <= B2ND_MAX_DIM && h[2] >= -1 && h[3] >= 0 && h[4] >= 0);
  f.bytes = malloc((size_t)h[3]+1); REQUIRE(f.bytes);
  REQUIRE(fread(f.bytes, 1, (size_t)h[3], fp) == (size_t)h[3]); fclose(fp);
  f.view.data = f.bytes; f.view.nbytes = (size_t)h[3]; f.view.offset = (size_t)h[4];
  f.view.typesize = (int32_t)h[0]; f.view.ndim = (int8_t)h[1];
  memcpy(f.view.shape, h+5, ND*sizeof(int64_t));
  memcpy(f.view.strides, h+5+ND, ND*sizeof(int64_t));
  if (h[2] >= 0) {
    int32_t chunks[B2ND_MAX_DIM], blocks[B2ND_MAX_DIM];
    for (int d = 0; d < h[2]; ++d) {
      REQUIRE(h[5+3*ND+d] > 0 && h[5+3*ND+d] <= INT32_MAX && h[5+4*ND+d] > 0 && h[5+4*ND+d] <= INT32_MAX);
      chunks[d] = (int32_t)h[5+3*ND+d]; blocks[d] = (int32_t)h[5+4*ND+d];
    }
    char dtype[] = "=f8"; dtype[2] = (char)('0'+h[0]);
    blosc2_cparams cp = BLOSC2_CPARAMS_DEFAULTS;
    cp.typesize = (int32_t)h[0]; cp.nthreads = (int16_t)threads; cp.compcode = BLOSC_LZ4; cp.clevel = 1; cp.splitmode = BLOSC_AUTO_SPLIT;
    /* Contexts borrow these settings and the path across requests. */
    f.dparams = malloc(sizeof(*f.dparams)); REQUIRE(f.dparams);
    *f.dparams = BLOSC2_DPARAMS_DEFAULTS; f.dparams->nthreads = (int16_t)threads;
    blosc2_storage storage = BLOSC2_STORAGE_DEFAULTS; storage.cparams = &cp; storage.dparams = f.dparams;
    if (persistent && index == 2) {
      REQUIRE(snprintf(path, sizeof(path), "%s/direct-result.b2nd", directory) < (int)sizeof(path));
      f.urlpath = strdup(path); REQUIRE(f.urlpath);
      remove(path); storage.urlpath = f.urlpath; storage.contiguous = true;
    }
    f.context = b2nd_create_ctx(&storage, (int8_t)h[2], h+5+2*ND, chunks, blocks, dtype, DTYPE_NUMPY_FORMAT, NULL, 0);
    REQUIRE(f.context);
    if (index != 2) {
      REQUIRE(b2nd_from_cbuffer(f.context, &f.view.array, f.bytes, h[3]) == 0);
      free(f.bytes); f.bytes = NULL;
    }
  }
  return f;
}

static double now(void) {
  struct timespec t; REQUIRE(clock_gettime(CLOCK_MONOTONIC, &t) == 0);
  return (double)t.tv_sec+(double)t.tv_nsec*1e-9;
}
static int order(const void *a, const void *b) {
  return (*(const double *)a > *(const double *)b)-(*(const double *)a < *(const double *)b);
}

static void request(fixture *f, const b2nd_matmul_options *options,
                    b2nd_matmul_view_report *report, const char *directory, bool persistent) {
  b2nd_array_t *previous = f[2].view.array;
  void *resident = f[2].view.data;
  f[2].view.array = NULL;
  if (persistent) {
    char path[4096]; REQUIRE(snprintf(path, sizeof(path), "%s/direct-result.b2nd", directory) < (int)sizeof(path));
    remove(path);
  }
  if (f[2].context) REQUIRE(b2nd_zeros(f[2].context, &f[2].view.array) == 0);
  else { f[2].view.data = malloc((size_t)f[2].header[3]+1); REQUIRE(f[2].view.data); }
  REQUIRE(b2nd_matmul_float_views(&f[0].view, &f[1].view, &f[2].view, options, report) == 0);
  if (previous) b2nd_free(previous);
  if (!f[2].context) free(resident);
}

int main(int argc, char **argv) {
  REQUIRE(argc == 4 || argc == 5);
  int threads = atoi(argv[2]), repeat = atoi(argv[3]);
  REQUIRE(threads > 0 && threads <= 32 && repeat > 0 && repeat <= 1000);
  bool persistent = argc == 5 && strcmp(argv[4], "persistent") == 0;
  blosc2_init(); blosc2_set_nthreads((int16_t)threads);
  const char *provider = getenv("B2ND_BENCH_BLAS");
  if (provider) { b2nd_clear_cblas_candidates(); REQUIRE(b2nd_add_cblas_candidate(provider) == 0); }
  REQUIRE(b2nd_init_cblas() >= 0);
  fixture f[3];
  for (int i = 0; i < 3; ++i) f[i] = read_fixture(argv[1], i, threads, persistent);
  size_t bytes = (size_t)f[2].header[3];
  void *actual = malloc(bytes+1); REQUIRE(actual);
  b2nd_matmul_options options = {0}; options.nthreads = (int16_t)threads;
  b2nd_matmul_view_report report;
  double times[1000], cold = 0;
  f[2].view.data = NULL;
  for (int warm = 0; warm < 3; ++warm) {
    double start = now();
    request(f,&options,&report,argv[1],persistent);
    if (!warm) {
      cold = now()-start;
      if (f[2].view.array) REQUIRE(b2nd_to_cbuffer(f[2].view.array, actual, (int64_t)bytes) == 0);
      else memcpy(actual, f[2].view.data, bytes);
      for (size_t i = 0; i < bytes/(size_t)f[2].view.typesize; ++i) {
        double got = f[2].view.typesize == 4 ? ((float *)actual)[i] : ((double *)actual)[i];
        double expected = f[2].view.typesize == 4 ? ((float *)f[2].bytes)[i] : ((double *)f[2].bytes)[i];
        double tolerance = f[2].view.typesize == 4 ? 0.003+0.0003*fabs(expected) : 3e-11+3e-12*fabs(expected);
        REQUIRE(fabs(got-expected) <= tolerance);
      }
    }
  }
  double start = now(); request(f,&options,&report,argv[1],persistent);
  int batch = (int)fmin(32.0, fmax(1.0, 0.003/fmax(now()-start,1e-9)));
  for (int sample = 0; sample < repeat; ++sample) {
    start = now();
    for (int i = 0; i < batch; ++i) request(f,&options,&report,argv[1],persistent);
    times[sample] = (now()-start)/batch;
  }
  qsort(times, (size_t)repeat, sizeof(double), order);
  struct rusage usage; REQUIRE(getrusage(RUSAGE_SELF, &usage) == 0);
  printf("{\"median_ms\":%.9g,\"cold_ms\":%.9g,\"peak_rss\":%ld,\"backend\":%d,\"workers\":%zu,\"blas_threads\":%d,\"isolated_blas\":%s,\"tasks\":%zu,\"kernel_calls\":%zu,\"decodes\":%zu,\"gathered_bytes\":%zu,\"scratch_bytes\":%zu}\n",
         times[repeat/2]*1000, cold*1000, usage.ru_maxrss, report.execution.backend, report.execution.workers,
         report.blas_threads, report.isolated_blas ? "true" : "false", report.execution.tasks,
         report.execution.kernel_calls, report.execution.decodes, report.execution.gathered_bytes, report.execution.scratch_bytes);
  if (!f[2].context) free(f[2].view.data);
  free(actual);
  for (int i = 0; i < 3; ++i) {
    if (f[i].view.array) b2nd_free(f[i].view.array);
    if (f[i].context) b2nd_free_ctx(f[i].context);
    free(f[i].dparams); free(f[i].urlpath); free(f[i].bytes);
  }
  blosc2_destroy();
  return 0;
}
