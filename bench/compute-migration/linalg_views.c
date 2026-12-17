/* Standalone replay of linalg_views.py fixtures; no Python or numerical callbacks. */
#define _DARWIN_C_SOURCE

#define _POSIX_C_SOURCE 200809L
#include "b2nd_matmul.h"
#include <errno.h>
#include <inttypes.h>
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

#ifdef B2ND_BF16_GEMV_API
static void *load_file(const char *dir, const char *name, size_t *bytes) {
  char path[4096];
  REQUIRE(snprintf(path, sizeof(path), "%s/%s", dir, name) < (int)sizeof(path));
  FILE *fp = fopen(path, "rb");
  REQUIRE(fp && !fseek(fp, 0, SEEK_END));
  long end = ftell(fp);
  REQUIRE(end >= 0 && !fseek(fp, 0, SEEK_SET));
  *bytes = (size_t)end;
  void *buf = malloc(*bytes + 1);
  REQUIRE(buf && fread(buf, 1, *bytes, fp) == *bytes);
  fclose(fp);
  return buf;
}

/* Replay frames from bf16_gemv.py using the installed C API. Optional final argument: scratch MiB. */
static int bf16_replay(int argc, char **argv) {
  REQUIRE(argc == 8 || argc == 9);
  const char *dir = argv[2], *arm = argv[3];
  int threads = atoi(argv[4]), repeat = atoi(argv[5]);
  REQUIRE(threads > 0 && threads <= 32 && repeat > 0 && repeat <= 1000);
  bool fused = !strcmp(arm, "fused"), fp32 = !strcmp(arm, "fp32");
  bool file = !strcmp(argv[6], "file"), stored = !strcmp(argv[7], "stored");
  REQUIRE(file || !strcmp(argv[6], "ram"));
  REQUIRE(stored || !strcmp(argv[7], "fp32"));
  REQUIRE(fused || fp32 || !strcmp(arm, "buffered") || !strcmp(arm, "lz4") || !strcmp(arm, "raw"));
  const char *name = fused || !strcmp(arm, "buffered") ? "blosc2lz" : arm;
  char filename[64], path[4096];
  snprintf(filename, sizeof(filename), "%s.b2nd", name);
  REQUIRE(snprintf(path, sizeof(path), "%s/%s", dir, filename) < (int)sizeof(path));
  blosc2_init();
  blosc2_set_nthreads((int16_t)threads);
  const char *provider = getenv("B2ND_BENCH_BLAS");
  if (provider) {
    b2nd_clear_cblas_candidates();
    REQUIRE(b2nd_add_cblas_candidate(provider) == 0);
  }
  REQUIRE(b2nd_init_cblas() >= 0);
  if (fp32 && provider) REQUIRE(b2nd_get_selected_matmul_backend() == B2_MATMUL_BACKEND_CBLAS);
  b2nd_array_t *matrix = NULL;
  void *frame = NULL;
  size_t bytes;
  if (file)
    REQUIRE(b2nd_open(path, &matrix) == 0);
  else {
    frame = load_file(dir, filename, &bytes);
    REQUIRE(b2nd_from_cframe(frame, (int64_t)bytes, false, &matrix) == 0);
  }
  int64_t m = matrix->shape[0], k = matrix->shape[1];
  REQUIRE(matrix->ndim == 2 && m > 0 && m <= INT32_MAX && k > 0 && k <= INT32_MAX);
  uint16_t *x = load_file(dir, "x.bin", &bytes);
  REQUIRE(bytes == (size_t)k * 2);
  double *ref = load_file(dir, "ref.bin", &bytes);
  REQUIRE(bytes == (size_t)m * 8);
  float *xf = malloc((size_t)k * 4), *y = calloc((size_t)m, 4);
  REQUIRE(xf && y);
  for (int j = 0; j < k; ++j)
    xf[j] = b2nd_bf16_to_float(x[j]);
  int w = fp32 ? 4 : 2, ow = stored && !fp32 ? 2 : 4;
  b2nd_matmul_view a = {.array = matrix, .ndim = 2, .typesize = w, .shape = {m, k}, .strides = {k * w, w}};
  b2nd_matmul_view v = {.data = fp32 ? (void *)xf : (void *)x,
                        .ndim = 2,
                        .typesize = w,
                        .shape = {k, 1},
                        .strides = {w, 0},
                        .nbytes = (size_t)k * w};
  b2nd_matmul_view out = {
      .data = y, .ndim = 2, .typesize = ow, .shape = {m, 1}, .strides = {ow, 0}, .nbytes = (size_t)m * ow};
  b2nd_matmul_options options = {.nthreads = (int16_t)threads};
  if (argc == 9) {
    char *end;
    errno = 0;
    long mib = strtol(argv[8], &end, 10);
    REQUIRE(!errno && end != argv[8] && !*end && mib >= 0 && (uintmax_t)mib <= SIZE_MAX / 1048576);
    options.max_scratch_bytes = (size_t)mib * 1048576;
  }
  b2nd_bf16_report r = {0};
  blosc2_cparams cp = BLOSC2_CPARAMS_DEFAULTS;
  cp.compcode = BLOSC_LZ4;
  cp.clevel = 1;
  cp.typesize = ow;
  cp.nthreads = (int16_t)threads;
  blosc2_storage st = BLOSC2_STORAGE_DEFAULTS;
  st.cparams = &cp;
  int32_t chunk = 256, block = 64;
  b2nd_context_t *ctx = NULL;
  if (stored) {
    ctx = b2nd_create_ctx(&st, 1, &m, &chunk, &block, ow == 4 ? "<f4" : "<bfloat16", DTYPE_NUMPY_FORMAT, NULL,
                          0);
    REQUIRE(ctx);
  }
  uint64_t digest = UINT64_C(14695981039346656037);
  double times[1000], cold = 0;
  for (int i = 0; i <= repeat; ++i) {
    double start = now();
    if (stored) REQUIRE(b2nd_zeros(ctx, &out.array) == 0);
    if (fp32)
      REQUIRE(b2nd_matmul_float_views(&a, &v, &out, &options, &r.matmul) == 0);
    else
      REQUIRE(b2nd_gemv_bf16(&a, &v, &out, &options, fused, &r) == 0);
    double elapsed = (now() - start) * 1000;
    if (i)
      times[i - 1] = elapsed;
    else {
      cold = elapsed;
      if (stored) REQUIRE(b2nd_to_cbuffer(out.array, y, m * ow) == 0);
      for (size_t j = 0; j < (size_t)m * ow; ++j)
        digest = (digest ^ ((const uint8_t *)y)[j]) * UINT64_C(1099511628211);
      for (int j = 0; j < m; ++j) {
        double got = ow == 4 ? y[j] : b2nd_bf16_to_float(((uint16_t *)y)[j]);
        REQUIRE(fabs(got - ref[j]) <= (ow == 4 ? 0.0003 : 0.004) * fabs(ref[j]) + 0.001);
      }
    }
    if (stored) {
      b2nd_free(out.array);
      out.array = NULL;
    }
  }
  qsort(times, (size_t)repeat, sizeof(double), order);
  struct rusage usage;
  REQUIRE(!getrusage(RUSAGE_SELF, &usage));
  bool bfdot = false;
#if B2ND_BF16_GEMV_API >= 2
  bfdot = b2nd_has_bfdot() != 0;
#endif
  printf("{\"arm\":\"%s\",\"median_ms\":%.9g,\"cold_ms\":%.9g,\"gflops\":%.4g,"
         "\"tasks\":%zu,\"workers\":%zu,\"backend\":%d,\"scratch\":%zu,\"decoded_bytes\":%zu,"
         "\"fused_blocks\":%zu,\"raw_blocks\":%zu,\"buffered_blocks\":%zu,\"special_blocks\":%zu,\"encoded_"
         "bytes\":%zu,\"peak_rss\":%ld,\"bfdot_available\":%s,\"digest\":\"%016" PRIx64 "\"}\n",
         arm, times[repeat / 2], cold, 2.0 * m * k / times[repeat / 2] / 1e6, r.matmul.execution.tasks,
         r.matmul.execution.workers, r.matmul.execution.backend, r.matmul.execution.scratch_bytes,
         r.matmul.execution.decoded_bytes, r.fused_blocks, r.raw_blocks, r.buffered_blocks, r.special_blocks,
         r.encoded_bytes, usage.ru_maxrss, bfdot ? "true" : "false", digest);
  if (ctx) b2nd_free_ctx(ctx);
  b2nd_free(matrix);
  free(frame);
  free(x);
  free(xf);
  free(ref);
  free(y);
  blosc2_destroy();
  return 0;
}
#endif

#ifdef B2ND_BF16_MATMUL_API
/* gemm DIRECTORY raw|panel|stream|auto|columns|dense N THREADS REPEATS */
static int bf16_gemm_replay(int argc, char **argv) {
  REQUIRE(argc == 7);
  const char *dir = argv[2], *arm = argv[3];
  int n = atoi(argv[4]), threads = atoi(argv[5]), repeats = atoi(argv[6]);
  bool raw = !strcmp(arm, "raw"), stream = !strcmp(arm, "stream"), automatic = !strcmp(arm, "auto");
  bool dense = !strcmp(arm, "dense"), columns = !strcmp(arm, "columns");
  REQUIRE(raw || stream || automatic || dense || columns || !strcmp(arm, "panel"));
  REQUIRE(n >= 1 && n <= 64 && threads > 0 && threads <= 32 && repeats > 0 && repeats <= 1000);
  blosc2_init();
  blosc2_set_nthreads((int16_t)threads);
  REQUIRE(b2nd_init_cblas() >= 0);
  size_t bytes;
  void *frame = load_file(dir, raw ? "raw.b2nd" : "blosc2lz.b2nd", &bytes);
  b2nd_array_t *w = NULL;
  REQUIRE(b2nd_from_cframe(frame, (int64_t)bytes, false, &w) == 0 && w->ndim == 2);
  int64_t m = w->shape[0], k = w->shape[1];
  REQUIRE(m > 0 && k > 0 && m <= INT32_MAX && k <= INT32_MAX);
  uint16_t *seed = load_file(dir, "x.bin", &bytes);
  REQUIRE(bytes == (size_t)k * 2);
  uint16_t *x = malloc((size_t)k * n * 2), *xt = malloc((size_t)k * n * 2);
  float *y = malloc((size_t)m * n * 4), *xf = NULL, *wf = NULL;
  REQUIRE(x && xt && y);
  for (int j = 0; j < n; ++j)
    for (int64_t i = 0; i < k; ++i)
      x[i * n + j] = xt[j * k + i] = seed[(i + 37 * j) % k];
  b2nd_matmul_view a = {.array = w, .ndim = 2, .typesize = 2, .shape = {m, k}, .strides = {2 * k, 2}};
  b2nd_matmul_view b = {.data = x,
                        .nbytes = (size_t)k * n * 2,
                        .ndim = 2,
                        .typesize = 2,
                        .shape = {k, n},
                        .strides = {2 * n, 2}};
  b2nd_matmul_view c = {.data = y,
                        .nbytes = (size_t)m * n * 4,
                        .ndim = 2,
                        .typesize = 4,
                        .shape = {m, n},
                        .strides = {4 * n, 4}};
  double decode_ms = 0, widen_ms = 0, samples[1000];
  if (dense) {
    uint16_t *bits = malloc((size_t)m * k * 2);
    wf = malloc((size_t)m * k * 4);
    xf = malloc((size_t)k * n * 4);
    REQUIRE(bits && wf && xf);
    double t = now();
    REQUIRE(b2nd_to_cbuffer(w, bits, m * k * 2) == 0);
    decode_ms = (now() - t) * 1000;
    t = now();
    for (int64_t i = 0; i < m * k; ++i) {
      uint32_t word = (uint32_t)bits[i] << 16;
      memcpy(wf + i, &word, 4);
    }
    for (int64_t i = 0; i < k * n; ++i)
      xf[i] = b2nd_bf16_to_float(x[i]);
    widen_ms = (now() - t) * 1000;
    free(bits);
    a.array = NULL;
    a.data = wf;
    a.nbytes = (size_t)m * k * 4;
    a.strides[0] = 4 * k;
    a.strides[1] = a.typesize = 4;
    b.data = xf;
    b.nbytes *= 2;
    b.strides[0] = 4 * n;
    b.strides[1] = b.typesize = 4;
  } else if (columns) {
    b.shape[1] = c.shape[1] = 1;
    b.strides[0] = 2;
    c.strides[0] = 4;
  }
  b2nd_matmul_options options = {.nthreads = (int16_t)threads};
  b2nd_bf16_report r = {0};
  size_t decoded = 0, fetched = 0;
  for (int rep = 0; rep <= repeats; ++rep) {
    double start = now();
    decoded = fetched = 0;
    if (columns) {
      for (int j = 0; j < n; ++j) {
        b.data = xt + j * k;
        b.nbytes = (size_t)k * 2;
        c.data = y + j * m;
        c.nbytes = (size_t)m * 4;
        REQUIRE(b2nd_gemv_bf16(&a, &b, &c, &options, true, &r) == 0);
        decoded += r.matmul.execution.decoded_bytes;
        fetched += r.encoded_bytes;
      }
    } else {
      if (dense)
        REQUIRE(b2nd_matmul_float_views(&a, &b, &c, &options, &r.matmul) == 0);
      else
        REQUIRE(b2nd_matmul_bf16_views(&a, &b, &c, &options,
                                       raw || automatic ? B2ND_BF16_AUTO
                                       : stream         ? B2ND_BF16_FUSED
                                                        : B2ND_BF16_BUFFERED,
                                       &r) == 0);
      decoded = r.matmul.execution.decoded_bytes;
      fetched = r.encoded_bytes;
    }
    if (rep)
      samples[rep - 1] = (now() - start) * 1000;
    else {
      uint16_t *row = malloc((size_t)k * 2);
      REQUIRE(row);
      for (int64_t i = 0; i < m; i += m / 3 + 1) {
        int64_t lo[] = {i, 0}, hi[] = {i + 1, k}, shape[] = {1, k};
        REQUIRE(b2nd_get_slice_cbuffer(w, lo, hi, row, shape, k * 2) == 0);
        for (int j = 0; j < n; ++j) {
          double sum = 0;
          for (int64_t s = 0; s < k; ++s)
            sum += (double)b2nd_bf16_to_float(row[s]) * b2nd_bf16_to_float(x[s * n + j]);
          REQUIRE(fabs(y[columns ? j * m + i : i * n + j] - sum) <= 0.001 + 0.0003 * fabs(sum));
        }
      }
      free(row);
    }
  }
  qsort(samples, (size_t)repeats, sizeof(double), order);
  printf("{\"arm\":\"%s\",\"n\":%d,\"ms\":%.6f,\"workers\":%zu,\"scratch\":%zu,\"decoded\":%zu,"
         "\"encoded\":%zu,\"backend\":%d,\"decode_ms\":%.3f,\"widen_ms\":%.3f}\n",
         arm, n, samples[repeats / 2], r.matmul.execution.workers, r.matmul.execution.scratch_bytes, decoded,
         fetched, r.matmul.execution.backend, decode_ms, widen_ms);
  free(x);
  free(xt);
  free(y);
  free(wf);
  free(xf);
  free(seed);
  b2nd_free(w);
  free(frame);
  blosc2_destroy();
  return 0;
}
#endif

int main(int argc, char **argv) {
#ifdef B2ND_BF16_MATMUL_API
  if (argc>1 && !strcmp(argv[1],"gemm")) return bf16_gemm_replay(argc,argv);
#endif
#ifdef B2ND_BF16_GEMV_API
  if (argc>1 && !strcmp(argv[1],"bf16")) return bf16_replay(argc,argv);
#endif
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
