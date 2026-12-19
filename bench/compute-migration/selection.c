/* Build against an installed C-Blosc2 with MiniExpr enabled. */
#undef NDEBUG
#include <b2nd_exec.h>
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <time.h>

static double now(void) {
  struct timespec t;
  assert(clock_gettime(CLOCK_MONOTONIC, &t) == 0);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
  const int count = 32768, repeats = 200;
  int32_t x[32768], y[32768], actual[32768];
  for (int i = 0; i < count; ++i) { x[i] = i; y[i] = i % 3; }
  blosc2_init();
  blosc2_cparams cp = BLOSC2_CPARAMS_DEFAULTS;
  cp.typesize = 4;
  cp.compcode = BLOSC_ZSTD;
  cp.clevel = 1;
  cp.splitmode = BLOSC_AUTO_SPLIT;
  cp.nthreads = argc > 1 ? (int16_t)atoi(argv[1]) : 12;
  cp.filters[BLOSC2_MAX_FILTERS - 1] = BLOSC_SHUFFLE;
  blosc2_dparams dp = BLOSC2_DPARAMS_DEFAULTS;
  dp.nthreads = cp.nthreads;
  blosc2_storage storage = {.cparams = &cp, .dparams = &dp};
  int64_t shape[] = {count}, empty[] = {0};
  int32_t chunks[] = {count}, blocks[] = {count};
  if (argc > 2) blocks[0] = atoi(argv[2]);
  b2nd_context_t *ctx = b2nd_create_ctx(&storage, 1, shape, chunks, blocks, "=i4", 0, NULL, 0);
  b2nd_array_t *sources[2];
  assert(ctx && b2nd_from_cbuffer(ctx, &sources[0], x, sizeof(x)) == 0);
  assert(b2nd_from_cbuffer(ctx, &sources[1], y, sizeof(y)) == 0);
  b2nd_free_ctx(ctx);
  b2nd_exec_input_spec_t specs[] = {{"x", B2ND_DTYPE_INT32, 0}, {"y", B2ND_DTYPE_INT32, 0}};
  b2nd_exec_error_t error = B2ND_EXEC_ERROR_INITIALIZER;
  b2nd_expr_options_t expr = B2ND_EXPR_OPTIONS_INITIALIZER;
  double prepare_start = now(), cold = 0;
  b2nd_plan_t *plan = NULL;
  assert(b2nd_plan_from_expr("(x > 200) & (y < 2)", specs, 2, NULL, &expr, &plan, &error) == 0);
  b2nd_exec_input_meta_t meta[2] = {B2ND_EXEC_INPUT_META_INITIALIZER, B2ND_EXEC_INPUT_META_INITIALIZER};
  for (int i = 0; i < 2; ++i) {
    meta[i].dtype = B2ND_DTYPE_INT32;
    meta[i].itemsize = 4;
    meta[i].ndim = 1;
    meta[i].shape[0] = count;
  }
  b2nd_schedule_t *schedule = NULL;
  b2nd_schedule_options_t opts = B2ND_SCHEDULE_OPTIONS_INITIALIZER;
  opts.tile_items = 0;
  assert(b2nd_schedule_create(plan, meta, 2, &opts, &schedule, &error) == 0);
  const size_t offsets[] = {0, 0};
  const b2nd_exec_dtype_t types[] = {B2ND_DTYPE_INT32, B2ND_DTYPE_INT32};
  b2nd_exec_report_t report = B2ND_EXEC_REPORT_INITIALIZER;
  double elapsed = 0;
  for (int r = -10; r < repeats; ++r) {
    double start = now();
    ctx = b2nd_create_ctx(&storage, 1, empty, chunks, blocks, "=i4", 0, NULL, 0);
    b2nd_array_t *out = NULL;
    assert(ctx && b2nd_empty(ctx, &out) == 0);
    assert(b2nd_select_fields(schedule, sources, offsets, types, 2, sources[0], false,
                             out, NULL, 0, 64*1024*1024, &report, &error) == 0);
    if (r == -10) cold = now() - prepare_start;
    if (r >= 0) elapsed += now() - start;
    if (r == 0) {
      assert(b2nd_to_cbuffer(out, actual, sizeof(actual)) == 0);
      int n = 0;
      for (int i = 201; i < count; ++i) if (y[i] < 2) assert(actual[n++] == x[i]);
      assert(out->nitems == n);
    }
    b2nd_free(out);
    b2nd_free_ctx(ctx);
  }
  struct rusage usage;
  assert(getrusage(RUSAGE_SELF, &usage) == 0);
  printf("{\"cold_ns\":%.0f,\"peak_rss\":%ld,\"input_cbytes\":[%" PRId64 ",%" PRId64 "],"
         "\"ns\":%.0f,\"tasks\":%zu,\"decodes\":%zu,\"decoded_bytes\":%zu,"
         "\"decode_buffer_bytes\":%zu,\"gather_bytes\":%zu}\n",
         cold * 1e9, usage.ru_maxrss, sources[0]->sc->cbytes, sources[1]->sc->cbytes,
         elapsed/repeats*1e9, report.tasks, report.decodes, report.decoded_bytes,
         report.decode_bytes, report.gather_bytes);
#if B2ND_SELECT_API >= 5
  assert(report.decodes == 2 && report.decoded_bytes == 2*sizeof(x));
  assert(report.decode_bytes == 2*sizeof(x) && report.storage_metadata_bytes > 0);
#endif
  b2nd_schedule_free(schedule);
  b2nd_plan_free(plan);
  b2nd_free(sources[0]);
  b2nd_free(sources[1]);
  blosc2_destroy();
  return 0;
}
