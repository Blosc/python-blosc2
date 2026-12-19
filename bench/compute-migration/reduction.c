/* Public C comparator. Inputs are raw native-endian buffers from the Python driver. */
#include <b2nd_exec.h>
#include <blosc2/filters-registry.h>
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void check(int ok, const char *message) {
  if (!ok) {
    fprintf(stderr, "%s\n", message);
    exit(1);
  }
}

static size_t number(const char *text) {
  char *end;
  errno = 0;
  unsigned long long value = strtoull(text, &end, 10);
  check(!errno && end != text && !*end && *text != '-' && value && value <= SIZE_MAX,
        "Expected a positive size");
  return (size_t)value;
}

static uint64_t now(void) {
  struct timespec value;
  check(timespec_get(&value, TIME_UTC) == TIME_UTC, "Clock unavailable");
  return (uint64_t)value.tv_sec * UINT64_C(1000000000) + (uint64_t)value.tv_nsec;
}

int main(int argc, char **argv) {
  check(argc == 12, "Usage: compute-reduction OP DTYPE COUNT WORKERS STORAGE SAMPLES CHUNK BLOCK JIT X Y");
  const char *ops[] = {"sum", "min", "max", "mean", "var", "std"};
  const b2nd_exec_op_t reducers[] = {B2ND_OP_SUM, B2ND_OP_MIN,
      B2ND_OP_MAX, B2ND_OP_MEAN, B2ND_OP_VAR, B2ND_OP_STD};
  size_t op = 0;
  while (op < 6 && strcmp(argv[1], ops[op])) op++;
  check(op < 6, "Unknown reduction");
  bool fp = !strcmp(argv[2], "float64"), mixed = !strcmp(argv[2], "mixed");
  check(fp || mixed || !strcmp(argv[2], "int32"), "Unknown dtype");
  size_t count = number(argv[3]), workers = number(argv[4]), samples = number(argv[6]);
  size_t chunk = number(argv[7]), block = number(argv[8]);
  check(count <= INT64_MAX && count <= SIZE_MAX / 8 && workers <= INT16_MAX &&
        chunk <= INT32_MAX && block <= chunk && samples <= 100000, "Size exceeds supported range");
  bool compressed = !strcmp(argv[5], "compressed");
  check(compressed || !strcmp(argv[5], "resident"), "Unknown storage");
  bool jit = !strcmp(argv[9], "jit");
  check(jit || !strcmp(argv[9], "interpret"), "Unknown execution policy");
  blosc2_init();
  blosc2_set_nthreads((int16_t)workers);
  const size_t width = fp ? 8 : 4;
  b2nd_operand_t inputs[2] = {B2ND_OPERAND_INITIALIZER, B2ND_OPERAND_INITIALIZER};
  b2nd_exec_input_meta_t meta[2] = {B2ND_EXEC_INPUT_META_INITIALIZER, B2ND_EXEC_INPUT_META_INITIALIZER};
  b2nd_exec_input_spec_t specs[2] = {{"x", fp ? B2ND_DTYPE_FLOAT64 : B2ND_DTYPE_INT32, 0},
      {"y", fp ? B2ND_DTYPE_FLOAT64 : mixed ? B2ND_DTYPE_UINT32 : B2ND_DTYPE_INT32, 0}};
  void *buffers[2];
  b2nd_array_t *arrays[2] = {NULL, NULL};
  for (size_t i = 0; i < 2; i++) {
    buffers[i] = malloc(count * width);
    check(buffers[i] != NULL, "Cannot allocate input");
    FILE *file = fopen(argv[10 + i], "rb");
    check(file != NULL, "Cannot open input");
    check(fread(buffers[i], width, count, file) == count && fgetc(file) == EOF, "Input size mismatch");
    check(fclose(file) == 0, "Input close failed");
    meta[i].dtype = specs[i].dtype;
    meta[i].itemsize = width;
    meta[i].ndim = 1;
    meta[i].shape[0] = (int64_t)count;
    if (compressed) {
      blosc2_cparams cp = BLOSC2_CPARAMS_DEFAULTS;
      cp.typesize = (int32_t)width;
      cp.compcode = BLOSC_BLOSCLZ;
      cp.clevel = 5;
      cp.nthreads = (int16_t)workers;
      cp.splitmode = BLOSC_AUTO_SPLIT;
      memset(cp.filters, 0, sizeof(cp.filters));
      cp.filters[0] = BLOSC_SHUFFLE;
      cp.filters[1] = BLOSC_FILTER_BYTEDELTA;
      cp.filters_meta[1] = (uint8_t)width;
      blosc2_dparams dp = BLOSC2_DPARAMS_DEFAULTS;
      dp.nthreads = cp.nthreads;
      blosc2_storage storage = BLOSC2_STORAGE_DEFAULTS;
      storage.cparams = &cp;
      storage.dparams = &dp;
      int64_t shape[] = {(int64_t)count};
      int32_t chunks[] = {(int32_t)chunk}, blocks[] = {(int32_t)block};
      const char *dtype = fp ? "=f8" : mixed && i == 1 ? "=u4" : "=i4";
      b2nd_context_t *ctx = b2nd_create_ctx(&storage, 1, shape, chunks, blocks, dtype, 0, NULL, 0);
      check(ctx && b2nd_from_cbuffer(ctx, &arrays[i], buffers[i], count * width) == 0, "Compression failed");
      b2nd_free_ctx(ctx);
      inputs[i].kind = B2ND_OPERAND_ARRAY;
      inputs[i].as.array = arrays[i];
    } else {
      inputs[i].kind = B2ND_OPERAND_VIEW;
      inputs[i].as.view = (b2nd_view_t){.base = buffers[i], .capacity = count * width,
                                        .strides = {(int64_t)width}};
    }
  }
  b2nd_exec_error_t error = B2ND_EXEC_ERROR_INITIALIZER;
  b2nd_exec_options_t exec = B2ND_EXEC_OPTIONS_INITIALIZER;
  exec.execution = jit ? B2ND_EXEC_POLICY_REQUIRE_JIT : B2ND_EXEC_POLICY_INTERPRET;
  b2nd_exec_node_t nodes[4] = {B2ND_EXEC_NODE_INITIALIZER, B2ND_EXEC_NODE_INITIALIZER,
                              B2ND_EXEC_NODE_INITIALIZER, B2ND_EXEC_NODE_INITIALIZER};
  for (size_t i = 0; i < 2; i++) {
    nodes[i].id = (uint32_t)i;
    nodes[i].op = B2ND_OP_INPUT;
    nodes[i].dtype = specs[i].dtype;
    nodes[i].itemsize = width;
    nodes[i].slot = (uint32_t)i;
  }
  nodes[2].id = 2;
  nodes[2].op = B2ND_OP_ADD;
  nodes[2].nargs = 2;
  nodes[2].args[1] = 1;
  nodes[3].id = 3;
  nodes[3].op = reducers[op];
  nodes[3].nargs = 1;
  nodes[3].args[0] = 2;
  b2nd_exec_graph_t graph = B2ND_EXEC_GRAPH_INITIALIZER;
  graph.nodes = nodes;
  graph.nnodes = 4;
  graph.ninputs = 2;
  graph.root = 3;
  b2nd_plan_t *plan = NULL;
  b2nd_schedule_t *schedule = NULL;
  b2nd_schedule_options_t sopts = B2ND_SCHEDULE_OPTIONS_INITIALIZER;
  sopts.tile_items = 0;
  sopts.pairwise_sum = true;
  uint64_t start = now();
  check(b2nd_plan_from_graph(&graph, &exec, &plan, &error) == 0, error.message);
  check(b2nd_schedule_create(plan, meta, 2, &sopts, &schedule, &error) == 0, error.message);
  uint64_t prepare_ns = now() - start;
  b2nd_plan_info_t info = B2ND_PLAN_INFO_INITIALIZER;
  check(b2nd_plan_describe(plan, &info) == 0 && info.itemsize <= 8, "Invalid result descriptor");
  uint64_t scalar = 0;
  unsigned char *result = (unsigned char *)&scalar;
  b2nd_output_t output = B2ND_OUTPUT_INITIALIZER;
  output.kind = B2ND_OUTPUT_VIEW;
  output.as.view = (b2nd_output_view_t){.base = result, .capacity = sizeof(scalar)};
  b2nd_run_options_t run = B2ND_RUN_OPTIONS_INITIALIZER;
  run.workers = workers;
  b2nd_exec_report_t report = B2ND_EXEC_REPORT_INITIALIZER;
  start = now();
  check(b2nd_execute(schedule, inputs, 2, &output, &run, &report, &error) == 0, error.message);
  uint64_t cold_ns = now() - start + prepare_ns;
  printf("{\"input_cbytes\":[%" PRId64 ",%" PRId64 "],",
         arrays[0] ? arrays[0]->sc->cbytes : 0, arrays[1] ? arrays[1]->sc->cbytes : 0);
  printf("\"prepare_ns\":%" PRIu64 ",\"cold_ns\":%" PRIu64 ",\"samples_ns\":[", prepare_ns, cold_ns);
  for (size_t i = 0; i < samples + 2; i++) {
    start = now();
    check(b2nd_execute(schedule, inputs, 2, &output, &run, &report, &error) == 0, error.message);
    uint64_t elapsed = now() - start;
    if (i >= 2) printf("%s%" PRIu64, i == 2 ? "" : ",", elapsed);
  }
  printf("],\"result_hex\":\"");
  for (size_t i = 0; i < info.itemsize; i++) printf("%02x", result[i]);
  printf("\",\"dtype\":%d,\"tasks\":%zu,\"jit_calls\":%zu,\"interpreter_calls\":%zu,"
         "\"decoded_bytes\":%zu,\"gathered_bytes\":%zu,\"worker_bytes\":%zu,"
         "\"intermediate_bytes\":%zu,\"fp_flags\":%u}\n",
         (int)info.dtype, report.tasks, report.jit_calls, report.interpreter_calls,
         report.decoded_bytes, report.gathered_bytes, report.worker_bytes, report.intermediate_bytes, report.fp.flags);
  b2nd_schedule_free(schedule);
  b2nd_plan_free(plan);
  for (size_t i = 0; i < 2; i++) {
    if (arrays[i]) b2nd_free(arrays[i]);
    free(buffers[i]);
  }
  blosc2_destroy();
  return 0;
}
