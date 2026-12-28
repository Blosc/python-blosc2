# Why does NF12 beat raw BF16 for the 32-column Qwen GEMM?

Open question on the M4 Pro. With the same losslessly stored Qwen2.5-7B layer 0 down-projection weights, raw BF16 wins with one worker and NF12 wins with six. Both routes widen weights into bounded FP32 panels and call the same Accelerate SGEMM. The cause of the reversal is unknown.

## Reproducer

Use the native C replay with resident weights, BF16 right-hand side and FP32 output. The matrix is 3,584 × 18,944, with 256-row chunks and 32-row full-width blocks. After preparing the Qwen fixture and building the replay, run the following from the directory containing both. The final three arguments are RHS columns, requested workers and warm repetitions. [Fixture and build instructions](../plans/compute-operation-ledger.md#reproduction-and-compatibility)

```sh
./replay gemm qwen raw  32 1 11
./replay gemm qwen auto 32 1 11
./replay gemm qwen raw  32 6 11
./replay gemm qwen auto 32 6 11
```

| Admitted workers | Raw BF16 | NF12 |
| ---: | ---: | ---: |
| 1 | 23.90 ms | 25.10 ms |
| 6 | 7.95 ms | 6.31 ms |

These are medians from five uninstrumented processes per case, with case order shuffled. In the original six-worker sweep, NF12 also won at 8 and 16 columns. Raw BF16 won at 1, 2, 4 and 64. [Full width sweep](../plans/compute-operation-ledger.md#bf16nf12-matrix-and-tensor-contractions)

## What the timings establish

- With one worker, weight preparation took 14.45 ms for raw BF16 and 15.82 ms for NF12. SGEMM took about 6.0–6.1 ms for either source.
- With six workers, the diagnostic timers selected the worker with the longest measured tile time in each scheduling wave and summed its phase times across waves. Weight preparation took 4.23 ms raw versus 3.75 ms NF12. Time inside SGEMM was 2.80 ms raw versus 1.77 ms NF12. These estimates locate much of the elapsed-time difference inside SGEMM. They include any stalls or preemption during that call.
- NF12 saves 33.6 MB of stored weights per pass. At an assumed sequential read rate of 200 GB/s, that difference represents 0.17 ms. The reported 21.6 GB/s divides logical BF16 weight bytes by end-to-end NF12 time. Actual DRAM traffic remains unmeasured.
- The raw widening loop already vectorizes. An explicit NEON version gave essentially the same 32-column result. Adding 128 or 512 bytes of padding to each raw weight row also left the six-worker gap largely intact.

## Next experiments

1. **Control what SGEMM receives.** Preload both frames in one process. Alternate their order using the same worker pool, tile geometry and per-worker buffer addresses. Verify A and B panels bit-for-bit and start C in the same state. Compare SGEMM immediately after each preparation route with a compute-only replay of identical prebuilt panels. This tests whether the preceding preparation changes the time of the next call.
2. **Trace the slow worker.** If the gap persists, record per-tile start and finish times, worker scheduling and core residency across the 14 row jobs. Compare full and partial waves at one, four and six workers. Collect cache or memory-traffic counters where available, and repeat without instrumentation to check the timing effect. A causal explanation should predict a change that measurably shrinks or reverses the gap.
3. **Production layout measured.** Before the batch-first kernel, with 32 tokens, resident weights and NF12 output, the public down projection took 38.87 ms with raw weights and 39.22 ms with NF12. The direct call used ordinary weight decoding. Computing the same all-NF12 projection weight-first and returning a batch-first result took 11.13 ms. The two shapes and both storage placements are recorded in the ledger. The native batch-first kernel now takes 9.54 ms raw and 9.86 ms NF12 with default chunking. The original SGEMM timing reversal remains open. [Native batch-first results](../plans/compute-operation-ledger.md#native-batch-first-bf16-projection) [Production projection benchmark](../plans/compute-operation-ledger.md#production-projection-with-stored-bf16-and-nf12-weights)
