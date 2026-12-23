# Persistent GRU update

This forward benchmark times a [FlagGems GRU kernel](https://github.com/flagos-ai/FlagGems/blob/3f1f896fd90f5db42d167d64fcb9691326071bc2/src/flag_gems/ops/quantized_gru.py#L407-L539) with precomputed input gates. It excludes input projection, weight preparation, memory allocation and other GRU layers. The two original JIT bodies are in [kernel.py](kernel.py) under [Apache 2.0](../../../LICENSE.FlagGems). Running the benchmark requires PyTorch and Triton with TritonBench's usual dependencies. No FlagGems installation is needed.

From the TritonBench checkout, run

```bash
python run.py --op persistent_gru --metrics latency,speedup,accuracy --cudagraph
python -m unittest test.test_gpu.test_persistent_gru
```

* `baseline` runs the original kernel with forwarding disabled.
* `forwarding` runs the same kernel with the experimental CUDA compiler option `enable_drf_forwarding=True`. TritonBench disables this provider on installations that lack the option. A baseline-only result gives no speedup comparison.

The default inputs use FP16 gates, initial state and recurrent weights, with FP32 bias. Each provider launches one four-warp program per sequence. Every program initializes its private scratch row from the initial state, updates that row at each timestep, and writes to separate output and final-state allocations. At these widths one 32-element tile covers the row. These access patterns permit forwarding the previous step's stored value in a compiler that assumes data-race freedom.

| Input ID | Batch | Steps | Hidden width |
|---:|---:|---:|---:|
| 0 | 32 | 16 | 32 |
| 1 | 128 | 128 | 32 |
| 2 | 512 | 128 | 32 |
| 3 | 128 | 128 | 24 |

Input 3 exercises masked padding. Inputs come from a local seeded CPU generator. The accuracy metric poisons the reusable buffers, then requires finite, bitwise-identical timestep outputs, final states and scratch rows. The CUDA unit test also checks the baseline against a double-precision recurrence with the same rounding at every state update.
