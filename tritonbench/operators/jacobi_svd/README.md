# Batched Jacobi SVD

This forward-only CUDA benchmark compares two compilations of the same FP32
Triton source. Run it from the TritonBench checkout with the desired Triton
build on your Python path.

```bash
python run.py --op jacobi_svd --device cuda --cudagraph --metrics latency,speedup,accuracy
python -m unittest test.test_gpu.test_jacobi_svd
```

Use `--input-id 1,4` to compare both outputs on the wide shape. Use
`--only baseline --metrics latency` for a baseline-only run.

| Input IDs, values / full | Matrix shape | Batch | Warps per program |
|---|---|---:|---:|
| 0 / 3 | 23 × 3 | 4096 | 1 |
| 1 / 4 | 4 × 64 | 4096 | 1 |
| 2 / 5 | 256 × 4 | 4096 | 4 |

Each program processes one matrix using eight sweeps. Values mode returns the
sorted singular values. Full mode returns reduced `(U, S, V)`, where
`A ≈ U @ diag(S) @ V.T` for each matrix. Both providers use the same
deterministic inputs and launch parameters, following the upstream warp
selection. They allocate separate outputs and workspace outside timing. Each
launch initializes its own workspace.

Use one warp for the 4 × 64 shape. In the initial experiments the four-warp
baseline gave different results on repeated launches with the same input.
The cause is unresolved.

* `baseline` runs with forwarding disabled.
* `forwarding` sets `enable_drf_forwarding=True`. Full mode also sets
  `drf_forwarding_grid_x` to the actual batch grid width so the compiler can
  reason about the two scratch arrays. This provider is disabled when either
  experimental CUDA compiler option is unavailable. The baseline runs with
  unmodified Triton.

The accuracy metric poisons and recomputes both providers' outputs, checks
them bit for bit, and compares singular values against a CPU FP64 reference.
For the full decomposition it also checks reconstruction and orthogonality.
These checks run outside timing. The listed shapes use random full-rank
matrices. This benchmark measures the kernels directly and excludes the
FlagGems operator dispatch path.

Run `python -m unittest -v test.test_gpu.test_jacobi_svd` to check discovery,
fallback behavior, launch options, input preservation and final scratch
contents. The GPU test also validates the baseline against the FP64 reference
when forwarding is unavailable.

## Source

[`kernels.py`](kernels.py) contains the original JIT function bodies from
[FlagGems svd.py](https://github.com/flagos-ai/FlagGems/blob/3f1f896fd90f5db42d167d64fcb9691326071bc2/src/flag_gems/ops/svd.py#L230),
copyright 2026 FlagOS Contributors. The extraction removes the
`@libentry()` wrappers and unrelated functions. The benchmark supplies
its own launchers, so FlagGems is unnecessary at runtime.
See the bundled [Apache 2.0 license](../../../LICENSE.FlagGems).
