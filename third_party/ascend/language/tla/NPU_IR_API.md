# NPU-IR Python API migration experiment

This branch starts from Triton-Ascend `origin/main-dev` at `50e450955b`.
It uses AscendNPU-IR `codex/tla-api-main-dev-compat` at `c08ba4f91`, including
the unified TLA API and zero-offset reshape fix. Install that Python package in
the same environment as this Triton build. An older NPU-IR compiler binary
alone does not supply `bishengir.tla`. TLA is loaded on demand so ordinary
Triton import does not require the optional NPU-IR Python package.

## Ownership

- NPU-IR owns allocation, views, DMA, Cube, SIMD, synchronization, enums and
  configuration dataclasses. Public Triton namespaces adapt these functions
  centrally rather than implement the operations again.
- Triton keeps its AST, JIT specialization, scalar arithmetic and promotion
  rules, control-flow construction, backend stages and runtime. `tla.select`,
  scalar casts and scalar math continue to follow Triton semantics. Scalar
  memory operations use NPU-IR after Triton's conversion checks.
- `core.py` retains the small Triton `base_type`/`base_value` protocol for
  buffers and vector registers. Layouts, logical unsigned dtypes and helper
  return types survive the API boundary.

The eight operation modules (`alloc`, `view`, `fill`, `debug`, `dma`, `cube`,
`simd`, `sync`) are registered together by `_api.register_api_modules()`.
It adapts NPU-IR functions once and re-exports enums and configuration classes
unchanged. There are no forwarding-only Python files for these modules.
Both namespace access and existing module imports retain the same functions:

```python
from triton.language.extra import tla
from triton.language.extra.tla.simd import vmuls

assert vmuls is tla.simd.vmuls
```

Kernels retain their existing spelling:

```python
@tla.jit
def scale(X, Y):
    with tla.scope.vector():
        buf = tla.alloc((64,), tl.float32)
        tla.load_gm_to_ub(tla.view(X, (64,)), buf)
        with tla.scope.simd():
            value = tla.simd.vlds(buf[0])
            tla.simd.vsts(buf[0], tla.simd.vmuls(value, 2.0))
        tla.store_ub_to_gm(buf, tla.view(Y, (64,)))
```

## Why there is an IR bridge

The two Python packages link separate MLIR libraries. Passing a native
`Value` or capsule between them is not a supported ownership/ABI boundary.
`_api.py` constructs an operation fragment with NPU-IR, then transfers its
assembly and operand list to Triton. Two generic native methods parse types
and clone fragment operations into Triton's insertion point. There are no
new per-operation native bindings.

The bridge preserves Triton's pointer-view lowering, logical integer
signedness, source locations and active core/VF scope. Internal barriers
expanded by `sync_all` are distinguished from user-authored intra-core
synchronization. Helper compilation retains the TLA generator subclass.
The JIT cache key includes the NPU-IR TLA Python implementation.

The existing native TLA builder remains for scopes, pipeline regions and
compatibility with other callers. The migrated Python operation modules do
not call its `create_tla_*` or `create_simd_*` operation constructors.
`assume` stays with Triton's LLVM binding because LLVM dialect versions
currently differ between the packages.

## Validation on yun

The native `triton` target was rebuilt against the main-dev NPU-IR submodule
revision `4dae2d0b0a45fad8206dd27b35a6a1c62b27a9b5`. This is a native-extension
build, not a newly packaged release wheel.

- Focused frontend/IR/scalar regression run: 4,952 passed.
- Centralized API registration: 19 import, signature, serialization and IR
  integration checks passed, including direct imports from the old submodules.
- Broader non-mock frontend run: 632 passed, 1 expected failure; 1,837 device
  tests skipped in IR mode.
- Seven NPU-IR frontend/compiler scripts passed, including the two companion
  API rejection regressions.
- Real DSA kernels with H=16/32/64/128 compiled through `TLASTSource`, the
  production TLA backend and `bishengir-compile`. All four ELF objects are
  byte-identical to the main-dev baseline.
- Real MLA full and ragged configurations also produced ELF objects. Launch
  metadata agrees with the baseline apart from cache/package paths. These
  two binaries differ: the API emits more precise memref layouts and unsigned
  index casts. Device accuracy and performance have not been validated.
- TLA Kernels `b797d7f33`: 88 host tests passed. The cold-compilation matrix
  passed all 27 configurations on both this branch and main-dev (26 operator
  configurations plus one Triton DSA control, at 28 Cube / 56 Vector cores).
  All outputs are ELF binaries; 24 match the baseline byte for byte.
- After consolidating the forwarding modules, all 27 configurations compiled
  again with identical input IR, linked bitcode and normalized compiler
  arguments. Of these, 25 ELF files matched the pre-consolidation artifacts;
  two DSA binaries differed. This comparison is not device validation.
- The matrix exposed an NPU-IR reshape bug: collapsing a zero-offset subview
  must preserve its explicit strided layout. The companion branch includes
  the fix and a collapse/expand verification regression.
- Device attempts used the requested privileged container on 950PR. Both
  branches compiled the same FlashAttention ELF but timed out during their
  accuracy checks. Independent PyTorch operations also stalled in stream
  synchronization. The 288 collected device tests were not run in full;
  there is no valid performance comparison from this environment.

The device-free DSA probe bypassed only its host module's eager `torch_npu`
import. Compilation used explicit target/core limits; no kernel operation,
compiler stage, subprocess result or output binary was mocked.

## Remaining integration work

This is an experimental branch, not yet a merge-ready full-suite result.
The complete `TLA_TEST_STAGE=ir` run has 5,136 passes, 377 failures, 1,837
skips and 1 expected failure. Of the failures, 368 are old mock contracts
that inspect the removed recording-builder/private-helper interface;
9 are existing device-test gating failures also seen on main-dev on yun.

The six affected mock modules are `simd_frontend_contract.py`, the three
Cube `mmad*_frontend_contract.py` modules, `fill_frontend_contract.py` and
`view_frontend_contract.py`. Their scenarios must be migrated to real API/IR
assertions before merging. They remain enabled: their contract coverage is
not counted as passed or replaced by the focused run.

Also required before release: select/distribute a compatible NPU-IR Python
package, measure cold-compilation serialization cost, and run device accuracy
and performance tests. Runtime execution itself was not changed.
