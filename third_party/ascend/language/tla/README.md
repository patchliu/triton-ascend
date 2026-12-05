# NPU-IR kernel frontend

`tla.jit` selects one frontend for the whole kernel, in this order:

1. Matching ABI API in `backends/ascend/bishengir/lib/python/cpXY/npuir`.
2. Independently installed `npuir`.
3. The original Triton TLA frontend when neither is available or its shared frontend lacks embedding support.

The NPU-IR path calls its existing `lower()` entry and Python Ops. Kernel
specialization, AST dispatch and module construction are shared; Triton only
overrides language-object and launcher-ABI hooks. Triton adapts source
language names and preserves the launcher ABI: two workspace arguments, runtime
arguments, and six launch grid arguments. Values stay in one MLIR context; there
is no per-operation fragment serialization or import.

A missing interface or an explicitly unsupported callable selects the original
frontend for the entire kernel. Type errors and compiler failures are reported
without retrying another frontend. A broken installed provider also reports its
import error. Import TLA before an independent NPU-IR package if the bundled API
must take precedence over that package.

Both paths reuse the same synchronization option policy, `bishengir-compile`
invocation, launcher and runtime. The frontend choice and NPU-IR builders are
included in the compilation cache key. Ordinary Triton kernels are unaffected.
