# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Licensed under the MIT License.
"""Select the NPU-IR provider without changing ordinary Triton imports."""
from functools import cache
from hashlib import sha256
from importlib import import_module
from importlib.machinery import PathFinder
from importlib.util import find_spec
from pathlib import Path
import sys
import sysconfig


@cache
def package():
    from triton.backends.ascend import compiler

    directory = Path(compiler.__file__).parent / "bishengir/lib/python"
    extension = sysconfig.get_config_var("EXT_SUFFIX")
    if extension and (directory / "npuir/__init__.py").is_file() and (
        directory / "npuir/_mlir_libs" / f"_mlir{extension}"
    ).is_file():
        # Use normal import machinery (including its lock), without changing sys.path.
        class BundledFinder:

            @staticmethod
            def find_spec(fullname, path=None, target=None):
                if fullname == "npuir":
                    return PathFinder.find_spec(fullname, [str(directory)])

        finder = BundledFinder()
        sys.meta_path.insert(0, finder)
        try:
            result = import_module("npuir")
        finally:
            sys.meta_path.remove(finder)
        if Path(result.__file__).resolve() != (directory / "npuir/__init__.py").resolve():
            raise ImportError(
                "A different npuir is already imported; load TLA before importing the independent package")
        return result
    return import_module("npuir") if find_spec("npuir") is not None else None


def npuir(original):
    """Mark a native builtin with its NPU-IR operation name."""
    from triton.language.core import builtin

    component = original.__module__.rsplit(".", 1)[-1]
    path = original.__name__
    if component in ("simd", "cube", "math", "sync"):
        path = f"{component}.{path}"
    original._npuir_path = path
    return builtin(original)


@cache
def frontend():
    if package() is None:
        return None
    return import_module(__package__ + "._frontend")


@cache
def cache_key():
    provider = package()
    if provider is None:
        return "native"
    root = Path(provider.__file__).parent
    info = root / "_build_info.json"
    # Include both the release revision and edited Python builders.
    digest = sha256(info.read_bytes() if info.is_file() else b"")
    for path in sorted((root / "tla").glob("*.py")):
        digest.update(path.read_bytes())
    return digest.hexdigest()
