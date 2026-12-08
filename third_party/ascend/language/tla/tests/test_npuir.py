# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Licensed under the MIT License.
"""Run directly with Python; these resolver tests need no device or native bindings."""
import importlib.util
from pathlib import Path
import sys
import sysconfig
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

EXT_SUFFIX = sysconfig.get_config_var("EXT_SUFFIX")

spec = importlib.util.spec_from_file_location("tla_resolver", Path(__file__).parents[1] / "_npuir.py")
resolver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(resolver)


class ResolutionTest(unittest.TestCase):

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.backend = self.root / "backend"
        ascend = ModuleType("triton.backends.ascend")
        ascend.compiler = SimpleNamespace(__file__=str(self.backend / "compiler.py"))
        modules = {name: ModuleType(name) for name in ("triton", "triton.backends")}
        modules["triton.backends.ascend"] = ascend
        modules["triton.language"] = ModuleType("triton.language")
        core = modules["triton.language.core"] = ModuleType("triton.language.core")
        core.builtin = lambda fn: fn
        modules_patch = patch.dict(sys.modules, modules)
        modules_patch.start()
        self.addCleanup(modules_patch.stop)
        for name in list(sys.modules):
            if name == "npuir" or name.startswith("npuir."):
                del sys.modules[name]
        path_patch = patch.object(sys, "path", [str(self.root / "installed")])
        path_patch.start()
        self.addCleanup(path_patch.stop)
        resolver.package.cache_clear()
        resolver.frontend.cache_clear()
        self.addCleanup(resolver.package.cache_clear)
        self.addCleanup(resolver.frontend.cache_clear)

    def write_package(self, directory, contents):
        package = directory / "npuir"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(contents)
        libraries = package / "_mlir_libs"
        libraries.mkdir()
        (libraries / f"_mlir{EXT_SUFFIX}").touch()

    @property
    def bundled(self):
        return self.backend / "bishengir/lib/python"

    def test_bundled_wins_over_installed(self):
        self.write_package(self.root / "installed", "source = 'installed'")
        self.write_package(self.bundled, "source = 'bundled'")
        previous = list(sys.path)
        self.assertEqual(resolver.package().source, "bundled")
        self.assertEqual(sys.path, previous)

    def test_installed_and_wrong_bundled_abi(self):
        self.write_package(self.bundled, "source = 'wrong'")
        libraries = self.bundled / "npuir/_mlir_libs"
        (libraries / f"_mlir{EXT_SUFFIX}").unlink()
        (libraries / "_mlir.cpython-999-unknown.so").touch()
        self.write_package(self.root / "installed", "source = 'installed'")
        self.assertEqual(resolver.package().source, "installed")

    def test_native_fallback(self):
        self.assertIsNone(resolver.frontend())

    def test_missing_adapter_does_not_use_native(self):
        self.write_package(self.bundled, "")
        with patch.object(resolver, "__package__", "tla_test"):
            with self.assertRaises(ModuleNotFoundError):
                resolver.frontend()

    def test_shared_frontend_selected_once(self):
        self.write_package(self.bundled, "")
        provider = resolver.package()
        adapter = ModuleType("adapter")
        with patch.object(resolver, "import_module", return_value=adapter) as imports:
            self.assertIs(resolver.frontend(), adapter)
            self.assertIs(resolver.frontend(), adapter)
            imports.assert_called_once()
        self.assertIs(resolver.package(), provider)

    def test_broken_package_is_not_hidden(self):
        self.write_package(self.bundled, "raise ImportError('broken native dependency')")
        with self.assertRaisesRegex(ImportError, "broken native dependency"):
            resolver.package()

    def test_conflicting_preimport_is_reported(self):
        self.write_package(self.root / "installed", "source = 'installed'")
        self.write_package(self.bundled, "source = 'bundled'")
        __import__("npuir")
        with self.assertRaisesRegex(ImportError, "already imported"):
            resolver.package()


if __name__ == "__main__":
    unittest.main()
