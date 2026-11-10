"""The offline guarantee, made structural.

`make all` must regenerate every reported number on a machine with no API key
and no spend. That holds only while the analysis layer cannot reach a provider.
"""

import importlib
import sys


_TRACKED = ("fittsbench",)
_EXTRA = {"anthropic", "openai"}


def _tracked_names() -> list[str]:
    return [n for n in sys.modules if n.startswith(_TRACKED) or n in _EXTRA]


def _import_closure(module_name: str) -> set[str]:
    """Import `module_name` from scratch and report what came with it.

    The saved modules are restored afterwards. Without that, a re-import
    replaces classes like GateFailure with fresh objects, and any test that
    imported the original at collection time silently stops catching it. The
    symptom is other test files failing for reasons that have nothing to do
    with them.
    """
    saved = {name: sys.modules[name] for name in _tracked_names()}
    for name in saved:
        del sys.modules[name]
    try:
        importlib.import_module(module_name)
        return set(sys.modules)
    finally:
        for name in _tracked_names():
            del sys.modules[name]
        sys.modules.update(saved)


def test_analysis_never_reaches_the_provider_layer():
    """If this fails, do not add a try/except: move whatever pulled llm.py in
    back into bench.py."""
    loaded = _import_closure("fittsbench.analysis")
    assert "fittsbench.llm" not in loaded
    assert "fittsbench.bench" not in loaded
    assert "anthropic" not in loaded
    assert "openai" not in loaded


def test_gates_do_not_reach_the_provider_layer():
    loaded = _import_closure("fittsbench.gates")
    assert "fittsbench.llm" not in loaded
    assert "anthropic" not in loaded


def test_core_modules_do_not_import_outer_layers():
    for core in ("fittsbench.models", "fittsbench.fit", "fittsbench.metrics"):
        loaded = _import_closure(core)
        assert "fittsbench.conditions" not in loaded, core
        assert "fittsbench.bench" not in loaded, core
        assert "fittsbench.llm" not in loaded, core


def test_data_layer_does_not_import_the_experiment_layer():
    for mod in ("fittsbench.conditions", "fittsbench.loaders", "fittsbench.splits"):
        loaded = _import_closure(mod)
        assert "fittsbench.bench" not in loaded, mod
        assert "fittsbench.llm" not in loaded, mod
