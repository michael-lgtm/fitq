import ast
import gc
import inspect
import weakref

import torch
import torch.nn as nn

import fitq.eval as fitq_eval


def test_eval_loop_releases_ex_mod_l_before_next_layer_build():
    """Verify _run_eval_passes deletes ex_mod_l so layer L experts are freed before layer L+1 builds."""
    src = inspect.getsource(fitq_eval._run_eval_passes)
    tree = ast.parse(src)

    # Locate the loop body that assigns `ex_mod_l` and verify `del ex_mod_l` appears before the loop ends.
    found_assign = False
    found_del_after_assign = False
    for node in ast.walk(tree):
        if isinstance(node, ast.For):
            body_stmts = node.body
            # Check inside `with _ple_ctx(...)` blocks as well.
            blocks = [body_stmts] + [s.body for s in body_stmts if isinstance(s, ast.With)]
            for stmts in blocks:
                assigned_idx = None
                deleted_idx = None
                for i, st in enumerate(stmts):
                    if isinstance(st, ast.Assign) and any(
                        isinstance(t, ast.Name) and t.id == "ex_mod_l" for t in st.targets
                    ):
                        assigned_idx = i
                    if isinstance(st, ast.Delete) and any(
                        isinstance(t, ast.Name) and t.id == "ex_mod_l" for t in st.targets
                    ):
                        deleted_idx = i
                if assigned_idx is not None:
                    found_assign = True
                    if deleted_idx is not None and deleted_idx > assigned_idx:
                        found_del_after_assign = True

    assert found_assign, "expected ex_mod_l assignment in _run_eval_passes"
    assert found_del_after_assign, "ex_mod_l must be deleted before the next layer build_layer() runs"


def test_weakref_control_for_loop_scoped_experts_reference():
    """Planted-fault control: demonstrates that a dangling loop-scoped ex_mod_l keeps layer 0 experts alive during layer 1 build."""

    class _DummyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = nn.Linear(4, 4, bias=False)

    refs = []
    # Fixed lifecycle (del ex_mod_l + del layer): layer 0 experts are collected before layer 1 builds.
    for lid in range(2):
        if lid == 1:
            gc.collect()
            assert refs[0]() is None, "layer 0 experts should be freed before layer 1 builds"
        layer = _DummyLayer()
        refs.append(weakref.ref(layer.experts))
        ex_mod_l = layer.experts
        _ = getattr(ex_mod_l, "_offload_experts", False)
        del ex_mod_l
        del layer

    # Planted-fault control (missing `del ex_mod_l`): layer 0 experts stay alive when layer 1 starts.
    fault_refs = []
    alive_at_l1 = False
    for lid in range(2):
        if lid == 1:
            gc.collect()
            alive_at_l1 = fault_refs[0]() is not None
        layer = _DummyLayer()
        fault_refs.append(weakref.ref(layer.experts))
        ex_mod_l = layer.experts  # noqa: F841 - intentionally retained to verify fault detection
        del layer
    assert alive_at_l1, "planted-fault control must observe retained layer 0 experts when del ex_mod_l is omitted"
