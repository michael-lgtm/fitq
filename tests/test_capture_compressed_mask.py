import pytest
import torch
import torch.nn as nn

from fitq.convert.capture import HessianHooks


class _CompressedIndexer(nn.Module):
    def __init__(self, in_features: int = 8, out_features: int = 4):
        super().__init__()
        self.wk = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.wk(x)


def test_compressed_valid_mask_downsamples_and_excludes_padding():
    torch.manual_seed(0)
    mod = _CompressedIndexer(8, 4)
    hooks = HessianHooks(mod)

    # Simulates DeepSeek-V4.1 compressed indexer wk: B=2, full S=8, stride r=2 -> [2, 4, 8].
    x = torch.randn(2, 4, 8)
    # Poison the last compressed slot of row 0 (tokens 6..7) and last two of row 1 (tokens 4..7).
    x[0, 3, :] = 1e4
    x[1, 2:, :] = 1e4

    valid_mask = torch.tensor(
        [
            [True, True, True, True, True, False, False, False],  # slot 2 is partially valid, slot 3 all-pad
            [True, True, True, True, False, False, False, False],  # slots 2..3 all-pad
        ],
        dtype=torch.bool,
    )
    hooks.valid_mask = valid_mask
    _ = mod(x)
    hooks.reset_call()
    hooks.remove()

    expected_keep = valid_mask.reshape(-1, 2).any(dim=-1)
    assert int(expected_keep.sum().item()) == 5
    X_valid = x.reshape(-1, 8)[expected_keep].double()
    expected_H = X_valid.T @ X_valid

    assert hooks.n["wk"] == 5
    torch.testing.assert_close(hooks.H["wk"].double(), expected_H, rtol=1e-4, atol=1e-4)

    # Planted-fault control: flipping one padding bit to True must include the poisoned 1e4 slot and diverge.
    hooks_fault = HessianHooks(mod)
    fault_mask = valid_mask.clone()
    fault_mask[0, 7] = True
    hooks_fault.valid_mask = fault_mask
    _ = mod(x)
    hooks_fault.reset_call()
    hooks_fault.remove()
    assert hooks_fault.n["wk"] == 6
    assert (hooks_fault.H["wk"].double() - expected_H).abs().max().item() > 1e6


def test_compressed_valid_mask_refuses_non_divisible_length():
    mod = _CompressedIndexer(8, 4)
    hooks = HessianHooks(mod)
    x = torch.randn(2, 4, 8)  # 8 compressed tokens
    hooks.valid_mask = torch.ones(2, 7, dtype=torch.bool)  # 14 tokens, not divisible by 8
    with pytest.raises(RuntimeError, match="valid_mask tokens"):
        _ = mod(x)
    hooks.remove()
