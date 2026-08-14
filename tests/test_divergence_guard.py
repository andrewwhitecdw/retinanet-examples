import math

import torch


def test_math_isfinite_rejects_tensor():
    """math.isfinite expects a Python Real, not a Tensor."""
    t = torch.tensor(1.0)
    try:
        math.isfinite(t)
    except TypeError:
        pass
    else:
        raise AssertionError("math.isfinite should reject torch.Tensor")


def test_divergence_guard_expression():
    """The replacement guard must evaluate to a Python bool."""
    cls_loss = torch.tensor(1.0)
    box_loss = torch.tensor(2.0)
    assert torch.isfinite(cls_loss + box_loss).all().item()

