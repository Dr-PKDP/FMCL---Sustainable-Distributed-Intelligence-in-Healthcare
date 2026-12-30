"""
Components of the federated training harness used by run_study.py: forward FLOP counting, update
serialisation sizes, the energy-aware client-selection policy and sample-weighted aggregation.
"""
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple
import torch
torch.set_num_threads(4)
import torch.nn as nn

torch.manual_seed(0)


def count_forward_flops(model: nn.Module, input_shape: Tuple[int, ...]) -> int:
    """Forward FLOPs of one sample through the convolutional and linear modules (one MAC = 2 FLOPs)."""
    flops = {"n": 0}
    hooks = []

    def conv2d_hook(m, inp, out):
        kh, kw = m.kernel_size
        cin_per_group = m.in_channels // m.groups
        flops["n"] += 2 * out.numel() * cin_per_group * kh * kw

    def conv1d_hook(m, inp, out):
        k = m.kernel_size[0] if isinstance(m.kernel_size, tuple) else m.kernel_size
        cin_per_group = m.in_channels // m.groups
        flops["n"] += 2 * out.numel() * cin_per_group * k

    def lin_hook(m, inp, out):
        flops["n"] += 2 * out.numel() * m.in_features

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv2d_hook))
        elif isinstance(m, nn.Conv1d):
            hooks.append(m.register_forward_hook(conv1d_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin_hook))

    model.eval()
    dummy_device = next(model.parameters()).device
    with torch.no_grad():
        model(torch.zeros(1, *input_shape, device=dummy_device))
    for h in hooks:
        h.remove()
    return flops["n"]


TRAIN_FLOP_MULTIPLIER = 3.0


def model_bytes(state_dict, dtype_bytes: int = 4) -> int:
    """Serialised size of a dense state dict."""
    return sum(t.numel() for t in state_dict.values()) * dtype_bytes


def sparse_payload_bytes(nnz: int, dtype_bytes: int = 4, index_bytes: int = 4) -> int:
    """Size of a sparse update holding a value and an index per kept element."""
    return nnz * (dtype_bytes + index_bytes)


TIER_ENERGY_MULT = {"low": 1.70, "medium": 1.10, "high": 1.00}


@dataclass
class Candidate:
    """Selection attributes of one available client."""
    cid: int
    data_utility: float
    system_utility: float
    marginal_energy_J: float
    grid_intensity: float
    label: int = -1


def policy_energy_aware(cands: List[Candidate], k: int, rng,
                        alpha=0.4, beta=0.3, gamma=0.3) -> List[int]:
    """Rank by s = alpha*U_data + beta*U_sys - gamma*E_marginal and take the first k."""
    if cands:
        emax = max(c.marginal_energy_J for c in cands) or 1.0
    else:
        emax = 1.0
    def score(c):
        return alpha * c.data_utility + beta * c.system_utility - gamma * (c.marginal_energy_J / emax)
    ranked = sorted(cands, key=lambda c: -score(c))
    return [c.cid for c in ranked[:k]]


POLICIES: Dict[str, Callable] = {"energy_aware": policy_energy_aware}


def fedavg(states: List[Dict], weights: List[float]) -> Dict:
    """Sample-weighted average of client states."""
    total = sum(weights)
    out = {k: torch.zeros_like(v, dtype=torch.float32)
           for k, v in states[0].items()}
    for state, w in zip(states, weights):
        for k in out:
            out[k] += state[k].float() * (w / total)
    for k, v in states[0].items():
        if v.dtype in (torch.int32, torch.int64, torch.int16, torch.int8):
            out[k] = out[k].round().to(v.dtype)
    return out
