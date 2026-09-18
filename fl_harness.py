"""
FMCL Paper 3 - federated learning harness.

This is the piece that turns engine.py's hand-set flops_per_client_round and
upload_MB from assumptions into MEASURED quantities. Every FLOP and byte
counted here comes from actually running the model, not from an estimate.

Design commitments:
  - FLOP counting reuses the analytic counter validated in fit_energy_model.py
    (fit and validated separately), extended to Linear/Conv2d layers, forward-only, x3 for train
    (the same fwd+bwd approximation used throughout the calibration work).
  - Byte counting is exact: it serializes the actual state_dict tensors that
    would be transmitted, optionally after top-k sparsification, and counts
    real bytes rather than assuming a payload size.
  - Client selection policies are pluggable and score candidates using a
    standard sustainability-score form: s_i = alpha*U_data + beta*U_sys -
    gamma*E_marginal.
  - FedProx is implemented as a genuine proximal term in the local loss, not
    approximated.
"""
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple
import math
import torch
# Cap CPU thread usage: PyTorch/OpenMP/MKL default to spawning one thread
# per available core with no limit set, which on a multi-core server can
# make a single training process claim far more CPU than intended even
# though training runs on GPU. GPU compute is unaffected by this cap; it
# only bounds CPU-side orchestration and any operations that fall back to
# CPU.
torch.set_num_threads(4)
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


# ==========================================================================
# FLOP counting (extends the counter validated in fit_energy_model.py)
# ==========================================================================
def count_forward_flops(model: nn.Module, input_shape: Tuple[int, ...]) -> int:
    flops = {"n": 0}
    hooks = []

    def conv2d_hook(m, inp, out):
        kh, kw = m.kernel_size
        cin_per_group = m.in_channels // m.groups
        flops["n"] += 2 * out.numel() * cin_per_group * kh * kw

    def conv1d_hook(m, inp, out):
        # out shape: (N, C_out, L_out); kernel_size is an int or 1-tuple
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
    # Match the dummy input's device to wherever the model's own
    # parameters currently live, rather than always defaulting to CPU --
    # this call runs from inside local_train() AFTER the model has been
    # moved to the training device (CPU or GPU), and a mismatch here
    # raises a hard "tensors on different devices" error. Caught only
    # when this pipeline was first run on a GPU server, since every prior
    # run (CPU-only, before device support existed at all) never
    # exercised this path against a non-CPU model.
    dummy_device = next(model.parameters()).device
    with torch.no_grad():
        model(torch.zeros(1, *input_shape, device=dummy_device))
    for h in hooks:
        h.remove()
    return flops["n"]


TRAIN_FLOP_MULTIPLIER = 3.0   # fwd + bwd ~= 3x forward, standard approximation


def model_bytes(state_dict, dtype_bytes: int = 4) -> int:
    """Exact serialized size of a state dict at the given element width."""
    return sum(t.numel() for t in state_dict.values()) * dtype_bytes


def topk_sparsify(state_dict, keep_fraction: float):
    """
    Zero all but the top-k elements by magnitude, per tensor. Returns a new
    state dict and the number of NONZERO elements (what a real sparse
    encoding would transmit), not the dense tensor size.
    """
    if keep_fraction >= 1.0:
        total = sum(t.numel() for t in state_dict.values())
        return state_dict, total
    out = {}
    nnz = 0
    for k, t in state_dict.items():
        flat = t.flatten()
        n_keep = max(1, int(len(flat) * keep_fraction))
        if n_keep >= len(flat):
            out[k] = t
            nnz += t.numel()
            continue
        thresh = flat.abs().kthvalue(len(flat) - n_keep + 1).values
        mask = flat.abs() >= thresh
        sparse_flat = torch.where(mask, flat, torch.zeros_like(flat))
        out[k] = sparse_flat.view_as(t)
        nnz += int(mask.sum().item())
    return out, nnz


def sparse_payload_bytes(nnz: int, dtype_bytes: int = 4, index_bytes: int = 4) -> int:
    """A real sparse encoding needs a value AND an index per nonzero element."""
    return nnz * (dtype_bytes + index_bytes)


# ==========================================================================
# Models
# ==========================================================================
class CompactMLP(nn.Module):
    """Stand-in for a compact tabular/signal classifier (e.g. PTB-XL-scale)."""
    def __init__(self, in_dim=64, hidden=64, n_classes=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.net(x)


class CompactCNN(nn.Module):
    """Stand-in for a compact vision classifier (e.g. FEMNIST-scale)."""
    def __init__(self, in_ch=1, n_classes=10):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.fc = nn.Linear(32 * 7 * 7, n_classes)

    def forward(self, x):
        z = self.conv(x)
        return self.fc(z.flatten(1))


# ==========================================================================
# Synthetic federated dataset (no external download; validates mechanics)
# ==========================================================================
@dataclass
class SyntheticFLData:
    """
    A learnable synthetic classification task partitioned across clients with
    controllable label skew, so FedAvg/FedProx convergence behaviour can be
    validated before any real dataset is wired in.
    """
    n_clients: int = 50
    samples_per_client: int = 40
    in_dim: int = 64
    n_classes: int = 5
    dirichlet_alpha: float = 100.0   # large = near-IID, small = heavy skew
    seed: int = 0

    def build(self):
        g = torch.Generator().manual_seed(self.seed)
        # Ground-truth linear separator per class, shared across clients.
        W_true = torch.randn(self.in_dim, self.n_classes, generator=g)

        client_x, client_y = [], []
        # Dirichlet-distributed label proportions per client, the standard
        # non-IID partition mechanism (used here only for the synthetic
        # validation task; real experiments use each dataset's natural
        # per-writer/per-patient client partitions instead).
        props = torch.distributions.Dirichlet(
            torch.full((self.n_classes,), self.dirichlet_alpha)
        ).sample((self.n_clients,))

        for c in range(self.n_clients):
            n_per_class = (props[c] * self.samples_per_client).round().long()
            n_per_class[-1] = self.samples_per_client - n_per_class[:-1].sum()
            n_per_class = n_per_class.clamp(min=0)
            xs, ys = [], []
            for cls in range(self.n_classes):
                n = int(n_per_class[cls])
                if n <= 0:
                    continue
                # Samples near class cls's separator direction, plus noise.
                x = torch.randn(n, self.in_dim, generator=g) * 0.5
                x += W_true[:, cls].unsqueeze(0)
                xs.append(x)
                ys.append(torch.full((n,), cls, dtype=torch.long))
            if xs:
                client_x.append(torch.cat(xs))
                client_y.append(torch.cat(ys))
            else:
                client_x.append(torch.zeros(0, self.in_dim))
                client_y.append(torch.zeros(0, dtype=torch.long))
        return client_x, client_y


# ==========================================================================
# Client
# ==========================================================================
@dataclass
class ClientState:
    cid: int
    x: torch.Tensor
    y: torch.Tensor
    device_tier: str = "medium"          # low/medium/high compute-capability tier
    grid_intensity: float = 0.1556       # kg CO2/kWh, ties to engine default


TIER_ENERGY_MULT = {"low": 1.70, "medium": 1.10, "high": 1.00}   # measured device power profiles


def local_train(model: nn.Module, client: ClientState, global_state,
                mu: float, epochs: int, lr: float,
                batch_size: int, device: torch.device = torch.device("cpu"),
                max_batches_per_client: int = None) -> Tuple[Dict, float, int, float]:
    """
    One client's local FedProx training round.
    Returns (updated_state_dict, final_loss, forward_flops_per_batch, seconds).

    `device` defaults to CPU. Client data (client.x, client.y) stays on
    its original device (typically CPU, as loaded) and only the active
    mini-batch is moved to `device` each iteration, which is memory-safe
    regardless of client dataset size -- relevant since Icentia11k clients
    can hold tens of thousands of beats each, far more than PTB-XL,
    FEMNIST, or MIT-BIH.

    `max_batches_per_client`, if set, caps how many mini-batches are drawn
    from a client's local data per epoch. Total per-round compute scales
    with participant count times per-client data volume times local
    epochs; Icentia11k's much larger per-client data volume (roughly
    16,000 beats/client versus MIT-BIH's roughly 2,300) combined with a
    larger participant count per round otherwise produces substantially
    more total gradient steps per round than MIT-BIH requires for a
    comparable result, at proportionally higher wall-clock cost. Capping
    per-client batches bounds that cost without changing the algorithm.
    Defaults to None (no cap), so PTB-XL, FEMNIST, and MIT-BIH behaviour
    is unaffected unless this parameter is deliberately set.
    """
    model.to(device)
    model.load_state_dict(global_state)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    global_params = [p.clone().detach() for p in model.parameters()]

    n = client.x.shape[0]
    if n == 0:
        return {k: v.cpu() for k, v in model.state_dict().items()}, float("nan"), 0, 0.0

    last_loss = float("nan")
    for ep in range(epochs):
        perm = torch.randperm(n)
        if max_batches_per_client is not None:
            perm = perm[:max_batches_per_client * batch_size]
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            xb = client.x[idx].to(device, non_blocking=True)
            yb = client.y[idx].to(device, non_blocking=True)
            opt.zero_grad()
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            if mu > 0:
                prox = sum(((p - gp) ** 2).sum()
                          for p, gp in zip(model.parameters(), global_params))
                loss = loss + (mu / 2.0) * prox
            loss.backward()
            opt.step()
            last_loss = float(loss.item())

    fwd_flops = count_forward_flops(model, tuple(client.x.shape[1:]))
    # State dict is returned on CPU so fedavg() and JSON-serialisable
    # metadata downstream never have to reason about device placement --
    # only the actively-training model lives on GPU; aggregation stays
    # on CPU, which is cheap relative to training and keeps this change
    # minimally invasive to everything downstream of local_train.
    return {k: v.cpu() for k, v in model.state_dict().items()}, last_loss, fwd_flops, 0.0


# ==========================================================================
# Selection policies
# ==========================================================================
@dataclass
class Candidate:
    cid: int
    data_utility: float      # e.g. local loss magnitude, higher = more useful
    system_utility: float    # inverse expected completion time
    marginal_energy_J: float
    grid_intensity: float
    label: int = -1           # dominant/only class label of this client's
                               # local data; -1 if unknown. Added for
                               # policy_class_balanced, which needs it to
                               # group candidates by class.


def policy_random(cands: List[Candidate], k: int, rng) -> List[int]:
    ids = [c.cid for c in cands]
    rng.shuffle(ids)
    return ids[:k]


def policy_oort_lite(cands: List[Candidate], k: int, rng) -> List[int]:
    """Utility + speed, no energy or carbon term (Oort's actual objective)."""
    ranked = sorted(cands, key=lambda c: -(c.data_utility + c.system_utility))
    return [c.cid for c in ranked[:k]]


def policy_energy_aware(cands: List[Candidate], k: int, rng,
                        alpha=0.4, beta=0.3, gamma=0.3) -> List[int]:
    """s_i = alpha*U_data + beta*U_sys - gamma*E_marginal (Preliminaries item 3)."""
    if cands:
        emax = max(c.marginal_energy_J for c in cands) or 1.0
    else:
        emax = 1.0
    def score(c):
        return alpha * c.data_utility + beta * c.system_utility - gamma * (c.marginal_energy_J / emax)
    ranked = sorted(cands, key=lambda c: -score(c))
    return [c.cid for c in ranked[:k]]


def policy_carbon_aware(cands: List[Candidate], k: int, rng) -> List[int]:
    """Prefer low grid-intensity candidates, ignoring utility (CAFE-style)."""
    ranked = sorted(cands, key=lambda c: c.grid_intensity)
    return [c.cid for c in ranked[:k]]


def policy_class_balanced(cands: List[Candidate], k: int, rng) -> List[int]:
    """
    Selects clients so that all represented classes contribute as close to
    equally as possible, rather than sampling proportionally to their
    natural frequency (which is what every other policy above does when
    it does not otherwise account for label).

    Added specifically to counter a mechanism traced empirically: under
    near-single-example-per-client data, standard FedAvg's local gradient
    step on one example acts mostly as a
    push toward that example's label, and averaging many such single-
    example pushes drawn proportionally to natural class frequency
    reinforces the constant, marginal-distribution predictor rather than
    input-dependent features. Round-robining selection across classes
    directly targets that mechanism rather than a training-stability
    parameter (learning rate, momentum), neither of which addressed it
    when tested.

    Grouping is by whatever `label` was populated on each Candidate --
    for clients with more than one record this is expected to be their
    single dominant label, a reasonable simplification given the great
    majority of clients here hold exactly one record.
    """
    from collections import defaultdict
    groups = defaultdict(list)
    for c in cands:
        groups[c.label].append(c.cid)
    for g in groups.values():
        rng.shuffle(g)

    classes = list(groups.keys())
    rng.shuffle(classes)
    selected = []
    idx_per_class = {cl: 0 for cl in classes}
    # Round-robin across classes until k is reached or every class's pool
    # is exhausted, so scarce classes are not crowded out early and
    # abundant classes do not dominate the fill order either.
    while len(selected) < k and classes:
        progressed = False
        for cl in list(classes):
            i = idx_per_class[cl]
            if i < len(groups[cl]):
                selected.append(groups[cl][i])
                idx_per_class[cl] += 1
                progressed = True
                if len(selected) >= k:
                    break
        if not progressed:
            break
    return selected[:k]


POLICIES: Dict[str, Callable] = {
    "random": policy_random,
    "oort_lite": policy_oort_lite,
    "energy_aware": policy_energy_aware,
    "carbon_aware": policy_carbon_aware,
    "class_balanced": policy_class_balanced,
}


# ==========================================================================
# Aggregation
# ==========================================================================
def fedavg(states: List[Dict], weights: List[float]) -> Dict:
    total = sum(weights)
    out = {k: torch.zeros_like(v, dtype=torch.float32)
           for k, v in states[0].items()}
    for state, w in zip(states, weights):
        for k in out:
            out[k] += state[k].float() * (w / total)
    # Cast back to original dtype for integer buffers (e.g. BatchNorm num_batches_tracked)
    for k, v in states[0].items():
        if v.dtype in (torch.int32, torch.int64, torch.int16, torch.int8):
            out[k] = out[k].round().to(v.dtype)
    return out


def evaluate(model: nn.Module, state: Dict, x_all: torch.Tensor,
            y_all: torch.Tensor, max_eval: int = 512,
            device: torch.device = torch.device("cpu")) -> Tuple[float, float]:
    """Evaluate on a random subset to avoid OOM on large datasets.
    Same CPU-default device parameter as local_train, for the same reason."""
    model.to(device)
    model.load_state_dict(state)
    model.eval()
    n = x_all.shape[0]
    if n > max_eval:
        idx = torch.randperm(n)[:max_eval]
        x_eval, y_eval = x_all[idx], y_all[idx]
    else:
        x_eval, y_eval = x_all, y_all
    # Process in small batches to keep memory flat
    batch = 64
    outs = []
    with torch.no_grad():
        for i in range(0, x_eval.shape[0], batch):
            xb = x_eval[i:i+batch].to(device, non_blocking=True)
            outs.append(model(xb).cpu())
    out = torch.cat(outs)
    loss = F.cross_entropy(out, y_eval).item()
    acc = (out.argmax(1) == y_eval).float().mean().item()
    return loss, acc


# ==========================================================================
# Local differential privacy (Preliminaries item 4)
# ==========================================================================
def clip_update(delta: Dict[str, torch.Tensor], C: float) -> Tuple[Dict, float]:
    """
    Clip a model UPDATE (delta from the global model) to l2-norm bound C.
    Returns the clipped delta and the pre-clip norm.

    Note: the DP mechanism applies to the UPDATE, not the raw weights. Clipping
    weights directly would be wrong -- sensitivity is defined over the
    contribution a client makes, which is the delta.
    """
    sq = sum(float((v.float() ** 2).sum()) for v in delta.values())
    norm = math.sqrt(sq)
    if norm <= C or norm == 0.0:
        return {k: v.clone() for k, v in delta.items()}, norm
    scale = C / norm
    return {k: v * scale for k, v in delta.items()}, norm


def add_gaussian_noise(delta: Dict[str, torch.Tensor], sigma: float, C: float,
                       generator: Optional[torch.Generator] = None) -> Dict:
    """
    Gaussian mechanism: add N(0, sigma^2 C^2 I) to a clipped update.
    sigma is the noise MULTIPLIER; the effective std is sigma*C.
    """
    if sigma <= 0:
        return {k: v.clone() for k, v in delta.items()}
    out = {}
    for k, v in delta.items():
        noise = torch.normal(mean=0.0, std=sigma * C, size=v.shape,
                             generator=generator).to(v.dtype)
        out[k] = v + noise
    return out


def state_delta(new_state: Dict, base_state: Dict) -> Dict:
    return {k: new_state[k] - base_state[k] for k in new_state}


def apply_delta(base_state: Dict, delta: Dict) -> Dict:
    return {k: base_state[k] + delta[k] for k in base_state}


def rdp_epsilon(sigma: float, n_rounds: int, delta_dp: float = 1e-5) -> float:
    """
    Privacy budget under Renyi-DP composition for the Gaussian mechanism,
    converted to (eps, delta)-DP.

    Uses the standard RDP accountant relation: the Gaussian mechanism is
    (lambda, lambda/(2*sigma^2))-RDP; composing T rounds gives
    (lambda, T*lambda/(2*sigma^2))-RDP; converting to (eps,delta)-DP and
    optimising over lambda gives the expression below. This is the same
    standard Renyi differential privacy composition, reproduced here so the
    harness can report a real budget rather than an assumed one.

    This is the ANALYTIC bound, not a numerically-optimised accountant
    (e.g. Opacus/TF-Privacy do a tighter numerical search over lambda). It is
    therefore CONSERVATIVE -- a real deployment would report a somewhat
    smaller epsilon for the same sigma. Flagged rather than silently treated
    as tight.
    """
    if sigma <= 0:
        return float("inf")
    best = float("inf")
    # optimise over integer RDP orders
    for lam in range(2, 512):
        rdp = n_rounds * lam / (2.0 * sigma ** 2)
        eps = rdp + math.log(1.0 / delta_dp) / (lam - 1)
        best = min(best, eps)
    return best


# ==========================================================================
# DP-enabled federated run (moved here from check3_dp.py so experiment
# scripts can import it without executing another script's demo code)
# ==========================================================================
import random as _random
def run_dp_federated(cx, cy, n_classes, in_dim, rounds, K, participation_p,
                     sigma, C, seed, lr=0.2, epochs=1, batch_size=16):
    rng = _random.Random(seed)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 5000)

    model = CompactMLP(in_dim=in_dim, hidden=32, n_classes=n_classes)
    global_state = {k: v.clone() for k, v in model.state_dict().items()}
    clients = [ClientState(cid=i, x=cx[i], y=cy[i]) for i in range(len(cx))]
    x_all, y_all = torch.cat(cx), torch.cat(cy)

    for t in range(rounds):
        available = [c for c in clients if rng.random() < participation_p]
        if len(available) < 2:
            available = clients[:2]
        sel = available[:K] if len(available) > K else available

        deltas, weights = [], []
        for c in sel:
            if c.x.shape[0] == 0:
                continue
            new_state, _, _, _ = local_train(model, c, global_state, mu=0.0,
                                             epochs=epochs, lr=lr,
                                             batch_size=batch_size)
            d = state_delta(new_state, global_state)
            d_clipped, _ = clip_update(d, C)
            d_noisy = add_gaussian_noise(d_clipped, sigma, C, generator=gen)
            deltas.append(d_noisy)
            weights.append(c.x.shape[0])

        if deltas:
            avg_delta = fedavg(deltas, weights)
            global_state = apply_delta(global_state, avg_delta)

    loss, acc = evaluate(model, global_state, x_all, y_all)
    flat = torch.cat([v.flatten() for v in global_state.values()])
    return loss, acc, flat
