"""
Fit of the two-term device energy model E = alpha*W + beta*t and of the per-batch duration model
t = t0 + W/R (paper Eqs. 10 and 11, Section IV-B).

Data: J. Yuan et al., ACM Web Conf. 2024, Table 2 (per-batch training time and energy, Xiaomi 10).
The source names its models but not their layer settings, so each is rebuilt in several variants and
the fit is repeated over every combination. W counts three times the forward FLOPs per sample.

    python fit_energy_model.py
"""
import itertools
import torch
import torch.nn as nn

torch.manual_seed(0)


def count_flops_fwd(model, input_shape):
    flops = {"n": 0}
    hooks = []

    def conv_hook(m, inp, out):
        kh, kw = m.kernel_size
        cin_per_group = m.in_channels // m.groups
        n_out = out.numel()
        flops["n"] += 2 * n_out * cin_per_group * kh * kw

    def lin_hook(m, inp, out):
        flops["n"] += 2 * out.numel() * m.in_features

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin_hook))

    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, *input_shape))
    for h in hooks:
        h.remove()
    return flops["n"]


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def lenet5_classic(nc=62):
    return nn.Sequential(
        nn.Conv2d(1, 6, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(16 * 5 * 5, 120), nn.ReLU(),
        nn.Linear(120, 84), nn.ReLU(), nn.Linear(84, nc))


def lenet5_leaf(nc=62):
    return nn.Sequential(
        nn.Conv2d(1, 32, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(7 * 7 * 64, 2048), nn.ReLU(),
        nn.Linear(2048, nc))


def lenet5_mid(nc=62):
    return nn.Sequential(
        nn.Conv2d(1, 16, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(7 * 7 * 32, 256), nn.ReLU(),
        nn.Linear(256, nc))


def vgg16_cifar(nc=10, classifier_width=512):
    cfg = [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M',
           512, 512, 512, 'M', 512, 512, 512, 'M']
    layers, cin = [], 3
    for v in cfg:
        if v == 'M':
            layers.append(nn.MaxPool2d(2))
        else:
            layers += [nn.Conv2d(cin, v, 3, padding=1), nn.ReLU()]
            cin = v
    layers += [nn.Flatten(), nn.Linear(512, classifier_width), nn.ReLU(),
               nn.Linear(classifier_width, nc)]
    return nn.Sequential(*layers)


CANDIDATES = {
    "FEMNIST": {
        "input": (1, 28, 28), "stated_MB": 1.6,
        "variants": {"LeNet-5 classic": lenet5_classic,
                     "LEAF FEMNIST CNN": lenet5_leaf,
                     "intermediate CNN": lenet5_mid}},
    "CIFAR": {
        "input": (3, 32, 32), "stated_MB": 15.0,
        "variants": {"VGG-16 (512-wide clf)": lambda: vgg16_cifar(10, 512),
                     "VGG-16 (4096-wide clf)": lambda: vgg16_cifar(10, 4096)}},
}


MEAS = {
    "CPU_FP32": [("FEMNIST", 5, 58.0, 0.30), ("CIFAR", 64, 2076.0, 13.6),
                 ("CIFAR", 64, 2096.0, 14.0)],
    "CPU_INT8": [("FEMNIST", 5, 30.0, 0.15), ("CIFAR", 64, 1075.0, 6.9),
                 ("CIFAR", 64, 1080.0, 7.2)],
    "DSP_INT8": [("FEMNIST", 5, 11.0, 0.02), ("CIFAR", 64, 397.0, 1.1),
                 ("CIFAR", 64, 401.0, 1.1)],
}
TRAIN_MULTIPLIER = 3.0


def fit_two_term(pairs):
    """Least squares for E = alpha*W + beta*t, no intercept. Returns (a, b, r2)."""
    Sww = sum(w * w for w, t, e in pairs)
    Swt = sum(w * t for w, t, e in pairs)
    Stt = sum(t * t for w, t, e in pairs)
    Swe = sum(w * e for w, t, e in pairs)
    Ste = sum(t * e for w, t, e in pairs)
    det = Sww * Stt - Swt * Swt
    if abs(det) < 1e-30:
        return None
    a = (Swe * Stt - Ste * Swt) / det
    b = (Ste * Sww - Swe * Swt) / det
    ss_res = sum((e - a * w - b * t) ** 2 for w, t, e in pairs)
    ss_tot = sum(e * e for w, t, e in pairs)
    return a, b, 1 - ss_res / ss_tot


def solve2(rows, target):
    """Least squares for target = a*x + b*y without intercept, rows given as (x, y)."""
    sxx = sum(x * x for x, _ in rows)
    sxy = sum(x * y for x, y in rows)
    syy = sum(y * y for _, y in rows)
    sxt = sum(x * t for (x, _), t in zip(rows, target))
    syt = sum(y * t for (_, y), t in zip(rows, target))
    det = sxx * syy - sxy * sxy
    return (sxt * syy - syt * sxy) / det, (syt * sxx - sxt * sxy) / det


recon = {(w, n): count_flops_fwd(c(), spec["input"])
         for w, spec in CANDIDATES.items() for n, c in spec["variants"].items()}


def points(cfg, femnist, cifar):
    out = []
    for workload, batch, t_ms, joules in MEAS[cfg]:
        flops = recon[(workload, femnist if workload == "FEMNIST" else cifar)]
        out.append((flops * TRAIN_MULTIPLIER * batch, t_ms / 1000.0, joules))
    return out


combos = list(itertools.product(CANDIDATES["FEMNIST"]["variants"], CANDIDATES["CIFAR"]["variants"]))
base = ("intermediate CNN", "VGG-16 (512-wide clf)")

print("Energy model: range of the coefficients over the model variants")
for cfg in MEAS:
    fits = [solve2([(w, t) for w, t, _ in points(cfg, *c)], [e for *_, e in points(cfg, *c)]) for c in combos]
    alphas, betas = [a * 1e9 for a, _ in fits], [b for _, b in fits]
    print(f"  {cfg}: alpha {min(alphas):.4f}-{max(alphas):.4f} nJ/FLOP, beta {min(betas):.3f}-{max(betas):.3f} W")

coef = {cfg: solve2([(w, t) for w, t, _ in points(cfg, *base)], [e for *_, e in points(cfg, *base)]) for cfg in MEAS}
print(f"  alpha FP32/INT8 on the CPU: {coef['CPU_FP32'][0] / coef['CPU_INT8'][0]:.2f}x")
print(f"  alpha CPU FP32/DSP INT8:    {coef['CPU_FP32'][0] / coef['DSP_INT8'][0]:.2f}x")
print(f"  beta CPU/DSP:               {coef['CPU_FP32'][1] / coef['DSP_INT8'][1]:.2f}x")

errors = []
for cfg in MEAS:
    pts = points(cfg, *base)
    for i, (w, t, e) in enumerate(pts):
        rest = [p for j, p in enumerate(pts) if j != i]
        a, b = solve2([(p[0], p[1]) for p in rest], [p[2] for p in rest])
        errors.append(abs(a * w + b * t - e) / e * 100)
print(f"  largest leave-one-out error: {max(errors):.0f}%")

print("Duration model, CPU FP32: per-batch overhead t0 and throughput R")
durations = []
for c in combos:
    pts = points("CPU_FP32", *c)
    t0, inverse = solve2([(1.0, w) for w, _, _ in pts], [t for _, t, _ in pts])
    durations.append((t0, 1.0 / inverse))
    print(f"  {c[0]:18s} {c[1]:24s} t0 {t0:.3f} s  R {1e-9 / inverse:.1f} GFLOP/s")
print(f"  mean: t0 {sum(d[0] for d in durations) / len(durations):.3f} s, "
      f"R {sum(d[1] for d in durations) / len(durations) / 1e9:.1f} GFLOP/s")
