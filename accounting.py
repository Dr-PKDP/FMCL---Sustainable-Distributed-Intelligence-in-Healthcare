"""
Lifecycle accounting for one training campaign under three deployment
architectures:

  FMCL   training on devices that already exist; every available device receives
         and scores the global model for client selection; aggregation on an
         existing institutional server
  EDGE   training on M servers provisioned for the workload (dedicated), or
         on an existing shared hospital server (shared)
  CLOUD  the same arithmetic work on a shared GPU facility

A campaign is defined by what the training run actually did: rounds T,
participant-rounds P (sum over rounds of devices that trained), samples
processed per client-round, forward FLOPs per sample, update size, and the
size of the training set.
"""
from dataclasses import dataclass, replace

H_PER_YEAR = 8760.0


@dataclass
class Campaign:
    name: str
    rounds: int
    participant_rounds: float
    samples_per_client_round: float
    batches_per_client_round: float
    fwd_flops_per_sample: float
    update_MB: float                   # dense update, what is aggregated
    sparse_update_MB: float            # top-30% value+index encoding
    dataset_GB: float                  # training set, float32
    n_params: int
    available_rounds: float = 0.0      # sum over rounds of devices available for selection
    selection_samples: float = 0.0     # local records scored per available device (up to eight)

    @property
    def flops_per_client_round(self):
        return 3.0 * self.fwd_flops_per_sample * self.samples_per_client_round

    @property
    def total_flops(self):
        return self.flops_per_client_round * self.participant_rounds


@dataclass
class Params:
    # device compute (Eq. 10) and duration (Eq. 11)
    alpha_J_per_FLOP: float = 0.0105e-9
    beta_W: float = 6.01
    batch_overhead_s: float = 0.055       # measured per-batch fixed time, Xiaomi 10 CPU FP32
    device_FLOPs: float = 59.0e9          # measured sustained training throughput, same device
    device_slowdown: float = 1.0          # 0.76 (high tier) .. 2.04 (low tier)
    # radio (transfer + one tail per round, both directions)
    link: str = "WiFi"
    use_sparse_uplink: bool = False
    wifi_W: float = 0.760; wifi_Mbps: float = 20.0; wifi_tail_W: float = 0.435; wifi_tail_s: float = 0.2
    lte_W: float = 1.520; lte_Mbps: float = 16.0; lte_tail_W: float = 1.216; lte_tail_s: float = 10.0
    # wide-area network energy, charged to every arm's traffic
    net_kWh_per_GB: float = 0.06
    # device wear (Eq. 12)
    battery_Wh: float = 12.43
    battery_cycles: float = 850.0
    theta: float = 1.0
    wear_allocation: str = "device"       # "device": whole-phone embodied; "battery": battery only
    phone_embodied_kg: float = 32.7
    battery_embodied_kg: float = 0.525
    # servers (Dell R740 inventory and power curve)
    srv_embodied_kg: float = 4288.0
    srv_life_years: float = 4.0
    srv_active_W: float = 369.0
    srv_idle_W: float = 201.0
    srv_FLOPs: float = 5.0e11
    srv_PUE: float = 1.55
    # dedicated edge
    edge_mode: str = "dedicated"          # or "shared"
    M: int = 1
    psi: float = 0.5
    campaign_years: float = 1.0
    # cloud
    cloud_W: float = 262.0
    cloud_FLOPs: float = 5.0e12
    cloud_PUE: float = 1.11
    cloud_embodied_mode: str = "time"     # "time": server-hours used; "flat": fixed per campaign
    cloud_embodied_flat_kg: float = 5.0
    cloud_srv_embodied_kg: float = 4288.0
    cloud_data_mode: str = "once"         # "once": training set moved once; "per_round"
    cloud_GB_per_round: float = 5.0
    # grids, kg CO2e per kWh
    I_dev: float = 0.1556
    I_edge: float = 0.1556
    I_cloud: float = 0.054


def kwh(j):
    return j / 3.6e6


# ---------------------------------------------------------------- devices
def client_round_seconds(c, p):
    return p.device_slowdown * (c.batches_per_client_round * p.batch_overhead_s
                                + c.flops_per_client_round / p.device_FLOPs)


def device_compute_J(c, p):
    return p.alpha_J_per_FLOP * c.flops_per_client_round + p.beta_W * client_round_seconds(c, p)


def device_comm_J(c, p):
    up = c.sparse_update_MB if p.use_sparse_uplink else c.update_MB
    bits = (up + c.update_MB) * 8e6
    if p.link == "WiFi":
        return p.wifi_W * bits / (p.wifi_Mbps * 1e6) + p.wifi_tail_W * p.wifi_tail_s
    return p.lte_W * bits / (p.lte_Mbps * 1e6) + p.lte_tail_W * p.lte_tail_s


def download_J(c, p):
    """Radio energy of receiving the dense global model, with the round's inactivity tail."""
    bits = c.update_MB * 8e6
    if p.link == "WiFi":
        return p.wifi_W * bits / (p.wifi_Mbps * 1e6) + p.wifi_tail_W * p.wifi_tail_s
    return p.lte_W * bits / (p.lte_Mbps * 1e6) + p.lte_tail_W * p.lte_tail_s


def selection_eval_J(c, p):
    """Forward passes of the global model on the records used to score one available device."""
    work = c.fwd_flops_per_sample * c.selection_samples
    seconds = p.device_slowdown * (p.batch_overhead_s + work / p.device_FLOPs)
    return p.alpha_J_per_FLOP * work + p.beta_W * seconds


def account_fmcl(c, p):
    e_round = device_compute_J(c, p) + device_comm_J(c, p)
    unselected = max(c.available_rounds - c.participant_rounds, 0.0)
    e_select = 0.0
    if c.available_rounds > 0:
        e_select = selection_eval_J(c, p) * c.available_rounds + download_J(c, p) * unselected
    e_total = e_round * c.participant_rounds + e_select
    op_dev = kwh(e_total) * p.I_dev
    up = c.sparse_update_MB if p.use_sparse_uplink else c.update_MB
    gb = ((up + c.update_MB) * c.participant_rounds + c.update_MB * unselected) / 1e3
    net = gb * p.net_kWh_per_GB * p.I_dev
    alloc = p.phone_embodied_kg if p.wear_allocation == "device" else p.battery_embodied_kg
    wear = e_total / 3600.0 / (p.battery_Wh * p.battery_cycles) * p.theta * alloc
    # aggregation on an existing server: weighted average of the updates,
    # energy above idle plus embodied impact pro rata to server-hours used
    agg_s = 2.0 * c.n_params * c.participant_rounds / p.srv_FLOPs
    agg_op = kwh((p.srv_active_W - p.srv_idle_W) * agg_s) * p.srv_PUE * p.I_edge
    agg_emb = p.srv_embodied_kg * agg_s / 3600.0 / (p.srv_life_years * H_PER_YEAR)
    total = op_dev + net + wear + agg_op + agg_emb
    return dict(total=total, device_op=op_dev, network=net, wear=wear,
                aggregation=agg_op + agg_emb, round_J=e_round,
                round_s=client_round_seconds(c, p), selection_J=e_select,
                selection_network=c.update_MB * unselected / 1e3 * p.net_kWh_per_GB * p.I_dev)


# ---------------------------------------------------------------- edge
def account_edge(c, p):
    active_s = c.total_flops / (p.M * p.srv_FLOPs)
    net = c.dataset_GB * p.net_kWh_per_GB * p.I_edge
    if p.edge_mode == "dedicated":
        campaign_s = p.campaign_years * H_PER_YEAR * 3600
        if active_s > campaign_s:
            raise OverflowError("campaign does not fit")
        idle_s = campaign_s - active_s
        e = p.M * (p.srv_active_W * active_s + p.psi * p.srv_idle_W * idle_s)
        op = kwh(e) * p.srv_PUE * p.I_edge
        emb = p.M * p.srv_embodied_kg * p.campaign_years / p.srv_life_years
    else:
        op = kwh((p.srv_active_W - p.srv_idle_W) * active_s * p.M) * p.srv_PUE * p.I_edge
        emb = p.srv_embodied_kg * active_s * p.M / 3600.0 / (p.srv_life_years * H_PER_YEAR)
    return dict(total=op + emb + net, operational=op, embodied=emb, network=net,
                active_h=active_s / 3600)


# ---------------------------------------------------------------- cloud
def account_cloud(c, p, flops=None):
    work = c.total_flops if flops is None else flops
    s = work / p.cloud_FLOPs
    op = kwh(p.cloud_W * s) * p.cloud_PUE * p.I_cloud
    gb = c.dataset_GB if p.cloud_data_mode == "once" else p.cloud_GB_per_round * c.rounds
    net = gb * p.net_kWh_per_GB * p.I_cloud
    if p.cloud_embodied_mode == "time":
        emb = p.cloud_srv_embodied_kg * s / 3600.0 / (p.srv_life_years * H_PER_YEAR)
    else:
        emb = p.cloud_embodied_flat_kg
    return dict(total=op + net + emb, operational=op, network=net, embodied=emb, active_h=s / 3600)


def account_all(c, p):
    return {"FMCL": account_fmcl(c, p), "EDGE": account_edge(c, p), "CLOUD": account_cloud(c, p)}


def crossover_rounds(c, p):
    """Eq. 9 for dedicated edge: rounds at which FMCL's per-round cost has
    accumulated to the edge arm's fixed cost. None if never within the year."""
    per_round_fmcl = account_fmcl(c, p)["total"] / c.rounds
    q0 = replace(c, rounds=1, participant_rounds=c.participant_rounds / c.rounds)
    edge_fixed = account_edge(replace(q0, participant_rounds=0.0), p)["total"]
    edge_slope = (account_edge(c, p)["total"] - edge_fixed) / c.rounds
    if per_round_fmcl <= edge_slope:
        return None
    return edge_fixed / (per_round_fmcl - edge_slope)
