# Lifecycle carbon of reuse-centric, dedicated-edge and cloud federated training

Code for the lifecycle carbon comparison of federated training on existing consumer devices, on a dedicated edge
server, and in a shared cloud facility. It contains the training harness behind the campaign workloads, the lifecycle
accounting model with its Monte Carlo and Sobol analyses, the device-availability analysis, and the scripts that
trace each accounting coefficient to its source.

## Installation

```
pip install -r requirements.txt
```

Python 3.10 or later. Training uses CUDA GPUs; the accounting and analysis scripts run on a CPU. The run files were
produced with PyTorch 2.5.1 and CUDA 12.1, and the accounting results with Python 3.13, NumPy 2.5.3, SciPy 1.18.1,
SALib 1.6.0 and Matplotlib 3.11.2.

## Data

All datasets are public.

| Dataset | Source |
|---|---|
| PTB-XL 1.0.3 | https://physionet.org/content/ptb-xl/1.0.3/ |
| MIT-BIH Arrhythmia Database 1.0.0 | https://physionet.org/content/mitdb/1.0.0/ |
| Icentia11k | https://physionet.org/content/icentia11k-continuous-ecg/1.0/ (subset fetched by `download_icentia11k.py`) |
| FEMNIST | TensorFlow Federated's distribution of the LEAF writer partition |
| Smartphone state trace | https://github.com/PKU-Chengxu/FLASH |
| Grid carbon intensity | https://api.carbonintensity.org.uk |

## Training runs

`run_study.py` runs one job, defined by domain, model, mode (`fl` or `central`) and seed. Subjects, meaning patients
or FEMNIST writers, are assigned to five folds, and seed s is evaluated on fold s mod 5. Every run writes its split,
class counts, per-round metrics, measured FLOPs and bytes, and full held-out evaluation to
`<out_dir>/<domain>/<model>/<mode>/seedNN.json`.

```
python run_study.py --domain mitbih --model tiny --mode fl --seed 0 \
    --data_dir /path/to/mitbih --out_dir results
```

`launch_all.sh` runs the whole study, 70 federated jobs (seven domain-model pairs, ten seeds) and 35 centralised jobs
(five seeds), after a smoke test of every configuration. Set `FMCL_ROOT` to a working folder that contains `code/`
and `data/`, and override the dataset folders through `MITBIH`, `ICENTIA`, `FEMNIST` and `PTBXL` if they sit elsewhere.
Finished jobs are skipped when the script is run again.

```
FMCL_ROOT=/path/to/work bash launch_all.sh
```

## Run files and manifest

`results/` holds the 105 run files behind the paper (70 federated, 35 centralised), in the layout written by
`run_study.py`. `manifest.csv` has one row per run file with its domain, model, mode, seed, held-out fold, a split
identifier (a hash of the held-out subject list, which the run file stores in full), subject and sample counts,
classes present in the held-out fold and the resulting chance level, selection policy, round budget and ceiling,
cohort cap, learning rate, batch size, GPU, PyTorch and CUDA versions, and the tables and figures that use it.
`make_manifest.py` rebuilds it from `results/`.

## Analysis

```
python analyse_results.py --results results --out analysis
```

Run on the files in `results/`, this computes the values of Tables 5-10 and Figs. 2-3 of the paper.

Lifecycle accounting of the reuse architecture charges the training and upload of every selected device, and the
model download and scoring pass of every available device in client selection. The counts of available and trained
devices per round are read from the run files.

This writes `analysis/results.json` with every number, table entry and figure input of the accounting results:
campaign descriptors, per-term breakdowns for the three architectures, scenario values, Monte Carlo probabilities
(20,000 draws over seventeen priors, seed 20260730), Sobol indices, held-out quality, and the quality-matched
comparison. Figures are written as SVG and PNG.

```
python analyse_trace.py state_traces.json grid_uk.json
```

This analyses device availability in the FLASH trace: availability statistics, the average pairwise correlation with a
device bootstrap, correlations after removing daily profiles, effective cohort sizes, a positive control on synthetic
data, and availability-weighted grid intensity.

## Files

| File | Role |
|---|---|
| `run_study.py` | One federated or centralised training job with subject-disjoint evaluation. |
| `launch_all.sh` | Runs all jobs on two GPUs. |
| `fl_harness.py` | Client selection, aggregation, FLOP and byte counting. |
| `data_ptbxl.py`, `data_mitbih.py`, `data_icentia11k.py`, `data_femnist.py` | Dataset loaders and model architectures. |
| `download_icentia11k.py` | Fetches the Icentia11k subset from PhysioNet. |
| `accounting.py` | Lifecycle accounting for the three architectures. |
| `uncertainty.py` | Priors, Monte Carlo sampling and Sobol analysis inputs. |
| `analyse_results.py` | Builds all results, tables and figures from the run files. |
| `make_manifest.py` | Writes `manifest.csv`, the run-to-table map. |
| `results/`, `manifest.csv` | The run files behind Tables 5-10 and Figs. 2-3, and their manifest. |
| `analyse_trace.py` | Device-availability analysis. |
| `analyse_www24.py`, `analyse_qiu.py`, `fit_energy_model.py` | Device energy and duration coefficients (Section IV-B). |
| `analyse_comms.py` | Radio energy per transfer (Table 2). |
| `analyse_lca.py`, `analyse_server_lca.py` | Embodied carbon of the phone and the server (Table 3, Sections IV-D and VII). |
| `analyze_grid.py` | Grid carbon intensity statistics (Section VII-D). |
