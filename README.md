# Emulating and Differentiating Climate Models: ClimateBench, SPEEDY and JAX

**DSC 180A Capstone, Group D06** · Cheryl Xiang · Jennifer Chang · Vishal Rana · Coleman Clougherty

This project asks how far fast, differentiable models can stand in for a full Earth system model. We work in three layers:

1. **Statistical emulators** trained on [ClimateBench](https://github.com/duncanwp/ClimateBench) (NorESM2-LM output): pattern scaling, Gaussian process, random forest, CNN-LSTM, and our own JAX neural-network emulator.
2. **A physics model:** the SPEEDY atmosphere in JAX ([JAX-GCM](https://github.com/climate-analytics-lab/jax-gcm), package `jcm`), evaluated against ERA5 and NorESM2-LM, then coupled to a Q-flux slab ocean ([JAX-ESM](https://github.com/climate-analytics-lab/jax-esm), package `jem`) to measure CO₂ forcing and climate sensitivity.
3. **Gradients:** because both the GCM and the emulator are written in JAX, we differentiate them to find which inputs and emissions drive regional warming and precipitation, and to compare a physics gradient with a statistical one.

---

## Table of contents

- [Reproducibility at a glance](#reproducibility-at-a-glance)
- [Quick start](#quick-start)
- [How the pieces fit together](#how-the-pieces-fit-together)
- [Repository layout](#repository-layout)
- [1. Set up the environment](#1-set-up-the-environment)
- [2. Get the data](#2-get-the-data)
- [3. Where files are read and written](#3-where-files-are-read-and-written)
- [4. Run each stage](#4-run-each-stage)
- [5. NRP cluster job files](#5-nrp-cluster-job-files)
- [Key results](#key-results)
- [Team and responsibilities](#team-and-responsibilities)
- [Development history](#development-history)
- [Known limitations](#known-limitations)
- [AI and human contributions](#ai-and-human-contributions)

---

## Reproducibility at a glance

This section is an honest summary of what a fresh clone can and cannot do today. 

- **All results are committed.** Predictions, scores, figures, trained emulators, and the summaries of our long model runs are in `results/` and `data/`. Every notebook is saved with its outputs, so you can read every result without running anything.
- **Most notebooks read and write through [`src/paths.py`](src/paths.py)** and should run from a fresh clone once ClimateBench is downloaded. Each stage table below marks every notebook or script that does not.
- **Raw climate-model output is not in git** (1.7–3.6 GB per run). Some of the runs it came from can be regenerated with scripts in this repo. Others were started directly with JEM commands that are not recorded here (see stage 03).

**Notebooks and scripts with known issues**

| File | Issue |
|---|---|
| `01/gaussian_process.ipynb`, `01/gaussian_process_alt.ipynb` | Open ClimateBench files as `data/inputs_{e}.nc`, relative to the folder Jupyter runs in, instead of using `DATA_ROOT`. They will not find the downloaded data. |
| `01/pattern_scaling.ipynb` | The third code cell still sets `data_path = "F:\\Local Data\\ClimateBench\\"` (left over from a personal machine). The fifth code cell calls `load_inputs` before the sixth cell defines it, so **Run All** stops there. Running the sixth cell first works around this. |
| `02/evaluation_vs_era5_noresm2.ipynb` | Reads raw SPEEDY output from `runs/jcm_runs/control/speedy-t31_monthly_*.nc`. No script in this repo writes files with that name, so the notebook cannot be rerun from a clone. Its committed outputs and the climatologies in `data/speedy_evaluation/` are available. |
| `03/aquaplanet_and_qflux.ipynb` | Launches JEM runs and reads their output from `runs/qflux_test/` and `runs/qflux_gen/`. The command that produced the 5-year relaxation run in `runs/qflux_gen/` is not in the notebook. |
| `scripts/analyze_abrupt_co2.py` | Reads `scripts/data/control_summary.nc`, which does not exist (the file is in `data/slab_ocean/`). |
| `scripts/check_drift.py`, `scripts/make_abrupt_summary.py` | Write their output next to the script (`scripts/` and `scripts/data/`), not to `results/` and `data/slab_ocean/`. |
| `scripts/make_qflux.py`, `scripts/check_drift.py`, `scripts/run_abrupt_co2.py` | Need JEM runs in `runs/earth-relax/` and `runs/earth-qflux-v2/` (the relaxed-slab spin-up and the 30-year Q-flux control). The commands that produced them are not in this repo. |
| Some notebooks | Write figures into the folder Jupyter runs in instead of `results/`: `gaussian_process*.ipynb` (`gp_results/`), `scoring_all_models.ipynb`, `erf_co2_task6.ipynb` (`output/erf/`), `evaluation_vs_era5_noresm2.ipynb` (`figures/`), `olr_sst_sensitivity.ipynb`, `stress_tests.ipynb`. |
| Several notebooks | Saved cell outputs (warnings and tracebacks) still show paths from our own machines, such as `/home/vpaidi/...` and `/home/jtc006/...`. These are records of past runs, not paths the code uses. |

---

## Quick start

```bash
# 1. Clone with git (not "Download ZIP": the notebooks find the repo root by looking for the .git folder)
git clone https://github.com/vishal-rana-p/dsc180-D03.git
cd dsc180-D03

# 2. Environment (Python 3.11)
conda create -n climate python=3.11 -y
conda activate climate
pip install -r config/requirements.txt
pip install "jax[cuda12]==0.10.2"          # only on a machine with an NVIDIA GPU
python -m ipykernel install --user --name climate

# 3. ClimateBench data from Zenodo (checked against the published MD5 sums)
python scripts/download_climatebench.py

# 4. Open the notebooks
jupyter lab
```

Run scripts from the repo root, for example `python scripts/download_climatebench.py`.

---

## How the pieces fit together

The stages are numbered in the order we did them, and later stages use outputs of earlier ones. The same numbers are used in `notebooks/` and `results/`.

```mermaid
flowchart LR
    Z[(ClimateBench<br/>Zenodo)] --> S1
    E[(ERA5)] --> S2
    S1["01 ClimateBench baselines<br/>pattern scaling · GP · RF · CNN-LSTM<br/>NRMSE leaderboard"]
    S2["02 SPEEDY evaluation<br/>control climate vs ERA5 / NorESM2<br/>CO₂ ERF"]
    S3["03 Slab ocean<br/>Q-flux control · abrupt 2×/4×CO₂<br/>Gregory · ECS · warming patterns"]
    S4["04 Differentiable GCM<br/>∂OLR/∂SST · parameter sensitivity<br/>smoothing switches"]
    S5["05 JAX NN emulator<br/>train · TCRE · regional gradients<br/>stress tests"]
    S6["06 Regional attribution<br/>Asia tas/pr gradients<br/>CO₂ pathway that stays below 2 K"]
    S1 -- "baseline scores to compare against" --> S5
    S2 -- "same SPEEDY setup" --> S3
    S2 -- "same SPEEDY setup" --> S4
    S4 -- "physics gradient vs<br/>statistical gradient" --> S5
    S5 -- "trained emulator.pkl" --> S6
```

| Stage | Question | Uses | Produces |
|---|---|---|---|
| **01** ClimateBench baselines | How well do standard emulators predict 2080–2100 climate under SSP2-4.5? | ClimateBench data | `results/01_climatebench_baselines/scores_all_models.csv` |
| **02** SPEEDY evaluation | How realistic is SPEEDY's climate, and what CO₂ forcing does it give? | ERA5, NorESM2-LM, SPEEDY runs | Climatology comparison, ERF at several CO₂ levels |
| **03** Slab-ocean sensitivity | How much does SPEEDY warm when CO₂ jumps (ECS), and where? | SPEEDY + JEM slab ocean | Q-flux, drift check, abrupt-CO₂ runs, Gregory regression, ECS |
| **04** Differentiable GCM | Are SPEEDY's gradients usable? | SPEEDY | ∂OLR/∂SST maps, gradient vs finite-difference checks |
| **05** JAX emulator | Can a small JAX network match the baselines, and are its gradients physical? | ClimateBench data | `emulator.pkl`, NRMSE, TCRE, stress tests |
| **06** Regional attribution | Which emissions drive warming and heavy rain over South and Southeast Asia? | JAX emulator | Sensitivity maps, optimised CO₂ pathway |

---

## Repository layout

```
dsc180-D03/
├── README.md               ← you are here
├── AI.md                   example prompts and how we checked AI output
├── config/
│   ├── requirements.txt    pinned Python packages (incl. JAX-GCM and JAX-ESM commits)
│   ├── pip-freeze_week4.txt  pip freeze of the environment we used in week 4
│   ├── speedy_control.json settings recorded for the 30-year SPEEDY control run
│   └── nrp/                Kubernetes job files we used on the NRP cluster
├── data/                   small inputs and run summaries kept in git (≈90 MB)
│   ├── climatebench/       ClimateBench files (download script fills this; only inputs_ssp245.nc is committed)
│   ├── speedy/             60-day SPEEDY spin-up state
│   ├── speedy_evaluation/  ERA5, NorESM2-LM and SPEEDY climatologies on the T31 grid
│   └── slab_ocean/         Q-flux files, control checkpoint, summaries of the control and CO₂ runs
├── docs/
│   ├── slab_ocean_runs.md  notes on the slab-ocean runs (read before stage 03)
│   └── emulator_notes.md   when to trust the SPEEDY gradient vs the emulator gradient
├── notebooks/              analysis, one folder per stage (01 … 06)
├── results/                saved predictions, scores, figures and trained emulators
├── scripts/                command-line scripts (downloads, long model runs, post-processing)
└── src/
    ├── paths.py            shared file locations
    └── metrics.py          ClimateBench NRMSE and area-weighted global mean
```

Not in git (see `.gitignore`): raw model output under `runs/` and credentials.

---

## 1. Set up the environment

We used **Python 3.11**. Packages are pinned in [`config/requirements.txt`](config/requirements.txt), including the commits of JAX-GCM (`jcm`) and JAX-ESM (`jem`) that the file installs.

```bash
conda create -n climate python=3.11 -y
conda activate climate
pip install -r config/requirements.txt
python -m ipykernel install --user --name climate
```

**GPU.** On a machine with an NVIDIA GPU, run this after the line above:

```bash
pip install "jax[cuda12]==0.10.2"
python -c "import jax; print(jax.devices())"   # should list a CudaDevice
```

We ran the SPEEDY and slab-ocean work (stages 02–04) and emulator training on GPUs. `erf_co2.ipynb` shows how to force JAX onto the CPU (`JAX_PLATFORM_NAME=cpu`) for machines without a GPU.

**Version notes**
- [`config/speedy_control.json`](config/speedy_control.json) records that the 30-year SPEEDY control ran with `jcm` commit `7c55e29`, while `requirements.txt` installs commit `f378069`. Results from a rerun may differ slightly.
- [`config/pip-freeze_week4.txt`](config/pip-freeze_week4.txt) is the full package list from our week-4 environment, if you need to match versions more closely.
- `erf_co2.ipynb` builds SPEEDY with JCM's `speedy-t31` configuration, which downloads terrain and forcing from Hugging Face on first use, so it needs internet access.

---

## 2. Get the data

| Data | How to get it | Used in |
|---|---|---|
| ClimateBench training and test sets (NorESM2-LM: historical, ssp126/245/370/585, hist-GHG, hist-aer) | `python scripts/download_climatebench.py`. Downloads `train_val.tar.gz` and `test.tar.gz` from [Zenodo record 7064308](https://zenodo.org/records/7064308), checks their MD5 sums, unpacks them into `data/climatebench/` and lists any files the notebooks need that are missing. | 01, 03 (`ecs_gregory_patterns`), 05, 06 |
| ERA5, NorESM2-LM and SPEEDY climatologies on the T31 grid | **Committed** in `data/speedy_evaluation/`. ERA5 monthly files can be fetched with `python scripts/era5_fetch.py` (from NCAR GDEX). | 02 |
| SPEEDY 60-day spin-up | **Committed** in `data/speedy/spinup_60days.nc` | 04 |
| Slab-ocean Q-flux, control checkpoint, control and abrupt-CO₂ summaries | **Committed** in `data/slab_ocean/` | 03 |
| SPEEDY boundary conditions (terrain, SST climatology) | Installed with `jcm`; `src.paths.jcm_bc_dir()` finds them | 02–04 |
| Raw SPEEDY / JEM output | Not in git. See stage 02 and 03 for what can be regenerated. | 02, 03 |

---

## 3. Where files are read and written

Shared locations are defined in [`src/paths.py`](src/paths.py):

| Name | Default | Override with |
|---|---|---|
| `DATA_ROOT` | `data/climatebench/` | `export DATA_ROOT=/path/to/climatebench` |
| `RUNS_ROOT` | `runs/` | `export RUNS_ROOT=/path/to/runs` |
| `RESULTS` | `results/` | – |
| `CONFIG` | `config/` | – |

For example, if ClimateBench is already on a shared drive, skip the download and run:

```bash
export DATA_ROOT=/shared/climatebench
jupyter lab
```

The first cell of each notebook walks up from the current folder until it finds the `.git` folder, then imports these names, so it works whatever folder Jupyter was started in. The exceptions listed in [Reproducibility at a glance](#reproducibility-at-a-glance) still use relative paths in later cells.

---

## 4. Run each stage

Open a notebook in Jupyter with the `climate` kernel and choose **Run All**, or run one without the browser from the repo root:

```bash
jupyter nbconvert --to notebook --execute notebooks/05_jax_emulator/train_emulator.ipynb --output train_emulator_executed.ipynb
```

In the tables, **Lead** is the team member who wrote the notebook or script, based on the git history.

### Stage 01: ClimateBench baselines

Needs: ClimateBench data.

| Notebook | What it does | Lead | Status |
|---|---|---|---|
| `pattern_scaling.ipynb` | Pattern scaling, plus a JAX re-implementation | Vishal | ⚠️ Run All stops early; personal path in an early cell (see above) |
| `gaussian_process.ipynb`, `gaussian_process_alt.ipynb` | Gaussian-process emulator, predictive variance maps | Jennifer | ⚠️ Relative `data/` paths (see above) |
| `random_forest.ipynb` | Random forest with randomized hyperparameter search | Cheryl | Uses `src/paths.py` |
| `cnn_lstm.ipynb` | CNN-LSTM, trained with 5 random seeds | Cheryl | Uses `src/paths.py` |
| `rf_cnnlstm_scores.ipynb` | NRMSE for the random forest and CNN-LSTM | Cheryl | Uses `src/paths.py` |
| `scoring_all_models.ipynb` | Leaderboard and difference maps for all models | Coleman | Reads model predictions from `results/`; writes its CSV and figure to the current folder |

`scoring_all_models.ipynb` reads the other models' saved predictions from `results/01_climatebench_baselines/` and the SSP2-4.5 truth from ClimateBench, so it does not require rerunning the other notebooks.
The metric is in [`src/metrics.py`](src/metrics.py): spatial, global and total NRMSE over 2080–2100 against the SSP2-4.5 ensemble mean, cos-latitude weighted.

### Stage 02: SPEEDY evaluation and CO₂ forcing

| Notebook / script | What it does | Lead | Status |
|---|---|---|---|
| `erf_co2.ipynb` | First SPEEDY runs, a forward-mode (JVP) gradient, and compile and throughput timing on CPU and GPU | Vishal | Runs SPEEDY itself; needs internet on first use |
| `erf_co2_task6.ipynb` | Effective radiative forcing at several CO₂ levels (1-year spin-up, then 5-year runs), compared with Myhre et al. (1998) and NorESM2; fast surface response to 4×CO₂ | Vishal | Runs SPEEDY itself; caches runs in `output/erf/` in the current folder |
| `evaluation_vs_era5_noresm2.ipynb` | SPEEDY control climate vs ERA5 and NorESM2-LM: maps, zonal means, TOA budget | Cheryl | ⚠️ Needs raw control output not produced by any script here (see above) |
| `scripts/run_speedy_control.py` | 30-year SPEEDY control (1 year spin-up + 30) with fixed SST | Coleman | Writes `runs/control/` relative to the current folder; run from the repo root |
| `scripts/month_average.py` | Monthly means of a run | Coleman | `python scripts/month_average.py runs/control` |
| `scripts/control_sigma.py` | Year-to-year noise of TOA net flux, and how many years an ERF estimate needs | Coleman | Reads `control.log` (see below) |

`control_sigma.py` reads per-year timings from a `control.log` file in the current folder. `run_speedy_control.py` prints those lines but does not save them, so capture its output:

```bash
python scripts/run_speedy_control.py | tee control.log
python scripts/month_average.py runs/control
python scripts/control_sigma.py
```

Committed outputs: `results/02_speedy_evaluation/`.

### Stage 03: Slab ocean, abrupt CO₂ and climate sensitivity

Read [`docs/slab_ocean_runs.md`](docs/slab_ocean_runs.md) for the setup, results and the pitfalls we hit (for example, branching from a checkpoint silently resets CO₂).

**Re-analysis from committed data.** `ecs_gregory_patterns.ipynb` reads only `data/slab_ocean/` and ClimateBench, so it should run from a clone.

**Regenerating the runs.** This needs a GPU and the earlier JEM runs in `runs/` (see the table). The order we used was:

1. Relaxed-slab spin-up in `runs/earth-relax/` (JEM; command not in this repo).
2. `python scripts/make_qflux.py`: Q-flux → `data/slab_ocean/qflux_t30.nc`.
3. 30-year Q-flux control in `runs/earth-qflux-v2/` (JEM; command not in this repo).
4. `python scripts/check_drift.py`: drift of the control against the SST climatology.
5. `python scripts/run_abrupt_co2.py 2 --years 40` and `... 4 --years 60`: abrupt CO₂ runs branched from the control. The script reads the control checkpoint from `runs/earth-qflux-v2/checkpoint` and the Q-flux from `runs/qflux_t30.nc`, not from the copies in `data/slab_ocean/`.
6. `python scripts/make_abrupt_summary.py`: condenses the raw output into `abrupt_summary.nc` and `abrupt_annual.csv`.
7. `python scripts/analyze_abrupt_co2.py`: time series, Gregory regression, ECS.

| Notebook / script | What it does | Lead | Status |
|---|---|---|---|
| `aquaplanet_and_qflux.ipynb` | First coupled runs (aquaplanet and Earth-like), a first Q-flux and validation run, Gregory regression and ECS from `abrupt_annual.csv` | Jennifer | ⚠️ Launches JEM and needs earlier run output in `runs/` (see above). Later sections only read `data/slab_ocean/`. |
| `ecs_gregory_patterns.ipynb` | ECS two ways, compared with NorESM2-LM and IPCC AR6; warming patterns vs NorESM2 | Vishal | Uses `src/paths.py` and committed data |
| `scripts/make_qflux.py` | Q-flux from the relaxed-slab spin-up | Coleman | Needs `runs/earth-relax/` |
| `scripts/check_drift.py` | Control drift: yearly table, time series and map | Coleman | Needs `runs/earth-qflux-v2/`; writes into `scripts/` |
| `scripts/run_abrupt_co2.py` | Abrupt N×CO₂ run branched from the control | Coleman | Needs `runs/earth-qflux-v2/checkpoint` and `runs/qflux_t30.nc` |
| `scripts/make_abrupt_summary.py` | Summaries of the abrupt runs | Coleman | Writes into `scripts/data/` |
| `scripts/analyze_abrupt_co2.py` | Gregory regression and ECS | Coleman | ⚠️ Looks for `scripts/data/control_summary.nc` |

Committed outputs: `data/slab_ocean/` and `results/03_slab_ocean_sensitivity/`.

### Stage 04: Differentiable GCM

These notebooks run SPEEDY themselves using the boundary files installed with `jcm`. A GPU is recommended.

| Notebook | What it does | Lead | Status |
|---|---|---|---|
| `olr_sst_sensitivity.ipynb` | 60-day spin-up, then the gradient of global-mean OLR with respect to SST, checked against finite differences | Jennifer | Runs SPEEDY; saves `spinup_60days.nc` to the current folder |
| `parameter_sensitivity.ipynb.ipynb` | Forward- and reverse-mode sensitivity of land evaporation to soil moisture and atmospheric warming | Vishal | Runs SPEEDY |
| `smoothing_switches.ipynb` | Smoothing the model's on/off switches to make gradients usable | Coleman | Uses the committed `data/speedy/spinup_60days.nc` if present |

### Stage 05: JAX neural-network emulator

Needs: ClimateBench data. A trained emulator is committed at `results/05_jax_emulator/emulator.pkl`. `tcre_from_gradients.ipynb` and `stress_tests.ipynb` load that file, so they can run without retraining.

| Notebook | What it does | Lead | Status |
|---|---|---|---|
| `train_emulator.ipynb` | Trains a 5-seed ensemble on 6 scenarios; scores it on SSP2-4.5; saves `emulator.pkl` | Cheryl | Uses `src/paths.py` (output folder can be set with `OUT_DIR`) |
| `tcre_from_gradients.ipynb` | Warming per 1000 GtCO₂ (TCRE) from the emulator's gradient, compared with IPCC | Jennifer | Uses `src/paths.py` |
| `regional_warming_gradients.ipynb` | Trains its own copy of the emulator, then the gradients of 2100 warming with respect to the inputs, globally and over South and Southeast Asia | Vishal | Uses `src/paths.py`; writes to `results/05_jax_emulator/regional_warming/` |
| `stress_tests.ipynb` | Runs the emulator on three scenarios outside its training range | Coleman | Uses `src/paths.py`; saves figures to the current folder |

When to trust these gradients, and when not: [`docs/emulator_notes.md`](docs/emulator_notes.md).

### Stage 06: Regional attribution

Needs: ClimateBench data.

| Notebook | What it does | Lead | Status |
|---|---|---|---|
| `asia_tas_pr_gradients.ipynb` | Which emissions (CO₂, CH₄, SO₂, BC), and from where, drive warming and heavy rain (`pr90`) over South and Southeast Asia | Cheryl | Uses `src/paths.py` (`OUT_DIR`, `TAS_EMULATOR` can be overridden) |
| `optimize_co2_pathway_2K.ipynb.ipynb` | Trains its own copy of the emulator, then finds the smallest change to SSP2-4.5 CO₂ that keeps 2081–2100 warming below 2 K, with checks on whether the result leaves the training range | Vishal | Uses `src/paths.py`; writes to `results/06_regional_attribution/task4/` |

Committed outputs: `results/06_regional_attribution/`.

---

## 5. NRP cluster job files

Some long jobs ran on the [National Research Platform](https://nrp.ai/). The Kubernetes files we used are in [`config/nrp/`](config/nrp/): a 20 GiB storage volume (`pvc.yaml`), a helper pod for copying files onto it (`helper.yaml`), a GPU job that trained the emulator (`job_train_emulator.yaml`) and a CPU job for the Asia gradients (`job_asia_gradients.yaml`).

They are a record of how we ran these jobs and **will not work unchanged**. They predate the restructure: `job_train_emulator.yaml` runs the old notebook name `week7_jax_emulator.ipynb`, and both jobs run notebooks from `/data/work`, outside a git clone, where the notebooks' first cell cannot find the repo root. They also install packages directly instead of from `requirements.txt`. The resource and volume names contain `cheryl` and would need to be changed for another user.

---

## Key results

| | Result | Source |
|---|---|---|
| Baselines, surface temperature (total NRMSE, lower is better) | Gaussian process 0.28; pattern scaling 0.32; CNN-LSTM 0.45; random forest 0.90 | `results/01_climatebench_baselines/scores_all_models.csv` |
| JAX emulator, surface temperature | Total NRMSE 0.29 (5-seed ensemble) | `results/05_jax_emulator/emulator_scores_ssp245.csv` |
| SPEEDY global-mean climate | Surface temperature 287.95 K (ERA5 287.55 K); TOA net +4.98 W/m² (ERA5 +0.68 W/m²) | `results/02_speedy_evaluation/evaluation/global_means.csv` |
| Equilibrium warming, slab ocean | 2.46 K at 2×CO₂, 3.73 K at 4×CO₂ (underestimates; see limitations) | `docs/slab_ocean_runs.md` |
| TCRE from the emulator gradient | 0.50 K per 1000 GtCO₂, inside the IPCC likely range (0.27–0.63) | `docs/emulator_notes.md` |
| Gradient checks | Emulator gradient matches finite differences to 0.4%. SPEEDY's (with smoothed switches) is off by about 13% at 6 hours and by more than 3× at 4 days. | `docs/emulator_notes.md` |

---

## Team and responsibilities

| Member | GitHub | Main responsibilities |
|---|---|---|
| **Cheryl Xiang** | [@cheryl-xiang](https://github.com/cheryl-xiang) | Random forest and CNN-LSTM baselines; SPEEDY vs ERA5/NorESM2 evaluation and ERA5 download; JAX emulator training; Asia attribution; NRP jobs; repository restructure and data download script |
| **Jennifer Chang** | [@jennifertchang](https://github.com/jennifertchang) | Gaussian-process baseline; first coupled slab-ocean runs, Q-flux, Gregory regression and ECS; OLR–SST gradient; TCRE from emulator gradients |
| **Vishal Rana** | [@vishal-rana-p](https://github.com/vishal-rana-p) | Pattern scaling (scikit-learn and JAX); SPEEDY first runs and CO₂ ERF; ECS and warming patterns; parameter sensitivity; regional gradients; CO₂ pathway optimisation; AI documentation |
| **Coleman [SURNAME]** | [@ColecamC](https://github.com/ColecamC) | Leaderboard and difference maps; SPEEDY control and noise analysis; Q-flux slab-ocean control and abrupt-CO₂ runs; smoothing switches; emulator stress tests |

---

## Development history

- **49 commits from all four members** between 14 October and 2 December 2026, with commits in most weeks as tasks were finished. See the [commit history](https://github.com/vishal-rana-p/dsc180-D03/commits/main) and [contributor graph](https://github.com/vishal-rana-p/dsc180-D03/graphs/contributors).
- Six changes were merged through **pull requests** ([#1–#6](https://github.com/vishal-rana-p/dsc180-D03/pulls?q=is%3Apr)) from feature branches such as `cheryl-week3`, `cheryl-week4` and `restructure`. Other work was committed directly to `main`.
- **December 2026 restructure (PR #6):** the original `weekN/<name>/` folders were reorganised into the stage-based layout above. Hard-coded paths in most notebooks and scripts were replaced with `src/paths.py`, and the data needed for re-analysis was committed. The remaining exceptions are listed in [Reproducibility at a glance](#reproducibility-at-a-glance). To see a file's history from before the move, run `git log --follow <file>`.

| Stage | Course week(s) |
|---|---|
| 01 ClimateBench baselines | 3 |
| 02 SPEEDY evaluation | 4 |
| 03 Slab ocean | 5 |
| 04 Differentiable GCM | 6 |
| 05 JAX emulator | 7–8 |
| 06 Regional attribution | 8 |

---

## Known limitations

- **Slab-ocean land temperature is held near the present-day climate.** JEM's `earth-slab` setup relaxes land temperature to its climatology with a 1-day timescale, so land acts as a heat sink. The TOA imbalance never decays, the Gregory regression is degenerate, ECS is underestimated and land warms less than the ocean. Details and the proper fix are in [`docs/slab_ocean_runs.md`](docs/slab_ocean_runs.md).
- **SPEEDY's control climate has a TOA imbalance of about +5 to +6 W/m²**, so CO₂ responses are measured against the control, not against zero.
- **The emulator has no memory.** Each year depends only on that year's inputs, so it cannot represent methane's roughly 12-year lifetime. Its SO₂ maps also mix together regions whose emissions changed together in the training scenarios.
- **SPEEDY gradients are only meaningful for short runs** (up to a day or two of simulated time), after which chaotic growth of perturbations dominates.

---

## AI and human contributions

We used an AI assistant (Claude, by Anthropic) as a tool throughout this project to explain the subject and the referenced papers, unfamiliar code and concepts, draft code, suggest terminal commands, debug errors, and draft written sections. All direction, execution, verification and final decisions were ours. Example prompts and how we tested the AI's output are in [`AI.md`](AI.md).

**How the AI was used**
- **Explaining:** walking through the ClimateBench baseline notebooks, the JEM slab-ocean code, and concepts such as Q-fluxes, ERF, Gregory regression and ECS.
- **Drafting code:** shared data utilities, pattern scaling and its JAX re-implementation, the NRMSE metric, the Q-flux construction script, and the Gregory, ECS and warming-pattern analyses.
- **Debugging:** environment and package conflicts, file paths, grid-orientation errors and plotting issues.
- **Writing:** first drafts of the report introduction and of this README, which we then revised.

**How we kept it accountable**
Every script was run by us, and every result was checked against an external reference or a physical expectation, such as the published ClimateBench leaderboard, the model's own log messages and basic energy-balance reasoning. Several AI suggestions were wrong and caught this way, including an incorrect NRMSE normalisation, a dependency downgrade that broke our Python environment, a Q-flux file with latitudes in reverse order, a Q-flux that ignored sea-ice temperatures, and a premature conclusion that the Gregory regression "does not work" for our setup, which we challenged and investigated further.

**Human contributions**
We chose the research questions, ran all simulations and notebooks, decided which results to trust, and wrote the final interpretations. 

---

## References

- Watson-Parris, D. et al. (2022). ClimateBench v1.0: A benchmark for data-driven climate projections. *Journal of Advances in Modeling Earth Systems*. Data: [Zenodo 7064308](https://zenodo.org/records/7064308)
- Molteni, F. (2003). Atmospheric simulations using a GCM with simplified physical parametrizations (SPEEDY). *Climate Dynamics*.
- Gregory, J. M. et al. (2004). A new method for diagnosing radiative forcing and climate sensitivity. *Geophysical Research Letters*.
- Myhre, G. et al. (1998). New estimates of radiative forcing due to well-mixed greenhouse gases. *Geophysical Research Letters*.
- Hersbach, H. et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*.
