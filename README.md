# Emulating and Differentiating Climate Models: ClimateBench, SPEEDY and JAX

**DSC 180A Capstone, Group D06** · Cheryl Xiang · Jennifer Chang · Vishal Rana Paidi · Coleman Clougherty

This project asks how far fast, differentiable models can stand in for a full Earth system model. We work in three layers:

1. **Statistical emulators** trained on [ClimateBench](https://github.com/duncanwp/ClimateBench) (NorESM2-LM output): pattern scaling, Gaussian process, random forest, CNN-LSTM, and our own JAX neural-network emulator.
2. **A physics model:** the SPEEDY atmosphere in JAX ([JAX-GCM](https://github.com/climate-analytics-lab/jax-gcm), package `jcm`), evaluated against ERA5 and NorESM2-LM, then coupled to a Q-flux slab ocean ([JAX-ESM](https://github.com/climate-analytics-lab/jax-esm), package `jem`) to measure CO₂ forcing and climate sensitivity.
3. **Gradients:** because both the GCM and the emulator are written in JAX, we differentiate them to find which inputs and emissions drive regional warming and precipitation, and to compare a physics gradient with a statistical one.

---

## Table of contents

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
| **02** SPEEDY evaluation | How realistic is SPEEDY's climate, and what CO₂ forcing does it give? | ERA5, NorESM2-LM, SPEEDY runs | Climatology comparison, ERF at 2× and 4×CO₂ |
| **03** Slab-ocean sensitivity | How much does SPEEDY warm when CO₂ jumps (ECS), and where? | SPEEDY + JEM slab ocean | Q-flux, drift check, abrupt-CO₂ runs, Gregory regression, ECS |
| **04** Differentiable GCM | Are SPEEDY's gradients usable? | SPEEDY | ∂OLR/∂SST maps, gradient vs finite-difference checks |
| **05** JAX emulator | Can a small JAX network match the baselines, and are its gradients physical? | ClimateBench data | `emulator.pkl`, NRMSE, TCRE, stress tests, optimised CO₂ pathway |
| **06** Regional attribution | Which emissions drive temperature and rainfall over South and East Asia? | JAX emulator (+ a precipitation emulator trained here) | Sensitivity maps, `emulator_pr.pkl` |

---

## Repository layout

```
dsc180-D03/
├── README.md               ← you are here
├── AI.md                   example prompts and how we checked AI output
├── environment.yml         conda environment (Python 3.11, pinned packages)
├── config/
│   ├── requirements.txt    pinned Python packages (incl. JAX-GCM and JAX-ESM commits)
│   ├── pip-freeze_week4.txt  pip freeze of the environment we used in week 4
│   ├── speedy_control.json settings of the SPEEDY control run (stage 02)
│   └── nrp/                Kubernetes files for running a notebook on the NRP cluster
├── data/                   small inputs and run summaries kept in git (≈90 MB); see data/README.md
│   ├── climatebench/       ClimateBench files (download script fills this; only inputs_ssp245.nc is committed)
│   ├── speedy/             60-day SPEEDY spin-up state
│   ├── speedy_evaluation/  ERA5, NorESM2-LM and SPEEDY climatologies on the T31 grid
│   └── slab_ocean/         Q-flux files, control checkpoint, summaries of the control and CO₂ runs
├── docs/
│   ├── slab_ocean_runs.md  notes on the slab-ocean runs (read before stage 03)
│   └── emulator_notes.md   when to trust the SPEEDY gradient vs the emulator gradient
├── notebooks/              analysis, one folder per stage (01 … 06)
├── results/                saved predictions, scores, figures and trained emulators, by stage
├── scripts/                command-line scripts (downloads, long model runs, post-processing)
└── src/
    ├── paths.py            shared file locations
    └── metrics.py          ClimateBench NRMSE and area-weighted global mean
```

Not in git (see `.gitignore`): raw model output under `runs/`, downloaded ClimateBench files and credentials.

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
| ClimateBench training and test sets (NorESM2-LM: historical, hist-GHG, hist-aer, ssp126/245/370/585) | `python scripts/download_climatebench.py`. Downloads `train_val.tar.gz` and `test.tar.gz` from [Zenodo record 7064308](https://zenodo.org/records/7064308), checks their MD5 sums, unpacks them into `data/climatebench/` and lists any files the notebooks need that are missing. Already have a copy? Set `DATA_ROOT=/path/to/it` instead. | 01, 03 (`ecs_gregory_patterns`), 05, 06 |
| ERA5, NorESM2-LM and SPEEDY climatologies on the T31 grid | **Committed** in `data/speedy_evaluation/`. To rebuild: ERA5 monthly files with `python scripts/era5_fetch.py` (NCAR GDEX, into `runs/era5/`); NorESM2-LM is read from the Pangeo CMIP6 catalog; the SPEEDY climatology comes from the control run. The evaluation notebook rebuilds any file that is missing. | 02 |
| SPEEDY 60-day spin-up | **Committed** in `data/speedy/spinup_60days.nc`. Produced by the spin-up cell of `olr_sst_sensitivity.ipynb`. | 04 |
| Slab-ocean Q-flux, control checkpoint, control and abrupt-CO₂ summaries | **Committed** in `data/slab_ocean/`. To rebuild: `scripts/run_slab_spinup.sh`, `make_qflux.py`, `run_abrupt_co2.py`, `make_abrupt_summary.py` (order in `docs/slab_ocean_runs.md`). | 03 |
| SPEEDY boundary conditions (terrain, SST and land climatologies) | Installed with `jcm` (JAX-GCM); `src.paths.jcm_bc_dir()` finds them. | 02–04 |
| Trained emulators | **Committed** in `results/05_jax_emulator/emulator.pkl` and `results/06_regional_attribution/emulator_pr.pkl`. Retrained by `train_emulator.ipynb` and `asia_tas_pr_gradients.ipynb`. | 05, 06 |
| Raw SPEEDY / JEM output (several GB, not in git) | Written to `runs/` (or `$RUNS_ROOT`): `jcm_runs/control/` (`run_speedy_control.py`), `era5/` (`era5_fetch.py`), `earth-relax/` and `earth-qflux-v2/` (`run_slab_spinup.sh`), `abrupt-2xco2/` and `abrupt-4xco2/` (`run_abrupt_co2.py`), `qflux_*/` (JEM runs in `aquaplanet_and_qflux.ipynb`). Only needed to regenerate the committed files above. | 02, 03 |

---

## 3. Where files are read and written

Shared locations are defined in [`src/paths.py`](src/paths.py). The defaults are folders inside
the repo, so they don't depend on where you start Jupyter or run a script:

| Name | Default (inside the repo) | Override with |
|---|---|---|
| `DATA_ROOT` | `data/climatebench/` | `export DATA_ROOT=/path/to/climatebench` |
| `RUNS_ROOT` | `runs/` | `export RUNS_ROOT=/path/to/runs` |
| `RESULTS` | `results/` | – |
| `CONFIG` | `config/` | – |
| `jcm_bc_dir()` | SPEEDY boundary conditions inside the installed `jcm` package | – |

For example, if ClimateBench is already on a shared drive, skip the download and run:

```bash
export DATA_ROOT=/shared/climatebench
jupyter lab
```

Set the variable in the same terminal **before** starting Jupyter (or the script); a running
notebook won't see a change.

- **Notebooks:** the first cell walks up from the current folder to the repo root, then imports these names.
- **Scripts:** in `scripts/`, they find the repo from their own location.

Either way, everything works whatever folder you start from. Clone the repo with `git`
rather than downloading a ZIP, since the notebooks look for the `.git` folder to find the repo root.

---

## 4. Run each stage

Open a notebook in Jupyter with the `climate` kernel and choose **Run All**, or run one without the browser from the repo root:

```bash
jupyter nbconvert --to notebook --execute notebooks/05_jax_emulator/train_emulator.ipynb --output train_emulator_executed.ipynb
```

In the tables, **Lead** is the team member who wrote the notebook or script, based on the git history.

### Stage 01: ClimateBench baselines

Needs: ClimateBench data.

| Notebook | What it does | Lead |
|---|---|---|
| `pattern_scaling.ipynb` | Pattern scaling, plus a JAX re-implementation | Vishal Rana |
| `gaussian_process.ipynb`, `gaussian_process_alt.ipynb` | Gaussian-process emulator, predictive variance maps | Jennifer |
| `random_forest.ipynb` | Random forest with randomized hyperparameter search | Cheryl |
| `cnn_lstm.ipynb` | CNN-LSTM, trained with 5 random seeds | Cheryl |
| `rf_cnnlstm_scores.ipynb` | NRMSE for the random forest and CNN-LSTM | Cheryl |
| `scoring_all_models.ipynb` | Leaderboard and difference maps for all models | Coleman |

`scoring_all_models.ipynb` reads the other models' saved predictions from `results/01_climatebench_baselines/` and the SSP2-4.5 truth from ClimateBench, so it does not require rerunning the other notebooks.
The metric is in [`src/metrics.py`](src/metrics.py): spatial, global and total NRMSE over 2080–2100 against the SSP2-4.5 ensemble mean, cos-latitude weighted.

### Stage 02: SPEEDY evaluation and CO₂ forcing

| Notebook / script | What it does | Lead |
|---|---|---|
| `erf_co2.ipynb` | First SPEEDY runs, a forward-mode (JVP) gradient, and compile and throughput timing on CPU and GPU | Vishal Rana |
| `erf_co2_task6.ipynb` | Effective radiative forcing at several CO₂ levels (1-year spin-up, then 5-year runs), compared with Myhre et al. (1998) and NorESM2; fast surface response to 4×CO₂ | Vishal Rana |
| `evaluation_vs_era5_noresm2.ipynb` | SPEEDY control climate vs ERA5 and NorESM2-LM: maps, zonal means, TOA budget | Cheryl |
| `scripts/run_speedy_control.py` | 30-year SPEEDY control (1 year spin-up + 30) with fixed SST | Coleman |
| `scripts/month_average.py` | Monthly means of a run | Coleman |
| `scripts/control_sigma.py` | Year-to-year noise of TOA net flux, and how many years an ERF estimate needs | Coleman |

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

| Notebook / script | What it does | Lead |
|---|---|---|
| `aquaplanet_and_qflux.ipynb` | First coupled runs (aquaplanet and Earth-like), a first Q-flux and validation run, Gregory regression and ECS from `abrupt_annual.csv` | Jennifer |
| `ecs_gregory_patterns.ipynb` | ECS two ways, compared with NorESM2-LM and IPCC AR6; warming patterns vs NorESM2 | Vishal Rana |
| `scripts/make_qflux.py` | Q-flux from the relaxed-slab spin-up | Coleman |
| `scripts/check_drift.py` | Control drift: yearly table, time series and map | Coleman |
| `scripts/run_abrupt_co2.py` | Abrupt N×CO₂ run branched from the control | Coleman |
| `scripts/make_abrupt_summary.py` | Summaries of the abrupt runs | Coleman |
| `scripts/analyze_abrupt_co2.py` | Gregory regression and ECS | Coleman |

Committed outputs: `data/slab_ocean/` and `results/03_slab_ocean_sensitivity/`.

### Stage 04: Differentiable GCM

These notebooks run SPEEDY themselves using the boundary files installed with `jcm`. A GPU is recommended.

| Notebook | What it does | Lead |
|---|---|---|
| `olr_sst_sensitivity.ipynb` | 60-day spin-up, then the gradient of global-mean OLR with respect to SST, checked against finite differences | Jennifer |
| `parameter_sensitivity.ipynb.ipynb` | Forward- and reverse-mode sensitivity of land evaporation to soil moisture and atmospheric warming | Vishal Rana |
| `smoothing_switches.ipynb` | Smoothing the model's on/off switches to make gradients usable | Coleman |

### Stage 05: JAX neural-network emulator

Needs: ClimateBench data. A trained emulator is committed at `results/05_jax_emulator/emulator.pkl`. `tcre_from_gradients.ipynb` and `stress_tests.ipynb` load that file, so they can run without retraining.

| Notebook | What it does | Lead |
|---|---|---|
| `train_emulator.ipynb` | Trains a 5-seed ensemble on 6 scenarios; scores it on SSP2-4.5; saves `emulator.pkl` | Cheryl |
| `tcre_from_gradients.ipynb` | Warming per 1000 GtCO₂ (TCRE) from the emulator's gradient, compared with IPCC | Jennifer |
| `regional_warming_gradients.ipynb` | Trains its own copy of the emulator, then the gradients of 2100 warming with respect to the inputs, globally and over South and Southeast Asia | Vishal Rana |
| `stress_tests.ipynb` | Runs the emulator on three scenarios outside its training range | Coleman |

When to trust these gradients, and when not: [`docs/emulator_notes.md`](docs/emulator_notes.md).

### Stage 06: Regional attribution

Needs: ClimateBench data.

| Notebook | What it does | Lead |
|---|---|---|
| `asia_tas_pr_gradients.ipynb` | Which emissions (CO₂, CH₄, SO₂, BC), and from where, drive warming and heavy rain (`pr90`) over South and Southeast Asia | Cheryl |
| `optimize_co2_pathway_2K.ipynb.ipynb` | Trains its own copy of the emulator, then finds the smallest change to SSP2-4.5 CO₂ that keeps 2081–2100 warming below 2 K, with checks on whether the result leaves the training range | Vishal Rana |

Committed outputs: `results/06_regional_attribution/`.

---

## 5. Running on the NRP cluster

Long jobs can run on the [National Research Platform](https://nrp.ai/) with the files in
[`config/nrp/`](config/nrp/). Replace `<user>` with your name in each file first.

1. Create a 20 GiB storage volume once: `kubectl apply -f config/nrp/pvc.yaml`
2. Put ClimateBench on it: start the helper pod (`config/nrp/helper.yaml`) and either copy your
   copy in with `kubectl cp` or download it there with `scripts/download_climatebench.py`
   (with `DATA_ROOT=/data/climatebench`).
3. Set `NOTEBOOK` in `config/nrp/job_notebook.yaml` and submit: `kubectl apply -f config/nrp/job_notebook.yaml`.
   The job clones this repo, installs `config/requirements.txt`, runs the notebook and copies
   `results/` and the executed notebook to `/data/results/` on the volume.
4. Copy the results back through the helper pod (`kubectl cp ...:/data/results ./results_nrp`).

For a GPU job, uncomment the `jax[cuda12]` line and add `nvidia.com/gpu: 1` to the resources.
NRP rules: never run `sleep` in a Job, and keep limits within about 20% of requests.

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
| **Vishal Rana Paidi** | [@vishal-rana-p](https://github.com/vishal-rana-p) | Pattern scaling (scikit-learn and JAX); SPEEDY first runs and CO₂ ERF; ECS and warming patterns; parameter sensitivity; regional gradients; CO₂ pathway optimisation; AI documentation |
| **Coleman Clougherty** | [@ColecamC](https://github.com/ColecamC) | Leaderboard and difference maps; SPEEDY control and noise analysis; Q-flux slab-ocean control and abrupt-CO₂ runs; smoothing switches; emulator stress tests |

---

## Development history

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
