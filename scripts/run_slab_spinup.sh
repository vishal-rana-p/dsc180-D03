#!/usr/bin/env bash
# Regenerate the two JEM runs the slab-ocean scripts read:
#   runs/earth-relax/     10-year relaxed-slab spin-up     -> input to scripts/make_qflux.py
#   runs/earth-qflux-v2/  30-year Q-flux slab control      -> input to scripts/check_drift.py,
#                                                             scripts/make_abrupt_summary.py
#
# Usage (from anywhere; GPU strongly recommended):
#   bash scripts/run_slab_spinup.sh relax      # step 1
#   python scripts/make_qflux.py               # step 2 -> data/slab_ocean/qflux_t30.nc
#   bash scripts/run_slab_spinup.sh control    # step 3
#
# RECONSTRUCTED, not copied from the original runs: built from JEM's own configuration
# files at the pinned commit (jax-esm 2ae7a1be: jem/config/configuration/earth-slab.yaml,
# ocean/slab_relax.yaml, ocean/slab_qflux.yaml, coupled_run/long_run.yaml) and the settings
# recorded in docs/slab_ocean_runs.md (earth-slab, tdland = 1 day, CO2 420 ppmv,
# 10-year spin-up, 30-year control, 30-day-window output). When the original runs'
# .hydra/overrides.yaml files are available, check these options against them.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
RUNS="${RUNS_ROOT:-$REPO/runs}"
QFLUX="$REPO/data/slab_ocean/qflux_t30.nc"

case "${1:-}" in
  relax)
    # earth-slab as shipped: SPEEDY T31L8, slab ocean RELAXED to the T30 SST climatology
    # (relaxation_time = 30 days), SPEEDY slab land (tdland = 1 day), slab sea ice.
    # long_run = 3600 days (10 x 360-day years) in 30-day chunks, 30-day-window means.
    python -m jem.main +configuration=earth-slab \
        coupled_run=long_run \
        hydra.run.dir="$RUNS/earth-relax"
    ;;
  control)
    [ -f "$QFLUX" ] || { echo "missing $QFLUX: run step 2 (scripts/make_qflux.py) first"; exit 1; }
    # Same Earth-like setup, but the ocean is switched from relaxation to a prescribed Q-flux
    # (ocean=slab_qflux). The SST climatology earth-slab sets is still used for the initial SST.
    # 10800 days = 30 x 360-day years. The final checkpoint is what the abrupt-CO2 runs branch from.
    python -m jem.main +configuration=earth-slab \
        ocean=slab_qflux \
        ocean.q_flux_file="$QFLUX" \
        coupled_run=long_run \
        coupled_run.total_time="10800 days" \
        hydra.run.dir="$RUNS/earth-qflux-v2"
    echo
    echo "Control done. To use it as the starting point of the abrupt-CO2 runs, copy its checkpoint:"
    echo "  cp -r \"$RUNS/earth-qflux-v2/checkpoint/.\" \"$REPO/data/slab_ocean/control_checkpoint/\""
    ;;
  *)
    echo "usage: bash scripts/run_slab_spinup.sh {relax|control}"
    exit 1
    ;;
esac
