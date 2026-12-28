#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $# -lt 1 || $# -gt 2 || ( $1 != train && $1 != replay && $1 != extend ) ]]; then
    echo "Usage: D=/data C=/cache bash run.sh {train|extend|replay} [/new/output/directory]" >&2
    exit 2
fi
: "${D:?Set D to the absolute competition data directory}"
: "${C:?Set C to an absolute cache directory}"
mode=$1
models=${MODELS:-both}
if [[ $models != both && $models != midpoint || $mode == extend && $models != both ]]; then
    echo "Use MODELS=both or MODELS=midpoint. The extend stage requires both." >&2
    exit 2
fi
out=${2:-$C/result}
if [[ $D != /* || $C != /* || $out != /* || -e $out || -L $out ]]; then
    echo "Use absolute paths and a new output directory." >&2
    exit 2
fi
if [[ $mode == train && -d $C && -n $(find "$C" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
    echo "Training requires a new or empty cache directory." >&2
    exit 2
fi
if [[ $mode != train && ! -f $C/dec24/repeat/goal/center.npz ]]; then
    echo "This stage needs a completed Midpoint training cache." >&2
    exit 2
fi
cd "$(dirname "$0")/src"
export D C F="$C/features" TMPDIR="$C" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -Bu data.py verify "$out"

fit_models() {
    python -Bu tabular.py trees
    python -Bu graph_net.py
    python -Bu multitask.py
    python -Bu pinsage.py hierarchy
    python -Bu tabular.py conditional
    python -Bu pinsage.py walks
    python -Bu pinsage.py ranking
}

fit_corrections() {
    python -Bu neighbors.py links
    OPENBLAS_NUM_THREADS=2 python -Bu neighbors.py similarity
    python -Bu tabular.py tasks
    OPENBLAS_NUM_THREADS=2 python -Bu neighbors.py latent
    python -Bu diffusion.py residuals
    python -Bu ensemble.py
    python -Bu adjustments.py attributes
    python -Bu adjustments.py contacts
    python -Bu diffusion.py communities
}

repeat="$C/dec24/repeat"
if [[ $mode == train ]]; then
    mkdir -p "$C"
    python -Bu features.py nodes
    python -Bu data.py folds
    python -Bu features.py messages
    python -Bu features.py walks
    python -Bu data.py repeat
    fit_models
    (export C="$repeat"; fit_models)

    mkdir -p "$C/papers" "$repeat/papers"
    python -Bu pretrain.py graph
    python -Bu pretrain.py encoder
    fit_corrections
    (export C="$repeat"; fit_corrections)
fi
if [[ $models == both && $mode != replay ]]; then
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    python -Bu -m restrained.spectral
    C="$repeat" python -Bu -m restrained.spectral
    python -Bu -m restrained.contact_fits
fi
python -Bu predict.py "$out" "$models"
