#!/usr/bin/env bash
#SBATCH --job-name=socrate-benchmark
#SBATCH --partition=h200
#SBATCH --qos=normal
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --gres=gpu:h200:1
#SBATCH --output=/users/%u/socrate-logs/%x-%j.out
#SBATCH --error=/users/%u/socrate-logs/%x-%j.err
#SBATCH --mail-user=pasquale.lisena@eurecom.fr
#SBATCH --mail-type=END,FAIL

set -euo pipefail
source /usr/share/Modules/init/bash
module purge

MODEL_NAME="${1:?usage: sbatch helix/run_benchmark.sbatch MODEL_NAME MODEL_PATH [DATA_PATH] [MODES]}"
MODEL_PATH="${2:?model path argument is required}"
DATA_PATH="${3:-subsets/subset_100}"
MODES="${4:-plain scaffolding_rigor}"
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-/scratches/$USER/socrate}}"
VENV_DIR="${VENV_DIR:-$PROJECT_DIR/.venv-helix}"
SUBSET_SIZE="${SUBSET_SIZE:-100}"
SUBSET_SEED="${SUBSET_SEED:-0}"

case "$MODEL_NAME" in
    qwen3.5-27b-hf)
        export QWEN35_27B_MODEL_PATH="$MODEL_PATH"
        ;;
    gemma-4-31b-it-hf)
        export GEMMA4_31B_IT_MODEL_PATH="$MODEL_PATH"
        ;;
    *)
        echo "Unsupported local model: $MODEL_NAME" >&2
        exit 2
        ;;
esac

if [[ ! -d "$MODEL_PATH" ]]; then
    echo "Local model directory does not exist: $MODEL_PATH" >&2
    exit 2
fi
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    echo "Missing Helix environment: complete the one-time setup in helix/helix_readme.md" >&2
    exit 2
fi

export http_proxy="${http_proxy:-http://proxy.eurecom.fr:8080}"
export https_proxy="${https_proxy:-http://proxy.eurecom.fr:8080}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export TOKENIZERS_PARALLELISM=false
export XDG_CACHE_HOME="/users/$USER/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

mkdir -p "/users/$USER/socrate-logs" "$XDG_CACHE_HOME"
cd "$PROJECT_DIR"

if [[ ! -f "$DATA_PATH/moments.jsonl" ]]; then
    srun "$VENV_DIR/bin/python" scripts/make_subset.py \
        --n "$SUBSET_SIZE" --seed "$SUBSET_SEED" --out "$DATA_PATH"
fi

# shellcheck disable=SC2086
srun "$VENV_DIR/bin/python" scripts/run_benchmark.py run \
    --config configs/socrate_config.yaml \
    --tutors "$MODEL_NAME" \
    --modes $MODES \
    --data_path "$DATA_PATH" \
    --concurrency 1
