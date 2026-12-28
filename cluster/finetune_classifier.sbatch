#!/usr/bin/env bash
# Fine-tune MiniLM for the pass-3 classifier and re-run TF-IDF on the same session-split folds.
# Submit from the repo root on the cluster:  sbatch cluster/finetune_classifier.sbatch
# Partition, GPU type and limits copied from helix/run_benchmark.sbatch: TO CONFIRM for our account (check_cluster.sh).
#SBATCH --job-name=socrate-clf-ft
#SBATCH --partition=h200
#SBATCH --qos=normal
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --output=/users/%u/socrate-logs/%x-%j.out
#SBATCH --error=/users/%u/socrate-logs/%x-%j.err

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-/scratches/$USER/socrate}}"
VENV_DIR="${VENV_DIR:-$PROJECT_DIR/.venv-helix}"
cd "$PROJECT_DIR"
source "$VENV_DIR/bin/activate"
nvidia-smi -L

# same folds for both (5-fold, split by session, fixed seed inside the script)
python scripts/structure_classifier.py train --finetune-epochs 3 --out models/structure_clf_ft --report reports/structure_clf_ft.md
python scripts/structure_classifier.py train --encoder tfidf --out models/structure_clf_tfidf_rerun --report reports/structure_clf_tfidf_rerun.md
echo "done: compare reports/structure_clf_ft.md with reports/structure_clf_tfidf_rerun.md"
