# Running Socrate on EURECOM Helix

The two benchmark jobs load the checkpoints directly from directories in
`/scratches/$USER`. They do not download model weights from Hugging Face. The
benchmark's simulated student, scorer, and taxonomy still use the EURECOM
gateway configured in `configs/models.yaml` and `configs/socrate_config.yaml`.

## 1. One-time setup

Clone the repository under `/scratches/$USER`, including the benchmark submodule:

```bash
ssh login.helix.eurecom.fr
cd /scratches/$USER
git clone --recursive https://github.com/stelo19/socrate.git
cd socrate
mkdir -p /scratches/$USER/socrate-logs
```

If the checkout already exists, initialize the submodule with:

```bash
git submodule update --init --recursive
```

Create `/scratches/$USER/socrate/.env` with the gateway credentials used for the
student and judge. Keep this file private:

```text
EURECOM_API_KEY=...
EURECOM_BASE_URL=https://llm.tools.eurecom.fr/v1
```

Create the environment and install the dependencies once:

```bash
python3 -m venv .venv-helix
. .venv-helix/bin/activate
python -m pip install --upgrade pip
python -m pip install -e "./tutormoments[analysis]" -r requirements.txt
python -m pip install --upgrade torch transformers accelerate safetensors
```

This is the only setup step performed before `sbatch`. Dataset preparation and
all benchmark Python execution happen inside the benchmark allocation. The
batch script uses the directory from which you submit it as `PROJECT_DIR`, so
run `sbatch` from the repository root and keep `.venv-helix` beside
`helix/`, `scripts/`, and `configs/`. To submit from another directory, export
`PROJECT_DIR` explicitly.

## 2. Put the model checkpoints under `/users`

The supplied directories must be complete local Transformers checkpoints.
For example:

```text
/scratches/$USER/models/Qwen3.5-27B
/scratches/$USER/models/gemma-4-31B-it
```

Each directory must contain its model configuration, tokenizer files, and
weights. The job uses `local_files_only=true`, so it fails instead of trying to
download missing files.

## 3. Submit each benchmark

The first argument is the registered model name and the second is its local
checkpoint directory:

```bash
sbatch helix/run_benchmark.sbatch \
  qwen3.5-27b-hf \
  /scratches/$USER/models/Qwen3.5-27B

sbatch helix/run_benchmark.sbatch \
  gemma-4-31b-it-hf \
  /scratches/$USER/models/gemma-4-31B-it
```

Each job requests one raw H200, 16 CPUs, 240 GB host memory, and up to 24 hours.
Run the jobs separately so each checkpoint has exclusive use of a GPU.

By default the batch job:

1. creates `subsets/subset_100/moments.jsonl` if it is absent;
2. runs both `plain` and `scaffolding_rigor` prompts;
3. uses concurrency 1 because model generation is serialized inside the
   Transformers process;
4. writes benchmark results beneath `results/`.

No dataset generation or benchmark Python code runs on the login node.

For a pilot or another pre-generated local release, pass its path as the third
argument:

```bash
sbatch helix/run_benchmark.sbatch \
  qwen3.5-27b-hf \
  /scratches/$USER/models/Qwen3.5-27B \
  subsets/pilot_10 \
  "plain scaffolding_rigor"
```

For another subset size, set `SUBSET_SIZE` for the submission:

```bash
SUBSET_SIZE=20 sbatch helix/run_benchmark.sbatch \
  gemma-4-31b-it-hf \
  /scratches/$USER/models/gemma-4-31B-it \
  subsets/pilot_20 \
  plain
```

The fourth argument is the whitespace-separated prompt mode list. Quote it when
it contains more than one mode.

## 4. Check a job

Capture the job ID printed by `sbatch`, then inspect it without consuming GPU
resources:

```bash
squeue -j JOB_ID
sacct -j JOB_ID --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS,AllocTRES,NodeList
seff JOB_ID
tail -f /scratches/$USER/socrate-logs/socrate-benchmark-JOB_ID.out
tail -f /scratches/$USER/socrate-logs/socrate-benchmark-JOB_ID.err
```

The run is resumable: submitting the same command on the same day skips moments
already completed in the corresponding result directory.

## Configuration overrides

The script uses its Slurm submission directory and falls back to
`/scratches/$USER/socrate`. If the checkout is elsewhere, export a path before
submitting:

```bash
PROJECT_DIR=/scratches/$USER/work/socrate \
sbatch helix/run_benchmark.sbatch ...
```

Slurm jobs inherit environment variables from `sbatch`, so this override reaches
the allocation. `VENV_DIR` can similarly override `.venv-helix`.

Before any real submission, check account access and current exact QoS/GRES
limits with:

```bash
sacctmgr show assoc user="$USER" format=Account,Partition,QOS,MaxJobs,MaxWall
sinfo -N -O NodeList:20,Partition:12,Gres:40,StateLong
sbatch --test-only helix/run_benchmark.sbatch \
  qwen3.5-27b-hf /scratches/$USER/models/Qwen3.5-27B
```
