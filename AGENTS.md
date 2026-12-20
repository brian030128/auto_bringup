# AGENTS.md

Rules for coding agents working in this repo on NCHC Nano4.
Background and measurements: `~/GB200.md`. Where the two disagree, this file wins.

## Rules

1. **Account: always `-A gov113008`** (the TAIDE project). Do not switch to another account for
   better priority, even though `~/GB200.md` discusses doing so.
2. **GPUs: use H200**, partition `8gpus` by default. Do not use GB200 unless the user asks for it.
3. **No heavy CPU work on the login node.** Submit it through Slurm.
4. **Always set `--mem`, `-c` and `-t`.** Keep them close to what the job needs.
5. **Don't waste GPUs.** Request only the GPUs the job will keep busy, and release them when it ends.

## Don't waste GPUs

- Start with one GPU. Request more only when the code uses them.
- Do downloads, environment setup and input checks before the GPU job where they are light enough for
  the login node. Do not leave a GPU idle while they run.
- Test on a small input with a short `-t` before a long run or a large job array.
- Make scripts exit on failure, and stop background servers on exit, so a dead job frees its GPU.
- Check `nvidia-smi` early in a run. If the GPU sits idle, fix or cancel your job.
- Make long runs resumable so a timeout or requeue does not repeat finished work.

## Login node

You are on a shared login node if `hostname` looks like `25a-lgn*`.

- Fine here: editing, git, `squeue`/`sbatch`/`sacct`, reading logs, small file inspection.
- Submit as a job: builds, large `pip install`s that compile, test suites, tokenization, parquet
  processing, model loading, anything multi-process or running longer than about a minute.
- In this repo that means `extract_prompts.py`, `package.py`, `rollout.py`, `verify_engine.py` and
  `vllm serve` all run inside a job.
- Do not poll Slurm in a tight loop.

## H200 jobs

H200 nodes are x86_64, the same as the login node: 8 GPUs, 112 CPUs (104 allocatable), 1.9 TB RAM.

```bash
#SBATCH -A gov113008
#SBATCH -p 8gpus
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=110G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x_%j.out
```

Create `logs/` before submitting; it is gitignored and Slurm does not create it.

Pick the partition by total GPU count:

| Partition | GPUs per job | Max walltime | Running / submitted jobs per user |
|---|---|---|---|
| `8gpus` | 1-8 | 2 days | 4 / 9 |
| `16gpus` | 9-16 | 2 days | 4 / 9 |
| `32gpus` | 17-32 | 1.5 days | 4 / 9 |
| `dev` | 16-32 | 1 hour | 1 / 2 |

- **`dev` is not for small tests.** A job below a partition's GPU minimum can be accepted and then
  stay pending (`QOSMinGRES`). Use `8gpus` with a short `-t` instead.
- **`taide` partition:** our account is allowed, but all 5 nodes were down when checked on
  2026-12-20. Check `sinfo -p taide` before using it.
- This account has no CPU-only partition. Run heavy CPU work in an `8gpus` job with one GPU, keep it
  short, and combine it with work that needs the GPU where possible.

Before submitting, check the account, partition and resources:

```bash
sbatch --test-only job.sbatch
```

This does not check the GPU minimums above. `AllowAccounts` is not proof that a job will be accepted.

After submitting:

```bash
squeue -u $USER -o "%.10i %.10P %.20j %.8T %.10M %R"   # state and pending reason
squeue -j <jobid> --start                              # estimated start
sacct -j <jobid> -o jobid,state,exitcode,elapsed,maxrss
wallet GOV113008                                       # SU balance
```

- **Combine small jobs.** `8gpus` runs at most 4 jobs per user, whatever their size, and other sessions
  share that limit. Run several one-GPU tasks as one multi-GPU job (up to 8 GPUs), for example with
  `scripts/rollout_multi.sbatch`. Larger jobs need that many free GPUs on one node.
- Priority is almost entirely fairshare, which is set by the account. Shorter walltime does not raise
  priority, but it helps a job get backfilled.
- Write unattended batch scripts. Do not hold an allocation with `sleep infinity` while waiting.
- Only cancel jobs you submitted.

## Files and environments

- Work under `/work/$USER`, which login and compute nodes share.
- `.venv/`, `models/`, `data/` and `logs/` are gitignored. Keep them out of commits.
- Use a separate build directory per job (include `$SLURM_JOB_ID`); concurrent builds in the same
  directory corrupt each other.

## Running the pipeline

`scripts/rollout.sbatch` and `scripts/smoke.sbatch` are set up for Nano4. Submit them from the repo
root. `CONC` defaults to 256 for the H200 (it was 512 on a 275 GB B300). See `HANDOFF.md` for the
pipeline steps; its "Change before running" section is already done here.

## GB200 (only if the user asks)

- GB200 is **aarch64**. Binaries and Python environments from the login node or H200 nodes do not
  work there, and the reverse is also true.
- Build and install on a GB200 node, obtained with
  `srun -A gov113008 -p gb200-dev -N1 --gres=gpu:1 -c 8 --mem=32G -t 02:00:00 --pty bash`.
  Confirm `uname -m` prints `aarch64` first.
- Keep separate directories per architecture, such as `venv-aarch64` and `build.aarch64`.
- `gb200-dev` allows 2 hours and 2 jobs per user. Omitting `--mem` can claim the whole node's 914 GB.
- See `~/GB200.md` for the toolchain and queue details.
