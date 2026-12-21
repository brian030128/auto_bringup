# Handoff: Muse Glimmer 1.5 teacher rollouts

State as of 2026-12-20. Work is moving to another machine.

## Goal

Generate Muse-Glimmer-1.5-30B answers for the QAD prompt set (124,098 train and 1,302 heldout
conversations; 145,170 user turns), then package them as a parquet dataset.

## Status

| Step | State |
| --- | --- |
| Extract prompts | Done. Published as `shadowpa0327/QAD-Rollout-Prompts` |
| Download model | Done on the old machine; download again on the new one |
| Smoke test (`scripts/smoke.sbatch`) | **Not passed yet.** Slurm job 258964 was cancelled on purpose after 2m41s, while loading weights. It produced no rollouts |
| vLLM vs transformers check (`scripts/verify_engine.py`) | Not run; it is part of the smoke test |
| Full rollout (`scripts/rollout.sbatch`) | Not started |
| Package and publish rollouts | Not started |

There are no partial rollouts to copy. Nothing has yet shown that the pipeline works end to end.

## Set up the new machine

`models/`, `data/`, `logs/` and `.venv/` are not in git. The old setup was Python 3.12.10, vLLM 0.35.0,
torch 2.14.0 (CUDA 13.0 build) and transformers 5.25.1, on one NVIDIA B300 (275 GB).
`requirements.lock.txt` is the full freeze from that environment; another GPU or CUDA version may need different builds.

```bash
git clone https://github.com/brian030128/auto_bringup.git && cd auto_bringup
uv venv --python 3.12.10 .venv && uv pip install -p .venv/bin/python -r requirements.lock.txt
mkdir -p logs data
.venv/bin/hf download meta-models/Muse-Glimmer-1.5-30B \
  --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa --local-dir models/Muse-Glimmer-1.5-30B
.venv/bin/hf download shadowpa0327/QAD-Rollout-Prompts --repo-type dataset \
  --revision 9d6cba8100cc660fd9ad30752675373b1146eba2 --local-dir data/prompts
```

The model is about 56 GB and the prompts about 41 MB. Create `logs/` before submitting, because Slurm writes there.

To rebuild the prompts instead, download `shadowpa0327/NemoChonk-Nano-QAD-SelfOutputs` at revision
`7420a0907275ba2d3d879683e1294757b0625ed5` to `data/source/nemochonk`, then run `extract_prompts.py` and `prompts_card.py`.

## Change before running

- `rollout.sbatch` and `smoke.sbatch` both hard-code `cd /home/cc2869/brianchan/auto_bringup`.
- Both also set the partition (`-p g3`), account (`-A abdelfattah`), 12 CPUs and 110 GB of memory for the old cluster.
- `CONC` defaults to 512 concurrent sequences with a 131,072-token context. This was never tested; lower it on a smaller GPU.

## Next steps

1. Run the smoke test: `sbatch scripts/smoke.sbatch`. It takes the first 300 prompts of each split (600 conversations),
   then compares vLLM logprobs with transformers.
2. In the log, look for `rollout rc 0`, no `ERR` lines, and close NLL and top-1 agreement between vLLM and transformers.
   The scripts set no pass threshold. Read some answers in `data/smoke/*.jsonl` too.
3. Run the full rollout: `sbatch scripts/rollout.sbatch`. Use the tok/s lines from the smoke log to estimate the time.
4. Package: `.venv/bin/python scripts/package.py --rollouts data/rollouts --out data/muse_rollouts`.
   It refuses incomplete input unless you pass `--partial`.
   Conversations where the model called a tool are dropped (about 1.3% in the smoke test); `--keep-tool-calls` keeps them.
5. Publish: `.venv/bin/python scripts/publish.py data/muse_rollouts <owner>/<name>`. It creates a private dataset
   and fails if the name exists. Write the card first: `.venv/bin/python scripts/rollouts_card.py data/muse_rollouts`.

## Good to know

- **Resuming:** resubmit the same command. Finished conversations are kept, and several workers can share one `OUT`
  directory. A dead worker's shard is picked up once its lock is 10 minutes old.
- **Moving partial rollouts later:** stop all workers, then copy the `.jsonl` and `.done` files but not `.lock`.
- **Keep fixed:** `--shard-size` (250) and `--date` (2026-12-20). Changing the shard size breaks resuming;
  changing the date changes the system prompt.
- **Slow startup:** vLLM warned that FlashInfer's precompiled kernels were missing, so it may compile them at startup.
  Its suggested fix is `.venv/bin/vllm download-kernels`. The job allows 30 minutes for startup.
- **Server logs** are in `logs/server_<jobid>.log`.
