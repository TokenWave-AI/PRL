# Setting up a site

A site is a cluster, or a single machine, that runs PRL. The README's [Quick start](../README.md#quick-start) goes
through it step by step, command by command; this page has the details. In short, set it up once, in two parts:

| # | Step | Command |
|---|---|---|
| 1 | **Site profile**: fill in its first block (scheduler, a work directory, the sandbox service, the registry, the judge) and put the key files where it names them (chmod 600) | `cp configs/sites/example.env configs/sites/<site>.env` |
| 2 | **Sandboxes**: an image and a template per task, on a machine with Docker | `PRL_SITE=<site> bash scripts/setup/build_sandboxes.sh` ([`sandboxes.md`](sandboxes.md)) |

Then, from the repository root on the cluster:

```bash
PRL_SITE=<site> bash scripts/quickstart.sh
```

Its first job also does the rest, each part once: the container image (`radixark/miles:v0.1.2`), Harbor and its
dependencies, the tasks (728 training + 70 TB-dev), the weights and their Megatron checkpoint, and a framework smoke
(2 updates on 8 tasks). Later runs skip them.

## What a site needs

- One node of 4 GPUs with ≥ 90 GB each (e.g. H100 94 GB, H200, GB200), ≥ 768 GB of host RAM and node-local NVMe.
  Another GPU model: set `NUM_GPUS`, `PRL_GPU_MIN_MIB` and the memory settings in `configs/arms/common_ota_single_node.env`.
- Apptainer ≥ 1.4 or SingularityCE on the GPU nodes, and outbound internet (sandboxes, model API, Hugging Face).
- PBS Pro, Fujitsu PJM, or no scheduler (`PRL_SCHEDULER=local`: the job runs on the machine you start it on).
- An E2B-compatible sandbox service (anything the e2b SDK can talk to) and a container registry it can pull from.
- For step 2, a linux/amd64 machine with Docker (buildx) and sudo; it may be the GPU machine.
- For transforms that ask a model (e.g. signed ATLAS, the default): an OpenAI-compatible Chat Completions endpoint.

## Good to know

- **A quicker first try**: `PRL_SANDBOX_SMOKE_ONLY=1` in step 2 builds only the smoke's 8 tasks; the same quick
  start command then tries the transform on them (2 updates, about 30 min; the job asks for 2 h) instead of training.
  Step 2 run again without it builds the rest. The smoke splits half of its trials with the context summary on
  purpose; a transform that rewrites or rerolls skips those (a split trajectory cannot be rewritten).
- **Logs**: in `$PRL_EXT/logs/`; each run's `train.log` (`$PRL_EXT/runs/<run>/`) has a line per update, `step N:
  {'train/loss': ...}`; the quick start prints both places. Harmless at the start: SGLang's `post-warmup freeze_gc
  failed` with a `Connection refused` traceback, FlashInfer's `workspace preflight probe failed (...
  CUDA_ERROR_NOT_SUPPORTED: 801)` on GB200, Apptainer's `signature not found` for the pulled (unsigned) image, and at the end of the convert step
`Stack (most recent call first): <no Python frame>` after `Log directory: None` (an exit handler). Later
  a trial's `failed to send non-blocking keys ... no server running` (Harbor's tmux) is tried again by itself
  (`rollout/abort_retried_trials`), as is one that Harbor aborts with `Command ended without an end event` (a traceback,
  then Miles' unrelated `All samples truncated`; then `trial aborted, retrying it alone`), and one with `mismatch_refill
  rejected` (its tokens did not match the inference server's; `exhausted`: its group is replaced).
- A job you cancel leaves its open sandboxes running until they expire, at most 30 min after their last renewal
  (`sandbox_timeout_secs` in `HARBOR_ENV_KWARGS`, `configs/arms/common_ota.env`).
- **Resources of a full run** (Qwen3.5-9B, 68 updates of 32 x 8): about 117 GB per Megatron checkpoint (`ckpt/`;
  training keeps the newest and `PRL_KEEP_ITERS`, a smoke's stays: once it has passed, delete
  `$PRL_EXT/runs/grpo_ota_train_smoke_<job>/ckpt` and keep the rest, its `acceptance.json` is the receipt), up to `PRL_TRIAL_CONCURRENCY` (64) sandboxes at once, then 16 for
  the TB-dev evaluation; a transform that asks the judge once per trajectory makes about 17,400 requests.
- **Stop, resume, start over**: a job stopped by the scheduler logs `[chain] job <id> stopped by the scheduler`;
  the same command goes on from the last checkpoint. A run stopped before its first checkpoint, or stopped twice at
  the same one, is refused next time (`[relay] no new checkpoint ...`): once the cause is fixed, submit again with
  `PRL_RELAY_RESET=1`. A new `PRL_RUN_ID` starts a new run. Templates and task images stay until you delete them
  in the sandbox service and the registry ([`sandboxes.md`](sandboxes.md)).
- `DRY_RUN=1` prints the scheduler command and submits nothing; `ELAPSE=hh:mm:ss` sets a job's time limit and
  `QUEUE=<queue>` its queue (PBS) or resource group (PJM), e.g. a short debug queue for the quicker first try, with
  `ELAPSE` within its limit (`ELAPSE=01:00:00` is enough when the image is already pulled: below). A job stopped by its
  time limit goes on when the same command is run again.
- `PRL_SITE=<site> CHAIN=task_check bash scripts/submit.sh` checks the smoke's 8 sandboxes alone (the official
  solution must score 1, a no-op agent 0); the first smoke does it by itself.
- The first job's steps, to run ahead (e.g. under a short time limit): `CHAIN=prepare` (image, Harbor, tasks),
  `download` (weights), `convert` (Megatron checkpoint), joined by `+`; measured on GB200: image pull ~10 min, the rest of
  `prepare` ~2 min, `convert` ~2 min; then the smoke reaches its first update in ~15-20 min.

## Reading a run

- Each trajectory gets a line in the run's `train.log`: `[prl] transform <name> on <trajectory>: ok; steps changed: <e.g. 5 weighted, 2 masked>; <kept>/<all> trained tokens kept`.
  `[prl] step weights: ...` (one line per training rank) counts samples, a trajectory split by the context summary being several, and step weights only, not masks; its last count,
  `with subgroup advantage spans`, is the original trajectories scored against their reroll siblings from a branch point on (with `verified`, only those a branch beat).
- The pass rate of the trajectories is `rollout/episode_raw_reward`; `rollout/raw_reward_unfiltered` counts samples (a branch, a split trajectory's parts).
- The TB-dev score is `eval/heldout` in the evaluation's `train.log`. From the trials: `python3 scripts/tools/tbdev_score.py --samples 8 <the eval's harbor_trials or harbor_trials.tar>` (a finished job packs its trials into the tar).
  A trial that the sandbox service failed runs again, up to 2 more times, and `--samples` leaves the failed attempts out; `PRL_EVAL_SANDBOX_RETRIES=0` scores such a trial 0, as
  TB-dev's own scoring does, and `--drop-sandbox-failures` compares with such an evaluation.

## Site specifics

- Put the repository where the compute nodes can write: every job applies `patches/` to `third_party/` into `build/`
  there (`bash scripts/setup/check_third_party.sh` checks that `third_party/` is byte-identical to upstream).
- The containers see only `PRL_ROOT`, `PRL_EXT`, `HF_HOME`, `PRL_SCRATCH` and `PRL_EXTRA_BINDS`: keep every file a job
  reads, the key files too, under them (e.g. `$PRL_EXT/private/`).
- Step 2 on another machine than the cluster (no Docker there, or not linux/amd64): a clone of the repository there
  with the same `configs/sites/<site>.env` (git ignores it: copy it), the paths of this machine, then the snapshots
  copied to the cluster ([`sandboxes.md`](sandboxes.md)):

  ```bash
  PRL_SITE=<site> PRL_EXT=<dir> E2B_API_KEY_FILE=<sandbox key> PRL_REGISTRY_CREDENTIALS_FILE=<registry credentials> \
    bash scripts/setup/build_sandboxes.sh   # PRL_DOCKER_COMMAND="sudo docker --config <dir>": a Docker logged in elsewhere
  rsync -a <dir>/task_snapshots <cluster>:<the cluster's PRL_EXT>/
  ```

  The registry credentials are needed only there; the cluster needs the sandbox key and the judge key.
- SingularityCE, or login nodes unlike the compute nodes (another CPU, Python < 3.10): the commented settings under
  "Only for some sites" in `configs/sites/example.env`.
- No scheduler inside another scheduler's allocation: a site profile with `PRL_SCHEDULER=local` (only its launcher
  reads it) and `FOREGROUND=1`; that scheduler sets the time limit (`ELAPSE`
  and `AFTER` do not apply), e.g. `sbatch -N 1 --gpus 4 --wrap "PRL_SITE=<site> FOREGROUND=1 bash scripts/quickstart.sh"`,
  or `echo "cd $PWD && PRL_SITE=<site> FOREGROUND=1 bash scripts/quickstart.sh" | qsub -l select=1 -l walltime=168:00:00`.
- Another scheduler: its own `scripts/<scheduler>/{submit.sh,job.sh}`, about 30 lines each (copy `scripts/pbs/`).
