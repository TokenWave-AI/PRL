<p align="right"><b>English</b> · <a href="README.zh-CN.md">中文</a></p>

# Transform guide

Start with the repository [README](../README.md). This page has the full interface, the rules and the branch template.
Items marked **(planned)** are not implemented yet; several and repeated branches, `subgroup` and the branch template
are implemented and have passed the unit tests and a GPU smoke.

## 1. How your function is called

- Where: the function of the same name, `<name>(traj, **params)`, in `transforms/<name>.py`; it may be `async`. Its
  default parameter values are the run's settings; `PRL_TRANSFORM_ARGS='{"param": value}'` overrides them (in a
  chain, per name).
- When: after every **training** trajectory has finished and been graded, before the advantage. Evaluation
  trajectories never go through it.
- Returns: the `traj` it was given, or `None`. **Only a normal return takes effect**: if the function raises, calls
  `traj.skip(...)` or times out, the trajectory trains as it was, so a multi-step pipeline needs no rollback.
- A plain (not `async`) function runs in a thread, so blocking HTTP requests in it do not hold up other trajectories.

## 2. Interface

### Read

| | |
|---|---|
| `traj.task` | the task's prompt: the harness's whole first prompt (its instructions, then the task), in the model's chat template (`<\|im_start\|>user` ... `<think>`) |
| `traj.reward` | the test reward (0–1, writable) |
| `traj.steps` | one `Step` per model turn, in order; `step.index` starts at 0 |
| `traj.trial_dir` | the trajectory's directory (Harbor's records and the test results are in it) |
| `step.action` / `step.observation` | the model's output in this turn / what the environment returned after it (with the chat template) |
| `step.thinking` / `step.command` / `step.terminal` | the reasoning / the action JSON (Terminus-2: analysis, plan, commands, task_complete; None if it does not parse) / the terminal output (without the template; None on the last step) |

A Terminus-2 step's `command`: `{"analysis": "...", "plan": "...", "commands": [{"keystrokes": "ls -la\n", "duration": 0.1}], "task_complete": false}`;
keystrokes end with `\n` to run, `C-c` and the like are keys, an empty one waits. `step.terminal` is the screen after
the step: the prompt and the typed command too, so a pattern taken from the command also matches its echo.


### Weights

| | |
|---|---|
| `step.mask()` | this step leaves the loss (under PPO the critic does not learn it either) |
| `step.weight = w` | this step's advantage × w. In GRPO a successful trajectory has A ≥ 0 and a failed one A ≤ 0, so a negative w reverses the direction |
| `step.weight = 0` vs `step.mask()` | both take the step out of the gradient; a masked step also leaves the trainable-token count (`trained tokens` in the check) and, under PPO, the critic's targets |
| `step.weight_text(text, w, every=False)` | only the tokens of this text get w, the rest of the step keeps `step.weight`. `text` must occur exactly once in the step's output (`every=True`: every occurrence); a command's keystrokes from `step.command` are found as the reply writes them (JSON-escaped). Not in the same call as a rewrite |

In a chain, a function gets the steps as the one before left them: `step.weight = w` replaces an earlier weight,
`step.weight *= w` combines with it; `step.masked` tells a masked step.

### Rewrite

| | |
|---|---|
| `step.edit_thinking(old, new)` | replace `old` (which must occur exactly once) with `new` in the reasoning |
| `step.set_thinking(text)`, `step.set_command({...})`, `step.set_terminal("...")` | replace the whole reasoning, action or terminal output. `set_command` writes what it is given and does not check it against the harness's format (Terminus-2: the dict above); `rewrite` checks its teacher's with the harness's parser |
| `step.delete()` | delete this turn and the terminal output after it (not the last turn) |
| `traj.reward = r` | change the reward (under GRPO it is normalized with the rest of the group: turn every failure of a group into a success and the group has no signal left) |

- Only the changed text is re-encoded; the rest keeps the policy's own tokens.
- Rewritten text was not sampled by the policy, so turn off `--use-tis` and `--use-rollout-logprobs`.
- `rewrite` with `mask_new=True`: the teacher's text is context only, out of the loss; only the policy's own tokens
  train. In our experiments, training on the teacher's text directly pushed the entropy up and made the log-probs
  drift.
- A trajectory that the context summary split into several parts (`traj.split`) cannot be rewritten: check it first.

### Branches

`step.reroll(n=1, credit="member", hint=None)`: after your function returns, the framework opens `n` new sandboxes
(branches) for this step. Each runs the commands before this step for real, in order (the rewritten ones, if there are
any), then the policy generates from this step on and the tests grade it. All branches run at once. A `hint` is shown to
the branches' policy at the end of the environment message before this step: part of its prompt, never trained (the
reroll agent adds it to the policy's request, so the branch's Harbor `trajectory.json` does not show it;
`reroll_replay.json` has its length, `hint_chars`).

- A branch's part before this step is context only and does not train; the branch trains with its own reward, scored
  as `credit` says (see [credit](#credit-how-a-new-trajectory-is-scored) below): `member` counts it as one more member
  of the group; `subgroup` compares it only with its siblings from the same start (GRPO only); `verified` is
  `subgroup`, with the original's prefix credited by what the branches found (GRPO only).
- A trajectory can branch at several steps (call `reroll` on each), at most 16 times each.
- The original trajectory trains as usual (its masks and weights apply; a rewrite of the prefix goes into the replay
  only, the original stays as it was).
- Limits: the rerolled step and the steps after it cannot be rewritten (a rewrite before it goes into the replay); not for trajectories split by the context summary (`traj.split`:
  check it first, a reroll on one raises); only one transform of a chain may ask for branches. Step 0 is allowed: its
  branches replay nothing, each is one more trajectory from the start (the branch template's `min_step` and
  `hint_reroll` leave it out).
- What trains after a hint: the branch's tokens from the step on, in a context that holds the hint, which the policy
  will not get at test time. How much of it carries over to runs without a hint is an open question; a hint that
  gives the answer away carries least. `hint_reroll`'s `prompt="hint_v3"` is stricter than the default `hint_v2` (it
  names only the part to look at, no detail inside it); the same transform with no hint is the control.
- A run with branches needs the branch post-processing: the arm `ota_train_transform_reroll` (it adds
  `--custom-reward-post-process-path prl.algo.added_rewards.group_rewards`); the quick start picks it for a
  transform that calls `reroll`, and the check before a run stops a job without it.
- Results: one `reroll/s<step>_b<j>/` per branch in the trajectory's directory (the request, the outcome, and
  `reroll_replay.json`: for each replayed turn, whether its terminal output matched the original, with both sides
  when it did not); metrics `rollout/reroll/*` (`requested_trials`, `branches`, `{ok,failed,subgroup}_branches`,
  `verified_steps`, `confirmed_steps` (a branch scored more than its trial; `subgroup_branches` counts `credit="subgroup"` only), `reward_mean`, `source_reward_mean`, `seconds_mean`). A branch's own trial directory sits next to the others in
  `harbor_trials/` (no `transform.json`; the branch's `outcome.json` names it). Each outcome has `beat_trial` (its
  reward above the trial's; with `verified`, what clears the trial's prefix), and the trial's `transform.json`,
  rewritten after the branches ran, `reroll` (the outcomes) and `reroll_beaten_steps`.
- The replayed terminal output is real and differs a little from the original (times, inodes, git hashes and the
  like); the framework records this and does not block it.

### Calling a model

```python
k = await ask(prompt, check=fn)     # prompt is a string or a list of messages
```

- Uses the run's judge model (`PRL_JUDGE_*`, set in the site profile; all settings: `configs/arms/ota_judge.env`).
  A teacher besides the judge: the same variables with another prefix (e.g. `PRL_TEACHER_*`), and
  `ask(..., prefix="PRL_TEACHER_")`.
- `check(answer)` returns the value to use; if it raises, the answer is rejected, and the framework tells the model
  why and asks again. If no answer passes, `ask` raises `Unanswered` and the trajectory trains as it was.
- Retries, waiting out 429s, concurrency, and switching in turn to the models of `PRL_JUDGE_FALLBACK_MODELS` when a
  content filter refuses are all handled by the framework.
- How often a request is tried (an error, a timeout or a rejected answer each uses an attempt), its time limit and
  `max_tokens`: `PRL_JUDGE_ATTEMPTS` (3), `PRL_JUDGE_TIMEOUT` (600 s), `PRL_JUDGE_MAX_TOKENS` (16384).
- Every call (request, answer, each rejected answer with the reason, time, token counts, the model that answered) is saved to
  `<trial_dir>/transform_calls.json`.

### Other

| | |
|---|---|
| `traj.skip("reason")` | give up on this trajectory: it trains as it was, with the reason recorded. Not an error, but it counts toward `PRL_TRANSFORM_MAX_FAILURES` (default 32 trajectories in a row left unchanged stop the run: a model that stays unreachable). To leave a trajectory alone on purpose (e.g. a passed one), just `return traj` |
| `traj.record["key"] = value` | saved to `<trial_dir>/transform.json` |
| `traj.add_sample(sample, reward)`, `traj.demonstrate(step, action, reward)` | advanced: build extra training samples yourself |

To look at the recorded trajectories in a REPL, as your function gets them:
`from prl.transforms.check import load_trajectories; trajs = load_trajectories("tokenizer")` (the tokenizer directory
of the README's ②, Try it on recorded trajectories), then e.g. `trajs[0].steps[1].command`, `trajs[0].steps[0].terminal`,
`trajs[0].split`.

## 3. Branch template

`TRANSFORM=branch`. Every method that rolls out again from the middle answers three questions; each question is a
replaceable plug-in:

```bash
TRANSFORM=branch PRL_TRANSFORM_ARGS='{"select": "first_bad", "allocate": {"name": "fixed", "n": 2, "view": "trial"}, "credit": "subgroup"}'
```

A plug-in name is looked up among the built-ins first, then as the function of the same name in
`transforms/<name>.py` (as for a transform); with parameters, write `{"name": ..., params...}`. The template's own
parameters: `min_step` (default 1: a branch from step 0 is just a rerun and is dropped) and `max_anchors` (default 1:
at most this many steps, in the order select gives). The chosen steps are recorded in `traj.record["branch"]`. Code:
`transforms/branch.py`.

### select: where to branch

`select(traj, **params) -> list of steps` (`Step`s or step numbers from 0, optionally with a score as
`(step, score)`, or `{"step": ..., "hint": "..."}` to give that step's branches a hint; best first). select may also
edit the steps before (for the replay only). The template's `hint` param gives every branch one hint, unless select
gave its own.

| Built-in | Meaning |
|---|---|
| `middle` | the middle step (for testing the framework) |
| `teacher` | a teacher reads the trajectory and picks a step, possibly after small edits to the steps before it (= `rewrite` with `added="reroll"`) |
| `first_bad` | the first bad step the judge marks |
| `surprisal` | the step that surprised the policy most: the highest mean −logprob of its sampled tokens (an approximation of the entropy); parameter `top` |
| `entropy`, `post_tool_entropy` (planned) | the true token entropy (FR3E); steps where the entropy rises after a tool output (ARPO). They need top-k logprobs from the inference server |

### allocate: how many times

`allocate(traj, anchors, **params) -> [(step, count)]`. Built-in `fixed`: `n` per step; `only` is `"failed"`
(default, reward 0), `"passed"` or `"all"`, checked before select, so an excluded trajectory costs no model call.
`view` decides when, and with how much information, the decision is made:

| `view` | Decided when | What it can do | Cost |
|---|---|---|---|
| `"trial"` (default) | as soon as this trajectory finishes | by its own outcome: `fixed`, n per step, failures only / successes only | almost no extra time: the branches run alongside the group's other trajectories |
| `"group"` (planned; configuring it now raises) | when the whole group has finished | by the whole group: `zero_signal_groups` only for all-correct or all-wrong groups; `by_score` by select's scores; a total budget per step | waits for the slowest trajectory of the group, so every step gets longer |

Why decide by group: in GRPO an all-correct or all-wrong group has zero advantage throughout and teaches nothing. In
the first 20 steps (640 groups) of our 9B training, 24% of the groups were all wrong and 31% all correct. In an
all-wrong group, one successful branch is the group's only positive signal.

### credit: how a new trajectory is scored

Example: a group of 8, 2 of them successful. A failed trajectory τ branches at step 5, and the branch succeeds.

| `credit` | How | In this example |
|---|---|---|
| `member` (default) | the branch is one more member of the group, normalized with everyone | the group mean goes from 0.25 to 0.33; all of τ's steps (the first 4 too) are still pushed down as a whole; the other 7 are pushed down a little too |
| `subgroup` | the branch is compared only with those from the same start: τ from step 5 on, plus the other branches at that step. If the siblings all score the same, τ's advantage from that step on is 0 (it is compared only with the alternatives, no longer pushed by the whole outcome) | τ after step 5 is pushed down, the branch is pushed up; τ's first 4 steps keep their group advantage; the other 7 are not affected |
| `verified` | when a branch scores more than τ (the state before the step could still succeed): as `subgroup`, and τ's steps before the step get advantage 0 (not blamed); when no branch does, τ keeps its group advantage throughout | τ's first 4 steps are no longer pushed down; after step 5 τ is pushed down and the branch up. If the branches fail too: τ is pushed down as in GRPO, the branches get advantage 0 |
| `value` (planned) | estimate the step's value as the mean score of every continuation from the same start, and weight the original trajectory's steps by it (the idea of VinePPO / FR3E) | — |

Trade-offs: `member` is simple and verified, but a branch starts with a prefix it got for free and is not fully
comparable with trajectories run from the start. `subgroup` compares the same state with different moves, so the
signal lands exactly on the step where they part, but with one branch per step only 2 are comparable and it is noisy:
use n ≥ 2. Branches work with GRPO and PPO only (not REINFORCE++); `subgroup` with GRPO only (PPO's advantage comes
from the critic).

### Existing methods as templates

| Method | select | allocate | credit |
|---|---|---|---|
| a teacher edits, then the policy rolls on | `teacher` | `fixed`, n=1, failures only | `member` |
| FR3E | `entropy`, top-K | M per step | `value` |
| ARPO | `post_tool_entropy` | Z when the entropy rises past a threshold | `subgroup` |
| judge + branches | `first_bad` | `fixed`, n=2 | `subgroup`, with a negative weight on the original's bad steps too |
| hint branches (`transforms/hint_reroll.py`) | the judge names the first wrong step and writes a hint of at most 15 words: where to look again, not what is wrong, no command | n=2, failed trials only | `verified`; the hint ends the message before the fork and does not train |

## 4. What the framework does for you

| | |
|---|---|
| Check before the run | every training job first runs your function on 8 recorded trajectories (model calls included); if it raises, returns an invalid result, hangs or skips them all, the job stops before training |
| Failures | a failure on one trajectory: it trains as it was and the reason is recorded; 32 failures in a row: training stops, so that it does not silently turn into plain GRPO |
| Consistency checks | every sample passes Miles' checks (tokens, loss mask, logprobs, length); the reward changes only if you wrote `traj.reward`; a sample with no trainable token is dropped |
| Records | `transform.json` per trajectory: each function's status, time and params (defaults included), the steps it changed (`weighted_steps` {step: new weight}, `masked_steps`, `token_weighted_steps`, `rewritten_steps`, `deleted_steps`, `reroll_steps`), the reward before / after, the trainable tokens before / after; matching `rollout/*` metrics in the training log |
| Framework smoke | needed once after the framework code changes (two updates, about half an hour); it writes a receipt, and training jobs find the receipt that matches the current code |

### Checking a function offline

`python -m prl.transforms.check` (README ②) runs the selected function on the 8 recorded trajectories:

- The terminal shows one line per trajectory: `[transform check] <trajectory>: reward <reward>, <steps> steps, <status>, steps changed: <e.g. 5 weighted, 2 masked>, trained tokens <before> -> <after>, <seconds> s`,
  where the status is `ok` or `skipped` (a skipped line ends with the reason). The framework's own `[prl]` lines and, with a judge, its HTTP requests are printed as well. The last line is `passed`, or `FAILED` with the trajectory and the reason.
- The output directory (please use an empty one) has one subdirectory per trajectory: `transform.json` is the framework's record (each function's status and time, what you wrote into `traj.record`,
  the steps it changed, e.g. `weighted_steps` {step: new weight}, the trainable tokens before / after) and `transform_calls.json` every `ask` request and answer (the ATLAS judge's: `atlas_labels.json`); `summary.json` sums up all 8.
- The step lists count from 0, as `step.index`; the judges' own numbers (ATLAS' `critical`, `good` / `bad`, `atlas_labels.json`; `hint_reroll`'s `step`) count from 1, as in their prompts.
- The recorded trajectories have no rollout log probs (`surprisal` sees all 0) and no test output (`hint_reroll`'s judge sees none), so such choices show in training only. To check on your own trajectories, `scripts/tools/make_transform_fixture.py` makes a fixture from a run's `traces/rollout_data/<update>.pt`, and `PRL_TRANSFORM_FIXTURE=<it>` selects it.
- A reroll is only recorded here (`reroll` in `transform.json`: the steps and the turns to replay); its branches run in training, where the quick start picks the arm a reroll needs by itself.
- The quick start's default, to check it the same way: `PRL_TRANSFORM=atlas_signed PRL_TRANSFORM_ARGS='{"failed_good_weight": 0.0}'`. A training arm may set more judge settings than the site profile (signed ATLAS: `PRL_JUDGE_EXTRA_BODY='{"reasoning_effort": "low"}'`); please set them here too. On another machine than the cluster, also `export PRL_JUDGE_KEY_FILE=<the key file there>`.

## 5. Settings

In a job, set them in the site profile (`configs/sites/<site>.env`) or an arm: a PBS or PJM job does not see the
environment of the shell that submits it, apart from the submission's own settings (`TRANSFORM`, `ARM`, `ALGO`,
`MODEL`, `PRL_RUN_ID` and the like, scripts/lib/submit_chain.sh) and `PRL_TRANSFORM_ARGS`, which the submission saves to a file
the job reads (a `local` site's job, a child of that shell, sees everything). A setting for every run, e.g. `PRL_EVAL_SANDBOX_RETRIES`, belongs in the site profile.

| Environment variable | Default | |
|---|---|---|
| `PRL_TRANSFORM` | none | a name, or a chain joined by `+` (the launchers' `TRANSFORM` is the same setting) |
| `PRL_TRANSFORM_ARGS` | none | JSON: `{"param": value}` for one function, `{"name": {"param": value}}` per name in a chain |
| `PRL_TRANSFORM_TIMEOUT` | 1800 | seconds allowed on one trajectory |
| `PRL_TRANSFORM_MAX_FAILURES` | 32 | failures in a row that stop training (0: never) |
| `PRL_REROLL_TIMEOUT` | 0 (no limit) | seconds allowed for one branch; a branch that takes longer is not added |
| `PRL_REROLL_CONCURRENCY` | 32 | branches running at once per rollout worker |
| `PRL_JUDGE_*`, `PRL_JUDGE_FALLBACK_MODELS` | see the judge settings | the model `ask` uses, its key file, concurrency (32 in a job, from `configs/arms/ota_judge.env`; 64 in the offline check, which does not read the arm), fallback models |

## 6. Ready transforms

| Name | What it does | Main parameters |
|---|---|---|
| `atlas` | a judge picks the critical steps; the others are masked (or scaled by `other_weight`) | `other_weight`; `select="random"` (no judge: random steps holding `keep_tokens` of the trained tokens, the control for the judge's choice; drawn by `seed` and the name of the trajectory's directory) |
| `atlas_signed` | a judge marks steps good / bad / neutral; bad steps of successful trajectories are pushed the other way | `mode` (mild / strict), `bad_weight`, `failed_good_weight`, `quote_bad` (push only the span that went wrong) |
| `rewrite` | a teacher makes small edits; or fixes failures only; or picks a step to branch from | `prompt`, `mask_new`, `successes` / `failures`, `added="reroll"`, limits on how much it may change |
| `branch` | the branch template (§3) | `select`, `allocate`, `credit`, `min_step`, `max_anchors` |
| `hint_reroll` | a judge names a failed trajectory's first wrong step (numbered from 1 in its record, as in its prompt) and writes a hint of at most `max_hint_words` (where to look again, no command); the policy tries again from there `n` times with it | `n` (2), `credit` (`verified`), `prompt` (`hint_v2`; `hint_v3` stricter: only the part to look at; `hint_v1` also names the mistake), `max_hint_words` (15), `test_chars` (the end of the trajectory's test output the judge sees; 1500) |
| `reroll_smoke` | for testing the framework: branches from a middle step | `min_steps`, `edit`, `every` |

Each file's docstring describes all of its parameters.
