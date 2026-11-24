"""TB-dev score of one or more Harbor trial dirs (an eval job's harbor_trials, plus any rerun of its capped trials).

Mean verifier reward over every trial. A trial with an exception scores its verifier reward if the verifier ran (e.g.
the agent hit its turn limit and the tests were still graded), else 0; --strict scores every exception 0.
--samples N (the eval's EVAL_N_SAMPLES): with PRL_EVAL_SANDBOX_RETRIES (prl/rollout/harbor_training.py) an
evaluation runs a trial again when it failed on the sandbox service, which leaves the failed attempt's trial dir beside
the new one; a task with more than N trials drops such failed attempts, the earliest first, down to N.
--drop-sandbox-failures: every trial the sandbox service failed is left out and the score is the mean over tasks of each
task's mean, as an evaluation that ran them again would score in expectation; the way to compare an evaluation from
before PRL_EVAL_SANDBOX_RETRIES with a later one.
    python3 scripts/tools/tbdev_score.py [--strict] [--samples 8 | --drop-sandbox-failures] <harbor_trials dir>...
"""

import argparse
import collections
import glob
import json
import tarfile
from pathlib import Path

# as SANDBOX_FAILURES in prl/rollout/harbor_training.py (tests/unit/test_tbdev_score.py checks they agree)
SANDBOX_FAILURES = ("RateLimitException", "SandboxException", "Command ended without an end event",
                    "ReadTimeout", "RemoteProtocolError", "TimeoutException")

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--strict", action="store_true", help="score every trial with an exception 0, graded or not")
retried = ap.add_mutually_exclusive_group()
retried.add_argument("--samples", type=int, default=0, metavar="N",
                     help="the eval's EVAL_N_SAMPLES: drop the sandbox failures a task ran again, down to N trials")
retried.add_argument("--drop-sandbox-failures", action="store_true",
                     help="leave every sandbox failure out; the mean of each task's mean (to compare with an "
                          "evaluation that did not run them again)")
ap.add_argument("dirs", nargs="+", help="harbor_trials directories or their .tar (an eval job's, plus any rerun of "
                                       "its trials)")
args = ap.parse_args()
per, exc = collections.defaultdict(list), collections.Counter()
def results(path):
    """Every result.json under a directory, or in a tar of one (a job packs its trial directories when it ends)."""
    if path.endswith(".tar"):
        with tarfile.open(path) as tar:
            for m in sorted((m for m in tar.getmembers() if m.isfile() and m.name.endswith("/result.json")),
                            key=lambda m: m.name):
                yield json.loads(tar.extractfile(m).read())
    else:
        for f in sorted(glob.glob(path + "/**/result.json", recursive=True)):
            yield json.loads(Path(f).read_text())


for d in args.dirs:
    for j in results(d):
        if "task_name" not in j and "trial_name" not in j:
            continue  # the job-level result.json
        task = j.get("task_name") or j["trial_name"].rsplit("__", 1)[0]
        rewards = (j.get("verifier_result") or {}).get("rewards") or {}
        e = j.get("exception_info")
        graded = not e or (rewards and not args.strict)
        text = f"{(e or {}).get('exception_type')} {(e or {}).get('exception_message')}"
        failed = bool(e) and not rewards and any(failure in text for failure in SANDBOX_FAILURES)
        per[task].append((j.get("started_at") or "", float(rewards.get("reward", 0) or 0) if graded else 0.0,
                          failed, (e or {}).get("exception_type")))
dropped = 0
if args.samples:
    for task, trials in per.items():
        trials.sort()
        while len(trials) > args.samples and any(t[2] for t in trials):
            trials.remove(next(t for t in trials if t[2]))
            dropped += 1
if args.drop_sandbox_failures:
    for task in list(per):
        dropped += sum(t[2] for t in per[task])
        per[task] = [t for t in per[task] if not t[2]]
        if not per[task]:
            del per[task]  # every trial of it failed on the sandbox service: nothing to score
for trials in per.values():
    exc.update(t[3] for t in trials if t[3])
if not per:
    raise SystemExit(f"no trial result.json under {' '.join(args.dirs)}")
n, total = sum(map(len, per.values())), sum(t[1] for trials in per.values() for t in trials)
mean = (sum(sum(t[1] for t in trials) / len(trials) for trials in per.values()) / len(per)
        if args.drop_sandbox_failures else total / n)
print(f"tasks={len(per)} trials={n} mean={mean:.4f} trials_per_task={dict(collections.Counter(map(len, per.values())))} "
      f"exceptions={dict(exc)}" + (f" dropped_sandbox_failures={dropped}"
                                   if args.samples or args.drop_sandbox_failures else ""))
