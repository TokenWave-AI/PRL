"""Protect per-trial evaluation weighting when summaries create TITO branches."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest

from prl.rollout.eval_sample_picker import latest_eval_leaf


def _sample(node_id: int, reward: float = 0.0) -> SimpleNamespace:
    return SimpleNamespace(metadata={"leaf": {"node_id": node_id}}, tokens=[node_id], reward=reward)


def test_summary_branches_do_not_reweight_trial(monkeypatch):
    monkeypatch.setenv("MODE", "rollout")
    # A successful trial with three branches must count once, like a failed
    # trial without summaries: mean reward is 1/2, not 3/4.
    success = [_sample(8, 1.0), _sample(1, 1.0), _sample(4, 1.0)]
    failed = [_sample(0)]
    before = deepcopy(success)
    picked = latest_eval_leaf(success, {}) + latest_eval_leaf(failed, {})
    assert len(picked) == 2
    assert sum(sample.reward for sample in picked) / len(picked) == 0.5
    assert picked[0] is success[0]
    assert success == before


def test_empty_session_stays_empty(monkeypatch):
    monkeypatch.setenv("MODE", "rollout")
    assert latest_eval_leaf([], {}) == []


@pytest.mark.parametrize("mode", [None, "train"])
def test_training_or_missing_mode_is_rejected(monkeypatch, mode):
    monkeypatch.delenv("MODE", raising=False)
    if mode is not None:
        monkeypatch.setenv("MODE", mode)
    with pytest.raises(ValueError, match="requires MODE=rollout"):
        latest_eval_leaf([_sample(0)], {})


def test_missing_leaf_metadata_fails_loudly(monkeypatch):
    monkeypatch.setenv("MODE", "rollout")
    with pytest.raises(KeyError):
        latest_eval_leaf([SimpleNamespace(metadata={})], {})


def test_an_aborted_trial_leaves_no_sample_so_the_adapter_can_run_it_again(monkeypatch):
    """With PRL_EVAL_SANDBOX_RETRIES the adapter retries an ABORTED sample, which Miles only reports when the picker
    returns nothing; a kept leaf would score the failed trial 0 and no retry would run."""
    monkeypatch.setenv("MODE", "rollout")
    aborted = {"agent": {"prl_evaluation": True, "prl_aborted": True}}
    assert latest_eval_leaf([_sample(0), _sample(3)], aborted) == []


@pytest.mark.parametrize("session", [{}, {"agent": None}, {"agent": {"prl_aborted": False}}])
def test_a_finished_trial_is_picked_with_or_without_the_adapter(monkeypatch, session):
    monkeypatch.setenv("MODE", "rollout")
    leaves = [_sample(0, 1.0), _sample(3, 1.0)]
    assert latest_eval_leaf(leaves, session) == [leaves[1]]
