"""ask: a transform's call to the run's model (the judge / teacher profile, prl/algo/llm_client.py). Every call
is saved with the trial by the framework (prl/transforms/core.py collects them through _calls).
"""

from __future__ import annotations

import contextvars
from collections.abc import Callable, Coroutine
from typing import Any


class Unanswered(Exception):
    """``ask`` got no acceptable answer: the trial is left unchanged (status skipped)."""


_calls: contextvars.ContextVar[list[dict[str, Any]] | None] = contextvars.ContextVar("transform_calls",
                                                                                      default=None)
# The coroutines ask() handed out during the current transform call: one still unawaited when the call returns means
# the transform called ask without await (a plain def, or a forgotten await), so the model was never asked
_pending: contextvars.ContextVar[list[Coroutine[Any, Any, Any]] | None] = contextvars.ContextVar("transform_asks",
                                                                                               default=None)


def ask(prompt: str | list[dict[str, str]], check: Callable[[str], Any] | None = None,
        prefix: str = "PRL_JUDGE_") -> Coroutine[Any, Any, Any]:
    """The run's model (the judge profile, e.g. configs/arms/ota_judge.env) on ``prompt``; await it for
    ``check(answer)``, or the answer. ``check`` raises to reject an answer, and the model is asked again with the
    reason (the profile's attempts). Retries, rate limits, refusals and concurrency are prl/algo/llm_client.py's; every call is saved
    with the trial (``<trial_dir>/transform_calls.json``). No acceptable answer: raises ``Unanswered``, which leaves
    the trial unchanged (skipped) unless the transform catches it. Must be awaited, in an ``async def``: a call that is
    not awaited fails the trial (prl/transforms/core.py) instead of silently asking nothing."""
    call = _ask(prompt, check, prefix)
    pending = _pending.get()
    if pending is not None:
        pending.append(call)
    return call


async def _ask(prompt: str | list[dict[str, str]], check: Callable[[str], Any] | None, prefix: str) -> Any:
    from prl.algo import llm_client

    messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    record: dict[str, Any] = {}
    # Boxed, so that a check returning None still counts as an answer
    result = await llm_client.ask(messages, lambda content: ((check or str)(content),), prefix=prefix, record=record,
                                  feedback=True)
    calls = _calls.get()
    if calls is not None:
        calls.append({"messages": messages, **record})
    if result is None:
        raise Unanswered(f"no acceptable answer from the model: {(record.get('errors') or ['?'])[-1]}"[:1000])
    return result[0]
