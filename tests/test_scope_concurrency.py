"""Concurrency isolation tests for per-invocation workspace apertures."""

from __future__ import annotations

import threading

from agent_motion_runtime.context import RuntimeEnvelope
from agent_motion_runtime.scope import WorkspaceContext, get_account_id, set_scope


def test_two_runtime_contexts_do_not_cross() -> None:
    rt_a = RuntimeEnvelope(WorkspaceContext(account_id="northstar"))
    rt_b = RuntimeEnvelope(WorkspaceContext(account_id="clearpath"))
    assert get_account_id(rt_a) == "northstar"
    assert get_account_id(rt_b) == "clearpath"
    assert get_account_id(rt_a) == "northstar"


def test_concurrent_invocations_isolated() -> None:
    accounts = [f"acct-{i}" for i in range(50)]
    results: dict[str, str | None] = {}
    errors: list[str] = []
    barrier = threading.Barrier(len(accounts))

    def worker(account_id: str) -> None:
        rt = RuntimeEnvelope(WorkspaceContext(account_id=account_id))
        barrier.wait()
        for _ in range(200):
            resolved = get_account_id(rt)
            if resolved != account_id:
                errors.append(f"{account_id} saw {resolved}")
                break
        results[account_id] = get_account_id(rt)

    threads = [threading.Thread(target=worker, args=(a,)) for a in accounts]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"aperture leaked across concurrent invocations: {errors[:5]}"
    for a in accounts:
        assert results[a] == a


def test_runtime_context_wins_over_cli_fallback() -> None:
    set_scope("cli-leftover")
    rt = RuntimeEnvelope(WorkspaceContext(account_id="northstar"))
    assert get_account_id(rt) == "northstar"
    set_scope(None)


def test_cli_contextvar_fallback_still_works() -> None:
    set_scope("clearpath")
    assert get_account_id(None) == "clearpath"
    set_scope(None)


def test_no_scope_fails_closed() -> None:
    set_scope(None)
    rt = RuntimeEnvelope(WorkspaceContext(account_id=""))
    assert get_account_id(rt) is None
