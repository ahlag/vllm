"""Replay the #68079 agent-mix workload through vLLM's prefix cache, with and
without #38514's priority holds, against Belady.

    PYTHONPATH=../vllm-pr38514 python apc_study/agent_mix.py \
        --wait-hint-kv /path/to/wait-hint-kv --seeds 33001 33002 33003

Sessions, waits, one-off requests and the oracle advice come from
wait-hint-kv unchanged. Each session is closed-loop: a turn arrives its gap
after the previous turn finished. At most `--max-running` requests run, and a
request waits (first come, first served) until its blocks fit. Service time
is prompt / prefill rate + output / decode rate, the same in every arm, so
every arm replays the identical schedule and only eviction differs.
"""

import argparse
import math
import sys
from collections import Counter, deque
from heapq import heappop, heappush
from pathlib import Path

from apc_replay import BLOCK, block_chains, replay, simulate

from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash

POOLS = (115_000, 57_600, 29_000, 18_000)


def requests(schedule: dict) -> dict[str, dict]:
    """Sessions by id, one-off requests as one-turn sessions without advice.
    Outputs are fresh tokens: the next prompt carries the schedule's own
    tokens, not the served output, as in the GPU runs."""
    out, fresh = {}, iter(range(10**8, 10**9))
    for s in schedule["sessions"]:
        out[s["session_id"]] = s
    for o in schedule["one_shots"]:
        out[o["session_id"]] = dict(
            session_id=o["session_id"],
            arrival_seconds=o["arrival_seconds"],
            adopter=False,
            one_shot=True,
            turns=[
                dict(
                    prompt_tokens=o["prompt_tokens"],
                    recorded_output_tokens=o["requested_output_tokens"],
                    gap_seconds=0.0,
                )
            ],
        )
    for s in out.values():
        for t in s["turns"]:
            t["output"] = [next(fresh) for _ in range(t["recorded_output_tokens"])]
    return out


def plan(
    sessions: dict[str, dict],
    num_blocks: int,
    max_running: int,
    prefill_tps: float,
    decode_tps: float,
    slack: int = 8,
) -> tuple[list[dict], list[tuple[float, int]]]:
    """Rows in admission order and their (time, i | ~i) events. Admission
    counts the slots running requests pin, sharing pinned prefixes as vLLM
    does, so it does not depend on the eviction policy; `slack` blocks cover
    a hit vLLM serves from a free duplicate instead of the pinned copy."""
    heap: list[tuple[float, int, str, object]] = []
    seq = iter(range(10**9))
    for s in sessions.values():
        heappush(heap, (s["arrival_seconds"], next(seq), "arrive", (s, 0)))
    waiting: deque[tuple[dict, int]] = deque()
    rows: list[dict] = []
    events: list[tuple[float, int]] = []
    holds: dict[int, list] = {}  # running request -> slot keys it pins
    copies: dict[int, dict] = {}  # block id -> pinned slot keys holding it
    pins: Counter = Counter()  # slot key -> running requests pinning it

    def chain_of(tokens: list[int]) -> list[int]:
        h, chain = None, []
        for j in range(len(tokens) // BLOCK):
            h = hash((h, tuple(tokens[j * BLOCK : (j + 1) * BLOCK])))
            chain.append(h)
        return chain

    def try_admit(now: float) -> None:
        while waiting and len(holds) < max_running:
            s, k = waiting[0]
            turn = s["turns"][k]
            prompt, output = turn["prompt_tokens"], turn["output"]
            chain = chain_of(prompt + output)
            n = 0
            while n < (len(prompt) - 1) // BLOCK and chain[n] in copies:
                n += 1
            total = -(-(len(prompt) + len(output)) // BLOCK)
            if len(pins) + total - n > num_blocks - 1 - slack:
                return
            waiting.popleft()
            i = len(rows)
            keys = [next(iter(copies[b])) for b in chain[:n]]
            keys += [(i, j) for j in range(n, total)]
            for j, key in enumerate(keys[n:], n):
                if j < len(chain):
                    copies.setdefault(chain[j], {})[key] = None
            pins.update(keys)
            holds[i] = (keys, chain)
            rows.append(
                dict(
                    t=now,
                    session=s["session_id"],
                    turn=k,
                    prompt=prompt,
                    output=output,
                    gap=turn["gap_seconds"],
                    meta=s,
                )
            )
            events.append((now, i))
            done = now + len(prompt) / prefill_tps + len(output) / decode_tps
            heappush(heap, (done, next(seq), "finish", i))

    while heap:
        now, _, kind, payload = heappop(heap)
        if kind == "arrive":
            waiting.append(payload)
        else:
            i = payload
            events.append((now, ~i))
            keys, chain = holds.pop(i)
            for j, key in enumerate(keys):
                pins[key] -= 1
                if not pins[key]:
                    del pins[key]
                    if j < len(chain):
                        copies[chain[j]].pop(key, None)
                        if not copies[chain[j]]:
                            del copies[chain[j]]
            r = rows[i]
            s, k = r["meta"], r["turn"]
            if k + 1 < len(s["turns"]):
                heappush(heap, (now + r["gap"], next(seq), "arrive", (s, k + 1)))
        try_admit(now)
    assert not waiting, "a request never fit the pool"
    return rows, events


def make_hints(rows: list[dict], advice_for_turn, ttl: float | None):
    """#38514 holds from the oracle advice, as in the GPU runs: priority
    falls with the wait, TTL is the advice's expiry (or `ttl`), the session's
    last turn clears its hold, compaction keeps only `keep_tokens`."""
    from vllm.v1.core.priority_eviction_queue import RetainDirective

    def hint(i: int):
        r = rows[i]
        s = r["meta"]
        if s.get("one_shot"):
            return None
        advice = advice_for_turn(s, r["turn"], "oracle")
        if advice is None:
            return None
        if advice["event"] == "done":
            return s["session_id"], [RetainDirective(0)]
        wait = advice["expected_return_ms"] / 1000
        priority = round(100 - 99 * math.log2(1 + wait) / math.log2(301))
        duration = ttl if ttl is not None else advice["expiry_ms"] / 1000
        end = advice["keep_tokens"]
        return s["session_id"], [RetainDirective(priority, 0, end, duration)]

    return hint


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-hint-kv", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[33001, 33002, 33003])
    ap.add_argument("--pools", type=int, nargs="+", default=list(POOLS))
    ap.add_argument("--sessions", type=int, default=9)
    ap.add_argument("--max-running", type=int, default=6)
    ap.add_argument("--window", type=float, default=480.0)
    ap.add_argument("--one-shot-mean", type=float, default=20.0)
    ap.add_argument("--wait-mix", default="long")
    ap.add_argument("--prefill-tps", type=float, default=20_000.0)
    ap.add_argument("--decode-tps", type=float, default=40.0)
    ap.add_argument(
        "--hint-at",
        choices=("completion", "admission"),
        default="completion",
        help="when a hold is applied, which is when its TTL starts",
    )
    args = ap.parse_args()
    sys.path.insert(0, str(args.wait_hint_kv))
    from tools.benchmarking.pr_agent_mix import advice_for_turn, agent_mix_schedule

    init_none_hash(sha256)
    early = args.hint_at == "admission"
    arms = ("lru", "priority", "priority-1d", "belady")
    print(
        "recomputed share of reusable prefix, returning turns of hinting "
        "sessions (reusable = max over lru and priority arms) | hit rate"
    )
    for pool in args.pools:
        rates = {a: [] for a in arms}
        for seed in args.seeds:
            schedule = agent_mix_schedule(
                "Q7",
                "decision",
                seed,
                args.sessions,
                args.window,
                args.one_shot_mean,
                args.max_running,
                args.wait_mix,
            )
            rows, events = plan(
                requests(schedule),
                pool // BLOCK + 1,
                args.max_running,
                args.prefill_tps,
                args.decode_tps,
            )
            n = pool // BLOCK + 1
            hits = {
                "lru": replay(rows, n, events),
                "priority": replay(
                    rows, n, events, make_hints(rows, advice_for_turn, None), early
                ),
                "priority-1d": replay(
                    rows, n, events, make_hints(rows, advice_for_turn, 86_410), early
                ),
            }
            chains, _ = block_chains(rows)
            assert simulate(rows, chains, n, events, "lru") == hits["lru"], (
                "model and vLLM disagree on LRU"
            )
            hits["belady"] = simulate(rows, chains, n, events, "belady")
            back = [
                i for i, r in enumerate(rows) if r["meta"]["adopter"] and r["turn"] > 0
            ]
            reusable = {i: max(hits[a][i] for a in arms[:3]) for i in back}
            total = sum(reusable.values()) or 1
            prompt = sum(len(r["prompt"]) for r in rows)
            for a in arms:
                rates[a].append(sum(hits[a]) / prompt)
            cells = "  ".join(
                f"{a} {sum(max(reusable[i] - hits[a][i], 0) for i in back) / total:.2%}"
                f" | {sum(hits[a]) / prompt:6.2%}"
                for a in arms
            )
            print(f"pool {pool:>7,} seed {seed} ({len(rows)} req): {cells}", flush=True)
        mean = {a: sum(v) / len(v) for a, v in rates.items()}
        gap = mean["belady"] - mean["lru"]
        closed = (mean["priority"] - mean["lru"]) / gap if gap > 1e-9 else 1.0
        print(
            f"MEAN pool {pool:>7,} hit rate: "
            + "  ".join(f"{a} {v:6.2%}" for a, v in mean.items())
            + f"  | priority closes {closed:.0%} of the lru-belady gap"
        )


if __name__ == "__main__":
    main()
