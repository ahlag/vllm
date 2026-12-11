"""Replay agent-shaped traffic through vLLM's real prefix cache, without a GPU.

    python apc_study/apc_replay.py gen --preset agent --out /tmp/agent.jsonl
    python apc_study/apc_replay.py run /tmp/agent.jsonl
    python apc_study/apc_replay.py selftest
    # Mooncake FAST'25 traces (github.com/kvcache-ai/Mooncake, FAST25-release):
    python apc_study/apc_replay.py gen --mooncake toolagent_trace.jsonl \
        --out /tmp/toolagent.jsonl
    python apc_study/apc_replay.py run /tmp/toolagent.jsonl \
        --sizes 0.0025 0.005 0.01 0.02 0.05 --policies vllm hint belady

Run from the repository root with PYTHONPATH=. so `tests` imports.

`gen` writes one JSON line per request: arrival time, session, the gap since
the session's previous turn, the prompt token ids and the output token ids.
`run` feeds the requests, in arrival order, to `KVCacheManager` (the same
object the scheduler uses) at several cache sizes and reports how many prompt
tokens hit the cache, against a cache that never evicts.
"""

import argparse
import json
import random
from bisect import bisect_right
from collections import OrderedDict
from heapq import heappop, heappush
from math import lcm
from pathlib import Path

import torch

from tests.v1.core.utils import new_kv_cache_group  # noqa: E402
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.utils.hashing import sha256  # noqa: E402
from vllm.v1.core.kv_cache_manager import KVCacheManager  # noqa: E402
from vllm.v1.core.kv_cache_utils import (  # noqa: E402
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig  # noqa: E402
from vllm.v1.request import Request  # noqa: E402

BLOCK = 16
MAX_MODEL_LEN = 1 << 20

# Workload shapes. Lengths are tokens; gaps are seconds of tool or user time.
PRESETS = {
    # Many short turns, short pauses: plain multi-turn chat.
    "chat": dict(
        sessions=300,
        turns=(4, 10),
        system=800,
        task=(50, 300),
        new=(30, 200),
        out=(100, 400),
        gap=8.0,
        fanout=0.0,
    ),
    # Coding-agent style: big shared tool schema, large tool results,
    # long and very uneven tool waits.
    "agent": dict(
        sessions=120,
        turns=(8, 25),
        system=6000,
        task=(200, 800),
        new=(200, 3000),
        out=(50, 400),
        gap=30.0,
        fanout=0.0,
    ),
    # As "agent", but a turn sometimes spawns sub-agents that start from the
    # parent's whole context.
    "fanout": dict(
        sessions=60,
        turns=(8, 20),
        system=6000,
        task=(200, 800),
        new=(200, 3000),
        out=(50, 400),
        gap=30.0,
        fanout=0.15,
    ),
}


def gen(p: dict, seed: int) -> list[dict]:
    rng = random.Random(seed)
    tok = lambda n: [rng.randrange(1000, 150000) for _ in range(n)]  # noqa: E731
    system = tok(p["system"])
    rows = []
    # (start time, session id, base context, number of turns)
    pending = [
        (
            rng.uniform(0, 600),
            f"s{i}",
            system + tok(rng.randint(*p["task"])),
            rng.randint(*p["turns"]),
        )
        for i in range(p["sessions"])
    ]
    n_sub = 0
    while pending:
        t, sid, ctx, turns = pending.pop()
        gap = 0.0
        for turn in range(turns):
            output = tok(rng.randint(*p["out"]))
            rows.append(
                dict(t=t, session=sid, turn=turn, gap=gap, prompt=ctx, output=output)
            )
            if ".sub" not in sid and rng.random() < p["fanout"]:
                for _ in range(rng.randint(2, 4)):
                    n_sub += 1
                    pending.append(
                        (
                            t + rng.uniform(0, 2),
                            f"{sid}.sub{n_sub}",
                            ctx + output + tok(rng.randint(50, 300)),
                            rng.randint(2, 6),
                        )
                    )
            # Heavy-tailed waits: most tool calls are quick, some are minutes.
            gap = rng.expovariate(1 / p["gap"]) * rng.choice([0.3, 1, 1, 3])
            ctx = ctx + output + tok(rng.randint(*p["new"]))
            t += gap
    rows.sort(key=lambda r: r["t"])
    return rows


def mooncake(path: Path) -> list[dict]:
    """Rows from a Mooncake FAST'25 trace. It gives one hash id per 512-token
    block, so each id becomes one 16-token block of tokens derived from it:
    block reuse is kept exactly, all lengths are scaled down 32 times. It
    has no sessions, so every request counts as a first turn."""
    rows = []
    for i, line in enumerate(path.open()):
        m = json.loads(line)
        ids, scale = m["hash_ids"], 512 // BLOCK
        tail = -(-(m["input_length"] - 512 * (len(ids) - 1)) // scale)
        prompt = [1000 + h * BLOCK + j for h in ids for j in range(BLOCK)]
        prompt = prompt[: len(prompt) - BLOCK + max(tail, 1)]
        output = [10**8 + i * 10000 + j for j in range(-(-m["output_length"] // scale))]
        rows.append(
            dict(
                t=m["timestamp"] / 1000,
                session=str(i),
                turn=0,
                gap=0.0,
                prompt=prompt,
                output=output,
            )
        )
    return rows


def make_manager(num_blocks: int) -> KVCacheManager:
    spec = AttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[new_kv_cache_group(["layer"], spec)],
    )
    return KVCacheManager(
        config,
        max_model_len=MAX_MODEL_LEN,
        scheduler_block_size=lcm(BLOCK),
        hash_block_size=BLOCK,
        enable_caching=True,
    )


def make_request(rid: str, tokens: list[int]) -> Request:
    params = SamplingParams(max_tokens=1)
    params.update_from_generation_config({}, eos_token_id=0)
    return Request(
        request_id=rid,
        prompt_token_ids=tokens,
        mm_features=None,
        sampling_params=params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK, sha256, 0),
    )


Schedule = int | list[tuple[float, int]]


def drive(rows: list[dict], schedule: Schedule, admit, finish, running: dict):
    """Run requests in `rows` order. An int schedule is a FIFO window: each
    request stays resident while the next `schedule - 1` are admitted. A
    list is timed events: (time, i) admits request i, (time, ~i) finishes
    it; requests must be admitted in index order."""
    if isinstance(schedule, int):
        for i in range(len(rows)):
            admit(i, rows[i]["t"])
            if len(running) >= schedule:
                finish(next(iter(running)), rows[i]["t"])
    else:
        for t, e in schedule:
            admit(e, t) if e >= 0 else finish(~e, t)


def make_room(fits, running: dict, schedule: Schedule, finish, now: float) -> None:
    # A FIFO window frees its oldest request until the new one fits. A timed
    # schedule admitted it only if it fits, so running short is a model bug.
    while not fits():
        if not running or not isinstance(schedule, int):
            raise SystemExit("cache too small for the running requests")
        finish(next(iter(running)), now)


def replay(
    rows: list[dict],
    num_blocks: int,
    schedule: Schedule,
    hints=None,
    hint_at_admit: bool = False,
) -> list[int]:
    """Return the cached prompt tokens of every request, in order.

    Each request prefills its prompt and decodes its output when admitted,
    and frees its blocks when it finishes. `hints(i)`, if given, returns
    (scope, directives) applied to request i just before it frees, as
    #38514's completion hook does, on a clock set to the event times. With
    `hint_at_admit` they apply once the request holds its blocks instead, so
    a TTL runs from admission.
    """
    # ponytail: the whole output is decoded at admission and service time
    # comes from the schedule, not the real scheduler's steps.
    manager = make_manager(num_blocks)
    running: dict[int, Request] = {}
    if hints is not None:
        from types import SimpleNamespace

        import vllm.v1.core.priority_eviction_queue as queue

        import vllm.v1.core.block_pool as block_pool

        clock = SimpleNamespace(now=0.0)
        block_pool.time = queue.time = SimpleNamespace(monotonic=lambda: clock.now)

    def apply_hint(i: int, now: float) -> None:
        if hints is not None and (hint := hints(i)) is not None:
            clock.now = now
            manager.apply_priority_directives(running[i], hint[1], hint[0])

    def finish(i: int, now: float) -> None:
        if not hint_at_admit:
            apply_hint(i, now)
        manager.free(running.pop(i))

    def allocate(req: Request, now: float, *args) -> None:
        def fits() -> bool:
            return manager.allocate_slots(req, *args) is not None

        make_room(fits, running, schedule, finish, now)

    hits = [0] * len(rows)

    def admit(i: int, now: float) -> None:
        if hints is not None:
            clock.now = now
        r = rows[i]
        req = make_request(str(i), r["prompt"])
        computed, n_hit, _ = manager.get_computed_blocks(req)
        allocate(req, now, len(r["prompt"]) - n_hit, n_hit, computed)
        req.num_computed_tokens = len(r["prompt"])
        req.append_output_token_ids(r["output"])
        allocate(req, now, len(r["output"]))
        hits[i] = n_hit
        running[i] = req
        if hint_at_admit:
            apply_hint(i, now)

    drive(rows, schedule, admit, finish, running)
    return hits


def block_chains(rows: list[dict]) -> tuple[list[list[int]], int]:
    """Number every distinct full block, chained on its prefix as vLLM hashes
    it. Returns each request's block ids (prompt and output) and the count."""
    ids: dict[int, int] = {}
    chains = []
    for r in rows:
        tokens, h, chain = r["prompt"] + r["output"], None, []
        for j in range(len(tokens) // BLOCK):
            h = hash((h, tuple(tokens[j * BLOCK : (j + 1) * BLOCK])))
            chain.append(ids.setdefault(h, len(ids)))
        chains.append(chain)
    return chains, len(ids)


def simulate(
    rows: list[dict],
    chains: list[list[int]],
    num_blocks: int,
    schedule: Schedule,
    policy: str,
) -> list[int]:
    """`replay` on a model of vLLM's BlockPool, so the eviction choice can
    change. "lru" mirrors vLLM: free blocks without a hash go first, then
    hashed ones oldest-freed first, a request's tail before its head.
    "belady" evicts the hashed block whose next use is furthest away, the
    deeper block on ties: the standard offline reference, not a proven
    optimum once prefixes chain and running requests pin blocks.
    "2q" is LRU, except blocks not hit since they were cached go first, in
    the order they were freed: what vLLM's `deprioritize_blocks` region of
    the free queue already does. "hint" is LRU, except blocks that no later
    request will use go first: what a perfect "done with this context"
    hint from the client could achieve."""
    never = len(rows)
    hit_len = [(len(r["prompt"]) - 1) // BLOCK for r in rows]
    uses: dict[int, list[int]] = {}
    for i, chain in enumerate(chains):
        for b in chain[: hit_len[i]]:
            uses.setdefault(b, []).append(i)
    depth = {b: k for chain in chains for k, b in enumerate(chain)}

    def next_use(b: int, now: int) -> int:
        u = uses.get(b, ())
        k = bisect_right(u, now)
        return u[k] if k < len(u) else never

    holder: list[int | None] = [None] * num_blocks  # block id in each slot
    ref = [0] * num_blocks
    cached: dict[int, dict[int, None]] = {}  # block id -> slots, oldest first
    plain = list(range(num_blocks - 1, 0, -1))  # free, no hash; 0 is null
    lru: OrderedDict[int, None] = OrderedDict()  # free with a hash
    probe: OrderedDict[int, None] = OrderedDict()  # "2q": free, never hit
    seen: set[int] = set()  # "2q": slots hit since they were cached
    heap: list[tuple[int, int, int]] = []  # (-next use, -depth, slot)
    key: dict[int, tuple[int, int, int]] = {}  # live heap entry per slot

    def push(s: int, now: int) -> None:
        if policy != "belady":
            keep = policy == "lru" or (
                s in seen if policy == "2q" else next_use(holder[s], now) < never
            )
            (lru if keep else probe)[s] = None
        else:
            key[s] = (-next_use(holder[s], now), -depth[holder[s]], s)
            heappush(heap, key[s])

    def n_free() -> int:
        return len(plain) + len(lru) + len(probe) + len(key)

    def take(n: int) -> list[int]:
        out = []
        for _ in range(n):
            if plain:
                out.append(plain.pop())
                continue
            if policy != "belady":
                s = (probe or lru).popitem(last=False)[0]
                seen.discard(s)
            else:
                while key.get(heap[0][2]) != heap[0]:
                    heappop(heap)
                s = heappop(heap)[2]
                del key[s]
            slots = cached[holder[s]]
            del slots[s]
            if not slots:
                del cached[holder[s]]
            holder[s] = None
            out.append(s)
        for s in out:
            ref[s] = 1
        return out

    def free(slots: list[int], now: int) -> None:
        for s in reversed(slots):
            ref[s] -= 1
            if ref[s] == 0:
                if holder[s] is None:
                    plain.append(s)
                else:
                    push(s, now)

    def room(n: int, hit_slots: list[int], i: int) -> None:
        # As `allocate` in `replay`: the new blocks, plus hits sitting in the
        # free pool, must fit.
        make_room(
            lambda: n + sum(ref[s] == 0 for s in hit_slots) <= n_free(),
            running,
            schedule,
            lambda j, _: finish(j, i),
            0.0,
        )

    def finish(j: int, now: int) -> None:
        free(running.pop(j), now)

    def store(slots: list[int], chain: list[int], lo: int, hi: int) -> None:
        for k in range(lo, hi):
            holder[slots[k]] = chain[k]
            cached.setdefault(chain[k], {})[slots[k]] = None

    running: dict[int, list[int]] = {}
    hits = [0] * len(rows)

    latest = [-1]

    def admit(i: int, _now: float) -> None:
        latest[0] = i
        r, chain = rows[i], chains[i]
        k = 0
        while k < hit_len[i] and chain[k] in cached:
            k += 1
        slots = [next(iter(cached[b])) for b in chain[:k]]
        if policy == "belady":  # blocks this request could not reach: rekey
            for b in chain[k : hit_len[i]]:
                for s in cached.get(b, ()):
                    if s in key:
                        push(s, i)
        n_prompt, n_total = len(r["prompt"]), len(r["prompt"]) + len(r["output"])
        n_new = -(-n_prompt // BLOCK) - k
        room(n_new, slots, i)
        for s in slots:  # touch the hits before taking new blocks, as vLLM does
            if ref[s] == 0:
                lru.pop(s, None)
                probe.pop(s, None)
                key.pop(s, None)
            ref[s] += 1
            seen.add(s)
        slots += take(n_new)
        store(slots, chain, k, n_prompt // BLOCK)
        n_new = -(-n_total // BLOCK) - len(slots)
        room(n_new, [], i)
        slots += take(n_new)
        store(slots, chain, n_prompt // BLOCK, n_total // BLOCK)
        hits[i] = k * BLOCK
        running[i] = slots

    # Belady's clock is the admission index: a finish after admitting request
    # i happens "at" i, so blocks it frees are next used after i.
    drive(rows, schedule, admit, lambda j, _: finish(j, latest[0]), running)
    return hits


def run(trace: Path, sizes: list[float], in_flight: int, policies: list[str]) -> None:
    rows = [json.loads(line) for line in trace.open()]
    total = sum(len(r["prompt"]) for r in rows)
    chains, unique_blocks = block_chains(rows)
    # Plus one partial block per running request and the null block.
    ideal = replay(rows, unique_blocks + in_flight + 2, in_flight)
    ideal_hit = sum(ideal)
    print(
        f"{trace.name}: {len(rows)} requests, {total:,} prompt tokens, "
        f"about {unique_blocks:,} distinct blocks, {in_flight} in flight"
    )
    print(f"never-evict cache: hit rate {ideal_hit / total:.1%}\n")

    # Returning turns only: how much of the context they already had survived.
    turns = [i for i, r in enumerate(rows) if r["turn"] > 0]
    gaps = sorted(rows[i]["gap"] for i in turns) or [0.0]
    edges = [gaps[len(gaps) // 3], gaps[2 * len(gaps) // 3]]
    print(
        f"gap buckets for returning turns: <{edges[0]:.0f}s, "
        f"{edges[0]:.0f}-{edges[1]:.0f}s, >{edges[1]:.0f}s"
    )
    print(
        "vllm = the real KVCacheManager (LRU); model = `simulate` with LRU, "
        "which should match it; belady = furthest next use\n"
    )
    print(
        f"{'cache':>6} {'policy':>7} {'hit rate':>9} {'of ideal':>9} "
        f"{'recomputed':>12}   resumed context kept, by gap"
    )
    for frac in sizes:
        n = max(int(unique_blocks * frac), 64)
        for policy in policies:
            hits = (
                replay(rows, n, in_flight)
                if policy == "vllm"
                else simulate(
                    rows, chains, n, in_flight, "lru" if policy == "model" else policy
                )
            )
            kept = []
            for lo, hi in ((-1, edges[0]), (edges[0], edges[1]), (edges[1], 1e18)):
                idx = [i for i in turns if lo < rows[i]["gap"] <= hi]
                kept.append(
                    sum(hits[i] for i in idx) / max(sum(ideal[i] for i in idx), 1)
                )
            print(
                f"{frac:>6.0%} {policy:>7} {sum(hits) / total:>9.1%} "
                f"{sum(hits) / ideal_hit:>9.1%} {ideal_hit - sum(hits):>12,}   "
                + "  ".join(f"{k:6.1%}" for k in kept),
                flush=True,
            )


def selftest() -> None:
    rng = random.Random(0)
    a = [rng.randrange(1000, 9000) for _ in range(10 * BLOCK)]
    b = [rng.randrange(1000, 9000) for _ in range(10 * BLOCK)]
    row = lambda p, t: dict(
        t=t,
        session="x",
        turn=t,
        gap=1,
        prompt=p,  # noqa: E731
        output=[7] * 3,
    )
    # Same prompt twice in a big cache: the second one hits all full blocks
    # except the block holding the last prompt token, which vLLM recomputes.
    assert replay([row(a, 0), row(a, 1)], 100, 1) == [0, 9 * BLOCK]
    # A 12-block cache cannot keep `a` while `b` runs, so LRU evicts it.
    assert replay([row(a, 0), row(b, 1), row(a, 2)], 12, 1)[2] == 0
    # The model must reproduce vLLM's LRU hit for hit, under real pressure.
    rows = gen(dict(PRESETS["fanout"], sessions=6), seed=1)
    chains, n = block_chains(rows)
    for size in (n // 6, n // 3):
        vllm = replay(rows, size, 4)
        assert simulate(rows, chains, size, 4, "lru") == vllm, size
        assert sum(simulate(rows, chains, size, 4, "belady")) >= sum(vllm), size
    print("selftest ok")


def main() -> None:
    init_none_hash(sha256)
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--preset", choices=PRESETS, default="agent")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--mooncake", type=Path, help="convert this trace instead")
    g.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("trace", type=Path)
    r.add_argument(
        "--sizes", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.2, 0.4]
    )
    r.add_argument("--in-flight", type=int, default=16)
    r.add_argument(
        "--policies", nargs="+", default=["vllm", "model", "2q", "hint", "belady"]
    )
    sub.add_parser("selftest")
    args = ap.parse_args()
    if args.cmd == "gen":
        rows = (
            mooncake(args.mooncake)
            if args.mooncake
            else gen(PRESETS[args.preset], args.seed)
        )
        with args.out.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(
            f"{args.out}: {len(rows)} requests, "
            f"{sum(len(r['prompt']) for r in rows):,} prompt tokens"
        )
    elif args.cmd == "run":
        run(args.trace, args.sizes, args.in_flight, args.policies)
    else:
        selftest()


if __name__ == "__main__":
    main()
