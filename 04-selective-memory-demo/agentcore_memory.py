"""Mechanism C, Amazon Bedrock AgentCore Memory: managed selective memory.

The fully managed version of what this demo builds by hand. The agent uses the
SAME native Strands `MemoryManager` as mechanisms A and B; only the stores change.
`create_stores()` returns one `AgentCoreMemoryStore` per built-in strategy
namespace (official integration, `bedrock_agentcore...strands.memorystore`). One
store is the writer: it sends the raw turns to AgentCore (create_event), and
AgentCore's built-in strategies decide what is worth keeping, extract it, embed
it, and index it per memory type:

  | Strategy (this demo's name) | Type            | What it extracts            |
  |------------------------------|-----------------|------------------------------|
  | facts                        | SEMANTIC        | durable facts                |
  | preferences                  | USER_PREFERENCE | likes/dislikes               |
  | tripSummary                  | SUMMARIZATION   | rolling session summary      |
  | episodes                     | EPISODIC        | event episodes (reflection)  |

Extraction is asynchronous, records become retrievable seconds after the
event is written (measured ~1 min in this demo; the tests poll and report the
real number, because AWS publishes none).

Self-provisioning (series rule): ensure_memory() creates the memory with all
four strategies if it doesn't exist. Real API facts verified live 2026-07-16:
  - episodicMemoryStrategy REQUIRES reflectionConfiguration namespaces -
    a bare {'name': ...} fails with a blank ValidationException.
  - DeleteMemory fails while status is CREATING, wait for ACTIVE first.
The store does not provision anything, and it recalls only from the namespace
the strategy writes to, so create_stores() reads the namespaces back from the
memory instead of hardcoding them (works for a memory created here or by infra/).
"""

import asyncio
import os
import threading
import time

import boto3
from strands.memory import IntervalTrigger

from bedrock_agentcore.memory.integrations.strands.memorystore import create_agentcore_memory_stores

MEMORY_NAME = os.getenv("AGENTCORE_MEMORY_NAME", "SelectiveMemoryDemo")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

# Per-strategy recall threshold (the managed equivalent of tightening a prompt).
MIN_SCORE = {"facts": 0.3, "preferences": 0.3, "tripSummary": 0.5, "episodes": 0.5}

_session = None


def _aws():
    global _session
    if _session is None:
        profile = os.getenv("AWS_PROFILE")
        _session = boto3.Session(profile_name=profile) if profile else boto3.Session()
    return _session


def control():
    return _aws().client("bedrock-agentcore-control", region_name=AWS_REGION)


def ensure_memory() -> dict:
    """Create the demo memory with the 4 built-in strategies if missing; return
    {'memory_id', 'strategy_ids': {name: id}, 'namespaces': {name: template}} once ACTIVE."""
    ctrl = control()
    memory = None
    for m in ctrl.list_memories(maxResults=50).get("memories", []):
        if m["id"].startswith(MEMORY_NAME + "-"):
            memory = m
            break

    if memory is None:
        resp = ctrl.create_memory(
            name=MEMORY_NAME,
            description="Selective-memory demo, the 4 built-in strategies",
            eventExpiryDuration=7,
            memoryStrategies=[
                # Each strategy declares the namespace the matching AgentCoreMemoryStore
                # recalls from. {actorId}/{sessionId} are the only placeholders the store resolves.
                {"semanticMemoryStrategy": {
                    "name": "facts",
                    "namespaceTemplates": ["/facts/{actorId}/"]}},
                {"userPreferenceMemoryStrategy": {
                    "name": "preferences",
                    "namespaceTemplates": ["/preferences/{actorId}/"]}},
                {"summaryMemoryStrategy": {
                    "name": "tripSummary",
                    "namespaceTemplates": ["/summaries/{actorId}/{sessionId}/"]}},
                {"episodicMemoryStrategy": {
                    "name": "episodes",
                    "namespaceTemplates": ["/episodes/{actorId}/{sessionId}/"],
                    # Reflection namespace must be a hierarchical prefix of the
                    # episodic namespace (verified live: CreateMemory rejects
                    # otherwise). Keep it under the same /episodes/ root.
                    "reflectionConfiguration": {
                        "namespaceTemplates": ["/episodes/{actorId}/{sessionId}/"]},
                }},
            ],
        )
        memory = resp["memory"]
        print(f"  created AgentCore memory {memory['id']}")

    # Wait until ACTIVE (a memory in CREATING accepts no events and can't be deleted).
    for _ in range(60):
        detail = ctrl.get_memory(memoryId=memory["id"])["memory"]
        if detail["status"] == "ACTIVE":
            break
        threading.Event().wait(10)
    else:
        raise TimeoutError(f"memory {memory['id']} not ACTIVE after 10 min")

    strategies = detail.get("strategies", [])
    return {
        "memory_id": detail["id"],
        "strategy_ids": {s["name"]: s["strategyId"] for s in strategies},
        "namespaces": {s["name"]: _namespace(s) for s in strategies},
    }


def _namespace(strategy: dict) -> str:
    """The strategy's namespace with {memoryStrategyId} filled in (infra/ uses AWS defaults)."""
    template = (strategy.get("namespaceTemplates") or strategy.get("namespaces"))[0]
    for token in ("{memoryStrategyId}", "{strategyId}"):
        template = template.replace(token, strategy["strategyId"])
    return template


def create_stores(info: dict, actor_id: str, session_id: str) -> list:
    """One AgentCoreMemoryStore per strategy, for a native Strands MemoryManager.

    `facts` is the single writer: it sends every turn (IntervalTrigger(turns=1)) as a
    raw event; AgentCore extracts server-side into all four namespaces.
    """
    return create_agentcore_memory_stores(
        memory_id=info["memory_id"],
        actor_id=actor_id,
        session_id=session_id,
        namespaces=[
            {"name": name, "namespace": ns, "max_search_results": 10,
             "min_score": MIN_SCORE.get(name, 0.3), "writable": name == "facts"}
            for name, ns in info["namespaces"].items()
        ],
        extraction={"cadence": IntervalTrigger(turns=1)},
        region_name=AWS_REGION,
        boto3_session=_aws(),
    )


async def read_stores(stores: list, query: str) -> dict[str, list[str]]:
    """Recall from every store through the native MemoryStore.search API."""
    results = await asyncio.gather(*(s.search(query) for s in stores))
    return {s.name: [e.content for e in entries] for s, entries in zip(stores, results)}


async def wait_for_extraction(store, query: str, expect_min: int = 1,
                              timeout_s: int = 300) -> float | None:
    """Poll one store until AgentCore's async extraction surfaces records.

    Returns the lag in seconds (the number AWS doesn't publish), or None if
    extraction has not surfaced records before the timeout.
    """
    start = time.time()
    while time.time() - start < timeout_s:
        if len(await store.search(query)) >= expect_min:
            return time.time() - start
        await asyncio.sleep(10)
    return None


async def wait_until_stable(read_fn, score_fn, rounds: int = 12, interval_s: int = 10):
    """Waiter for AgentCore's asynchronous extraction: the four strategies land at
    different times, so re-read and re-score until the score stops improving (or a
    cap is hit), then return the best (text, per_namespace, score) seen.

    Blocking waits belong here, in the infrastructure helper (like a boto3 waiter),
    not inline in demo code.
    """
    text, per = await read_fn()
    best = score_fn(text)
    best_text, best_per = text, per
    for _ in range(rounds):
        if best["kept"] >= best["kept_of"]:
            break
        await asyncio.sleep(interval_s)
        text, per = await read_fn()
        s = score_fn(text)
        if s["kept"] > best["kept"]:
            best, best_text, best_per = s, text, per
    return best, best_text, best_per
