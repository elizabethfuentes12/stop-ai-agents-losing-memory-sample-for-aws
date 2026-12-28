# AGENTS.md

Six independent memory-pattern demos (`01-` to `06-`) for Strands Agents in Python. Each folder has its own `requirements.txt`, `.env.example` and README; there is no root package. Teaching order and the demo table are in `README.md`. Python 3.9+ per the READMEs.

Pins: `04-selective-memory-demo/requirements.txt` pins exactly (`strands-agents[openai]==1.69.0`, `bedrock-agentcore==1.30.0`, `boto3==1.45.0`). The other demos use `>=` floors (for example `strands-agents[openai]>=1.56.0`).

## Commands

No offline test suite and no CI workflow exist in this repo. The test scripts call live models and cost tokens; they need keys in `.env`.

```bash
cd 01-key-value-memory-demo                      # any demo folder
uv venv && uv pip install -r requirements.txt    # or: python3 -m venv .venv && pip install -r requirements.txt
cp .env.example .env                             # fill in the keys it names
uv run python test_key_value_memory.py           # live run
```

Entry points per demo (run from that folder, with `uv run python`):

- 01 `test_key_value_memory.py`
- 02 `test_vector_memory.py`
- 03 `test_graph_memory.py`, `chat_graph.py`, `chat_semantic.py`
- 04 `test_selective_memory.py`, `chat_single_store.py`, `chat_typed_stores.py`, `chat_agentcore.py`
- 05 `test_memory_hygiene.py`, `chat_graph.py`, `chat_no_graph.py`
- 06 `test_reasoning_memory.py`, `chat_test.py --flat` or `--graph`

03, 05 and 06 also need a running Neo4j (5.18.1+ or Aura); the connection values go in `.env`.

Syntax check that needs no keys:

```bash
python -m py_compile $(git ls-files '*.py')
```

Deploy (01, 02, 04 only). This creates AWS resources and costs money; ask first:

```bash
cd 02-vector-memory-demo/infra && ./deploy.sh    # bootstrap + cdk deploy --require-approval never
cdk destroy                                      # run from the same infra folder to tear down
```

Chart and architecture PNGs: `images/generate_*.py` write to the current directory, so run them from `images/`:

```bash
cd 03-graph-memory-demo/images && uv run python generate_chart.py
```

## Gotchas

- Each demo's `test_<name>.py` is the runnable mirror of `test_<name>.ipynb`. Change both in the same edit.
- `flights_api.py` and `weather_api.py` are identical copies in 01, 03, 04, 05 and 06: keep them identical. `fallback_offers.json` matches in 01, 03, 04 and 06; 05's copy differs, so check it before syncing.
- The READMEs embed the PNGs in `images/`, and the `generate_*.py` scripts overwrite them. Regenerate only when the chart itself changes.
- `deploy.sh` writes stack outputs into `.env` (via `write_env.py`) and creates `cdk-outputs.json` in `infra/`. Both are git-ignored; keep them that way.
- Demo 06 creates its own Neo4j database `reasoningdemo`. `teardown_database()` drops it only after a name check. Keep that guard, and never point the demo at a shared database.
- Demo 04 writes to AgentCore memory and DynamoDB tables that expire or need manual deletion; the README lists the delete commands.

## Conventions

- Keep the demos self-contained: no imports across demo folders, no root-level shared module.
- Keep each demo's README commands runnable as written. A renamed script or flag must change in the README in the same edit.

## Boundaries

- Always: run `python -m py_compile` on the Python you changed, and run the affected demo's test script when keys are available.
- Ask first: deploying any `infra/` stack; adding or changing a dependency or version pin; changing a demo's model provider.
- Never: commit `.env`, `cdk-outputs.json`, API keys, AWS account IDs, ARNs or profile names; add Docker to an infra app (the deploy scripts say none is needed); hand-edit generated PNGs.
