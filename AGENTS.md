# AGENTS.md

Six standalone Strands Agents memory demos (blog and talk series). Each numbered folder runs on its own.

## Layout

- `01-key-value-memory-demo/` to `06-reasoning-memory-demo/`: one demo per folder with its own `README.md`, `requirements.txt` and `.env.example`.
- `01`, `02`, `04` have CDK infra in `infra/` (native CloudFormation, `deploy.sh`). `03`, `05`, `06` need Neo4j (Desktop or Aura).
- Demo 07 (hybrid memory) is planned and not in the repo.

## Commands

```bash
cd 0N-<demo>-memory-demo        # see the folder's README for the exact script
uv venv && uv pip install -r requirements.txt
cp .env.example .env            # fill in the keys listed there
uv run python <script>.py
```

## Conventions

- Python 3.12+. Pin exact versions in each `requirements.txt` and `infra/requirements.txt`.
- No Docker, no account IDs or real profile names in code or docs. Use `CDK_DEFAULT_ACCOUNT` or `<account-id>`.
- CDK: `RemovalPolicy.DESTROY` on sample resources, private buckets with TLS only, no `*` IAM actions.
- Strands doc links point to `https://strandsagents.com/docs/user-guide/sdk/...`.
- Keep each README runnable top to bottom. Update this file in the same change when commands, layout or pins change.

## Current state

- Flight searches use the Duffel sandbox and fall back to `fallback_offers.json` when the live call fails. The fallback only serves offers whose departure date matches the query; offline 2027 searches raise instead of returning 2026 flights. Re-capture to cover 2027 dates.
- Demo 04 mechanism C creates its AgentCore Memory through CloudFormation (`AWS::BedrockAgentCore::Memory`). Stacks built with the old custom-resource Lambdas must be destroyed before redeploying.
