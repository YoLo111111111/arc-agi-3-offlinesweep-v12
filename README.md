# ARC-AGI-3 OfflineSweep v12

Deterministic offline ARC-AGI-3 agent based on the official ARC-AGI-3 Agents starter repository.

## Submission Summary

- Competition: ARC Prize 2026 ARC-AGI-3
- Agent name: `offlinesweep`
- System nickname: `OfflineSweep v12`
- External APIs: none
- Internet required at inference time: no
- Local public-environment score: `13.965079365079363`
- Local public levels completed: `30/183`

## Solution Description

`OfflineSweep` is a deterministic portfolio agent. It uses local game state exposed by the official offline SDK, available actions, sprite metadata, simulator lookahead, and a small set of symbolic planners for public ARC-AGI-3 environment families.

The current portfolio includes:

- Symbolic assignment planning for `sb26`
- Rewrite-rule planning for `tr87`
- Paint-canvas planning for `cd82`
- Sokoban-style attachment planning for `wa30`
- Mirror-pair BFS planning for `m0r0`
- Spell-grid scripted planning for early `sc25` levels
- Deterministic lookahead and fallback action sweep for other games

The agent is intentionally offline-only and does not call LLM APIs, hosted models, web services, or external data sources during evaluation.

## Reproduce The Run

Install dependencies with the official project tooling:

```bash
uv sync
```

Run all available local offline environments:

```bash
OPERATION_MODE=offline \
ARC_AGENT_MAX_ACTIONS=220 \
uv run main.py --agent=offlinesweep --tags=offlinesweep-v12
```

Run a single environment smoke test:

```bash
OPERATION_MODE=offline \
ARC_AGENT_MAX_ACTIONS=220 \
uv run main.py --agent=offlinesweep --game=sc25 --tags=offlinesweep-v12-smoke
```

For official online scoring, configure the ARC-AGI-3 API key/environment as required by the official competition instructions, then run:

```bash
ARC_AGENT_MAX_ACTIONS=220 \
uv run main.py --agent=offlinesweep --tags=offlinesweep-v12
```

The command prints a scorecard URL when the online ARC service accepts the run.

## Files Of Interest

- `agents/templates/offline_sweep_agent.py`: agent implementation
- `agents/__init__.py`: registers `offlinesweep`
- `main.py`: official starter entrypoint

## Reproducibility Notes

The submitted policy is deterministic and has no training phase. The public local score was produced on the local official environment bundle available at submission-prep time.
