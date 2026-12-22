# Autonomous Engineering System — OpenCode Starter

A starter configuration for a multi-agent software engineering team using OpenCode.

## Agents

| Agent | Model | Mode | Responsibility |
|---|---|---|---|
| Orchestrator | `opencode/deepseek-v4.1-flash-free` | Primary | Coordinates the workflow |
| Planner | `opencode/deepseek-v4.1-flash-free` | Subagent | Requirements and architecture |
| Developer | `opencode/mimo-v2.6-flash-free` | Subagent | Implementation and bug fixes |
| Tester | `opencode/nemotron-3.5-lightning-free` | Subagent | Test design and execution |
| Evaluator | `opencode/nemotron-3.5-super-vl-free` | Subagent | Independent review |

These are initial model assignments based on the model IDs selected in the user's OpenCode model picker. They are not benchmark claims. Free model availability, limits, and provider terms may change.

## Installation

1. Back up any existing `.opencode/agents/` files and `opencode.jsonc` in your target project.
2. Extract this archive.
3. Copy `.opencode/`, `AGENTS.md`, and `opencode.jsonc` into the root of your `autonomous-engineering-system` project.
4. If `opencode.jsonc` already exists, merge the `default_agent` setting instead of overwriting it.
5. Restart or reload OpenCode.
6. Select the `orchestrator` agent and confirm the specialist agents appear.

## First smoke test

Ask the orchestrator:

> Use the planner to create a short plan for a tiny command-line notes app. Do not implement anything yet. Return the planner's report and explain the next step.

This tests whether the primary agent can discover and invoke the planner. Then test the developer, tester, and evaluator separately on a disposable sample project before trusting the workflow on important files.

## Important limitations

- OpenCode subagents run in separate child sessions with fresh context. The orchestrator must pass relevant context explicitly.
- Subagents run in the background and report back when idle.
- The permission settings are tool-level guardrails, not an operating-system sandbox.
- Shell commands marked `ask` require approval when OpenCode prompts.
- The tester is allowed to edit only `tests/**` and `logs/**` through its edit permission rules.
- Free hosted model endpoints may impose rate limits, change availability, or have provider-specific data policies. Do not send secrets or confidential data without checking those terms.
- Model context windows are maximum supported capacities, not a recommendation to fill every request with the entire repository.

## Next development stage

After verifying the agent definitions, build the durable workflow layer: task records, shared report schemas, project state, retry policy, and acceptance gates.
