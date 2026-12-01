# AI coding workflow

Shared guidance for Codex and Antigravity. Keep this file focused on rules that apply to both agents; keep product-specific behavior in the root `AGENTS.md` and `GEMINI.md` entry points.

## Start with the task

- State the goal, relevant context, constraints, and what counts as done.
- For complex or ambiguous changes, explore the relevant code first, write a short plan, then implement.
- Keep exploration scoped. Prefer CodeGraph for call paths and impact when available; otherwise use targeted `rg` searches and read only relevant files.
- Do not reread source already returned by CodeGraph unless more context is needed.

## Repository rules

- Follow the LangGraph state immutability, Pydantic validation, and async ERP client conventions in the codebase.
- Every ERP tool request must preserve valid `company_id` scoping. Never invent financial or inventory values; ground them in tool results or explicit calculations.
- Write operations require explicit human confirmation before dispatch.
- Preserve existing docstrings, module headers, and `TASK-*` tags.
- See `docs/ARCHITECTURE_MAP.md` for architecture and `app/agents/fastprint_erp/schemas.py` for tool contracts. Treat source code as authoritative when documentation conflicts.

## Verify changes

- Run focused checks for the changed behavior and inspect the diff before finishing.
- Run the full suite when shared behavior changes or the user requests it: `.venv\Scripts\python.exe -m unittest discover tests`.
- Run lint when Python code changes: `.venv\Scripts\ruff.exe check app cli.py scripts tests`.
- Report checks that were run and any that were not run. Do not claim verification that did not happen.

## Keep context and workflow efficient

- Load only task-relevant docs and tools. MCP is for live data or actions outside this repository; do not invoke it for ordinary local code edits.
- Turn a workflow into a skill only after it repeats and its steps and expected output are stable. Keep each skill focused on one job.
- Use one session per coherent task. Compact at milestones in long sessions; fork only to explore genuinely different implementation options.
- Use parallel agents only for independent, bounded tasks where the coordination cost is justified.
