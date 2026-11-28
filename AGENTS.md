# Codex instructions

Read [`docs/AI_WORKFLOW.md`](docs/AI_WORKFLOW.md) for shared repository rules and workflow. Keep this file for Codex-specific instructions only.

- Critical invariants: preserve valid `company_id` scoping on ERP requests, never invent financial/inventory values, and require explicit human confirmation before write operations.
- Use the repository's Windows virtual environment for Python commands: `.venv\Scripts\python.exe` and `.venv\Scripts\ruff.exe`.
- For architecture exploration, use CodeGraph if its MCP or CLI is available; if unavailable, continue with targeted source searches rather than blocking.
- For Codex sessions only: do not run tests unless the user asks for verification or the change requires it under the shared workflow.
- Keep plans proportional: plan first for complex or cross-module work; make a focused change directly for small, clear tasks.
