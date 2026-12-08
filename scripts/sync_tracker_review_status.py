"""Sync AI Agent Tracker 'Progres' column to 'Siap Review' for manifest-ready cases."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

DEFAULT_SPREADSHEET_ID = "1v1kXW40DJiVkTo_c_TeDoxLNNhY2yzzV9x9tcTCX-5w"
DEFAULT_TAB = "AI Agent Tracker"
DEFAULT_MANIFEST_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "fallback_tool_manifest.json"
)
WIB = timezone(timedelta(hours=7))
READY_PREFIX = "sudah ada tool:"
BLOCKER_MARKER = "kendala:"
TOOL_RE = re.compile(r"\b[a-z][a-z0-9_]*_[a-z0-9_]+\b")


@dataclass(frozen=True)
class CandidateUpdate:
    row_number: int
    case_id: str
    current_progress: str
    tools: tuple[str, ...]


def load_manifest_tools(manifest_path: Path) -> set[str]:
    """Return the set of tool names declared in fallback_tool_manifest.json."""
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    tools = payload.get("tools", payload) if isinstance(payload, dict) else payload
    if isinstance(tools, list):
        return {
            str(item.get("name") or item.get("tool_name") or "").strip()
            for item in tools
            if isinstance(item, dict) and (item.get("name") or item.get("tool_name"))
        }
    if isinstance(tools, dict):
        return {str(name).strip() for name in tools}
    raise ValueError(f"Unsupported manifest format in {manifest_path}")


def extract_declared_tools(detail: str) -> tuple[str, ...]:
    """Extract tool names listed after 'Sudah ada tool:' (before any parenthetical note)."""
    stripped = detail.strip()
    if not stripped.lower().startswith(READY_PREFIX):
        return ()
    body = stripped[len(READY_PREFIX) :].split("(", 1)[0]
    return tuple(TOOL_RE.findall(body))


def resolve_gsheets_bin() -> str:
    """Resolve the gsheets executable across PATH and common Windows locations."""
    found = shutil.which("gsheets")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "gsheets.exe"
    if candidate.exists():
        return str(candidate)
    raise FileNotFoundError("gsheets CLI not found on PATH.")


def run_gsheets(args: list[str]) -> str:
    """Execute a gsheets CLI command and return stdout."""
    cmd = [resolve_gsheets_bin(), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"gsheets {' '.join(args)} failed: {detail}")
    return proc.stdout


def evaluate_rows(
    rows: list[list[str]],
    manifest_tools: set[str],
) -> tuple[list[CandidateUpdate], dict[str, list[str]]]:
    """Classify tracker rows into promotable updates and skip buckets."""
    updates: list[CandidateUpdate] = []
    skipped: dict[str, list[str]] = {
        "already_done_or_review": [],
        "perlu_revisi": [],
        "terhambat": [],
        "has_kendala": [],
        "not_ready_or_empty": [],
        "missing_in_manifest": [],
    }

    for idx, row in enumerate(rows[1:], start=2):
        padded = row + [""] * max(0, 13 - len(row))
        case_id = str(padded[0]).strip()
        if not case_id:
            continue
        is_done = str(padded[3]).strip().upper() == "TRUE"
        progress = str(padded[4]).strip()
        detail = str(padded[7]).strip()
        status_review = str(padded[10]).strip()
        category = str(padded[11]).strip()
        feedback = str(padded[12]).strip()

        if is_done or progress == "Siap Review":
            skipped["already_done_or_review"].append(case_id)
            continue
        if progress == "Perlu Revisi" or status_review == "Perlu Revisi":
            note_parts = [part for part in (category, feedback) if part]
            summary = f"{case_id} ({' - '.join(note_parts)})" if note_parts else case_id
            skipped["perlu_revisi"].append(summary)
            continue
        if progress == "Terhambat":
            skipped["terhambat"].append(case_id)
            continue
        if BLOCKER_MARKER in detail.lower():
            skipped["has_kendala"].append(case_id)
            continue

        tools = extract_declared_tools(detail)
        if not tools:
            skipped["not_ready_or_empty"].append(case_id)
            continue

        missing = [tool for tool in tools if tool not in manifest_tools]
        if missing:
            skipped["missing_in_manifest"].append(f"{case_id} ({', '.join(missing)})")
            continue

        updates.append(
            CandidateUpdate(
                row_number=idx,
                case_id=case_id,
                current_progress=progress,
                tools=tools,
            )
        )

    return updates, skipped


def apply_updates(
    spreadsheet_id: str,
    tab: str,
    updates: list[CandidateUpdate],
    timestamp: str,
) -> None:
    """Write 'Siap Review' to column E and timestamp to column I via gsheets batch."""
    if not updates:
        return

    ops = []
    for item in updates:
        ops.append(
            {
                "op": "write",
                "range": f"'{tab}'!E{item.row_number}",
                "data": [["Siap Review"]],
            }
        )
        ops.append(
            {
                "op": "write",
                "range": f"'{tab}'!I{item.row_number}",
                "data": [[timestamp]],
            }
        )

    fd, tmp_path = tempfile.mkstemp(prefix="tracker_sync_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(ops, handle, ensure_ascii=False, indent=2)
        run_gsheets(["mutate", "batch", spreadsheet_id, "-f", tmp_path])
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Promote AI Agent Tracker cases to 'Siap Review' when all declared "
            "tools exist in fallback_tool_manifest.json and no 'kendala:' is present."
        )
    )
    parser.add_argument("--spreadsheet-id", default=DEFAULT_SPREADSHEET_ID)
    parser.add_argument("--tab", default=DEFAULT_TAB)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write changes to Google Sheets. Without this flag, runs in dry-run mode.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest_tools = load_manifest_tools(args.manifest)
    raw = run_gsheets(["readonly", "read", args.spreadsheet_id, f"'{args.tab}'!A1:M500", "--json"])
    rows = json.loads(raw)
    updates, skipped = evaluate_rows(rows, manifest_tools)

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"[{mode}] Manifest tools: {len(manifest_tools)} | Promotable cases: {len(updates)}")
    for item in updates:
        print(
            f"  - row {item.row_number:>3}: {item.case_id} "
            f"({item.current_progress or '<empty>'} -> Siap Review) "
            f"[{', '.join(item.tools)}]"
        )

    print("Skipped summary:")
    for reason, items in skipped.items():
        print(f"  - {reason}: {len(items)}")
        if reason in {"perlu_revisi", "has_kendala", "missing_in_manifest"} and items:
            print(f"      {', '.join(items)}")

    if args.apply and updates:
        timestamp = datetime.now(WIB).strftime("%Y-%m-%d %H:%M")
        apply_updates(args.spreadsheet_id, args.tab, updates, timestamp)
        print(f"Updated {len(updates)} rows at {timestamp} WIB.")
    elif not args.apply and updates:
        print("Re-run with --apply to write these updates to Google Sheets.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
