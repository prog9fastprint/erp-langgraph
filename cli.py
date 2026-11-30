"""
Interactive CLI Runner for FastPrint ERP LangGraph Agent (Framework V2).
Uses the 3-node StateGraph pipeline (prepare_context -> agent -> execute_tools).
Provides real-time interactive animated spinner and step/tool execution feedback.
Run with: python cli.py
"""
import asyncio
import sys
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

from app.agents import register_default_agents
from app.core.config import _is_test_runtime, settings
from app.framework.graph.checkpointer import CheckpointerFactory
from app.framework.graph.engine import astream_agent_events
from app.framework.registry import AgentRegistry
from app.services.llm import clean_model_display_name


class LiveStepSpinner:
    """
    Terminal spinner providing live animated progress and step-by-step node execution feedback.
    Uses ANSI colors and symbols. Gracefully degrades on non-interactive environments (pipes/mocks).
    """
    FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

    NODE_METADATA = {
        "prepare_context": ("Context", "Menyiapkan konteks & kandidat tool"),
        "agent": ("Agent", "Menganalisis query & memilih tool ERP"),
        "execute_tools": ("Tools", "Menghubungi backend ERP Django"),
    }

    def __init__(
        self,
        initial_msg: str = "Memulai pipeline Agent V2...",
        model_name: Optional[str] = None,
    ):
        self.msg = initial_msg
        self.running = False
        self.is_tty = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
        self.start_time = time.time()
        self.node_start_time = time.time()
        self.lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None
        self.model_name = model_name or settings.V2_AGENT_MODEL
        self.clean_model = clean_model_display_name(self.model_name)

    def set_model(self, model_name: Optional[str]) -> None:
        if model_name:
            with self.lock:
                self.model_name = model_name
                self.clean_model = clean_model_display_name(model_name)

    def start(self) -> "LiveStepSpinner":
        self.start_time = time.time()
        self.node_start_time = time.time()
        if not self.is_tty:
            return self
        self.running = True
        self.thread = threading.Thread(target=self._spin_loop, daemon=True)
        self.thread.start()
        return self

    def _spin_loop(self):
        idx = 0
        while self.running:
            with self.lock:
                elapsed = time.time() - self.node_start_time
                frame = self.FRAMES[idx % len(self.FRAMES)]
                model_tag = f"\033[35m[{self.clean_model}]\033[0m " if self.clean_model else ""
                text = f"\r\033[K\033[36m{frame}\033[0m {model_tag}{self.msg} \033[90m({elapsed:.1f}s)\033[0m"
                sys.stdout.write(text)
                sys.stdout.flush()
            time.sleep(0.08)
            idx += 1

    def on_event(self, event_type: str, payload: Dict[str, Any]) -> None:
        if event_type == "step":
            node_name = payload.get("node") or "step"
            if payload.get("model"):
                self.set_model(payload["model"])
            elapsed = time.time() - self.node_start_time
            node_title = self.NODE_METADATA.get(node_name, (node_name.capitalize(), node_name))[0]
            with self.lock:
                if self.is_tty:
                    sys.stdout.write(
                        f"\r\033[K\033[32m✔\033[0m \033[1m[{node_title}]\033[0m Selesai \033[90m({elapsed:.1f}s)\033[0m\n"
                    )
                    sys.stdout.flush()
                self.node_start_time = time.time()
                self.msg = "Melanjutkan langkah berikutnya..."
        elif event_type == "tool_end":
            tool_name = payload.get("tool") or "tool"
            status_val = payload.get("status") or "success"
            count = payload.get("records_found", 0)
            icon = "\033[32m✔\033[0m" if status_val == "success" else "\033[31m✖\033[0m"
            with self.lock:
                if self.is_tty:
                    sys.stdout.write(
                        f"\r\033[K{icon} \033[1m[Tool:{tool_name}]\033[0m {status_val} ({count} data)\n"
                    )
                    sys.stdout.flush()

    def stop(self) -> float:
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        total_time = time.time() - self.start_time
        if self.is_tty:
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()
        return total_time


_CLI_REGISTRY: Optional[AgentRegistry] = None
_CLI_CHECKPOINTER: Optional[CheckpointerFactory] = None


def _get_cli_runtime():
    global _CLI_REGISTRY, _CLI_CHECKPOINTER
    if _CLI_REGISTRY is None:
        _CLI_REGISTRY = register_default_agents(AgentRegistry())
    if _CLI_CHECKPOINTER is None:
        _CLI_CHECKPOINTER = CheckpointerFactory(
            settings.CHECKPOINT_DB_URL,
            test_runtime=_is_test_runtime(),
            max_threads=settings.MAX_CHECKPOINT_THREADS,
        )
    return _CLI_REGISTRY, _CLI_CHECKPOINTER


_DEFAULT_LOCAL_ROLES = ("admin",)


def run_agent_sync(
    *,
    user_query: str,
    user_token: Optional[str] = None,
    company_id: int = 1,
    thread_id: Optional[str] = None,
    company_id_explicit: bool = False,
    history: Optional[List[Dict[str, str]]] = None,
    on_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    user_roles: tuple[str, ...] = _DEFAULT_LOCAL_ROLES,
) -> Dict[str, Any]:
    """Run the V2 FastPrint agent synchronously for interactive CLI sessions."""
    registry, checkpointer = _get_cli_runtime()
    spec = registry.get(settings.DEFAULT_AGENT_ID)
    user_context: Dict[str, Any] = {
        "user_token": user_token,
        "company_id": company_id,
        "company_id_explicit": company_id_explicit,
        "authorized_company_ids": [company_id],
        "user_roles": list(user_roles),
    }

    async def _execute() -> Dict[str, Any]:
        final_state: Dict[str, Any] = {}
        async for event_type, payload in astream_agent_events(
            spec=spec,
            query=user_query,
            user_context=user_context,
            history=history,
            thread_id=thread_id,
            checkpointer=checkpointer,
        ):
            if on_event is not None:
                on_event(event_type, payload)
            if event_type == "complete":
                final_state = payload
            elif event_type == "error":
                final_state = {
                    "final_answer": None,
                    "verification_status": "ERROR",
                    "error_message": payload.get("detail", "Unknown error"),
                }
        return final_state

    return asyncio.run(_execute())


def main():
    print("=" * 68)
    print("🤖 FastPrint ERP — LangGraph StateGraph Assistant CLI")
    print("=" * 68)

    provider = settings.V2_AGENT_PROVIDER
    model_name = settings.V2_AGENT_MODEL
    print("• Pipeline     : Agent Framework V2 (PrepareContext -> Agent -> ExecuteTools)")
    print(f"• LLM Provider : {provider.upper()} ({model_name})")
    print(f"• ERP Base URL : {settings.ERP_BASE_URL}")
    print(f"• Default Co.  : ID {settings.DEFAULT_COMPANY_ID}")
    print("• Perintah     : 'exit', 'quit', 'q'   -> Keluar dari sesi")
    print("                 'new', 'reset'         -> Mulai thread percakapan baru")
    print("                 'undo', '/undo'        -> Batalkan (revert) pesan/turn terakhir")
    print("                 'co <id>'              -> Ubah Company ID aktif")
    print("                 'token <jwt>'          -> Set user token JWT (atau 'token clear')")
    print("                 'roles <izin ...>'     -> Set izin lokal (default: admin, 'roles clear' untuk kosong)")
    print("                 'verbose'              -> Toggle rincian eksekusi pipeline")
    print("-" * 68)

    current_company_id = settings.DEFAULT_COMPANY_ID
    current_roles = _DEFAULT_LOCAL_ROLES
    current_token: Optional[str] = settings.ERP_API_TOKEN
    session_id = f"cli_{uuid.uuid4().hex[:8]}"
    history: List[Dict[str, str]] = []
    verbose = False
    company_explicit_pending = False

    while True:
        try:
            prompt_label = f"\nUser [Co:{current_company_id}] > "
            user_input = input(prompt_label).strip()
            if not user_input:
                continue

            cmd_lower = user_input.lower()
            if cmd_lower in ("exit", "quit", "q"):
                print("\nSampai jumpa! Sesi CLI diakhiri.")
                break

            if cmd_lower in ("new", "reset"):
                session_id = f"cli_{uuid.uuid4().hex[:8]}"
                history.clear()
                print(f"\n✨ Sesi percakapan di-reset. Thread ID baru: {session_id}")
                continue

            if cmd_lower in ("undo", "/undo"):
                if len(history) >= 2:
                    history.pop()
                    undone_prompt = history.pop().get("content", "")
                    session_id = f"cli_{uuid.uuid4().hex[:8]}"
                    snippet = (
                        f' ("{undone_prompt[:35]}...")'
                        if len(undone_prompt) > 35
                        else (f' ("{undone_prompt}")' if undone_prompt else "")
                    )
                    print(f"\n↩️ Pesan terakhir{snippet} berhasil dibatalkan. (Sisa pesan dalam memori: {len(history)})")
                else:
                    print("\n⚠️ Tidak ada percakapan untuk dibatalkan dalam sesi ini.")
                continue

            if cmd_lower == "verbose":
                verbose = not verbose
                print(f"\n⚙️ Mode Verbose: {'AKTIF' if verbose else 'NONAKTIF'}")
                continue

            if cmd_lower.startswith("company ") or cmd_lower.startswith("co "):
                parts = user_input.split()
                if len(parts) >= 2 and parts[1].isascii() and parts[1].isdigit() and int(parts[1]) > 0:
                    current_company_id = int(parts[1])
                    company_explicit_pending = True
                    print(f"\n🏢 Active Company ID diubah ke: {current_company_id}")
                else:
                    print("\n⚠️ Format tidak valid. Gunakan: co <id> (contoh: co 2)")
                continue

            if cmd_lower.startswith("roles "):
                roles = tuple(user_input.split()[1:])
                current_roles = () if cmd_lower == "roles clear" else roles
                print(f"\nIzin lokal: {', '.join(current_roles) or '(kosong)'}")
                continue

            if cmd_lower.startswith("token "):
                token_val = user_input[6:].strip()
                if token_val.lower() == "clear":
                    current_token = None
                    print("\n🔑 User token dikosongkan.")
                else:
                    current_token = token_val
                    print(f"\n🔑 User token diset ({current_token[:15]}...).")
                continue

            print("\nMemproses alur Agent V2...", flush=True)
            spinner = LiveStepSpinner("Menginisialisasi Agent V2...", model_name=model_name).start()

            final_state = run_agent_sync(
                user_query=user_input,
                user_token=current_token,
                company_id=current_company_id,
                thread_id=session_id,
                company_id_explicit=company_explicit_pending,
                history=list(history) if history else None,
                on_event=spinner.on_event,
                user_roles=current_roles,
            )
            company_explicit_pending = False

            total_elapsed = spinner.stop()
            if spinner.is_tty:
                print(f"⏱️  Total waktu eksekusi: {total_elapsed:.2f}s\n")

            resolved_co = final_state.get("company_id")
            if resolved_co and resolved_co != current_company_id:
                current_company_id = resolved_co

            active_model = final_state.get("active_model") or model_name
            clean_model = clean_model_display_name(active_model)
            domain = final_state.get("detected_domain")
            tool = final_state.get("detected_tool")
            status = final_state.get("verification_status")
            llm_calls = final_state.get("llm_calls", 0)
            answer = (
                final_state.get("final_answer")
                or final_state.get("error_message")
                or "Tidak ada respons yang dihasilkan."
            )

            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": str(answer)})

            if verbose:
                print("\n--- [Rincian Eksekusi Pipeline StateGraph] ---")
                print(f"• Model AI      : {active_model} ({clean_model})")
                print(f"• Domain        : {domain}")
                print(f"• Target Tool   : {tool or '(None / Direct)'}")
                print(f"• Status Verif  : {status} (LLM Calls: {llm_calls})")
                print("----------------------------------------------\n")
            else:
                badge = f"[Model: {clean_model}] [Route: {domain} -> {tool or 'direct'} | Status: {status or 'DONE'}]"
                print(f"  {badge}")

            print(f"\nAssistant:\n{answer}\n")

        except (KeyboardInterrupt, EOFError):
            print("\nSesi dihentikan.")
            break
        except Exception as loop_err:
            print(f"\n❌ Kendala saat menjalankan workflow: {loop_err}")


if __name__ == "__main__":
    main()
