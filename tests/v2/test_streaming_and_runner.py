"""Verify live token delivery, tool turns, and finalized presentation."""

import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessageChunk, ToolMessage
from pydantic import BaseModel

from app.framework.graph.engine import astream_agent_events
from app.framework.spec import AgentSpec, PostToolResult, ToolDefinition


class LookupParams(BaseModel):
    pass


class StreamingTests(unittest.IsolatedAsyncioTestCase):
    async def test_streams_safe_text_while_model_is_still_running(self):
        allowed_to_finish = asyncio.Event()

        class Model:
            async def astream(self, messages):
                yield AIMessageChunk(content=" [[CLAR")
                yield AIMessageChunk(content="IFICATION]]   Bisa")
                await allowed_to_finish.wait()
                for part in (" jelaskan? \n``", "`JsOn:fol", 'lowups\n[{"label":"Detail","query":"Tampilkan detail"}]', "``` \n"):
                    yield AIMessageChunk(content=part)

        events = []
        with patch("app.framework.graph.engine.get_bound_chat_model", return_value=Model()):
            async with asyncio.timeout(3):
                async for name, data in astream_agent_events(AgentSpec("stream", "Help"), "Question"):
                    events.append((name, data))
                    if name == "token":
                        self.assertNotIn("CLARIFICATION", data["content"])
                        self.assertNotIn("followups", data["content"])
                        allowed_to_finish.set()

        complete = events[-1][1]
        self.assertEqual("".join(data["content"] for name, data in events if name == "token"), "Bisa jelaskan?")
        self.assertEqual(complete["final_answer"], "Bisa jelaskan?")
        self.assertTrue(complete["needs_clarification"])
        self.assertEqual(complete["suggested_followups"], [{"label": "Detail", "query": "Tampilkan detail"}])
        self.assertGreaterEqual(complete["ttft_ms"], 0)

    async def test_tool_turn_discards_text_before_late_tool_chunks(self):
        class Model:
            async def astream(self, messages):
                if isinstance(messages[-1], ToolMessage):
                    yield AIMessageChunk(content="Verifikasi")
                    yield AIMessageChunk(content=" selesai")
                else:
                    yield AIMessageChunk(content="Draft that must never be sent")
                    yield AIMessageChunk(
                        content="", tool_call_chunks=[{"name": "lookup", "id": "c1", "args": "{}", "index": 0}],
                    )

        connector = AsyncMock()
        connector.execute_tool.return_value = {"rows": [{"id": 3}]}
        spec = AgentSpec(
            "stream", "Help", (ToolDefinition("lookup", "Lookup", LookupParams, "test"),),
            {"test": connector}, max_tool_iterations=1,
        )
        with patch("app.framework.graph.engine.get_bound_chat_model", return_value=Model()):
            events = [event async for event in astream_agent_events(spec, "Lookup")]
        self.assertLess([name for name, _ in events].index("tool_end"),
                        [name for name, _ in events].index("token"))
        self.assertEqual("".join(data["content"] for name, data in events if name == "token"), "Verifikasi selesai")
        self.assertGreaterEqual(events[-1][1]["ttft_ms"], 0)

        formatter = AsyncMock(return_value=PostToolResult(deterministic_answer="Laporan resmi"))
        spec = AgentSpec(
            "stream", "Help", spec.tools, spec.connectors, post_tool_hooks=(formatter,),
        )
        with patch("app.framework.graph.engine.get_bound_chat_model", return_value=Model()):
            events = [event async for event in astream_agent_events(spec, "Lookup")]
        self.assertEqual("".join(data["content"] for name, data in events if name == "token"), "Laporan resmi")
        self.assertEqual(events[-1][1]["final_answer"], "Laporan resmi")

    async def test_stream_hides_split_source_marker_and_appends_selected_sources(self):
        class Model:
            async def astream(self, messages):
                if isinstance(messages[-1], ToolMessage):
                    for part in ("Jawaban berdasarkan ERP", "\n``", "`json:sour", "ces\n[1]\n```"):
                        yield AIMessageChunk(content=part)
                else:
                    yield AIMessageChunk(
                        content="", tool_call_chunks=[{"name": "lookup", "id": "c1", "args": "{}", "index": 0}],
                    )

        connector = AsyncMock()
        connector.execute_tool.return_value = {"rows": [{"id": 3}]}
        source = {"kind": "erp", "label": "Laporan ERP", "company_ids": [3], "tool_name": "lookup"}
        spec = AgentSpec(
            "stream", "Help", (ToolDefinition("lookup", "Lookup", LookupParams, "test"),),
            {"test": connector}, max_tool_iterations=1, collect_sources=lambda *_: [source],
        )
        with patch("app.framework.graph.engine.get_bound_chat_model", return_value=Model()):
            events = [event async for event in astream_agent_events(spec, "Lookup")]
        answer = "".join(data["content"] for name, data in events if name == "token")
        self.assertEqual(answer, "Jawaban berdasarkan ERP\n\n**Sumber**\n\n- Laporan ERP")
        self.assertEqual(events[-1][1]["final_answer"], answer)
