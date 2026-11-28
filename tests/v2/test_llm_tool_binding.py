import unittest
from unittest.mock import patch

from app.services.llm import get_bound_chat_model, sanitize_json_schema_for_tool_calling, settings


class ToolBindingTests(unittest.TestCase):
    def test_bind_every_provider_before_fallback(self):
        tool = {
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "$defs": {"Value": {"type": "string"}},
                    "properties": {"value": {"anyOf": [{"$ref": "#/$defs/Value"}, {"type": "null"}]}},
                },
            },
        }
        with (
            patch.object(settings, "OPENAI_API_KEY", "test-openai"),
            patch.object(settings, "OPENROUTER_API_KEY", "test-openrouter"),
            patch.object(type(settings), "get_gemini_api_keys", return_value=["test-one", "test-two"]),
            patch("app.services.llm.is_provider_unhealthy", return_value=False),
        ):
            chain = get_bound_chat_model([tool], provider="openai", model_name="gpt-5-mini")
        self.assertEqual(chain.runnable.bound.provider_name, "openai")
        self.assertEqual(chain.runnable.bound.reasoning_effort, "low")
        self.assertEqual(len(chain.fallbacks), 2)
        for fallback in chain.fallbacks:
            self.assertTrue(fallback.bound.provider_name.startswith("gemini:"))
            schema = fallback.kwargs["tools"][0]["function"]["parameters"]
            self.assertEqual(schema["properties"]["value"], {"type": "string"})

    def test_sanitizer_does_not_modify_schema(self):
        schema = {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None}
        self.assertEqual(sanitize_json_schema_for_tool_calling(schema), {"type": "string"})
        self.assertIn("anyOf", schema)

    def test_excludes_openrouter_by_default(self):
        with self.assertRaises(ValueError):
            get_bound_chat_model([], provider="openrouter")

    def test_gemini_falls_back_to_openai_when_configured(self):
        tool = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}}
        with (
            patch.object(settings, "OPENAI_API_KEY", "test-openai"),
            patch.object(settings, "OPENROUTER_API_KEY", "test-openrouter"),
            patch.object(type(settings), "get_gemini_api_keys", return_value=["test-one", "test-two"]),
            patch("app.services.llm.is_provider_unhealthy", return_value=False),
        ):
            chain = get_bound_chat_model([tool], provider="gemini", model_name="gemini-2.5-flash")
        self.assertTrue(chain.runnable.bound.provider_name.startswith("gemini:"))
        providers = [fb.bound.provider_name for fb in chain.fallbacks]
        self.assertEqual(len(providers), 2)
        self.assertTrue(providers[0].startswith("gemini:"))
        self.assertEqual(providers[1], "openai")
