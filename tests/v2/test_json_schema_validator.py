"""Tests for Draft 2020-12 JSON Schema compilation and runtime argument validation."""

import unittest

from app.framework.json_schema_validator import (
    JsonSchemaValidationError,
    validate_json_schema_args,
    validate_schema_definition,
)


class JsonSchemaValidatorTests(unittest.TestCase):
    def test_validate_schema_definition_rejects_invalid_and_non_object_schemas(self):
        with self.assertRaises(ValueError):
            validate_schema_definition({"type": "string"})
        with self.assertRaises(ValueError):
            validate_schema_definition({"type": "object", "properties": {"limit": {"type": "not-a-type"}}})
        with self.assertRaises(ValueError):
            validate_schema_definition({"type": "object", "properties": {"x": {"$ref": "https://example.com/x.json"}}})

        valid = validate_schema_definition({
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["open", "all"], "default": "open"},
                "date_from": {"type": "string", "format": "date"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
            },
            "required": [],
        })
        self.assertEqual(valid["type"], "object")

    def test_validate_args_applies_defaults_strips_none_and_checks_constraints(self):
        schema = {
            "type": "object",
            "properties": {
                "order_ref": {"type": "string"},
                "status": {"type": "string", "enum": ["open", "all"], "default": "open"},
                "date_from": {"type": "string", "format": "date"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
                "filters": {
                    "type": "object",
                    "properties": {
                        "tag": {"type": "string"},
                        "min_qty": {"type": "integer", "minimum": 1},
                    },
                    "required": ["tag"],
                },
            },
            "required": ["order_ref"],
        }

        cleaned = validate_json_schema_args(schema, {
            "order_ref": "PO/2026/001",
            "date_from": None,
            "filters": {"tag": "urgent", "min_qty": None},
        })
        self.assertEqual(cleaned, {
            "order_ref": "PO/2026/001",
            "status": "open",
            "limit": 20,
            "filters": {"tag": "urgent"},
        })

        cleaned_date = validate_json_schema_args(schema, {
            "order_ref": "PO/2026/001",
            "date_from": "2026-11-01",
        })
        self.assertEqual(cleaned_date["date_from"], "2026-11-01")

    def test_validate_args_reports_missing_required_enum_range_and_bad_date_fields(self):
        schema = {
            "type": "object",
            "properties": {
                "order_ref": {"type": "string"},
                "status": {"type": "string", "enum": ["open", "all"]},
                "date_from": {"type": "string", "format": "date"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
            },
            "required": ["order_ref"],
        }

        with self.assertRaises(JsonSchemaValidationError) as ctx:
            validate_json_schema_args(schema, {
                "status": "closed",
                "date_from": "2026-02-30",
                "limit": 500,
            })
        self.assertEqual(ctx.exception.fields, ("date_from", "limit", "order_ref", "status"))
        self.assertGreaterEqual(len(ctx.exception.errors), 4)

    def test_validate_args_rejects_bool_for_integer_and_non_dict_input(self):
        schema = {
            "type": "object",
            "properties": {"limit": {"type": "integer", "minimum": 1}},
            "required": [],
        }
        with self.assertRaises(JsonSchemaValidationError) as bool_ctx:
            validate_json_schema_args(schema, {"limit": True})
        self.assertEqual(bool_ctx.exception.fields, ("limit",))

        with self.assertRaises(JsonSchemaValidationError) as type_ctx:
            validate_json_schema_args(schema, "not-a-dict")
        self.assertEqual(type_ctx.exception.fields, ("args",))
