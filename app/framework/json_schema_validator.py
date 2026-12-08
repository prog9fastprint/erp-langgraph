"""Draft 2020-12 JSON Schema validation and compilation for dynamic tools."""

from copy import deepcopy
from datetime import date
import re
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError

from app.services.llm import sanitize_json_schema_for_tool_calling

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_REQUIRED_PROP_RE = re.compile(r"^'([^']+)' is a required property")

FORMAT_CHECKER = FormatChecker()


@FORMAT_CHECKER.checks("date", ValueError)
def _check_iso_date(value: Any) -> bool:
    """Validate YYYY-MM-DD calendar dates for JSON Schema format='date'."""
    if not isinstance(value, str):
        return True
    if not _ISO_DATE_RE.fullmatch(value):
        raise ValueError(f"Invalid date format {value!r}; expected YYYY-MM-DD")
    date.fromisoformat(value)
    return True


class JsonSchemaValidationError(ValueError):
    """Structured argument validation error matching Pydantic field reporting."""

    def __init__(self, fields: tuple[str, ...] | list[str], errors: tuple[str, ...] | list[str] = ()):
        self.fields = tuple(sorted(set(fields)))
        self.errors = tuple(errors)
        super().__init__("; ".join(self.errors) or f"Invalid arguments for fields: {', '.join(self.fields)}")


def _strip_none(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _strip_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_strip_none(item) for item in value]
    return value


def validate_schema_definition(schema: Any) -> dict[str, Any]:
    """Verify a tool params_schema is a valid Draft 2020-12 object schema and LLM-sanitizable."""
    if not isinstance(schema, dict):
        raise ValueError("params_schema must be a JSON object dictionary")
    if schema.get("type") != "object":
        raise ValueError("params_schema must declare top-level type='object'")
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValueError(f"Invalid JSON Schema: {exc.message}") from exc
    return sanitize_json_schema_for_tool_calling(schema)


def compile_json_schema_validator(schema: dict[str, Any]) -> Draft202012Validator:
    """Compile and return a Draft 2020-12 validator with strict date format checking."""
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FORMAT_CHECKER)


def _extract_error_field(error: Any) -> str:
    path_parts = [str(part) for part in getattr(error, "absolute_path", ())]
    if getattr(error, "validator", None) == "required":
        match = _REQUIRED_PROP_RE.match(str(getattr(error, "message", "")))
        if match:
            path_parts.append(match.group(1))
    return ".".join(path_parts) if path_parts else "args"


def validate_json_schema_args(
    schema_or_validator: dict[str, Any] | Draft202012Validator,
    raw_args: Any,
) -> dict[str, Any]:
    """Validate and normalize LLM tool arguments against a Draft 2020-12 JSON Schema."""
    if not isinstance(raw_args, dict):
        raise JsonSchemaValidationError(["args"], ["Tool arguments must be a JSON object."])

    validator = (
        schema_or_validator
        if isinstance(schema_or_validator, Draft202012Validator)
        else compile_json_schema_validator(schema_or_validator)
    )
    schema = validator.schema if isinstance(validator.schema, dict) else {}

    cleaned = _strip_none(raw_args)
    properties = schema.get("properties")
    if isinstance(properties, dict):
        for prop_name, prop_schema in properties.items():
            if prop_name not in cleaned and isinstance(prop_schema, dict):
                default = prop_schema.get("default")
                if default is not None:
                    cleaned[prop_name] = deepcopy(default)

    errors = sorted(
        validator.iter_errors(cleaned),
        key=lambda err: (list(map(str, err.absolute_path)), err.message),
    )
    if errors:
        fields = [_extract_error_field(err) for err in errors]
        messages = [str(err.message) for err in errors]
        raise JsonSchemaValidationError(fields, messages)

    return cleaned
