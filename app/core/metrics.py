"""Process-local Prometheus metrics for registered agents and tools."""

from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, field
from itertools import accumulate
import math
import re
from threading import Lock


_PREFIX = "erp_orchestrator_"
_REQUEST_BUCKETS = (0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)
_TTFT_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)
_AGENT = ("agent_id",)
_TOOL = ("agent_id", "tool_name")
_COUNTERS = {
    "requests_total": ("Chat requests reaching the gateway", (*_AGENT, "transport", "status", "status_code")),
    "llm_calls_total": ("Model calls reported by completed requests", _AGENT),
    "llm_tokens_total": ("Provider-reported model tokens", (*_AGENT, "direction")),
    "tool_executions_total": ("Tool dispatch outcomes", (*_TOOL, "status", "error_category")),
    "tool_payload_compactions_total": ("Tool payloads compacted for the model", _TOOL),
    "tool_payload_bytes_saved_total": ("Bytes removed from model tool payloads", _TOOL),
    "catalog_sync_total": ("Manifest catalog sync outcomes", (*_AGENT, "outcome")),
    "catalog_quarantined_tools_total": ("Manifest tools quarantined for contract errors", _AGENT),
}
_HISTOGRAMS = {
    "request_duration_seconds": ("Chat request duration in seconds", _AGENT + ("transport",), _REQUEST_BUCKETS),
    "llm_ttft_seconds": ("Time to the first non-empty provider chunk in seconds", _AGENT, _TTFT_BUCKETS),
    "tool_duration_seconds": ("Tool dispatch duration in seconds", _TOOL, _REQUEST_BUCKETS),
}


def _identifier(value: str) -> str:
    return value if re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,63}", value) else "unknown"


def _labels(names: tuple[str, ...], values: tuple[str, ...]) -> str:
    return "{" + ",".join(f'{name}="{value}"' for name, value in zip(names, values, strict=True)) + "}"


@dataclass
class _Histogram:
    bins: list[int] = field(default_factory=list)
    total: float = 0.0


class MetricsRegistry:
    """Record and expose bounded-label metrics with atomic updates."""

    def __init__(self):
        self._lock = Lock()
        self._counters = {name: Counter() for name in _COUNTERS}
        self._histograms: dict[str, dict[tuple[str, ...], _Histogram]] = {name: {} for name in _HISTOGRAMS}

    def _observe(self, name: str, labels: tuple[str, ...], value: float) -> None:
        if not math.isfinite(value) or value < 0:
            return
        bounds = _HISTOGRAMS[name][2]
        series = self._histograms[name]
        if labels not in series:
            series[labels] = _Histogram([0] * (len(bounds) + 1))
        histogram = series[labels]
        histogram.bins[bisect_left(bounds, value)] += 1
        histogram.total += value

    def record_request(
        self, agent_id: str, transport: str, status: str, status_code: int, elapsed_ms: float,
        *, llm_calls: int | None, input_tokens: int | None, output_tokens: int | None, ttft_ms: float | None,
    ) -> None:
        agent = (_identifier(agent_id),)
        with self._lock:
            self._counters["requests_total"][(*agent, transport, status, str(status_code))] += 1
            self._observe("request_duration_seconds", (*agent, transport), elapsed_ms / 1000)
            if llm_calls is not None and llm_calls >= 0:
                self._counters["llm_calls_total"][agent] += llm_calls
            for direction, count in (("input", input_tokens), ("output", output_tokens)):
                if count is not None and count >= 0:
                    self._counters["llm_tokens_total"][(*agent, direction)] += count
            if ttft_ms is not None:
                self._observe("llm_ttft_seconds", agent, ttft_ms / 1000)

    def record_tool(
        self, agent_id: str, tool_name: str, status: str, error_category: str, elapsed_ms: float,
        *, payload_bytes: int, compacted_bytes: int, compacted: bool,
    ) -> None:
        tool = (_identifier(agent_id), _identifier(tool_name))
        with self._lock:
            self._counters["tool_executions_total"][(*tool, status, error_category)] += 1
            self._observe("tool_duration_seconds", tool, elapsed_ms / 1000)
            if compacted:
                self._counters["tool_payload_compactions_total"][tool] += 1
                self._counters["tool_payload_bytes_saved_total"][tool] += max(0, payload_bytes - compacted_bytes)

    def record_catalog_sync(self, agent_id: str, outcome: str) -> None:
        with self._lock:
            self._counters["catalog_sync_total"][(_identifier(agent_id), _identifier(outcome))] += 1

    def record_quarantined_tool(self, agent_id: str, count: int = 1) -> None:
        if count <= 0:
            return
        with self._lock:
            self._counters["catalog_quarantined_tools_total"][(_identifier(agent_id),)] += count

    def render(self) -> str:
        lines = []
        with self._lock:
            for name, (help_text, labels) in _COUNTERS.items():
                metric = _PREFIX + name
                lines.extend((f"# HELP {metric} {help_text}.", f"# TYPE {metric} counter"))
                for values, count in sorted(self._counters[name].items()):
                    lines.append(f"{metric}{_labels(labels, values)} {count}")
            for name, (help_text, labels, bounds) in _HISTOGRAMS.items():
                metric = _PREFIX + name
                lines.extend((f"# HELP {metric} {help_text}.", f"# TYPE {metric} histogram"))
                for values, histogram in sorted(self._histograms[name].items()):
                    upper_limits = (*map(str, bounds), "+Inf")
                    for bound, count in zip(upper_limits, accumulate(histogram.bins), strict=True):
                        bucket = _labels((*labels, "le"), (*values, bound))
                        lines.append(f"{metric}_bucket{bucket} {count}")
                    sample = _labels(labels, values)
                    lines.append(f"{metric}_sum{sample} {histogram.total}")
                    lines.append(f"{metric}_count{sample} {sum(histogram.bins)}")
        return "\n".join(lines) + "\n"


metrics = MetricsRegistry()
