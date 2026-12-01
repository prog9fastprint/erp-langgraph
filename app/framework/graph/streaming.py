"""Filter internal answer markers from incrementally generated SSE text."""

import re

_CLARIFICATION = "[[CLARIFICATION]]"
_FOLLOWUP_FENCE = "```json:followups"
_FOLLOWUPS = re.compile(re.escape(_FOLLOWUP_FENCE) + r"\b\s*(.*?)(?:```|\Z)", re.IGNORECASE | re.DOTALL | re.ASCII)


class _SafeTokenStreamBuffer:
    """Hold incomplete markers and trailing whitespace across chunk boundaries."""

    def __init__(self):
        self._fence_buffer = ""
        self._inside_followups = False
        self._prefix = ""
        self._checking_prefix = True
        self._trailing = ""
        self._started = False

    def consume(self, text_delta: str) -> str:
        return self._consume_answer(self._filter_fences(text_delta))

    def flush(self) -> str:
        return self._consume_answer(self._filter_fences("", final=True), final=True)

    def _filter_fences(self, text_delta: str, *, final: bool = False) -> str:
        self._fence_buffer += text_delta
        visible = []
        while self._fence_buffer:
            if self._inside_followups:
                closing = self._fence_buffer.find("```")
                if closing < 0:
                    tail = self._fence_buffer[-2:]
                    self._fence_buffer = tail[len(tail.rstrip('`')):] if not final else ""
                    break
                self._inside_followups = False
                self._fence_buffer = self._fence_buffer[closing + 3:]
                continue
            opening = self._fence_buffer.find('`')
            if opening < 0:
                visible.append(self._fence_buffer)
                self._fence_buffer = ""
                break
            visible.append(self._fence_buffer[:opening])
            self._fence_buffer = self._fence_buffer[opening:]
            prefix = self._fence_buffer[:len(_FOLLOWUP_FENCE)].lower()
            if not final and len(self._fence_buffer) <= len(_FOLLOWUP_FENCE) and _FOLLOWUP_FENCE.startswith(prefix):
                break
            if prefix == _FOLLOWUP_FENCE:
                suffix = self._fence_buffer[len(_FOLLOWUP_FENCE):]
                if not suffix or not re.match(r"\w", suffix, flags=re.ASCII):
                    self._inside_followups = True
                    self._fence_buffer = suffix
                    continue
            visible.append(self._fence_buffer[0])
            self._fence_buffer = self._fence_buffer[1:]
        return "".join(visible)

    def _consume_answer(self, text: str, *, final: bool = False) -> str:
        if self._checking_prefix:
            self._prefix = (self._prefix + text).lstrip()
            if not final and _CLARIFICATION.startswith(self._prefix) and len(self._prefix) < len(_CLARIFICATION):
                return ""
            text = self._prefix.removeprefix(_CLARIFICATION)
            self._prefix = ""
            self._checking_prefix = False
        text = self._trailing + text
        if not self._started:
            text = text.lstrip()
        visible = text.rstrip()
        self._trailing = text[len(visible):]
        self._started |= bool(visible)
        return visible
