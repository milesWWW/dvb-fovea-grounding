"""Prompt templates and coordinate parsers for Qwen VLMs and Holo1.5 GUI grounders."""

from __future__ import annotations

import json
import re
from typing import Optional, Tuple

QWEN_COMPUTER_USE_SYS = """You are a helpful assistant.
# Tools
You may call one or more functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "computer_use", "description": "Use a mouse and keyboard to interact with a computer.", "parameters": {"properties": {"action": {"enum": ["left_click"], "type": "string"}, "coordinate": {"description": "(x, y) in [0, 1000] normalized coordinates", "type": "array"}}, "required": ["action", "coordinate"], "type": "object"}}}
</tools>
For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [x, y]}}
</tool_call>"""

QWEN_VISUAL_COT_SYS = (
    QWEN_COMPUTER_USE_SYS
    + """

Before outputting <tool_call>, briefly reason in 1-2 short sentences about:
(1) which panel/toolbar/menu of the application contains the target element, and
(2) its exact visual appearance (text label or icon shape).
Then output the <tool_call> with precise [x, y] coordinates in [0, 1000]."""
)

HOLO15_CLICK_SCHEMA = (
    '{"properties": {"action": {"const": "click_absolute", "default": "click_absolute", '
    '"title": "Action", "type": "string"}, "x": {"description": "The x coordinate, number '
    'of pixels from the left edge.", "title": "X", "type": "integer"}, "y": {"description": '
    '"The y coordinate, number of pixels from the top edge.", "title": "Y", "type": "integer"}}, '
    '"required": ["x", "y"], "title": "ClickAbsoluteAction", "type": "object"}'
)


def build_holo15_prompt(instruction: str) -> str:
    return (
        "Localize an element on the GUI image according to the provided target "
        "and output a click position.\n"
        f" * You must output a valid JSON following the format: {HOLO15_CLICK_SCHEMA}\n"
        f" Your target is:\n{instruction}"
    )


def parse_qwen_tool_coord(text: str) -> Optional[Tuple[float, float]]:
    """Parse normalized [x, y] in [0, 1000] from Qwen <tool_call> or JSON/bracket fallback."""
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(1))
            coord = obj.get("arguments", obj).get("coordinate")
            if isinstance(coord, (list, tuple)) and len(coord) >= 2:
                return float(coord[0]), float(coord[1])
        except Exception:
            pass

    m = re.search(r'"coordinate"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]', text)
    if m:
        return float(m.group(1)), float(m.group(2))

    m = re.search(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", text)
    if m:
        return float(m.group(1)), float(m.group(2))
    return None


def parse_holo15_xy(text: str) -> Optional[Tuple[float, float]]:
    """Parse absolute pixel (x, y) from Holo1.5 ClickAbsoluteAction JSON."""
    m = re.search(r'"x"\s*:\s*(-?\d+(?:\.\d+)?)\s*,\s*"y"\s*:\s*(-?\d+(?:\.\d+)?)', text)
    if m:
        return float(m.group(1)), float(m.group(2))
    m = re.search(r'"y"\s*:\s*(-?\d+(?:\.\d+)?)\s*,\s*"x"\s*:\s*(-?\d+(?:\.\d+)?)', text)
    if m:
        return float(m.group(2)), float(m.group(1))
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    if len(nums) >= 2:
        return float(nums[0]), float(nums[1])
    return None
