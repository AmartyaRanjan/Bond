import json
import re

from bond.errors import LLMOutputError


def parse_json(text: str):
    """Extract the first JSON object/array from an LLM reply (tolerates code fences and prose)."""
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    for opener, closer in (("{", "}"), ("[", "]")):
        i, j = t.find(opener), t.rfind(closer)
        if i != -1 and j > i:
            try:
                return json.loads(t[i:j + 1])
            except json.JSONDecodeError:
                pass
    raise LLMOutputError(f"no JSON in model output: {text[:120]!r}")
