"""The schemas' shared pieces: a model's pick from fixed values, and
the review's severity."""
import re
from typing import Annotated, Literal

from pydantic import BeforeValidator


def _choice(*values, prefixes=None, other=None):
    """A string the model picks from `values` (cleanup E14, §E4): the JSON
    schema lists them, and an answer that differs only in case, spaces,
    hyphens or underscores ("Major", "not ready", "less_likely") is read as
    the value it names, as is one starting with one of a value's
    `prefixes` ({value: (prefix, …)}). Anything else is `other` when one is
    given, else it fails validation (the client asks again)."""
    def key(s):
        return re.sub(r"[\s_-]+", "", s.lower())
    by_key = {key(v): v for v in values}

    def canon(v):
        if not isinstance(v, str):
            return v
        if key(v) in by_key:
            return by_key[key(v)]
        low = v.strip().lower()
        return next((w for w, ps in (prefixes or {}).items() if low.startswith(ps)),
                    v if other is None else other)
    return Annotated[Literal[values], BeforeValidator(canon)]


Severity = _choice("critical", "major", "minor")


