"""Free, deterministic recovery of a structured reply the API path's
validation rejected, and the re-ask line that names what was wrong.

No call is made here: `repair_structured` reads the rejected payload an
orchestral ``StructuredOutputError`` carries and returns a schema instance
when one can be recovered, else None (the caller then re-asks with
`schema_retry_line`)."""
from __future__ import annotations

import re
from typing import Type


def repair_structured(schema: Type, err: Exception):
    """Deterministic salvage of an orchestral ``StructuredOutputError``.

    orchestral's forced-tool structured path (used on Claude) occasionally gets
    the payload DOUBLE-ENCODED: the model calls the schema-tool with the whole
    object serialized as a JSON string — either as the entire argument payload
    or stuffed under a single key (e.g. ``{"propositions": '{"theme": ...}'}``).
    The error object carries the full raw payload in ``.raw``; if any string in
    it parses as JSON that validates against ``schema``, return that instance.
    A bare item where the schema's one field is a list is wrapped
    (`wrap_bare_item`), as sent or once decoded.
    Costs no API call. Returns None when nothing salvages (caller re-raises).
    """
    import json as _json
    raw = getattr(err, "raw", None)
    candidates = []
    if isinstance(raw, str):
        candidates.append(raw)
    elif isinstance(raw, dict):
        candidates.extend(v for v in raw.values() if isinstance(v, str))
    for cand in candidates:
        try:
            obj = _json.loads(cand)
        except Exception:
            continue
        out = _first_valid(schema, (obj, wrap_bare_item(schema, obj)))
        if out is not None:
            return out
    out = _first_valid(schema, (wrap_bare_item(schema, raw),))
    return out if out is not None else _xml_param_salvage(schema, raw)


def wrap_bare_item(schema: Type, obj):
    """``{field: [obj]}`` when `schema`'s only field is a list and `obj` is
    one bare item (a bare list: ``{field: obj}``); else None. On the G4 run
    (2026-11-07, claude-opus-5) a starting-credence call answered a bare
    ``{node_id, blurb}`` four times instead of ``{blurbs: [...]}``. The
    result is still validated, so the item itself must fit."""
    import typing
    fields = getattr(schema, "model_fields", {})
    if len(fields) != 1 or obj is None:
        return None
    (name, field), = fields.items()
    if typing.get_origin(field.annotation) is not list:
        return None
    if isinstance(obj, list):
        return {name: obj}
    if isinstance(obj, dict) and name not in obj:
        return {name: [obj]}
    return None


def _first_valid(schema: Type, shapes):
    """The first of `shapes` that validates against `schema`, or None."""
    for shape in shapes:
        if shape is None:
            continue
        try:
            return schema.model_validate(shape)
        except Exception:
            continue
    return None


def _bad_fields(schema: Type, raw):
    """The fields of `raw` (the rejected payload) that are missing or
    invalid under `schema`, as dotted paths ("reasons[0].if_true")."""
    import json as _json

    from pydantic import ValidationError
    if isinstance(raw, str):
        try:
            raw = _json.loads(raw)
        except Exception:
            return []
    if not isinstance(raw, dict):
        return []
    try:
        schema.model_validate(raw)
    except ValidationError as ve:
        out = []
        for err in ve.errors():
            path = ""
            for p in err.get("loc") or ():
                path += f"[{p}]" if isinstance(p, int) else (f".{p}" if path else str(p))
            if path and path not in out:
                out.append(path)
        return out
    except Exception:
        return []
    return []


def schema_retry_line(schema: Type, err: Exception):
    """The API path's re-ask after a rejected structured reply (P18, D-120):
    the fields that were missing or invalid, by name — never the
    validator's own text."""
    fields = _bad_fields(schema, getattr(err, "raw", None))
    if fields:
        return (f"YOUR PREVIOUS REPLY was missing, or had an invalid value "
                f"for: {', '.join(fields)}. Return the COMPLETE object, with "
                f"every field filled with your single best committed value.")
    return ("YOUR PREVIOUS REPLY could not be read as the requested object. "
            "Return the COMPLETE object, with every field filled with your "
            "single best committed value.")


_XML_FRAG_RE = re.compile(r'(\w+)"\s*>\s*(.*?)\s*</parameter>', re.DOTALL)


def _xml_param_salvage(schema: Type, raw):
    """Salvage sonnet-5's JSON->XML encoding drift: the forced-tool payload
    sometimes starts as JSON, then the model switches to Anthropic's
    '<parameter name="x">value</parameter>' syntax mid-object — the
    remaining fields arrive EMBEDDED in the first field's string value
    (often with the first tag's opening mangled, e.g. 'estatement">true').
    Extract the fragments, match them to schema fields by name suffix,
    trim the XML out of the host string, and revalidate. No API call."""
    if not isinstance(raw, dict):
        return None
    fields = list(getattr(schema, "model_fields", {}))
    merged, changed = dict(raw), False
    for key, val in raw.items():
        if not isinstance(val, str):
            continue
        hits = list(_XML_FRAG_RE.finditer(val))
        if not hits:
            continue
        for m in hits:
            name = m.group(1)
            tgt = next((f for f in fields
                        if f == name or f.endswith(name)
                        or name.endswith(f)), None)
            if tgt and tgt not in raw:
                merged[tgt] = m.group(2)
                changed = True
        if changed:
            host = val[:hits[0].start()].split("<parameter")[0]
            merged[key] = host.rstrip('<"\n ')
    if not changed:
        return None
    try:
        return schema.model_validate(merged)
    except Exception:
        return None
