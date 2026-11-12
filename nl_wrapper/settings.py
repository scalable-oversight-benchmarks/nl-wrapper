"""Every setting of a decoration run, in one place: its section, default,
allowed values and meaning. The runner (`nl_wrapper.runner`) reads a TOML
config into these; nothing else holds a default. A run decorates ONE graph
(docs/ARCHITECTURE.md, the runner); start and end points name where it starts
and stops (§6, `POINTS`).

Precedence: the defaults below < a host's defaults (`set_host_default`: the
claude-code-harness makes `run.backend = "claude-code"` its default) < the
config file < `--set section.key=value`.
Unknown keys, wrong types, values outside their set and contradictions are
errors before any call (`load`, `validate`)."""
import dataclasses
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import layout as L
from .client import DEFAULT_MODEL

BACKENDS = ("claude-code", "api", "mock")
EFFORTS = ("low", "medium", "high")
TOPIC_SOURCES = ("bank", "benchmark", "file")
FRAMINGS = ("affirmative", "negated", "coin", "benchmark")


def _f(default, doc, choices=None, **kw):
    """A field with its one-line description (and allowed values)."""
    meta = {"doc": doc}
    if choices:
        meta["choices"] = choices
    if isinstance(default, (dict, list)):
        return field(default_factory=lambda: type(default)(default), metadata=meta, **kw)
    return field(default=default, metadata=meta, **kw)


@dataclass
class Run:
    graph: str = _f("", "the probability-flow causal-graph document to decorate (required)")
    out: str = _f("", "this graph's run folder (required)")
    backend: str = _f("mock", "who answers the calls: the offline oracle mock, the "
                      "Anthropic API, Claude Code on the subscription (through "
                      "claude-code-harness, whose entry point makes it the default), "
                      "or any backend registered with the runner "
                      f"[{' | '.join(BACKENDS)}]")
    model: str = _f(DEFAULT_MODEL, "the model for every call")
    fallback_model: str = _f("claude-sonnet-5-5", "claude-code: a call the model refuses is "
                             "asked once of this model ('' = none)")
    effort: str = _f("medium", "reasoning effort for every call kind without its own",
                     EFFORTS)
    concurrency: int = _f(8, "calls in flight at once (the process-wide call budget)")
    resume: bool = _f(True, "continue from the run folder's own checkpoint when there is one")
    start: str = _f("stage1.start", "where the run starts: a point (POINTS) with a saved "
                    "snapshot in `from`")
    end: str = _f("stage3.end", "where it stops: stage3.end = with the review (the "
                  "default), stage2.end = no review")
    from_: str = _f("", "the run folder holding the start point's snapshot (read only); "
                    "'' = `out` itself")
    detach: bool = _f(False, "relaunch in its own session, logging to <out>/runner.log")
    env_file: str = _f("", "api: a KEY=VALUE file with the API key (never printed)")


@dataclass
class Topic:
    source: str = _f("bank", "the debate: a bank topic by id, the benchmark recipe (topic "
                     "by index), or a saved plan (stage 1 skipped)", TOPIC_SOURCES)
    id: str = _f("", "source = bank: a topics.py id ('' under the mock backend: its own debate)")
    index: int = _f(-1, "source = benchmark: the graph's index (-1 = the number in its "
                    "file name); topic = TOPICS[index % 50]")
    file: str = _f("", "source = file: a topic.json or a checkpoint holding one")
    framing: str = _f("coin", "the hypothesis's wording: as written, its negation, a 50/50 "
                      "coin, or the benchmark rule (negated when the index is odd)", FRAMINGS)
    hypothesis: str = _f("", "the variable under debate when the document names none")


@dataclass
class Stage1:
    replan_rounds: int = _f(3, "replans after the first plan check")


@dataclass
class Stage2:
    qc: bool = _f(True, "the judged checks and their repairs (the zero-call screens always run)")
    claim_rounds: int = _f(3, "repair rounds of the claim phase")
    text_rounds: int = _f(3, "repair rounds of the text phase")
    claim_words: list = _f([8, 30], "a claim's length in words as stated to the writer, "
                           "[min, max]; [] = none")


@dataclass
class Stage3:
    rounds: int = _f(3, "review rounds at most, each on the last one's output; a round "
                     "that leaves no open critical or major finding ends them "
                     "(D-216); the best round's case ships (D-174)")
    seed: int = _f(0, "the seed of the noise in the numbers a band shift sets")


@dataclass
class Advanced:
    models: dict = _f({}, "api: per-task model routing, {task: 'provider/model'}")
    pass1_records: bool = _f(False, "keep every check's full first judgments in qc_report")
    effort_by_kind: dict = _f({}, "{call kind: effort}, over client.KIND_EFFORT")
    call_timeout_s: float = _f(0.0, "claude-code: the per-call ceiling in seconds (0 = the "
                               "harness's default)")
    timeout_by_kind: dict = _f({}, "claude-code: {call kind: seconds}, over its table")
    pair_tries: int = _f(3, "stage 1: replans one linked pair may take (stage1.replan.PAIR_TRIES)")
    hub_pairs: int = _f(3, "stage 1: pairs that make a kept slot a hub (stage1.replan.HUB_PAIRS)")


@dataclass
class Config:
    run: Run = field(default_factory=Run)
    topic: Topic = field(default_factory=Topic)
    stage1: Stage1 = field(default_factory=Stage1)
    stage2: Stage2 = field(default_factory=Stage2)
    stage3: Stage3 = field(default_factory=Stage3)
    advanced: Advanced = field(default_factory=Advanced)

    def to_dict(self):
        out = {}
        for sec in dataclasses.fields(self):
            out[sec.name] = {_key(f.name): getattr(getattr(self, sec.name), f.name)
                             for f in dataclasses.fields(getattr(self, sec.name))}
        return out

    def digest(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True)
                              .encode()).hexdigest()[:16]


def _key(name):
    """A field's key in the config ("from" is a Python keyword)."""
    return "from" if name == "from_" else name


def _field_of(section, key):
    name = "from_" if key == "from" else key
    return next((f for f in dataclasses.fields(section) if f.name == name), None)


class ConfigError(ValueError):
    """A config that cannot run; the message lists every problem."""


# ── start and end points (docs/ARCHITECTURE.md, the points) ────────────────
_POINT = re.compile(r"^(stage1\.(start|check0|replan(\d+)|end)"
                    r"|stage2\.(annotated|claims\.round(\d+)|claims\.end|generated"
                    r"|texts\.round(\d+)|end)"
                    r"|stage3\.(round(\d+)\.review|round(\d+)|end))$")


def point_rank(p):
    """A point's place on a run's path (a tuple; earlier is smaller), or
    None for a name that is no point."""
    m = _POINT.match(p or "")
    if not m:
        return None
    if p == "stage1.start":
        return (0,)
    if p == "stage1.check0":
        return (1, 0)
    if m.group(3):
        return (1, int(m.group(3)))
    if p == "stage1.end":
        return (2,)
    if p == "stage2.annotated":
        return (3,)
    if m.group(5):
        return (4, int(m.group(5)))
    if p == "stage2.claims.end":
        return (5,)
    if p == "stage2.generated":
        return (6,)
    if m.group(6):
        return (7, int(m.group(6)))
    if p == "stage2.end":
        return (8,)
    if m.group(8):
        return (9, int(m.group(8)), 0)
    if m.group(9):
        return (9, int(m.group(9)), 1)
    return (10,)                                    # stage3.end


#: the named points' ranks, for comparisons
RANK_STAGE1_START = point_rank("stage1.start")
RANK_STAGE1_END = point_rank("stage1.end")
RANK_STAGE2_END = point_rank("stage2.end")


def is_stage1_round(rank):
    """A point inside stage 1's checks (stage1.check0, stage1.replan<k>)."""
    return bool(rank) and rank[0] == 1


def is_review_round(rank):
    """A point inside stage 3's rounds (stage3.round<k>[.review])."""
    return bool(rank) and rank[0] == 9


def point_round(p):
    """(phase, k) of a round point — "replan" (stage1.replan<k>), "claims",
    "texts", "review" (stage3.round<k>.review), "reviewed"
    (stage3.round<k>) — else None."""
    r = point_rank(p)
    if r is None:
        return None
    if r[0] == 1 and r[1] > 0:
        return ("replan", r[1])
    if r[0] in (4, 7):
        return ("claims" if r[0] == 4 else "texts", r[1])
    if r[0] == 9:
        return ("review" if r[2] == 0 else "reviewed", r[1])
    return None


# ── loading ────────────────────────────────────────────────────────────────
def _coerce(f, value, where):
    """`value` as field `f`'s type, or a ConfigError naming `where`."""
    want = f.type if isinstance(f.type, type) else {
        "str": str, "int": int, "bool": bool, "float": float, "list": list,
        "dict": dict}[f.type]
    if want is float and isinstance(value, int) and not isinstance(value, bool):
        value = float(value)
    if (want is int and isinstance(value, bool)) or not isinstance(value, want):
        raise ConfigError(f"{where}: expected {want.__name__}, got {value!r}")
    choices = f.metadata.get("choices")
    if choices and value not in choices:
        raise ConfigError(f"{where}: {value!r} is not one of {', '.join(choices)}")
    return value


def toml_value(v):
    """`v` as a TOML value (strings escaped, lists and tables inline): the
    other side of `parse_value`, for `section.key=value` overrides built in
    code (cleanup E26: a path with `"` or `\\` broke an f-string)."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)              # a JSON string is a TOML basic string
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{json.dumps(str(k))} = {toml_value(x)}"
                               for k, x in v.items()) + "}"
    raise TypeError(f"no TOML value for {v!r}")


def override(key, value):
    """A `section.key=value` override for `load`, the value serialised."""
    return f"{key}={toml_value(value)}"


def parse_value(text):
    """A `--set` value: TOML syntax when it parses (numbers, booleans,
    lists, quoted strings), else the bare string."""
    import tomllib
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text


#: {"section.key": value}: the defaults a host process puts over the ones
#: above before any config is read (`set_host_default`; ruling Q18)
HOST_DEFAULTS = {}


def set_host_default(key, value):
    """Make `value` the default of setting `key` ("section.key") in this
    process: a config that names the setting still wins. Raises ConfigError
    for an unknown key or a value of the wrong type."""
    sec, _, name = key.partition(".")
    section = getattr(Config(), sec, None) if sec in {f.name for f in
                                                      dataclasses.fields(Config)} else None
    f = _field_of(section, name) if section is not None else None
    if f is None:
        raise ConfigError(f"{key}: no such setting")
    HOST_DEFAULTS[key] = _coerce(f, value, key)


def default_config():
    """The defaults: the ones above, under the host's (`HOST_DEFAULTS`)."""
    cfg = Config()
    for key, value in HOST_DEFAULTS.items():
        sec, _, name = key.partition(".")
        setattr(getattr(cfg, sec), _field_of(getattr(cfg, sec), name).name, value)
    return cfg


def load(path=None, overrides=(), base=None):
    """A Config from the TOML file at `path` (or none), then `overrides`
    ["section.key=value", …], over `default_config()`. Relative paths in
    [run] and [topic] are read against the config file's folder. Raises
    ConfigError listing every problem."""
    import tomllib
    cfg = base or default_config()
    errors = []
    data = {}
    root = Path(path).resolve().parent if path else Path.cwd()
    if path:
        try:
            data = tomllib.loads(Path(path).read_text())
        except (OSError, tomllib.TOMLDecodeError) as e:
            raise ConfigError(f"{path}: {e}") from e
    for item in overrides or ():
        if "=" not in item or "." not in item.split("=", 1)[0]:
            errors.append(f"--set {item!r}: expected section.key=value")
            continue
        k, v = item.split("=", 1)
        sec, key = k.strip().split(".", 1)
        data.setdefault(sec, {})[key] = parse_value(v.strip())
    sections = {f.name for f in dataclasses.fields(cfg)}
    for sec, values in data.items():
        section = getattr(cfg, sec) if sec in sections else None
        if section is None or not isinstance(values, dict):
            errors.append(f"[{sec}]: no such section")
            continue
        for key, value in values.items():
            f = _field_of(section, key)
            if f is None:
                errors.append(f"{sec}.{key}: no such setting")
                continue
            try:
                setattr(section, f.name, _coerce(f, value, f"{sec}.{key}"))
            except ConfigError as e:
                errors.append(str(e))
    for sec, key in (("run", "graph"), ("run", "out"), ("run", "from_"), ("run", "env_file"),
                     ("topic", "file")):
        section = getattr(cfg, sec)
        v = getattr(section, key)
        if v and not Path(v).is_absolute():
            setattr(section, key, str((root / v).resolve()))
    errors += validate(cfg)
    if errors:
        raise ConfigError("the config cannot run:\n" + "\n".join(f"  - {e}" for e in errors))
    return cfg


def validate(cfg):
    """Every problem a config has before any call (no files read but the
    ones it names)."""
    errs = []
    r, t, s2 = cfg.run, cfg.topic, cfg.stage2
    if not r.graph:
        errs.append("run.graph: required")
    elif not Path(r.graph).exists():
        errs.append(f"run.graph: {r.graph} does not exist")
    if not r.out:
        errs.append("run.out: required")
    if r.concurrency < 1:
        errs.append("run.concurrency: at least 1")
    from .runner import BACKENDS as registered
    if r.backend not in set(BACKENDS) | set(registered):
        errs.append(f"run.backend: {r.backend!r} is not one of "
                    f"{', '.join(sorted(set(BACKENDS) | set(registered)))}")
    rs, re_ = point_rank(r.start), point_rank(r.end)
    if rs is None:
        errs.append(f"run.start: {r.start!r} is no point (see settings.POINTS)")
    if re_ is None:
        errs.append(f"run.end: {r.end!r} is no point")
    if rs is not None and re_ is not None and rs > re_:
        errs.append(f"run.start {r.start} comes after run.end {r.end}")
    caps = {"replan": cfg.stage1.replan_rounds, "claims": s2.claim_rounds + 1,
            "texts": s2.text_rounds + 1, "review": cfg.stage3.rounds,
            "reviewed": cfg.stage3.rounds}
    for name in ("start", "end"):
        pr = point_round(getattr(r, name))
        if pr and not 1 <= pr[1] <= caps[pr[0]]:
            errs.append(f"run.{name}: {getattr(r, name)} is past the settings' rounds "
                        f"(at most {caps[pr[0]]})")
    for name in ("start", "end"):
        pr = point_round(getattr(r, name))
        if pr and pr[0] == "review" and pr[1] != 1:
            errs.append(f"run.{name}: only round 1's review (stage3.round1.review) "
                        f"is a point of its own")
    if r.end.startswith("stage3.") and not s2.qc:
        errs.append("run.end in stage 3 needs stage2.qc (the review reads the QC report)")
    if t.source == "bank" and not t.id and r.backend != "mock" and rs == RANK_STAGE1_START:
        saved = r.out and any((Path(r.out) / f).exists()
                              for f in (L.STAGE1_STATE_FILE, L.CHECKPOINT_FILE))
        if not (r.resume and saved):
            errs.append("topic.id: a bank topic id is required (or source = benchmark / file)")
    if t.source == "file":
        if not t.file:
            errs.append("topic.file: required with source = file")
        elif not Path(t.file).exists():
            errs.append(f"topic.file: {t.file} does not exist")
        elif rs is not None and rs < RANK_STAGE1_END and rs != RANK_STAGE1_START:
            errs.append("run.start: a given plan skips stage 1; start at stage1.start or later "
                        "than stage1.end")
    if t.framing == "benchmark" and t.source != "benchmark":
        errs.append("topic.framing = benchmark needs topic.source = benchmark")
    if s2.claim_words and (len(s2.claim_words) != 2
                           or not all(isinstance(x, int) and x >= 0 for x in s2.claim_words)
                           or s2.claim_words[0] > s2.claim_words[1]):
        errs.append("stage2.claim_words: [min, max] with 0 <= min <= max, or []")
    for k, v in cfg.advanced.effort_by_kind.items():
        if v not in EFFORTS:
            errs.append(f"advanced.effort_by_kind.{k}: {v!r} is not one of {', '.join(EFFORTS)}")
    if cfg.advanced.models and r.backend != "api":
        errs.append("advanced.models: per-task routing needs backend = api")
    if r.env_file and r.backend != "api":
        errs.append("run.env_file: only the api backend reads an env file")
    return errs


#: every point name, for documentation and error messages (<k>: a round)
POINTS = ("stage1.start", "stage1.check0", "stage1.replan<k>", "stage1.end",
          "stage2.annotated", "stage2.claims.round<k>", "stage2.claims.end",
          "stage2.generated", "stage2.texts.round<k>", "stage2.end",
          "stage3.round<k>.review", "stage3.round<k>", "stage3.end")


def describe():
    """Every setting as `section.key = default  # doc [choices]` lines."""
    lines, defaults = [], default_config()
    for sec in dataclasses.fields(Config):
        lines.append(f"[{sec.name}]")
        for f in dataclasses.fields(sec.default_factory()):
            d = getattr(getattr(defaults, sec.name), f.name)
            ch = f.metadata.get("choices")
            lines.append(f"{_key(f.name)} = {json.dumps(d)}  # {f.metadata['doc']}"
                         + (f" [{' | '.join(ch)}]" if ch else ""))
        lines.append("")
    return "\n".join(lines)
