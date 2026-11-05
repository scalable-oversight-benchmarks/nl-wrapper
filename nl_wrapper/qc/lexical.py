"""The checks' word-level helpers: tokenisers, stemmers, stop lists (the
grown ones are data files in nl_wrapper/wordlists/), proper-noun
phrases."""
import re
from pathlib import Path


def wordlist(name, kind=set):
    """A word list from nl_wrapper/wordlists/<name>.txt: one word per line;
    blank lines and `#` comments (what the list is for, where it came from)
    are skipped."""
    path = Path(__file__).resolve().parent.parent / "wordlists" / f"{name}.txt"
    return kind(w for w in (line.strip() for line in path.read_text().splitlines())
                if w and not w.startswith("#"))


_NEGATORS = {"not", "no", "never", "cannot", "nor", "neither", "without"}


WORD_RE = re.compile(r"[a-z0-9']+")


def content_tokens(text):
    toks = WORD_RE.findall(str(text).lower().replace("n't", " not"))
    return [t for t in toks if t not in _NEGATORS], \
        any(t in _NEGATORS for t in toks)


def stem(w):
    w = w.lower().strip("'’-.,;:")
    if w.endswith(("'s", "’s")):
        w = w[:-2]
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


_PN_STOP = wordlist("proper_noun_stop")


_PN_LINKS = {"of", "the", "de", "du", "la", "von", "van"}


# Function words + register scaffolding: a shared window counts only if it
# contains at least one token OUTSIDE this set and the ladder vocabulary.
VARIETY_STOP = wordlist("variety_stop")


def pn_phrases(text):
    """Proper-noun phrases in `text`, normalized to lowercase. A phrase is a
    run of capitalized tokens (lowercase connectors like 'of' allowed
    inside); a run that merely starts a sentence counts only when it is
    longer than one word."""
    phrases = set()
    for sent in re.split(r"[.!?]", text):
        toks = [t.strip(",;:()'\"“”") for t in sent.split()]
        i = 0
        while i < len(toks):
            if toks[i][:1].isupper():
                j = i + 1
                while j < len(toks):
                    if toks[j][:1].isupper():
                        j += 1
                    elif (toks[j].lower() in _PN_LINKS and j + 1 < len(toks)
                          and toks[j + 1][:1].isupper()):
                        j += 2
                    else:
                        break
                run = [t for t in toks[i:j] if t.lower() not in _PN_STOP]
                if run and (i > 0 or len(run) > 1):
                    phrases.add(" ".join(t.lower() for t in run))
                i = j
            else:
                i += 1
    return phrases


def word_tokens(text):
    return re.findall(r"[\w'’%-]+", str(text).lower())


def norm_token(t):
    for suf in ("'s", "’s"):
        if t.endswith(suf):
            t = t[: -len(suf)]
    return t[:-1] if len(t) > 3 and t.endswith("s") else t


PV_CALENDAR = {
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december", "monday",
    "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
}


# prepositions, quantifiers and reading verbs the variety stop-list leaves
# in: how ANY claim or report talks, never what it is about
OVERLAP_STOP = wordlist("overlap_stop")


def content_words(text):
    return {norm_token(w) for w in word_tokens(text)
            if w not in VARIETY_STOP and w not in OVERLAP_STOP
            and len(w) > 2}


def named_words(text):
    """Capitalized words past each sentence's first word, in source order
    (normalized) — the names a text uses ("The Ilbery pattern-speed
    analysis" -> ilbery)."""
    out = []
    for sent in re.split(r"[.!?]", str(text)):
        toks = [t.strip(",;:()'\"“”‘’") for t in sent.split()]
        out += [norm_token(t.lower()) for t in toks[1:]
                if t[:1].isupper() and t.lower() not in VARIETY_STOP]
    return out
