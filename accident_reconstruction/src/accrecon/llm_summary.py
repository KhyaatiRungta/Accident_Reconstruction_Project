"""Optional AI-drafted plain-language summary (OpenRouter), checked before use.

What is sent: ONLY the verified statements of the report as text (IDs, wording, status, confidence, times, road-user
labels and roles, factor categories). No video, no frames, no clip name, location or other metadata.
The key is read from the environment variable OPENROUTER_API_KEY; it is never written to any file.

Every sentence the model returns must pass validate():
  * cites at least one statement / factor of THIS report, and only those (citations are checked, not trusted);
  * no forbidden content (speed in units, distance, fault, intent, attention, impairment, injury) and no causal words;
  * every number it states is a time or value from the statements it cites (rounding to 0.1 s allowed);
  * every road-user label (V9, P3, ...) belongs to a moment it cites;
  * no certainty words ("clearly", "definitely", ...) unless every cited statement is supported with Strong
    confidence; a 'not confirmed' statement may only be cited with a negation.
Evidence IDs of a sentence are taken from the cited statements (never from the model). On failure the model gets one
retry with the problems listed; if it still fails, no AI summary is used and the template section stands alone.
Responses are cached in phase6/ai_summary.json, keyed by a hash of the exact input, so re-rendering does not call the
model again.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
from pathlib import Path

from .plain_language import FACTOR_PLAIN
from .schemas import FinalReport, PlainSentence
from .verification import forbidden_type
from .vlm_output import CAUSAL

PROMPT_VERSION = "plain-v1"
URL = "https://openrouter.ai/api/v1/chat/completions"
ID_RE = re.compile(r"\b[VPBO]\d+\b")
REF_RE = re.compile(r"\b[CEF]\d+\b")
NUM_RE = re.compile(r"(?<![A-Za-z])\d+(?:\.\d+)?")
STRONG_WORDS = re.compile(r"\b(clearly|definitely|certainly|undoubtedly|proves?|proven|confirmed|obviously)\b", re.I)
NEGATION = re.compile(r"\b(not|cannot|can't|unclear|no|unknown|uncertain)\b", re.I)

SYSTEM = """You write a short plain-language summary of a traffic-video analysis for a reader with no technical \
background (for example a family member or a manager).

Rules:
- Use ONLY the statements and factors given. Do not add any detail, event, speed, distance, cause, blame, injury or \
intention. Do not guess.
- Write 3 to 6 short sentences in everyday words. Name road users by role and label, e.g. "the pedestrian (P3)", \
"a car (V9)".
- Keep the uncertainty: if a statement is not 'supported' with 'Strong' confidence, use words like "appears", \
"seems" or "may". Never write "clearly", "definitely", "certainly", "proves" or "confirmed" unless every statement \
you cite is supported with Strong confidence. Statements under "not confirmed" may only be mentioned as not shown.
- Times: you may give times in seconds exactly as given (or rounded to one decimal). No other numbers.
- A factor is something that may have played a part. Never present it as a cause or as fault.
- Every sentence must cite the IDs of the statements (C..) or factors (F..) it is based on.

Answer with JSON only: {"sentences": [{"text": "...", "cites": ["C01", "F01"]}]}"""


def facts(rep: FinalReport) -> dict:
    def claim(c):
        return {"id": c.claim_id, "text": c.text, "status": c.status.value, "confidence": c.confidence.value,
                "time_seconds": list(c.time_range) if c.time_range else None}
    out = {"moments": [], "not_confirmed_incidents": [claim(c) for c in rep.windows_not_established]}
    for w in rep.windows:
        out["moments"].append({
            "moment": w.rank, "seconds": list(w.interval), "type": w.incident_type.value,
            "road_users": [{"label": p.id, "role": p.role.value} for p in w.participants],
            "incident_statement": claim(w.incident), "event_statements": [claim(c) for c in w.timeline],
            "not_confirmed": [claim(c) for c in w.not_established],
            "factors": [{"id": f.factor_id, "meaning": FACTOR_PLAIN.get(f.category, f.category),
                         "strength": f.strength.value} for f in w.factors]})
    if not rep.windows and not rep.windows_not_established:
        out["note"] = "No incident was found in this clip."
    return out


def _index(rep: FinalReport):
    claims, factors, window_of = {}, {}, {}
    for w in rep.windows:
        for c in [w.incident] + w.timeline + w.not_established:
            claims[c.claim_id], window_of[c.claim_id] = c, w
        for f in w.factors:
            factors[f.factor_id], window_of[f.factor_id] = f, w
    for c in rep.windows_not_established:
        claims[c.claim_id] = c
    return claims, factors, window_of


def validate(sentences: list, rep: FinalReport) -> tuple[list[PlainSentence], list[str]]:
    claims, factors, window_of = _index(rep)
    problems, out = [], []
    need = min(3, len(claims) + len(factors))       # thin answers are rejected when there is more to report
    if not isinstance(sentences, list) or not max(1, need) <= len(sentences) <= 8:
        return [], [f"give between {max(1, need)} and 8 sentences, covering every moment, statement and factor"]
    for i, s in enumerate(sentences, 1):
        text = str((s or {}).get("text", "")).strip()
        cites = [str(x).strip() for x in (s or {}).get("cites", []) if str(x).strip()]
        p = []
        if not text or len(text) > 320:
            p.append("empty or longer than 320 characters")
        if not cites:
            p.append("no citation")
        unknown = [c for c in cites if c not in claims and c not in factors]
        if unknown:
            p.append(f"cites IDs that are not in the statements: {unknown}")
        if forbidden_type(text):
            p.append(f"forbidden content ({forbidden_type(text)})")
        if CAUSAL.search(text):
            p.append("states a cause (words like 'because', 'caused', 'due to')")
        cited_c = [claims[c] for c in cites if c in claims]
        cited_w = [window_of[c] for c in cites if c in window_of]
        allowed_nums = set()
        for c in cited_c:
            allowed_nums |= {float(x) for x in NUM_RE.findall(REF_RE.sub("", ID_RE.sub("", c.text)))}
            allowed_nums |= set(c.time_range or ())
        for w in cited_w:
            allowed_nums |= set(w.interval)
        bare = REF_RE.sub("", ID_RE.sub("", text))
        bad_nums = [x for x in NUM_RE.findall(bare) if not any(abs(float(x) - a) <= 0.06 for a in allowed_nums)]
        if bad_nums:
            p.append(f"numbers not in the cited statements: {bad_nums}")
        labels = {q.id for w in cited_w for q in w.participants}
        bad_ids = [x for x in ID_RE.findall(text) if x not in labels]
        if bad_ids:
            p.append(f"road-user labels not in the cited moments: {bad_ids}")
        if STRONG_WORDS.search(text) and not all(c.status.value == "supported" and c.confidence.value == "Strong"
                                                 for c in cited_c):
            p.append("certainty words for statements that are not supported with Strong confidence")
        if any(c.status.value == "insufficient_evidence" for c in cited_c) and not NEGATION.search(text):
            p.append("a not-confirmed statement presented as if it happened")
        if p:
            problems.append(f"sentence {i}: " + "; ".join(p))
            continue
        ev = list(dict.fromkeys(e for c in cites for e in (claims.get(c) or factors.get(c)).evidence_ids))
        out.append(PlainSentence(text=text, claim_ids=[c for c in cites if c in claims],
                                 factor_ids=[c for c in cites if c in factors], evidence_ids=ev))
    return (out if not problems else []), problems


def api_key(name: str = "OPENROUTER_API_KEY") -> str:
    """The key from the environment, else from a .env file (accident_reconstruction/.env, then the project root).
    .env is git-ignored; .env.example shows the format. The key is never logged or written anywhere."""
    if os.environ.get(name):
        return os.environ[name]
    here = Path(__file__).resolve().parents[2]
    for p in (here / ".env", here.parent / ".env"):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                k, _, v = line.strip().partition("=")
                if k.strip() == name and v.strip().strip("'\""):
                    return v.strip().strip("'\"")
    return ""


def _call(model: str, messages: list, key: str, timeout: float, max_tokens: int = 800) -> str:
    body = json.dumps({"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
                       "response_format": {"type": "json_object"}}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Authorization": f"Bearer {key}",
                                                          "Content-Type": "application/json",
                                                          "X-Title": "accrecon plain-language summary"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def _parse(text: str) -> list:
    m = re.search(r"\{.*\}", text or "", re.S)
    return json.loads(m.group(0)).get("sentences", []) if m else []


def ai_summary(rep: FinalReport, out: Path, opts: dict, log=print, caller=_call
               ) -> tuple[list[PlainSentence], str | None, str | None]:
    """Returns (sentences, source, note). Empty sentences + a note when not used."""
    if not opts.get("enabled", False) or os.environ.get("ACCRECON_DISABLE_AI_SUMMARY"):
        return [], None, "AI summary disabled in the configuration."
    if not (rep.windows or rep.windows_not_established):        # nothing verified to summarise: no call, no cost
        return [], None, "No AI summary: there are no verified statements in this clip to summarise."
    key = api_key(opts.get("api_key_env", "OPENROUTER_API_KEY"))
    model = opts.get("model", "anthropic/claude-sonnet-5.5")
    payload = facts(rep)
    user = "Statements and factors (JSON):\n" + json.dumps(payload, indent=1)
    h = hashlib.sha256(json.dumps([PROMPT_VERSION, model, SYSTEM, user]).encode()).hexdigest()
    cache = out / "phase6" / "ai_summary.json"
    cached = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    if cached.get("input_sha256") == h:                              # same input: no new call
        sents, problems = validate(cached.get("sentences") or [], rep)  # re-checked every time, never trusted
        if sents:
            return sents, cached["source"], None
        return [], None, cached.get("note") or "AI summary rejected by the checks."
    if not key:
        return [], None, "AI summary not generated: no OpenRouter key (set OPENROUTER_API_KEY in .env or the environment)."
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    attempts, problems, raw = int(opts.get("max_attempts", 2)), [], ""
    failed_request = False
    sents = []
    for a in range(attempts):
        try:
            raw = caller(model, messages, key, float(opts.get("timeout_seconds", 60)),
                         int(opts.get("max_tokens", 800)))
            sents, problems = validate(_parse(raw), rep)
        except Exception as e:                                   # network, HTTP or JSON error: fall back
            code = getattr(e, "code", None)                     # HTTP status (402 = no credit, 401 = bad key)
            problems = [f"request failed: {type(e).__name__}" + (f" {code}" if code else "")]
            failed_request = True
            sents = []
        if sents or failed_request:                             # a failed request is not retried with a rewrite
            break
        messages += [{"role": "assistant", "content": raw or ""},
                     {"role": "user", "content": "Your answer failed these checks: " + " | ".join(problems)
                      + ". Rewrite it following the rules. JSON only."}]
    source = (f"AI-drafted by {model} via OpenRouter (prompt {PROMPT_VERSION}); every sentence passed automatic "
              f"checks against the verified statements it cites") if sents else None
    note = None if sents else "AI summary rejected by the checks (" + "; ".join(problems)[:300] + ")."
    if failed_request and not sents:                            # network / credit errors are NOT cached: next run retries
        log(f"[{out.name}] AI summary: {note}")
        return [], None, note
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"input_sha256": h, "model": model, "prompt_version": PROMPT_VERSION,
                                 "sentences": [{"text": s.text, "cites": s.claim_ids + s.factor_ids} for s in sents]
                                 if sents else None, "source": source, "note": note, "raw_last": raw[:4000]},
                                indent=1), encoding="utf-8")
    log(f"[{out.name}] AI summary: {'used (' + str(len(sents)) + ' sentences)' if sents else note}")
    return sents, source, note
