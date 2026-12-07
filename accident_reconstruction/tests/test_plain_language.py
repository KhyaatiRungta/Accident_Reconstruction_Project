"""Plain-language section: template sentences cite only verified items; the AI summary is used only when every
sentence passes the checks (fake model, no network)."""
import json

import pytest

from accrecon import llm_summary
from accrecon.plain_language import build_plain_language, cite
from accrecon.report_generation import build_final_report, run_phase6
from tests.test_phase6 import _checker, clip  # noqa: F401  (fixture)


def test_template_section_is_built_from_the_report(clip):
    rep = build_final_report(clip)
    pl = build_plain_language(rep)
    assert "1 moment" in pl.headline
    first = pl.what_happened[0]
    assert first.claim_ids == ["C01"] and first.evidence_ids == ["E001", "E002"]
    assert "pedestrian P1 was hit by vehicle V1" in first.text and "clearly supports" in first.text
    assert '"the car touches the pedestrian"' in pl.what_happened[1].text            # verbatim, quoted
    assert pl.not_confirmed and pl.not_confirmed[0].claim_ids == ["C03"]
    assert pl.factors[0].factor_ids == ["F01"] and "not a cause" in pl.factors[0].text
    assert "80 km/h" not in json.dumps(pl.model_dump())                               # unsupported claim never appears
    assert cite(first) == "[C01; evidence E001, E002]"
    assert len(pl.glossary) >= 8 and all(len(v) > 60 for v in pl.glossary.values())


def test_report_with_plain_section_passes_the_checker(clip):
    run_phase6(clip, log=lambda m: None)
    rep = json.loads((clip / "final_report.json").read_text(encoding="utf-8"))
    assert rep["plain_language"]["ai_summary"] == [] and "disabled" in rep["plain_language"]["ai_note"]
    res = _checker().check_clip(clip)
    assert all(v["ok"] for v in res.values()), {k: v for k, v in res.items() if not v["ok"]}


GOOD = {"sentences": [{"text": "A car (V1) appears to have hit a pedestrian (P1) between 0.8 and 1.4 seconds.",
                       "cites": ["C01"]},
                      {"text": "The car seems to have slowed down just before; this is not a cause.", "cites": ["F01"]},
                      {"text": "Whether the pedestrian is lying on the road afterwards is not shown.", "cites": ["C03"]}]}


@pytest.mark.parametrize("bad, why", [
    ({"text": "The car was going 80 km/h.", "cites": ["C01"]}, "forbidden"),
    ({"text": "The pedestrian was hit.", "cites": []}, "no citation"),
    ({"text": "The pedestrian was hit.", "cites": ["C99"]}, "not in the statements"),
    ({"text": "The car hit P1 at 7.5 seconds.", "cites": ["C01"]}, "numbers"),
    ({"text": "The car clearly touched the pedestrian.", "cites": ["C02"]}, "certainty"),
    ({"text": "The pedestrian is lying on the road.", "cites": ["C03"]}, "not-confirmed"),
    ({"text": "V7 was involved.", "cites": ["C01"]}, "labels"),
    ({"text": "The crash happened because the car braked.", "cites": ["C01"]}, "cause"),
])
def test_validator_rejects_unsafe_sentences(clip, bad, why):
    rep = build_final_report(clip)
    ok, problems = llm_summary.validate(GOOD["sentences"], rep)
    assert len(ok) == 3 and not problems
    ok, problems = llm_summary.validate(GOOD["sentences"] + [bad], rep)
    assert ok == [] and why in " ".join(problems)


def test_ai_summary_used_only_after_checks_with_retry_and_cache(clip, monkeypatch):
    monkeypatch.delenv("ACCRECON_DISABLE_AI_SUMMARY")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    rep = build_final_report(clip)
    calls = []

    def fake(model, messages, key, timeout, max_tokens=800):
        calls.append(messages)
        assert "clip_x" not in json.dumps(messages) and "CAM1" not in json.dumps(messages)   # no metadata sent
        return json.dumps({"sentences": [{"text": "It was 80 km/h.", "cites": ["C01"]}]}) if len(calls) == 1 \
            else json.dumps(GOOD)
    opts = {"enabled": True, "model": "test/model", "max_attempts": 2}
    sents, source, note = llm_summary.ai_summary(rep, clip, opts, log=lambda m: None, caller=fake)
    assert len(calls) == 2 and "failed these checks" in calls[1][-1]["content"]
    assert len(sents) == 3 and sents[0].evidence_ids == ["E001", "E002"] and "test/model" in source and note is None
    sents2, _, _ = llm_summary.ai_summary(rep, clip, opts, log=lambda m: None,
                                          caller=lambda *a: pytest.fail("cached: no second call"))
    assert [s.text for s in sents2] == [s.text for s in sents]


def test_ai_summary_falls_back_when_always_rejected_or_no_key(clip, monkeypatch):
    monkeypatch.delenv("ACCRECON_DISABLE_AI_SUMMARY")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(llm_summary, "api_key", lambda name="": "")
    rep = build_final_report(clip)
    sents, _, note = llm_summary.ai_summary(rep, clip, {"enabled": True}, log=lambda m: None)
    assert sents == [] and "no OpenRouter key" in note
    monkeypatch.setattr(llm_summary, "api_key", lambda name="": "test-not-a-key")
    bad = lambda *a: json.dumps({"sentences": [{"text": "Someone is to blame.", "cites": ["C01"]}]})
    sents, _, note = llm_summary.ai_summary(rep, clip, {"enabled": True, "model": "m2"}, log=lambda m: None, caller=bad)
    assert sents == [] and "rejected" in note


def test_thin_summary_is_rejected_and_empty_clip_is_not_sent(clip, monkeypatch):
    rep = build_final_report(clip)
    ok, problems = llm_summary.validate(GOOD["sentences"][:1], rep)
    assert ok == [] and "covering every moment" in problems[0]
    monkeypatch.delenv("ACCRECON_DISABLE_AI_SUMMARY")
    empty = rep.model_copy(update={"windows": [], "windows_not_established": []})
    sents, _, note = llm_summary.ai_summary(empty, clip, {"enabled": True}, log=lambda m: None,
                                            caller=lambda *a: pytest.fail("nothing to summarise: no call"))
    assert sents == [] and "no verified statements" in note
