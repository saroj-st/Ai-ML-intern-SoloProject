"""The SkillBridge pipeline: requirements -> retrieve -> judge -> plan (+ follow-up chat)."""
import os

import prompts as P
from utils import (
    call_json,
    call_llm,
    compute_fit_score,
    enforce_grounding,
    validate_gap_results,
    validate_plan,
    validate_requirements,
)

MIN_JOB_CHARS = 30
MAX_JOB_CHARS = 6000


def _min_sim(index):
    """MIN_SIMILARITY in .env wins; otherwise use the default for the active embedding backend."""
    raw = os.getenv("MIN_SIMILARITY", "").strip()
    try:
        return float(raw) if raw else index.default_min_sim
    except ValueError:
        return index.default_min_sim


def _query_for(req):
    """Skill name plus its aliases: a cheap query expansion so 'ReactJS' also finds notes about 'React'."""
    return " ".join([req["skill"], *req.get("aliases", [])])


def extract_requirements(text, mode="Job post"):
    text = (text or "").strip()
    if len(text) < MIN_JOB_CHARS:
        raise ValueError("The job post / client brief is too short. Paste the full text.")
    data = call_json(
        P.REQUIREMENTS_SYSTEM,
        P.build_requirements_user(mode, text[:MAX_JOB_CHARS]),
        validate_requirements,
    )
    if not data["requirements"]:
        raise ValueError("No skills could be found in this text. Paste a real job post or client brief.")
    return data


def analyze_gaps(index, reqs_data, k=3, min_sim=None):
    if index.count() == 0:
        raise ValueError("Your notes library is empty. Add notes first (tab 1).")
    min_sim = _min_sim(index) if min_sim is None else min_sim
    reqs = reqs_data["requirements"]

    # RETRIEVE: for each required skill, find the closest chunks in the user's notes
    retrieved = [index.query(_query_for(r), k) for r in reqs]

    # JUDGE: one LLM call sees every skill with its own excerpts
    llm = call_json(P.GAP_SYSTEM, P.build_gap_user(reqs, retrieved), validate_gap_results)
    by_name = {x["skill"].lower(): x for x in llm["results"]}
    same_length = len(llm["results"]) == len(reqs)

    results = []
    for i, (r, chunks) in enumerate(zip(reqs, retrieved)):
        item = by_name.get(r["skill"].lower()) or (llm["results"][i] if same_length else None)
        extra = []
        if item is None:
            extra = ["no_model_verdict"]
            item = {
                "skill": r["skill"], "status": "missing", "evidence_quote": "",
                "source": "", "confidence": 0.3,
                "reason": "The model returned no verdict for this skill.",
            }
        item = enforce_grounding(item, chunks, min_sim)  # code-level hallucination guard
        item["flags"] = extra + item["flags"]
        item["skill"], item["importance"] = r["skill"], r["importance"]
        results.append(item)
    return {
        "role_title": reqs_data["role_title"],
        "results": results,
        "fit_score": compute_fit_score(results),
    }


def make_plan(report, days=14, hours=2.0, level="Beginner", tone="Simple",
              language="English", mode="Job post"):
    order = {"missing": 0, "partial": 1}
    gaps = sorted(
        (r for r in report["results"] if r["status"] != "covered"),
        key=lambda r: (r["importance"] != "must", order[r["status"]]),
    )
    covered = [r for r in report["results"] if r["status"] == "covered"]
    return call_json(
        P.PLAN_SYSTEM,
        P.build_plan_user(gaps, covered, days, hours, level, tone, language, mode),
        lambda d: validate_plan(d, days, hours),
    )


def summarize_report(report):
    if not report:
        return ""
    lines = [f"Role: {report['role_title']} | fit score {report['fit_score']}/100"]
    for r in report["results"]:
        lines.append(f"- {r['skill']} ({r['importance']}): {r['status']} - {r['reason']}")
    return "\n".join(lines)


def chat_answer(index, question, report, history):
    chunks = index.query(question, 4) if index.count() else []
    messages = [{"role": "system", "content": P.build_chat_system(summarize_report(report), chunks)}]
    for m in (history or [])[-6:]:  # short conversation memory
        if m.get("role") in ("user", "assistant"):
            messages.append({"role": m["role"], "content": str(m["content"])})
    messages.append({"role": "user", "content": question})
    return call_llm(messages, json_mode=False, temperature=0.3, max_tokens=800)
