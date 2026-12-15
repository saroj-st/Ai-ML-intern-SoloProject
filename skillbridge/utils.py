"""API calls, JSON parsing/validation and scoring helpers."""
import json
import os
import re

from dotenv import load_dotenv

load_dotenv()

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "llama-3.3-70b-versatile"
MAX_SKILLS = 15
VALID_STATUS = ("covered", "partial", "missing")
VALID_IMPORTANCE = ("must", "nice")


class LLMJSONError(Exception):
    """The model kept returning JSON that fails our schema checks."""


# ---------------------------------------------------------------- API calls
_client = None


def _get_client():
    global _client
    if _client is None:
        key = os.getenv("LLM_API_KEY", "").strip()
        if not key:
            raise RuntimeError(
                "LLM_API_KEY is missing. Copy .env.example to .env and add your key."
            )
        from openai import OpenAI

        _client = OpenAI(
            api_key=key, base_url=os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL)
        )
    return _client


def call_llm(messages, json_mode=False, temperature=0.2, max_tokens=2500):
    """One chat completion. Works with any OpenAI-format API (Groq, OpenRouter, OpenAI)."""
    from openai import BadRequestError

    client = _get_client()
    kwargs = dict(
        model=os.getenv("LLM_MODEL", DEFAULT_MODEL),
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    try:
        resp = client.chat.completions.create(**kwargs)
    except BadRequestError:
        if not json_mode:
            raise
        # Some models/providers reject response_format; the prompt still demands JSON.
        kwargs.pop("response_format")
        resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content or ""


def call_json(system, user, validator, retries=1):
    """Ask for JSON, parse it, validate it in code; on failure tell the model what was wrong."""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    last_err = None
    for _ in range(retries + 1):
        raw = call_llm(messages, json_mode=True)
        try:
            return validator(parse_json(raw))
        except ValueError as e:  # JSONDecodeError is a ValueError too
            last_err = e
            messages += [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": f"That output was invalid: {e}. "
                    "Return ONLY the corrected JSON object in the required shape.",
                },
            ]
    raise LLMJSONError(
        f"The model did not return valid JSON after {retries + 1} tries ({last_err}). "
        "Try again or use a stronger model."
    )


# ------------------------------------------------------------------ parsing
def parse_json(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty response")
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    try:
        data = json.loads(t)
    except json.JSONDecodeError:
        start, end = t.find("{"), t.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("no JSON object found")
        try:
            data = json.loads(t[start : end + 1])
        except json.JSONDecodeError as e:
            raise ValueError(f"invalid JSON ({e})")
    if not isinstance(data, dict):
        raise ValueError("top-level JSON must be an object")
    return data


def _to_float(value, default):
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def _aliases(value):
    if not isinstance(value, list):
        return []
    return [str(a).strip()[:40] for a in value if str(a).strip()][:3]


def validate_requirements(d):
    reqs = d.get("requirements")
    if not isinstance(reqs, list):
        raise ValueError("'requirements' must be a list")
    out, seen = [], set()
    for r in reqs:
        if isinstance(r, str):
            r = {"skill": r}
        if not isinstance(r, dict):
            continue
        skill = str(r.get("skill", "")).strip()
        if not skill or skill.lower() in seen:
            continue
        seen.add(skill.lower())
        importance = str(r.get("importance", "must")).lower().strip()
        if importance not in VALID_IMPORTANCE:
            importance = "must"
        out.append(
            {
                "skill": skill[:80],
                "importance": importance,
                "context": str(r.get("context", "")).strip()[:200],
                "aliases": _aliases(r.get("aliases")),
            }
        )
    return {
        "role_title": str(d.get("role_title") or "Unknown").strip()[:120],
        "requirements": out[:MAX_SKILLS],
    }


def validate_gap_results(d):
    res = d.get("results")
    if not isinstance(res, list):
        raise ValueError("'results' must be a list")
    out = []
    for r in res:
        if not isinstance(r, dict):
            raise ValueError("each result must be an object")
        skill = str(r.get("skill", "")).strip()
        status = str(r.get("status", "")).lower().strip()
        if not skill:
            raise ValueError("a result has no 'skill'")
        if status not in VALID_STATUS:
            raise ValueError(
                f"status '{status}' for '{skill}' must be covered, partial or missing"
            )
        out.append(
            {
                "skill": skill,
                "status": status,
                "evidence_quote": str(r.get("evidence_quote", "")).strip(),
                "source": str(r.get("source", "")).strip(),
                "confidence": _to_float(r.get("confidence"), 0.5),
                "reason": str(r.get("reason", "")).strip()[:300],
            }
        )
    return {"results": out}


def validate_plan(d, days, hours_per_day):
    steps = d.get("steps")
    if not isinstance(steps, list):
        raise ValueError("'steps' must be a list")
    clean, total = [], 0.0
    for s in steps:
        if not isinstance(s, dict):
            continue
        tasks = s.get("tasks", [])
        if not isinstance(tasks, list):
            tasks = [str(tasks)]
        try:
            hrs = max(0.0, float(s.get("hours", 0)))
        except (TypeError, ValueError):
            hrs = 0.0
        total += hrs
        clean.append(
            {
                "days": str(s.get("days", "")).strip(),
                "skill": str(s.get("skill", "")).strip(),
                "tasks": [str(t).strip() for t in tasks if str(t).strip()],
                "hours": hrs,
            }
        )
    mini = d.get("mini_project")
    mini = mini if isinstance(mini, dict) else {}
    pitch = d.get("pitch_points", [])
    pitch = [str(p).strip() for p in pitch if str(p).strip()] if isinstance(pitch, list) else []
    warnings = []
    budget = days * hours_per_day
    if total > budget * 1.1:
        warnings.append(
            f"Plan needs about {total:g} hours but you have {budget:g} "
            f"({days} days x {hours_per_day:g} h). Trim it or add days."
        )
    return {
        "summary": str(d.get("summary", "")).strip(),
        "steps": clean,
        "mini_project": {
            "title": str(mini.get("title", "")).strip(),
            "description": str(mini.get("description", "")).strip(),
            "skills_practiced": [str(x) for x in mini.get("skills_practiced", []) if x]
            if isinstance(mini.get("skills_practiced", []), list)
            else [],
        },
        "pitch_points": pitch,
        "warnings": warnings,
    }


# ------------------------------------------------- grounding / hallucination guard
def _norm(text):
    text = text.lower().replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", text).strip(" \"'.\u2026")


def verify_quote(quote, chunks):
    """True only if the model's evidence quote really appears in a retrieved chunk."""
    q = _norm(quote.replace("...", " ").replace("\u2026", " "))
    if len(q) < 8:
        return False
    return any(q in _norm(c["text"]) for c in chunks)


def _source_of_quote(quote, chunks):
    q = _norm(quote.replace("...", " ").replace("\u2026", " "))
    for c in chunks:
        if q in _norm(c["text"]):
            return c["source"]
    return ""


def enforce_grounding(item, chunks, min_sim):
    """Code-level checks on the model's verdict so it cannot claim skills the notes don't show."""
    item = dict(item)
    flags = []
    best = max((c["sim"] for c in chunks), default=0.0)
    if best < min_sim:
        if item["status"] != "missing":
            flags.append("no_relevant_notes")
        item.update(
            status="missing",
            evidence_quote="",
            source="",
            confidence=0.8,
            reason="No note was similar enough to this skill.",
        )
    elif item["status"] != "missing":
        if verify_quote(item["evidence_quote"], chunks):
            item["source"] = _source_of_quote(item["evidence_quote"], chunks)
        else:
            flags.append("quote_not_verified")
            item["status"] = "partial" if item["status"] == "covered" else "missing"
            item["evidence_quote"] = ""
            item["source"] = ""
            item["confidence"] = min(item["confidence"], 0.4)
    item["flags"] = flags
    item["best_similarity"] = round(best, 2)
    return item


def compute_fit_score(results):
    """0-100. 'must' skills count double; partial counts half."""
    credit = {"covered": 1.0, "partial": 0.5, "missing": 0.0}
    total = got = 0.0
    for r in results:
        w = 2 if r["importance"] == "must" else 1
        total += w
        got += w * credit[r["status"]]
    return round(100 * got / total) if total else 0


# ----------------------------------------------------------------- rendering
def plan_to_markdown(plan):
    lines = []
    if plan.get("summary"):
        lines += [plan["summary"], ""]
    if plan.get("steps"):
        lines += ["### Study plan", ""]
        for s in plan["steps"]:
            lines.append(f"**Days {s['days']} - {s['skill']}** ({s['hours']:g} h)")
            lines += [f"- {t}" for t in s["tasks"]]
            lines.append("")
    mini = plan.get("mini_project") or {}
    if mini.get("title"):
        lines += ["### Mini project", f"**{mini['title']}** - {mini['description']}"]
        if mini.get("skills_practiced"):
            lines.append("Practices: " + ", ".join(mini["skills_practiced"]))
        lines.append("")
    if plan.get("pitch_points"):
        lines += ["### Points you can safely claim (backed by your notes)", ""]
        lines += [f"- {p}" for p in plan["pitch_points"]]
        lines.append("")
    for w in plan.get("warnings", []):
        lines.append(f"> Warning: {w}")
    return "\n".join(lines).strip() or "No plan needed."
