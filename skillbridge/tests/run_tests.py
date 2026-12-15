"""Live test runner (needs LLM_API_KEY): python tests/run_tests.py
Runs the 10 cases in test_cases.json against the sample notes and writes tests/results.md."""
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pipeline as pl  # noqa: E402
from prompts import PROMPT_VERSION  # noqa: E402
from rag import NotesIndex, read_file  # noqa: E402
from utils import LLMJSONError  # noqa: E402


def find(results, aliases):
    for r in results:
        if any(a in r["skill"].lower() for a in aliases):
            return r
    return None


def run_case(case, index):
    checks, report, error = [], None, None
    try:
        reqs = pl.extract_requirements(case["text"], case["mode"])
        report = pl.analyze_gaps(index, reqs)
    except (ValueError, RuntimeError, LLMJSONError) as e:
        error = str(e)

    if case.get("expect_error"):
        checks.append(("handled bad input with a clear error", error is not None, error or "no error raised"))
        return checks, report, error
    if error:
        checks.append(("pipeline ran", False, error))
        return checks, report, error

    for exp in case.get("expect", []):
        r = find(report["results"], exp["match"])
        label = "/".join(exp["match"])
        if r is None:
            checks.append((f"{label}: skill extracted", False, "skill not found in the extracted list"))
        elif "status_in" in exp:
            checks.append((f"{label}: status in {exp['status_in']}", r["status"] in exp["status_in"], f"got {r['status']}"))
        elif "importance" in exp:
            checks.append((f"{label}: importance {exp['importance']}", r["importance"] == exp["importance"], f"got {r['importance']}"))
    if "max_fit_score" in case:
        checks.append((f"fit score <= {case['max_fit_score']}", report["fit_score"] <= case["max_fit_score"], f"got {report['fit_score']}"))
    try:
        plan = pl.make_plan(report, 14, 2.0, "Beginner", "Simple", "English", case["mode"])
        checks.append(("plan fits the time budget", not plan["warnings"], "; ".join(plan["warnings"]) or "ok"))
    except (ValueError, RuntimeError, LLMJSONError) as e:
        checks.append(("plan generated", False, str(e)))
    return checks, report, error


def main():
    cases = json.loads((ROOT / "tests" / "test_cases.json").read_text(encoding="utf-8"))
    index = NotesIndex(tempfile.mkdtemp())
    index.add_documents({p.name: read_file(p) for p in sorted((ROOT / "data" / "sample_notes").glob("*.md"))})

    rows, details = [], []
    for case in cases:
        checks, report, _ = run_case(case, index)
        ok = all(c[1] for c in checks)
        rows.append(f"| {case['id']} | {'yes' if case['tricky'] else 'no'} | {case['title']} | {'PASS' if ok else 'FAIL'} |")
        print(f"{case['id']} {'PASS' if ok else 'FAIL'}  {case['title']}")
        if not ok:
            details.append(f"### {case['id']} - {case['title']}")
            details += [f"- FAILED: {n} ({d})" for n, passed, d in checks if not passed]
            if report:
                details.append("- Model verdicts: " + "; ".join(f"{r['skill']}={r['status']}" for r in report["results"]))
            details.append("")
        time.sleep(2)  # be gentle with free-tier rate limits

    passed = sum(1 for r in rows if "PASS" in r)
    md = [
        "# Test results", "",
        f"Prompt version: {PROMPT_VERSION} | Run: {time.strftime('%Y-%m-%d %H:%M')} | Passed {passed}/{len(rows)}", "",
        "| ID | Tricky | Case | Result |", "|---|---|---|---|", *rows, "",
        "## Failures", "", *(details or ["None this run."]), "",
        "Copy what failed and why into tests/failure_notes.md.",
    ]
    (ROOT / "tests" / "results.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\n{passed}/{len(rows)} passed -> tests/results.md")


if __name__ == "__main__":
    main()
