"""SkillBridge - Gradio app. Run: python app.py"""
import json
import time
from pathlib import Path

import gradio as gr

import pipeline as pl
from rag import NotesIndex, read_file
from utils import LLMJSONError, plan_to_markdown

ROOT = Path(__file__).parent
SAMPLE_NOTES = ROOT / "data" / "sample_notes"
OUT_DIR = ROOT / "outputs"
LANGUAGES = ["English", "Nepali-English (Roman script)"]
TONES = ["Simple", "Formal", "Short and direct"]
LEVELS = ["Beginner", "Intermediate"]
MODES = ["Job post", "Freelance client brief"]

_index = None


def get_index():
    global _index
    if _index is None:
        _index = NotesIndex(str(ROOT / ".chroma"))
    return _index


def _path(f):
    return f if isinstance(f, str) else f.name


def library_status():
    idx = get_index()
    if idx.count() == 0:
        return "Notes library is empty. Upload notes or load the sample notes."
    names = ", ".join(idx.sources())
    return f"Notes library: {idx.count()} chunks from: {names}"


def add_notes(files, clear_first):
    if not files:
        raise gr.Error("Choose at least one .txt, .md or .pdf file.")
    idx = get_index()
    if clear_first:
        idx.reset()
    docs = {}
    for f in files:
        p = _path(f)
        try:
            docs[Path(p).name] = read_file(p)
        except Exception as e:
            raise gr.Error(f"Could not read {Path(p).name}: {e}")
    idx.add_documents(docs)
    return library_status()


def load_samples():
    idx = get_index()
    idx.reset()
    docs = {p.name: read_file(p) for p in sorted(SAMPLE_NOTES.glob("*.md"))}
    idx.add_documents(docs)
    return library_status()


def clear_library():
    get_index().reset()
    return library_status()


def analyze(mode, job_text, job_file, days, hours, level, tone, language,
            progress=gr.Progress()):
    text = job_text or ""
    if job_file:
        try:
            text = read_file(_path(job_file))
        except Exception as e:
            raise gr.Error(f"Could not read the job file: {e}")
    try:
        idx = get_index()
        progress(0.1, desc="Reading the requirements...")
        reqs = pl.extract_requirements(text, mode)
        progress(0.4, desc="Searching your notes (RAG)...")
        report = pl.analyze_gaps(idx, reqs)
        progress(0.75, desc="Building your study plan...")
        plan = pl.make_plan(report, int(days), float(hours), level, tone, language, mode)
    except (ValueError, RuntimeError, LLMJSONError) as e:
        raise gr.Error(str(e))
    except Exception as e:
        raise gr.Error(f"Unexpected error: {type(e).__name__}: {e}")

    results = report["results"]
    counts = {s: sum(1 for r in results if r["status"] == s) for s in ("covered", "partial", "missing")}
    score_md = (
        f"## Fit score: {report['fit_score']}/100\n"
        f"**{report['role_title']}** - {counts['covered']} covered, "
        f"{counts['partial']} partial, {counts['missing']} missing"
    )
    rows = [
        [r["skill"], r["importance"], r["status"], f"{r['confidence']:.2f}",
         r["evidence_quote"], r["source"], ", ".join(r["flags"])]
        for r in results
    ]
    full = {"prompt_version": __import__("prompts").PROMPT_VERSION, "report": report, "plan": plan}
    OUT_DIR.mkdir(exist_ok=True)
    out_path = OUT_DIR / f"skillbridge_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out_path.write_text(json.dumps(full, indent=2, ensure_ascii=False), encoding="utf-8")
    return (score_md, rows, plan_to_markdown(plan),
            json.dumps(full, indent=2, ensure_ascii=False), str(out_path), report)


def respond(message, history, report):
    history = history or []
    if not message or not message.strip():
        return "", history
    try:
        answer = pl.chat_answer(get_index(), message, report, history)
    except Exception as e:
        answer = f"Sorry, something went wrong: {e}"
    return "", history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer},
    ]


def build_ui():
    with gr.Blocks(title="SkillBridge") as demo:
        gr.Markdown(
            "# SkillBridge\nCompare a job post or freelance brief with **your own notes**. "
            "Find your skill gaps and get a study plan."
        )
        report_state = gr.State(None)

        with gr.Tab("1. My notes"):
            gr.Markdown("Add the notes, docs or PDFs that show what you know. They are chunked and stored locally.")
            files = gr.File(label="Notes (.txt, .md, .pdf)", file_count="multiple",
                            file_types=[".txt", ".md", ".pdf"])
            clear_first = gr.Checkbox(label="Replace my existing library", value=False)
            with gr.Row():
                add_btn = gr.Button("Add to library", variant="primary")
                sample_btn = gr.Button("Load sample notes")
                clear_btn = gr.Button("Clear library")
            status = gr.Markdown(library_status())
            add_btn.click(add_notes, [files, clear_first], status)
            sample_btn.click(load_samples, None, status)
            clear_btn.click(clear_library, None, status)

        with gr.Tab("2. Analyze"):
            mode = gr.Radio(MODES, value=MODES[0], label="What are you checking?")
            job_text = gr.Textbox(label="Paste the job post or client brief", lines=8)
            job_file = gr.File(label="...or upload it (.txt, .md, .pdf)", file_types=[".txt", ".md", ".pdf"])
            with gr.Row():
                days = gr.Slider(3, 30, value=14, step=1, label="Days available")
                hours = gr.Slider(0.5, 8, value=2, step=0.5, label="Hours per day")
            with gr.Row():
                level = gr.Dropdown(LEVELS, value=LEVELS[0], label="Your level")
                tone = gr.Dropdown(TONES, value=TONES[0], label="Tone")
                language = gr.Dropdown(LANGUAGES, value=LANGUAGES[0], label="Language")
            run_btn = gr.Button("Analyze and build plan", variant="primary")
            score = gr.Markdown()
            table = gr.Dataframe(
                headers=["Skill", "Importance", "Status", "Confidence", "Evidence from your notes", "Source", "Flags"],
                wrap=True, interactive=False,
            )
            plan_md = gr.Markdown()
            with gr.Accordion("Raw JSON output", open=False):
                raw = gr.Code(language="json")
            download = gr.File(label="Saved report")
            run_btn.click(
                analyze,
                [mode, job_text, job_file, days, hours, level, tone, language],
                [score, table, plan_md, raw, download, report_state],
            )

        with gr.Tab("3. Ask follow-ups"):
            gr.Markdown("Ask about your gaps or your notes. The assistant remembers the last few messages.")
            chatbot = gr.Chatbot(type="messages", height=380)
            msg = gr.Textbox(label="Your question", placeholder="Which gap should I fix first?")
            msg.submit(respond, [msg, chatbot, report_state], [msg, chatbot])
    return demo


if __name__ == "__main__":
    build_ui().launch()
