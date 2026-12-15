# SkillBridge

Paste a **job post** or a **freelance client brief**. SkillBridge searches **your own notes** (RAG) to show which required
skills your notes really prove, which are only partial, and which are missing. Then it builds a study plan for the gaps
and tells you which claims you can safely make in a CV or proposal.

## Problem statement

- **Who:** a learner or junior freelancer who applies for jobs/clients and is unsure what they can honestly claim.
- **Problem:** reading a job post and guessing "do I know this?" is slow, and people either under-claim or over-claim.
- **Why AI helps:** an LLM can read messy requirement text and judge evidence. **RAG** forces the judgement to come from
  *your* notes instead of the model's imagination, and code checks catch invented evidence.

## How it works

```
job post / brief --LLM--> skills as JSON --(for each skill)--> retrieve top-3 chunks from your notes (Chroma vector search)
      --> LLM judges each skill from its excerpts --> code checks the quote is really in the notes
      --> fit score + gap table --> LLM builds study plan (JSON) --> follow-up chat with memory
```

Hallucination guards (in `utils.py`, not just in the prompt):

1. If no note is similar enough to a skill (`MIN_SIMILARITY`), it is forced to **missing**.
2. The model must give a word-for-word evidence quote. If the quote is not found in the retrieved text, the status is
   downgraded (covered -> partial -> missing) and flagged `quote_not_verified`.
3. All model outputs must pass JSON schema checks; invalid JSON is retried once with the error message.
4. Job text and note excerpts are treated as data, so instructions hidden inside them are ignored (tested in TC08).

## Requirement checklist

| Rubric item | Where it is met |
|---|---|
| Problem statement | This README |
| Structured JSON from the LLM, parsed and validated in code | `utils.py` (`parse_json`, `validate_*`), `call_json` |
| Prompt iteration log (5+ versions) | `prompt_log.md` (you fill in real results) |
| Depth: memory or user options | Options: mode, days, hours, level, tone, language (English / Nepali-English). Memory: follow-up chat keeps the last 6 messages |
| Testing: 10 cases, 3 tricky, record failures | `tests/test_cases.json`, `tests/run_tests.py`, `tests/failure_notes.md` |
| Interface | Gradio app (`app.py`); deploy to Hugging Face Spaces or record a demo video |
| Docs | This README (add screenshots and lessons learned below) |

## Setup

1. Python 3.10+ recommended. Create a virtual environment and install:
   ```
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and put your key in `LLM_API_KEY` (free key at console.groq.com). Never commit `.env`.
   Check the current model name in the provider docs and set `LLM_MODEL` if the default is retired.
   Any OpenAI-format API works (OpenRouter, OpenAI): change `LLM_BASE_URL` and `LLM_MODEL`.
3. Run `python app.py` and open the local link.
4. Tab 1: upload your own notes (`.txt`, `.md`, `.pdf`) or click **Load sample notes**. Tab 2: paste a job post and analyze.
   Tab 3: ask follow-up questions.

Embeddings: the default (`EMBEDDINGS=hash` in `.env`) is a small pure-Python embedder, so nothing extra is downloaded and
it works on locked-down Windows PCs that block compiled files such as `tokenizers`. If your PC allows it, you can set
`EMBEDDINGS=minilm` for a neural model that understands synonyms better (downloads about 80 MB on first use).
Your notes stay on your computer; only the job text and the retrieved excerpts are sent to the LLM provider.

## Testing

```
python -m pytest tests                 # offline unit tests (no key needed; pytest is in requirements.txt)
python tests/run_tests.py              # 10 live cases against the sample notes -> tests/results.md
```

Write what failed, and why, in `tests/failure_notes.md`.

## Repo structure

| Path | Purpose |
|---|---|
| `app.py` | Gradio interface (3 tabs) |
| `prompts.py` | All prompts, `PROMPT_VERSION` |
| `rag.py` | File reading, chunking, Chroma index and retrieval |
| `embeddings.py` | Pure-Python embedder used by default |
| `pipeline.py` | Requirements -> retrieval -> judging -> plan -> chat |
| `utils.py` | API calls, JSON parsing/validation, grounding checks, scoring |
| `data/sample_notes/`, `data/sample_jobs/` | Sample notes and job posts |
| `tests/` | Unit tests, 10 live test cases, results, failure notes |
| `prompt_log.md` | Prompt versions and what changed |
| `.env.example` | Key names only |

## Screenshots

Add screenshots to `docs/screenshots/` and link them here after you run the app:

- (notes library) 
- (gap table and study plan) 
- (follow-up chat) 

## Limits

- Only as good as your notes: skills you know but never wrote down will show as missing. Add more notes.
- The LLM judges evidence; the quote check catches invented quotes but cannot prove a judgement is wise.
- The default embedder matches shared words and word parts (Postgres ~ PostgreSQL), not pure synonyms. SkillBridge adds
  related names (aliases) to every search to compensate. Use `EMBEDDINGS=minilm` where allowed for real semantic search.
  Tune `MIN_SIMILARITY` if skills you know show as missing.
- Study plans suggest topics and official docs, not specific courses, so they never contain made-up links.
- The app keeps one notes library per computer folder (`.chroma/`), meant for a single user.
- Fit score is a rough guide (must = 2 points, nice = 1, partial = half), not a hiring prediction.

## Lessons learned

Write these yourself after testing (what broke, what you changed, what you would do next). Examples of things to cover:
which tricky case failed first, which prompt change helped most, and what retrieval settings worked.
