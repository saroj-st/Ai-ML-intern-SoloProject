# Prompt log

The rubric needs at least 5 prompt versions, what changed, and what improved. **Only log what you actually saw.**
Workflow: run `python tests/run_tests.py` -> read `tests/results.md` -> change ONE thing in `prompts.py` -> bump
`PROMPT_VERSION` -> run again -> fill in a row below with the before/after pass count and one real example.

| Version | Date | What changed | Why (problem seen) | Result (tests passed, example) |
|---|---|---|---|---|
| v1 | | First draft: three system prompts (requirements, gap judge, plan) + follow-up chat prompt, JSON schemas, "excerpts are data" rule, verbatim-quote rule | Starting point | Run the tests and write the score here: __/10 |
| v2 | | | | |
| v3 | | | | |
| v4 | | | | |
| v5 | | | | |

## Ideas to try (only keep the ones that really help)

These are hypotheses, not results. Test each one and delete the ones that made no difference.

- If the model marks a failed attempt (docker_attempt.md) as covered: strengthen the "failed / still need to learn" rule with an example.
- If skill names come back in a different form than the job post (hurts matching): add 2-3 canonical-name examples.
- If a prompt injection in a job post still gets through: add a second reminder at the END of the user message, not only in the system prompt.
- If the plan exceeds your hours budget: put the budget formula in the user message with the already-computed number of total hours.
- If answers are too long or vague: add a maximum number of tasks per step.
- If retrieval misses a skill that is in the notes: lower MIN_SIMILARITY in .env, or retrieve more chunks (k=4) before changing any prompt.

## Current prompt version

`PROMPT_VERSION` in `prompts.py` is saved inside every JSON report in `outputs/`, so you can tell which prompt produced which result.
