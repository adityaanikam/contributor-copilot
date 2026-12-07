# AGENTS.md

Instructions for AI coding agents working in this repository.

Contributor Copilot answers questions about the docs of microsoft/apm and
cites the file and line range, or the issue, behind each answer. It runs
locally: Ollama for the model, embedded Chroma for vectors.
`EXPLAIN.md` walks through every file.

## Set up (Windows PowerShell, from the repo root)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

The tests need only the `dev` extra. The `models` extra (PyTorch) is for real
dense search and reranking; see `README.md`.

## Test

All tests, offline, with a fake LLM:

```powershell
.venv\Scripts\python.exe -m pytest
```

One file:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_graph.py
```

Without the `models` extra, `tests/test_models_offline.py` is skipped. Run all
tests before saying a change works, and read the pytest summary line. An exit
code from a pipeline can hide a command that never ran.

In Claude Code, a hook runs all tests after an Edit or Write to a Python file
or `pyproject.toml` and reports the result. If no report appears, run the tests
or say they were not run. CI runs them on Linux and Windows.

## Run it without a model

```powershell
$env:PYTHONUTF8 = "1"
$env:COPILOT_LLM_PROVIDER = "fake"
$env:COPILOT_EMBEDDINGS = "none"
$env:COPILOT_RERANK = "0"
$env:COPILOT_CORPUS_DIR = "tests/sample_corpus"
.venv\Scripts\python.exe -m contributor_copilot "How long can the apm doctor network probe take?"
```

Retrieval scores only, in the same window:

```powershell
.venv\Scripts\python.exe eval.py --retrieval-only --chunk-sizes 1000 --rerank off --corpus tests/sample_corpus
```

## How the modules fit

One question goes through the graph in `graph.py`:
rewrite, retrieve, generate, check, then finish, retry once, or give up.

| Module | Job |
|---|---|
| `config.py` | `Settings`, read from `COPILOT_*` environment variables |
| `ingest.py` | Markdown and issues into `Chunk`s with source and line range |
| `bm25.py`, `dense.py` | Keyword search and vector search |
| `fusion.py`, `rerank.py`, `retriever.py` | Merge, rerank and return the top chunks |
| `guardrails.py` | Redacts instruction-like text in retrieved chunks |
| `prompts.py` | All prompt text |
| `llm.py`, `fake_llm.py` | Ollama, or the rule-based model used by tests |
| `answer.py` | Turns `[n]` in an answer into citations |
| `telemetry.py` | Tokens and latency per request |
| `service.py` | Builds the `Copilot` used by `api.py`, `__main__.py` and `eval.py` |
| `evaluation.py` | Retrieval and answer metrics |

All modules are in `contributor_copilot/`.

## Do not

- Do not edit anything under `tests/sample_corpus/`. It is copied from
  microsoft/apm with its MIT license. Do not run
  `scripts/fetch_corpus.py --write-sample`, which overwrites it.
- Do not let the model write file paths or URLs into citations. It writes
  `[n]`; `answer.py` maps `n` to a retrieved chunk.
- Do not bypass or weaken the guardrail. Retrieved text is untrusted.
  `sanitize_sources=False` is for tests only.
- Do not put a chunk field into a prompt unless `guardrails.sanitize_hits`
  cleans it. Headings and issue titles are untrusted too.
- Do not retell a review as a pass. If the reviewer says a risk was not
  touched, say that.
- Do not change the `<source>` block, the `Question:` line or the `Answer:`
  line in `prompts.py` without updating the patterns in `fake_llm.py`.
- Do not delete lines when cleaning markdown in `ingest.py`. Blank them, or
  citation line numbers shift.
- Do not make tests need the network or a downloaded model. Use `fake_llm.py`
  and `tests/fakes.py`, and keep `sentence_transformers` imports inside
  `__init__`.
- Do not stop the fake LLM from obeying injected text. The guardrail test
  relies on that to prove the guardrail did the blocking.
- Do not skip, delete or loosen a test to make it pass.
- Do not add or change measured numbers in `README.md` or `EXPLAIN.md` unless
  you ran the command that produces them.
- Do not commit, push or open a pull request without asking the owner.
- Commit messages are one subject line, with no body and no trailers.
- Do not use em-dashes in code, docs or commit messages.
