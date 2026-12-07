# Agent notes

What agents got wrong while this setup was built and first used (2026-12-07),
and what changed because of it. A "test" is enforced. A "rule" is only an
instruction that an agent can ignore.

| What happened | What was added | Kind |
|---|---|---|
| The agent fixing the guardrail said it could not run the tests. The hook had run them after each of its three edits, but a passing hook printed nothing. | The hook now reports the result of a passing run. `AGENTS.md` says no report means not run. Seen working in one later run. | Hook and rule |
| The reviewer said the fake LLM's patterns "still match". They failed on 88 of 215 sample chunks, every one with `>` in its heading path. | A test that the fake LLM sees every sample chunk, and a one-line pattern fix. | Test |
| The reviewer ran `find`, although told to use Bash only for Git. Nothing blocked it. | Tighter wording in the reviewer. It used only Git commands in the one later run. | Rule |
| The model that called the reviewer reported "not touched" risks as "passed". | A rule in `AGENTS.md` and in the reviewer. | Rule |
| The guardrail fix redacted headings but left `</source>` in them unescaped, so a title could still fake the end of its block. The fixing agent missed it and so did the first check of its work. The reviewer found it. | A test and a one-line escape in `prompts.py`. | Test |
| A Linux rehearsal of CI reported exit code 0 although Python was not found and no test ran. The output was piped into `tail`. | A rule to read the pytest summary line. | Rule |
| The headless run that fixed the guardrail was described as using only this repository's instructions. It had also loaded personal user-level instructions. | Nothing. Treat such runs as not isolated. | None |

## Bugs that were already there

These were found while setting up. They are not agent mistakes.

- Fixed: the guardrail cleaned a chunk's text but not its heading or issue title,
  which also goes into the prompt.
- Fixed: the fake LLM silently skipped sources with `>` in the heading path.
- Open: tests in `tests/test_service.py` set no `log_path`, so they append to
  `logs/requests.jsonl` in the repository.

## Limits

- All injection tests use the fake LLM. No real model was run against them.
- A file path also goes into the prompt and is not cleaned.
