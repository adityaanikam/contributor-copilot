"""Claude Code PostToolUse hook: run the tests after the agent edits Python code.

Claude Code sends a JSON description of the tool call on stdin. On a pass the
hook returns one line of context, so the agent knows the tests ran. On a
failure, exit code 2 shows stderr to the agent.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def is_project_code(file_path: str) -> bool:
    path = Path(file_path).resolve()
    if not path.is_relative_to(ROOT) or ".venv" in path.parts:
        return False
    return path.suffix == ".py" or path.name == "pyproject.toml"


def main() -> int:
    # Read bytes: the payload is UTF-8, but Windows would decode stdin as cp1252.
    payload = json.load(sys.stdin.buffer)
    if not is_project_code(payload["tool_input"]["file_path"]):
        return 0
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode == 0:
        summary = result.stdout.strip().splitlines()[-1]
        context = f"The test hook ran all tests after this edit: {summary}"
        output = {"hookEventName": "PostToolUse", "additionalContext": context}
        print(json.dumps({"hookSpecificOutput": output}))
        return 0
    sys.stderr.reconfigure(encoding="utf-8")
    tail = "\n".join((result.stdout + result.stderr).splitlines()[-40:])
    print(f"Tests failed after this edit (pytest exit {result.returncode}):\n{tail}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
