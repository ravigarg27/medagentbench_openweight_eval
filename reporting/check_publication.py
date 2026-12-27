"""Check staged Git blobs locally or the checked-out commit in CI. Never echo matches."""

import re
import subprocess
from pathlib import PurePosixPath

PLACEHOLDERS = {"runs/.gitkeep", "data/.gitkeep", "data/README.md"}
PRIVATE = {"docs", "runs", "traces", "data", ".langfuse", "external", ".venv"}
SUFFIXES = (".jsonl", ".sqlite", ".sqlite3", ".db", ".pem", ".key", ".tar", ".gz", ".zip")
SECRET = re.compile(
    rb"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----|"
    rb"\b(?:sk-|ghp_|github_pat_|hf_|AIza)[A-Za-z0-9_-]{24,}|"
    rb"(?im:^\s*(?:export\s+)?[A-Z0-9_]*(?:API_KEY|ACCESS_TOKEN|SECRET_KEY)"
    rb"[ \t]*=[ \t]*['\"]?[a-z0-9_-]{20,})"
)
RECORD = re.compile(
    rb'\bS\d{7}\b|"resourceType"\s*:\s*"(?:Patient|Bundle|Observation)"|'
    rb'"(?:final_output|reasoning_content|turns|trace_id)"\s*:'
)


def violation(name: str, content: bytes) -> str | None:
    path = PurePosixPath(name.lower())
    if name not in PLACEHOLDERS and PRIVATE.intersection(path.parts):
        return "private directory"
    if path.name.startswith(".env") and name != ".env.example":
        return "environment file"
    if path.name.endswith(SUFFIXES) or str(path) == "configs/litellm_config.yaml":
        return "private artifact"
    if SECRET.search(content):
        return "possible credential"
    if path.suffix == ".csv" and re.search(
        rb"(?i)\b(patient_id|mrn|final_output|reasoning_content|raw_response|prompt_text)\b",
        content.split(b"\n", 1)[0],
    ):
        return "possible raw case export"
    if path.suffix not in {".py", ".lock"} and RECORD.search(content):
        return "possible raw record"
    return None


def main() -> int:
    entries = subprocess.check_output(["git", "ls-files", "--stage", "-z"])
    failed = False
    for entry in entries.split(b"\0"):
        if not entry:
            continue
        meta, path = entry.split(b"\t", 1)
        mode, oid, _ = meta.split()
        name = path.decode(errors="replace")
        if mode not in {b"100644", b"100755"}:
            reason = "unexpected link or submodule"
        else:
            reason = violation(name, subprocess.check_output(["git", "cat-file", "blob", oid]))
        if reason:
            print(f"Blocked {name!r} ({reason})")
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
