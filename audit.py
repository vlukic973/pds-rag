"""Tamper-evident audit log for the PDS question answering demo.

Each question produces one JSON record, appended as one line to
``logs/audit.jsonl``. Records are chained together with SHA-256:

    record 1: prev_hash = 000...0       record_hash = H(record 1)
    record 2: prev_hash = H(record 1)   record_hash = H(record 2)
    record 3: prev_hash = H(record 2)   record_hash = H(record 3)

``H`` is SHA-256 over the record's canonical JSON (sorted keys, no extra
spaces), computed with ``record_hash`` left out. Because every record contains
the hash of the one before it, changing, deleting or reordering any record
breaks every link after it, and ``verify_log`` reports where.

What the chain does NOT do: it does not stop someone rewriting the whole file
and recomputing every hash, and it cannot notice records cut off the end. The
fix for both is to copy the latest hash (``python audit.py head``) somewhere
the log writer can't change, such as a ticket, a git commit or a second
machine. See docs/AUDIT_LOG.md.

What is logged: actions and settings (which chunks were retrieved, which model
and prompt version, whether citations checked out), not the model's reasoning.
The question is stored with numbers, emails and phone numbers masked. The
answer is stored only as a hash, so a displayed answer can be matched to its
record without keeping the text.

Standard library only.

Usage:
    python audit.py verify [path]   # check the chain, exit code 1 if broken
    python audit.py head [path]     # print the latest record_hash
    python audit.py tail [path] [n] # show the last n records
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parent / "logs" / "audit.jsonl"
GENESIS_HASH = "0" * 64  # prev_hash of the very first record
SCHEMA_VERSION = 1


class AuditLogError(RuntimeError):
    """The audit log could not be read or written."""


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------
def canonical_json(record: dict) -> str:
    """One fixed text form per record, so the same data always hashes the same."""
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_hash(record: dict) -> str:
    """SHA-256 of the record without its own ``record_hash`` field."""
    body = {k: v for k, v in record.items() if k != "record_hash"}
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------
# Order matters: emails and phone numbers first, so their digits are not
# masked one by one by the general number rule.
_REDACTIONS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[EMAIL]"),
    (re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)"), "[PHONE]"),
    (re.compile(r"\d+(?:[.,]\d+)*"), "[NUM]"),
]


def redact(text: str) -> str:
    """Mask emails, phone numbers and any other numbers (amounts, ages, dates).

    A question like "I'm 67 with $250,000, should I buy?" becomes
    "I'm [NUM] with $[NUM], should I buy?". The intent is kept for review;
    the personal details are not.
    """
    for pattern, label in _REDACTIONS:
        text = pattern.sub(label, text)
    return text


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def _read_last_line(path: Path) -> str | None:
    if not path.exists():
        return None
    last = None
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                last = line
    return last


class AuditLog:
    """Append-only, hash-chained JSONL writer.

    One instance per log file. A lock keeps two Streamlit reruns in the same
    process from writing at the same moment. (Two separate processes writing
    the same file would need a file lock; out of scope for a one-user demo.)
    """

    def __init__(self, path: Path = LOG_PATH):
        self.path = Path(path)
        self._lock = threading.Lock()

    def _chain_tip(self) -> tuple[str, int]:
        """The last record's hash and sequence number, or the genesis values."""
        last = _read_last_line(self.path)
        if last is None:
            return GENESIS_HASH, 0
        try:
            rec = json.loads(last)
            return rec["record_hash"], int(rec["seq"])
        except (ValueError, KeyError) as exc:
            # Refuse to extend a chain whose end we can't read: appending would
            # hide the damage. Run `python audit.py verify` to find it.
            raise AuditLogError(f"last line of {self.path} is not a valid record: {exc}") from exc

    def append(self, fields: dict) -> dict:
        """Add ``seq``, ``prev_hash`` and ``record_hash``, write one line, return the record."""
        with self._lock:
            prev_hash, seq = self._chain_tip()
            record = {"schema": SCHEMA_VERSION, "seq": seq + 1, **fields, "prev_hash": prev_hash}
            record["record_hash"] = compute_hash(record)
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(canonical_json(record) + "\n")
                    f.flush()
            except OSError as exc:
                raise AuditLogError(f"could not write audit record: {exc}") from exc
            return record


# ---------------------------------------------------------------------------
# Verifying
# ---------------------------------------------------------------------------
@dataclass
class VerifyResult:
    ok: bool
    records: int
    head: str  # latest record_hash (GENESIS_HASH for an empty log)
    problems: list[str] = field(default_factory=list)


def verify_log(path: Path = LOG_PATH) -> VerifyResult:
    """Recompute every hash and check every link. Reports problems by line number.

    Checks, for each line:
      1. it is valid JSON,
      2. its record_hash matches its contents (catches edits),
      3. its prev_hash equals the previous record's record_hash
         (catches deletions, insertions and reordering),
      4. its seq is one more than the previous seq.
    """
    path = Path(path)
    problems: list[str] = []
    expected_prev = GENESIS_HASH
    expected_seq = 1
    count = 0
    if not path.exists():
        return VerifyResult(ok=True, records=0, head=GENESIS_HASH)

    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            count += 1
            try:
                rec = json.loads(line)
            except ValueError:
                problems.append(f"line {lineno}: not valid JSON")
                expected_prev = None  # can't know the next link
                continue

            stored = rec.get("record_hash")
            if stored != compute_hash(rec):
                problems.append(f"line {lineno} (seq {rec.get('seq')}): contents changed, record_hash does not match")
            if expected_prev is not None and rec.get("prev_hash") != expected_prev:
                problems.append(
                    f"line {lineno} (seq {rec.get('seq')}): prev_hash does not match the record before it "
                    "(a record was deleted, inserted or moved)"
                )
            if rec.get("seq") != expected_seq:
                problems.append(f"line {lineno}: expected seq {expected_seq}, found {rec.get('seq')}")

            expected_prev = stored
            expected_seq = (rec.get("seq") or expected_seq) + 1

    head = expected_prev or "unknown"
    return VerifyResult(ok=not problems, records=count, head=head, problems=problems)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def _main(argv: list[str]) -> int:
    if not argv or argv[0] not in {"verify", "head", "tail"}:
        print(__doc__.split("Usage:")[1].strip())
        return 2
    cmd, rest = argv[0], argv[1:]
    path = Path(rest[0]) if rest else LOG_PATH

    if cmd == "verify":
        result = verify_log(path)
        if result.ok:
            print(f"OK: {result.records} records, chain intact.\nhead: {result.head}")
            return 0
        print(f"FAILED: {len(result.problems)} problem(s) in {result.records} records:")
        for p in result.problems:
            print(f"  - {p}")
        return 1

    if cmd == "head":
        print(verify_log(path).head)
        return 0

    n = int(rest[1]) if len(rest) > 1 else 5
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []
    for line in lines[-n:]:
        print(json.dumps(json.loads(line), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
