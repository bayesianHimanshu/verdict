"""
VERDICT Framework - Audit Trail
Layer: Pipeline
GxP Relevance: ALCOA+ Attributable, Legible, Contemporaneous, Original, Accurate —
    this module is the backbone of regulatory compliance. Every result produced by
    VERDICT is immutably logged here before being returned to any caller.

Description:
    Append-only JSONL audit log with blockchain-style hash chaining. Each entry
    includes a SHA-256 hash of its content and a reference to the previous entry's
    hash, forming a tamper-evident chain. Compliant with 21 CFR Part 11 requirements
    for secure, computer-generated, time-stamped audit trails.

Mathematical Basis:
    Hash chain integrity: H(entry_n) = SHA256(content_n || H(entry_{n-1}))
    Verification: recompute all hashes from entry_0 and compare.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from verdict.providers.provider_base import utc_timestamp, generate_session_id

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AuditEntry:
    """A single immutable audit trail entry."""
    entry_index: int
    event_type: str
    payload: dict
    entry_hash: str
    previous_hash: str
    timestamp_utc: str
    session_id: str


@dataclass(frozen=True)
class ChainIntegrityReport:
    """Result of verifying the hash chain of an audit trail."""
    total_entries: int
    verified_entries: int
    broken_at_index: Optional[int]
    chain_intact: bool
    verification_timestamp_utc: str


class AuditTrail:
    """
    Append-only JSONL audit log. Never overwrites. Never deletes.

    Compliant with:
    - 21 CFR Part 11: secure, computer-generated, time-stamped
    - ALCOA+: Attributable, Legible, Contemporaneous, Original, Accurate

    Every write operation:
    1. Appends to JSONL file (never modifies existing entries)
    2. Computes SHA-256 of the new entry
    3. Writes entry + hash + previous_entry_hash (blockchain-style chain)
    4. Flushes immediately (no buffered writes)
    """

    _GENESIS_HASH = "0" * 64

    def __init__(self, session_id: Optional[str] = None, results_dir: Optional[str] = None) -> None:
        self._session_id = session_id or generate_session_id()
        self._results_dir = Path(results_dir or os.environ.get("VERDICT_AUDIT_TRAIL_DIR", "./results/audit_trails"))
        self._results_dir.mkdir(parents=True, exist_ok=True)
        self._file_path = self._results_dir / f"audit_trail_{self._session_id}.jsonl"
        self._previous_hash = self._GENESIS_HASH
        self._entry_count = 0
        self._lock = threading.Lock()

        logger.info(
            "AuditTrail initialized",
            extra={
                "session_id": self._session_id,
                "file_path": str(self._file_path),
                "timestamp_utc": utc_timestamp(),
            },
        )

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def file_path(self) -> Path:
        return self._file_path

    def log(self, event_type: str, payload: dict) -> str:
        """
        Append a new entry to the audit trail.

        Returns the SHA-256 hash of the new entry.
        """
        with self._lock:
            timestamp = utc_timestamp()
            content_for_hash = json.dumps(
                {
                    "entry_index": self._entry_count,
                    "event_type": event_type,
                    "payload": payload,
                    "previous_hash": self._previous_hash,
                    "timestamp_utc": timestamp,
                    "session_id": self._session_id,
                },
                sort_keys=True,
                default=str,
            )
            entry_hash = hashlib.sha256(content_for_hash.encode("utf-8")).hexdigest()

            entry = {
                "entry_index": self._entry_count,
                "event_type": event_type,
                "payload": payload,
                "entry_hash": entry_hash,
                "previous_hash": self._previous_hash,
                "timestamp_utc": timestamp,
                "session_id": self._session_id,
            }

            with open(self._file_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
                f.flush()
                os.fsync(f.fileno())

            self._previous_hash = entry_hash
            self._entry_count += 1

            logger.debug(
                "Audit entry logged",
                extra={
                    "entry_index": entry["entry_index"],
                    "event_type": event_type,
                    "entry_hash": entry_hash[:16],
                    "session_id": self._session_id,
                },
            )

            return entry_hash

    def verify_chain_integrity(self) -> ChainIntegrityReport:
        """
        Recompute all hashes from the JSONL file and verify the chain.
        Returns a ChainIntegrityReport with the result.
        """
        if not self._file_path.exists():
            return ChainIntegrityReport(
                total_entries=0,
                verified_entries=0,
                broken_at_index=None,
                chain_intact=True,
                verification_timestamp_utc=utc_timestamp(),
            )

        entries: list[dict] = []
        with open(self._file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))

        if not entries:
            return ChainIntegrityReport(
                total_entries=0,
                verified_entries=0,
                broken_at_index=None,
                chain_intact=True,
                verification_timestamp_utc=utc_timestamp(),
            )

        previous_hash = self._GENESIS_HASH
        verified = 0

        for entry in entries:
            content_for_hash = json.dumps(
                {
                    "entry_index": entry["entry_index"],
                    "event_type": entry["event_type"],
                    "payload": entry["payload"],
                    "previous_hash": entry["previous_hash"],
                    "timestamp_utc": entry["timestamp_utc"],
                    "session_id": entry["session_id"],
                },
                sort_keys=True,
                default=str,
            )
            expected_hash = hashlib.sha256(content_for_hash.encode("utf-8")).hexdigest()

            if entry["previous_hash"] != previous_hash:
                return ChainIntegrityReport(
                    total_entries=len(entries),
                    verified_entries=verified,
                    broken_at_index=entry["entry_index"],
                    chain_intact=False,
                    verification_timestamp_utc=utc_timestamp(),
                )

            if entry["entry_hash"] != expected_hash:
                return ChainIntegrityReport(
                    total_entries=len(entries),
                    verified_entries=verified,
                    broken_at_index=entry["entry_index"],
                    chain_intact=False,
                    verification_timestamp_utc=utc_timestamp(),
                )

            previous_hash = entry["entry_hash"]
            verified += 1

        return ChainIntegrityReport(
            total_entries=len(entries),
            verified_entries=verified,
            broken_at_index=None,
            chain_intact=True,
            verification_timestamp_utc=utc_timestamp(),
        )

    def read_entries(self, event_type: Optional[str] = None) -> list[dict]:
        """Read all entries, optionally filtered by event_type."""
        if not self._file_path.exists():
            return []

        entries = []
        with open(self._file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    entry = json.loads(line)
                    if event_type is None or entry.get("event_type") == event_type:
                        entries.append(entry)
        return entries
