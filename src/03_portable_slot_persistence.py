#!/usr/bin/env python3
"""
03_portable_slot_persistence.py
Model-agnostic, hardware-agnostic Layer A neural slot persistence + prefix-budget helper.

Designed for Omega Cipher Systems (OCS), by Omega Cipher Labs.
"""
from __future__ import annotations

import json
import pathlib
import time
import urllib.error
import urllib.request
from typing import Dict, Any, Optional


def enforce_slot_quota(slot_dir: pathlib.Path, max_gb: float = 2.0, keep_name: str = "live.slot") -> None:
    """Bounded rolling quota so persistent slot caches cannot exhaust local storage."""
    if not slot_dir.exists():
        return
    cap_bytes = int(max_gb * (1024 ** 3))
    files = [p for p in slot_dir.iterdir() if p.is_file()]
    total = sum(p.stat().st_size for p in files)
    if total <= cap_bytes:
        return
    # Remove stale .tmp files first, then oldest non-active snapshots
    files.sort(key=lambda p: (0 if p.name.endswith(".tmp") else 1 if p.name != keep_name else 2, p.stat().st_mtime))
    for p in files:
        if total <= cap_bytes:
            break
        if p.name == keep_name:
            continue
        sz = p.stat().st_size
        p.unlink(missing_ok=True)
        total -= sz


def save_slot_before_stop(
    server_url: str,
    slot_dir: pathlib.Path,
    slot_id: int = 0,
    filename: str = "live.slot",
    metadata: Optional[Dict[str, Any]] = None,
    max_gb: float = 2.0,
    timeout_s: int = 45,
) -> Dict[str, Any]:
    """Atomically snapshot active neural slot (KV + indexer + recurrent state) prior to shutdown/swap."""
    base = server_url.rstrip("/")
    slot_dir.mkdir(parents=True, exist_ok=True)
    tmp_name = f"{filename}.tmp"
    tmp_path = slot_dir / tmp_name
    final_path = slot_dir / filename
    meta_path = slot_dir / f"{filename}.meta.json"

    try:
        with urllib.request.urlopen(f"{base}/health", timeout=3) as resp:
            h = json.loads(resp.read().decode("utf-8"))
        if h.get("status") != "ok":
            return {"ok": False, "reason": "server_not_healthy"}
    except Exception as e:
        return {"ok": False, "reason": f"health_unreachable:{e}"}

    req = urllib.request.Request(
        f"{base}/slots/{slot_id}?action=save",
        data=json.dumps({"filename": tmp_name}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            res = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        tmp_path.unlink(missing_ok=True)
        return {"ok": False, "reason": f"slot_save_failed:{e}"}

    if not tmp_path.exists() or tmp_path.stat().st_size <= 0:
        return {"ok": False, "reason": "empty_slot_file"}

    cap_bytes = int(max_gb * (1024 ** 3))
    if tmp_path.stat().st_size > cap_bytes:
        tmp_path.unlink(missing_ok=True)
        return {"ok": False, "reason": "slot_exceeds_quota"}

    tmp_path.replace(final_path)
    meta = dict(metadata or {})
    meta.update({"saved_at": time.time(), "n_tokens": res.get("n_tokens", 0), "n_bytes": res.get("n_bytes", 0)})
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    enforce_slot_quota(slot_dir, max_gb=max_gb, keep_name=filename)
    return {"ok": True, "path": str(final_path), "res": res}


def restore_slot_on_boot(
    server_url: str,
    slot_dir: pathlib.Path,
    slot_id: int = 0,
    filename: str = "live.slot",
    expected_meta: Optional[Dict[str, Any]] = None,
    timeout_s: int = 45,
) -> Dict[str, Any]:
    """Restore compatible neural snapshot after server restart cleanly (never blocks boot if mismatched)."""
    final_path = slot_dir / filename
    meta_path = slot_dir / f"{filename}.meta.json"
    if not final_path.exists():
        return {"ok": False, "reason": "no_saved_slot"}

    if expected_meta and meta_path.exists():
        try:
            saved = json.loads(meta_path.read_text(encoding="utf-8"))
            for k, v in expected_meta.items():
                if v is not None and saved.get(k) != v:
                    return {"ok": False, "reason": f"metadata_mismatch:{k}"}
        except Exception:
            pass

    req = urllib.request.Request(
        f"{server_url.rstrip('/')}/slots/{slot_id}?action=restore",
        data=json.dumps({"filename": filename}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        return {"ok": True, "res": res}
    except Exception as e:
        return {"ok": False, "reason": f"restore_failed:{e}"}


def scale_append_only_char_budget(num_ctx: int, reserve_reply_tokens: int = 6144, chars_per_tok: float = 3.5) -> int:
    """
    Prevent premature wrapper-side history truncation from busting LCP KV prefixes.
    Keeps earlier turns immutable & append-only up to true context capacity.
    """
    usable_tokens = max(2048, num_ctx - reserve_reply_tokens)
    return int(usable_tokens * chars_per_tok)
