"""Checksum of a LoRA adapter folder. Imports no torch, so scoring code can use it."""

import hashlib
import json
from pathlib import Path


def adapter_sha256(folder: Path) -> str:
    """Returns the SHA-256 that identifies an adapter folder.

    The hash covers every file under the folder: it is the SHA-256 of the
    canonical JSON (sorted keys) of {relative posix path: file SHA-256}. It
    does not depend on file order, folder location or file timestamps, and any
    changed byte changes it.

    Args:
        folder: The folder that PeftModel.from_pretrained loads.

    Returns:
        The hex digest.
    """
    assert folder.is_dir(), f"adapter folder not found: {folder}"
    file_shas = {
        path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in folder.rglob("*") if path.is_file()
    }
    assert file_shas, f"adapter folder is empty: {folder}"
    canonical = json.dumps(file_shas, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
