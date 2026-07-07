"""
Session Persistence Manager.

Provides a lightweight, filesystem-backed persistence layer for validation sessions.
Each workflow execution initializes a unique directory under the configured storage root,
storing input artifacts, intermediate outputs, and runtime metadata (meta.json).
This architecture ensures state persistence across application restarts and simplifies
offline telemetry inspection.
"""
from __future__ import annotations

import json
import logging
import shutil
import uuid
from pathlib import Path
from typing import Any

from core.config import settings
from core.exceptions import SessionNotFoundError

logger = logging.getLogger(__name__)

META_FILENAME = "meta.json"


class SessionManager:
    def __init__(self, root: Path | None = None):
        self.root = root or settings.SESSIONS_DIR
        self.root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    def create_session(self) -> str:
        session_id = uuid.uuid4().hex[:12]
        session_dir = self.root / session_id
        session_dir.mkdir(parents=True, exist_ok=False)
        self._write_meta(session_id, {"session_id": session_id})
        logger.info("Created new session: %s", session_id)
        return session_id

    def session_dir(self, session_id: str) -> Path:
        clean_id = Path(session_id).name
        d = (self.root / clean_id).resolve()
        if not d.is_relative_to(self.root.resolve()):
            raise SessionNotFoundError(f"Session '{session_id}' is invalid.")
        if not d.exists():
            raise SessionNotFoundError(f"Session '{session_id}' was not found.")
        return d

    def path_for(self, session_id: str, filename: str) -> Path:
        clean_filename = Path(filename).name
        return self.session_dir(session_id) / clean_filename

    # ------------------------------------------------------------------ #
    def get_meta(self, session_id: str) -> dict[str, Any]:
        meta_path = self.session_dir(session_id) / META_FILENAME
        if not meta_path.exists():
            return {"session_id": session_id}
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def update_meta(self, session_id: str, **fields: Any) -> dict[str, Any]:
        meta = self.get_meta(session_id)
        meta.update(fields)
        self._write_meta(session_id, meta)
        return meta

    def _write_meta(self, session_id: str, meta: dict[str, Any]) -> None:
        meta_path = self.session_dir(session_id) / META_FILENAME
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    # ------------------------------------------------------------------ #
    def delete_session(self, session_id: str) -> None:
        clean_id = Path(session_id).name
        d = (self.root / clean_id).resolve()
        if d.is_relative_to(self.root.resolve()) and d.exists():
            shutil.rmtree(d, ignore_errors=True)
            logger.info("Deleted session: %s", session_id)


# Singleton instance representing the primary session manager resource.
session_manager = SessionManager()
