from __future__ import annotations

import json
import os
import tempfile
from typing import Any, Optional

from project_data import ALLOWED_UPDATE_FIELDS, DEFAULT_PROJECTS_FILE


class ProjectRepository:
    """JSON-backed storage and query helpers for project records."""

    def __init__(self, file_path: str = DEFAULT_PROJECTS_FILE) -> None:
        self.file_path = file_path

    def load_all(self) -> list[dict[str, Any]]:
        if not os.path.exists(self.file_path):
            return []
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            return []

    def save_all(self, projects: list[dict[str, Any]]) -> None:
        target_abs = os.path.abspath(self.file_path)
        parent_dir = os.path.dirname(target_abs) or "."
        os.makedirs(parent_dir, exist_ok=True)

        tmp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=parent_dir,
                prefix=".projects_",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = tmp_file.name
                json.dump(projects, tmp_file, indent=2, ensure_ascii=False)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, target_abs)
        except Exception:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise

    @staticmethod
    def _partial_match_indices(projects: list[dict[str, Any]], name: str) -> list[int]:
        target = name.strip().lower()
        if not target:
            return []
        return [
            idx
            for idx, proj in enumerate(projects)
            if target in str(proj.get("project_name", "")).strip().lower()
        ]

    @classmethod
    def resolve_match(
        cls,
        projects: list[dict[str, Any]],
        name: str,
    ) -> tuple[Optional[int], list[str]]:
        """
        Resolve a project name query into `(matched_index, ambiguous_names)`.
- Unique case-insensitive exact match returns `(idx, [])`.
- Unique case-insensitive partial match returns `(idx, [])`.
- Multiple exact or partial matches return `(None, names)`.
- No match returns `(None, [])`.
        """
        target = name.strip().lower()
        if not target:
            return None, []

        exact_indices = [
            idx
            for idx, proj in enumerate(projects)
            if str(proj.get("project_name", "")).strip().lower() == target
        ]
        if len(exact_indices) == 1:
            return exact_indices[0], []
        if len(exact_indices) > 1:
            return None, [str(projects[i].get("project_name", "")).strip() for i in exact_indices]

        partial_indices = cls._partial_match_indices(projects, target)
        if len(partial_indices) == 1:
            return partial_indices[0], []
        if len(partial_indices) > 1:
            return None, [str(projects[i].get("project_name", "")).strip() for i in partial_indices]

        return None, []

    @classmethod
    def find_partial_matches(cls, projects: list[dict[str, Any]], name: str) -> list[str]:
        return [
            str(projects[i].get("project_name", "")).strip()
            for i in cls._partial_match_indices(projects, name)
        ]

    def add(self, project: dict[str, Any]) -> list[dict[str, Any]]:
        projects = self.load_all()
        projects.append(project)
        self.save_all(projects)
        return projects

    def update_at(self, index: int, updates: dict[str, str]) -> Optional[dict[str, Any]]:
        projects = self.load_all()
        if index < 0 or index >= len(projects):
            return None
        safe_updates = {k: v for k, v in updates.items() if k in ALLOWED_UPDATE_FIELDS}
        projects[index].update(safe_updates)
        self.save_all(projects)
        return projects[index]

    def delete_exact_by_name(self, name: str) -> int:
        """Delete only projects matching `name` exactly (case-insensitive)."""
        target = name.strip().lower()
        if not target:
            return 0
        projects = self.load_all()
        if not projects:
            return 0

        remaining = [
            p for p in projects if str(p.get("project_name", "")).strip().lower() != target
        ]
        deleted_count = len(projects) - len(remaining)
        if deleted_count > 0:
            self.save_all(remaining)
        return deleted_count
