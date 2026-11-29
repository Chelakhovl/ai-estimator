from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


@lru_cache(maxsize=1)
def load_project_intake_knowledge() -> str:
    repo_root = _repo_root()
    instruction_path = (
        repo_root / "estimator_files" / "PROJECT_INSTRUCTIONS_PASTE_INTO_CLAUDE.md"
    )
    knowledge_dir = repo_root / "estimator_files" / "knowledge"
    # This service is deployed on its own, without the main repository's estimator_files. A missing file used to raise
    # FileNotFoundError, which the caller swallowed into the canned reply "Received. Continue." - so the intake chat
    # never really worked in production. The knowledge is background only: without it the chat still runs.
    chunks: list[str] = []
    if instruction_path.exists():
        chunks.append(
            f"# {instruction_path.name}\n{instruction_path.read_text(encoding='utf-8')}"
        )
    else:
        logger.warning(
            "Project intake knowledge not found at %s; continuing without it.",
            instruction_path,
        )
    if knowledge_dir.exists():
        for path in sorted(knowledge_dir.iterdir()):
            if path.is_file():
                chunks.append(f"# {path.name}\n{path.read_text(encoding='utf-8')}")
    return "\n\n".join(chunks)
