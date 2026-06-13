from __future__ import annotations

import logging
from contextlib import contextmanager


class LSPClient:
    def __init__(self, repo: str, lang: str):
        self.repo, self.lang, self._srv = repo, lang, None

    @contextmanager
    def session(self):
        try:
            from multilspy import SyncLanguageServer
            from multilspy.multilspy_config import MultilspyConfig
            from multilspy.multilspy_logger import MultilspyLogger
            cfg = MultilspyConfig.from_dict({"code_language": self.lang})
            srv = SyncLanguageServer.create(cfg, MultilspyLogger(), self.repo)
            with srv.start_server():
                self._srv = srv
                yield self
        except Exception as e:
            logging.warning("LSP unavailable (%s); degrading to no-LSP", e)
            self._srv = None
            yield self

    def hover(self, rel_path: str, line: int, col: int) -> str:
        if not self._srv:
            return ""
        try:
            h = self._srv.request_hover(rel_path, line, col)
            return (h or {}).get("contents", {}).get("value", "") if isinstance(h, dict) else str(h)
        except Exception:
            return ""

    def definition(self, rel_path: str, line: int, col: int) -> list[dict]:
        if not self._srv:
            return []
        try:
            return self._srv.request_definition(rel_path, line, col) or []
        except Exception:
            return []

    def references(self, rel_path: str, line: int, col: int) -> list[dict]:
        if not self._srv:
            return []
        try:
            return self._srv.request_references(rel_path, line, col) or []
        except Exception:
            return []
