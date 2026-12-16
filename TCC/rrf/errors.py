from typing import Any


class ReplayError(Exception):
    def __init__(self, code: str, message: str, **context: Any) -> None:
        super().__init__(message)
        self.details = {"code": code, "message": message, **context}
