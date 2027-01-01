"""The shape of one tool. A leaf module, so tool builders need not import the tool registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict  # JSON schema object
    handler: Callable[..., str]
    #: True only for tools that change nothing and send nothing outward. Remote
    #: channels (Telegram etc.) get read-only tools only; default False = fail closed.
    read_only: bool = False

    def schema(self) -> dict:
        """OpenAI/Ollama-compatible function schema (both accept this shape)."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
