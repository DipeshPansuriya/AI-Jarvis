"""Jarvis MVP base architecture: staged, config-driven voice loop.

wake -> VAD -> STT -> LLM -> TTS, every stage behind one typed interface
and selectable by name from config. See config/jarvis.yaml.
"""

__version__ = "0.1.0"