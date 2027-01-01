"""Shared test doubles: no real hardware, network or Keychain entries."""

import base64


class FakeKeychain:
    """In-memory Keychain stand-in; never touches /usr/bin/security.

    Records every call so tests can assert the exact service/account and can
    tell an env-only save (no write) from a UI save (write).
    """

    def __init__(self, items=None):
        self.items = dict(items or {})  # (service, account) -> password
        self.add_calls: list[tuple[str, str, str]] = []
        self.get_calls: list[tuple[str, str]] = []
        self.delete_calls: list[tuple[str, str]] = []

    def add(self, service: str, account: str, password: str) -> None:
        self.add_calls.append((service, account, password))
        self.items[(service, account)] = password

    def get(self, service: str, account: str) -> str | None:
        self.get_calls.append((service, account))
        return self.items.get((service, account))

    def delete(self, service: str, account: str) -> bool:
        self.delete_calls.append((service, account))
        # Idempotent, matching SecurityKeychain.delete: already gone is success.
        self.items.pop((service, account), None)
        return True

    def contains(self, service: str, account: str) -> bool:
        return (service, account) in self.items

    def set(self, password: str, service: str = "AI-OS",
            account: str = "SARVAM_API_KEY") -> str:
        """Convenience: seed the one item the app uses."""
        self.add(service, account, password)
        return password

    def clear(self) -> None:
        self.items.clear()
        self.add_calls.clear()
        self.get_calls.clear()
        self.delete_calls.clear()


class FakeTransport:
    """Records requests and returns fixed audio; never touches the network."""

    def __init__(self, audio: bytes | None = None, response: dict | None = None):
        self.calls: list[dict] = []
        self.audio = audio if audio is not None else _pcm_bytes(0.25, 22050)
        self.response = response

    def post_json(self, url: str, payload: dict, headers: dict) -> dict:
        self.calls.append({"url": url, "payload": payload, "headers": headers})
        if self.response is not None:
            return self.response
        return {"audios": [base64.b64encode(self.audio).decode("ascii")]}

    def post_multipart(
        self,
        url: str,
        fields: dict,
        files: dict,
        headers: dict,
    ) -> dict:
        self.calls.append(
            {"url": url, "fields": fields, "files": files, "headers": headers}
        )
        if self.response is not None:
            return self.response
        return {"transcript": "hello", "language_code": "en-IN"}


def _pcm_bytes(seconds: float, rate: int, freq: float = 440.0) -> bytes:
    import numpy as np

    count = int(rate * seconds)
    t = np.arange(count, dtype=np.float32) / rate
    samples = (0.2 * np.sin(2 * np.pi * freq * t)).astype("<i2")
    return samples.tobytes()