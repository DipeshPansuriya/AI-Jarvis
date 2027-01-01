"""Helper server + client over a real loopback socket, fake engine only."""

import numpy as np
import pytest

from jarvis.haru.client import HaruClient
from jarvis.haru.errors import HaruUnavailable
from jarvis.haru.protocol import FRAME_SAMPLES, b64_to_audio
from jarvis.haru.server import HaruServer, fake_engine_factory


@pytest.fixture()
def running_server():
    server = HaruServer(fake_engine_factory(), host="127.0.0.1", port=0, logger=lambda _m: None)
    port = server.start()
    assert port > 0
    try:
        yield port
    finally:
        server.stop()


def test_hello_ready_frames_barge_in_stop(running_server):
    client = HaruClient(port=running_server, timeout_s=3.0)
    hello = client.connect()
    assert hello["type"] == "hello" and hello["helper"] == "harud"
    ready = client.start("a warm friend", "reference.wav")
    assert ready["type"] == "ready"
    assert ready["loader"] == "fake"
    # The server sends the prefill frame right after ready.
    first = client.next_event(timeout_s=3.0)
    assert first["type"] == "frame" and first.get("first") is True
    assert len(b64_to_audio(first["audio_b64"])) == FRAME_SAMPLES * 4

    seq = client.send_audio(np.zeros(FRAME_SAMPLES, dtype=np.float32))
    frame = client.next_event(timeout_s=3.0)
    assert frame["type"] == "frame" and frame["seq"] == seq
    assert len(b64_to_audio(frame["audio_b64"])) == FRAME_SAMPLES * 4

    client.barge_in("test")
    ack = client.next_event(timeout_s=3.0)
    assert ack["type"] == "barge_in_ack"

    stopped = client.stop(timeout_s=3.0)
    assert stopped is not None and stopped["type"] == "stopped"
    client.close()


def test_bad_sample_rate_is_rejected(running_server):
    client = HaruClient(port=running_server, timeout_s=3.0)
    client.connect()
    client.send_start("card", "ref.wav", sample_rate=16000, frame_samples=1600)
    message = client.next_event(timeout_s=3.0)
    assert message["type"] == "error"
    assert message["code"] == "config_invalid"
    client.close()


def test_connect_to_closed_port_is_actionable(tmp_path):
    # Bind and close a port to get a definitely-closed local port.
    import socket

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    with pytest.raises(HaruUnavailable, match="harud is not listening"):
        HaruClient(port=port, timeout_s=0.5).connect()


def test_second_connection_while_busy_is_refused(running_server):
    first = HaruClient(port=running_server, timeout_s=3.0)
    first.connect()
    try:
        second = HaruClient(port=running_server, timeout_s=3.0)
        with pytest.raises(Exception, match="already has a session|busy"):
            second.connect()
        second.close()
    finally:
        first.close()

# ---------- Lane A: hostile client values ----------


def _raw(port, lines: list[bytes], read_timeout=3.0):
    import socket

    sock = socket.create_connection(("127.0.0.1", port), timeout=read_timeout)
    sock.recv(65536)  # hello
    for line in lines:
        sock.sendall(line)
    data = b""
    try:
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            data += chunk
            if b"error" in data:
                break
    except OSError:
        pass  # the server closed the connection
    sock.close()
    return data.decode(errors="replace")


def test_non_numeric_start_fields_get_config_invalid_not_a_silent_close(running_server):
    out = _raw(running_server, [b'{"type":"start","protocol":1,"card":"c","reference":"a.wav","sample_rate":"abc"}\n'])
    assert "config_invalid" in out


def test_start_reference_must_be_an_audio_file(running_server):
    for ref in ("/etc/passwd", "~/.ssh/id_rsa", "../../secret.txt"):
        out = _raw(running_server, [('{"type":"start","card":"c","reference":"%s"}\n' % ref).encode()])
        assert "config_invalid" in out, ref


def test_reference_root_confines_start_reference(tmp_path):
    root = tmp_path / "refs"
    root.mkdir()
    server = HaruServer(fake_engine_factory(), port=0, logger=lambda _m: None, reference_root=root)
    port = server.start()
    try:
        out = _raw(port, [('{"type":"start","card":"c","reference":"%s"}\n' % (tmp_path / "x.wav")).encode()])
        assert "config_invalid" in out and "inside" in out
        out = _raw(port, [b'{"type":"start","card":"c","reference":"../x.wav"}\n'])
        assert "config_invalid" in out
    finally:
        server.stop()


def test_oversized_line_is_rejected(running_server):
    out = _raw(running_server, [b"x" * 1_100_000 + b"\n"])
    assert "protocol_error" in out


def test_idle_client_is_dropped():
    import socket

    server = HaruServer(fake_engine_factory(), port=0, logger=lambda _m: None, idle_timeout_s=0.3)
    port = server.start()
    try:
        sock = socket.create_connection(("127.0.0.1", port), timeout=3)
        sock.recv(65536)
        sock.settimeout(3)
        assert sock.recv(65536) == b""  # server closed the stalled connection
        sock.close()
        client = HaruClient(port=port, timeout_s=3.0)  # the session lock was released
        assert client.connect()["type"] == "hello"
        client.close()
    finally:
        server.stop()


def test_server_refuses_non_loopback_host():
    with pytest.raises(ValueError):
        HaruServer(fake_engine_factory(), host="0.0.0.0", port=0)


def test_settings_reject_non_loopback_host():
    from jarvis.haru.settings import HaruSettings

    assert any("loopback" in p for p in HaruSettings(host="0.0.0.0").problems(check_files=False))
