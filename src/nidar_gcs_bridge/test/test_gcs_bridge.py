"""Unit tests for GCS bridge WebSocket framing, trajectory metrics, and state snapshots."""

import math
from types import SimpleNamespace

from nidar_gcs_bridge.gcs_bridge_node import (
    compute_path_length_m,
    compute_websocket_accept,
    decode_ws_frame,
    downsample_path_points,
    encode_ws_text_frame,
)


def test_websocket_rfc6455_accept_and_text_roundtrip():
    # RFC 6455 Section 4.2.2 standard test vector
    assert compute_websocket_accept("dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="

    raw = encode_ws_text_frame('{"command":"RETURN_HOME"}')
    buf = bytearray(raw)
    decoded = decode_ws_frame(buf)
    assert decoded is not None
    opcode, payload = decoded
    assert opcode == 0x1
    assert payload.decode("utf-8") == '{"command":"RETURN_HOME"}'
    assert len(buf) == 0


def test_decode_masked_client_websocket_frame():
    msg = b'{"command":"PING"}'
    mask = b"\x37\xfa\x21\x3d"
    masked = bytes(msg[i] ^ mask[i & 3] for i in range(len(msg)))
    frame = bytearray([0x81, 0x80 | len(msg)]) + mask + masked
    decoded = decode_ws_frame(frame)
    assert decoded == (0x1, msg)


def test_path_length_and_compact_downsampling():
    pts = [(float(i), 0.0, 1.2) for i in range(11)]
    assert math.isclose(compute_path_length_m([(x, y) for x, y, _ in pts]), 10.0, rel_tol=1e-6)
    sampled = downsample_path_points(pts, max_points=4)
    assert sampled[0] == {"x": 0.0, "y": 0.0, "z": 1.2}
    assert sampled[-1] == {"x": 10.0, "y": 0.0, "z": 1.2}
    assert len(sampled) <= 5
