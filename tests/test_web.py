import pytest

from conftest import FakeProvider, turn

pytest.importorskip("fastapi")
pytest.importorskip("cv2")

from fastapi.testclient import TestClient

from reli.runtime import build_system
from reli.web.app import create_app


def test_websocket_roundtrip_and_estop(cfg):
    provider = FakeProvider({"hallo": turn("de", "converse", "Hallo! Wie kann ich helfen?")})
    system = build_system(cfg, provider=provider)
    app = create_app(cfg, system)
    with TestClient(app) as client:
        info = client.get("/api/info").json()
        assert info["destinations"][0]["key"] == "kitchen"
        assert client.get("/").status_code == 200
        assert client.get("/video").status_code == 404  # simulated perception has no camera
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "user_input", "text": "hallo", "language": None})
            seen = []
            for _ in range(50):
                msg = ws.receive_json()
                seen.append(msg)
                if msg["type"] == "response":
                    break
            assert {"type": "user", "text": "hallo"} in seen
            assert seen[-1] == {
                "type": "response",
                "text": "Hallo! Wie kann ich helfen?",
                "language": "de",
            }
            ws.send_json({"type": "stop"})
            for _ in range(50):
                msg = ws.receive_json()
                if msg["type"] == "response":
                    break
            # The fake model "translates" templates by echoing them.
            assert msg == {"type": "response", "text": "I stopped.", "language": "de"}
        assert client.post("/api/stop").json() == {"ok": True}
        assert (
            client.post("/api/transcribe", files={"audio": ("a.webm", b"x")}).status_code == 400
        )  # browser speech recognition by default
