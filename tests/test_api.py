"""FastAPI endpoint unit tests (using TestClient with mocked agent)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from askdb.agent.schemas import AgentResponse, ChartSpec
from askdb.api import main as api_main


class _StubAgent:
    def ask(self, question: str, thread_id: str | None = None) -> AgentResponse:
        return AgentResponse(
            thread_id=thread_id or "t1",
            question=question,
            status="success",
            answer="60 IPL matches were played in 2019.",
            sql="SELECT COUNT(*) AS match_count FROM cricket.matches WHERE season = '2019' LIMIT 200",
            columns=["match_count"],
            rows=[[60]],
            row_count=1,
            chart=ChartSpec(chart_type="none"),
            elapsed_ms=12.5,
        )

    def stream_ask(self, question: str, thread_id: str | None = None):
        yield {"event": "step", "node": "question", "thread_id": thread_id or "t1", "detail": {"intent": "answerable"}}
        yield {"event": "final", "data": self.ask(question, thread_id=thread_id).model_dump()}


def test_ask_endpoint_returns_typed_response(monkeypatch) -> None:
    monkeypatch.setattr(api_main, "get_agent", lambda *args, **kwargs: _StubAgent())
    client = TestClient(api_main.app)

    resp = client.post("/ask", json={"question": "How many IPL matches in 2019?", "thread_id": "demo1"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "success"
    assert body["rows"] == [[60]]
    assert "SELECT COUNT(*)" in body["sql"]


def test_ask_stream_emits_sse_events(monkeypatch) -> None:
    monkeypatch.setattr(api_main, "get_agent", lambda *args, **kwargs: _StubAgent())
    client = TestClient(api_main.app)

    resp = client.post("/ask/stream", json={"question": "How many IPL matches in 2019?"})
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    text = resp.text
    assert "event: step" in text
    assert "event: final" in text
