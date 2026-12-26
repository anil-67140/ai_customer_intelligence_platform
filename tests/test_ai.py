from backend.app.services.ai_service import ai_service

def test_negative_sentiment():
    assert ai_service.analyze("This is terrible and I hate it")["sentiment"] == "negative"

def test_no_sources_escalates(monkeypatch):
    monkeypatch.setattr(ai_service, "search", lambda *a, **k: [])
    assert ai_service.answer("unknown thing")["generated"] is False
