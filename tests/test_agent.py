"""Tests with a fake Gemini client, so they need no key and no network."""

import json
from types import SimpleNamespace

import pytest

from src import classifier, gemini, generator, rag_pipeline
from src.escalator import should_escalate
from src.rag_pipeline import LocalRAGPipeline

CHUNK = {"text": "Reset it in Settings.", "source": "guide.md", "score": 0.9}


class FakeGemini:
    def __init__(self):
        self.models, self.embedded, self.generated, self.fail = self, [], [], False

    def embed_content(self, model, contents):
        if self.fail:
            raise RuntimeError("quota")
        self.embedded.append(contents)
        # Texts sharing words get similar vectors
        words = ["refund", "webhook", "password"]
        return SimpleNamespace(embeddings=[
            SimpleNamespace(values=[t.lower().count(w) + 0.01 for w in words]) for t in contents])

    def generate_content(self, model, contents, config):
        self.generated.append((contents, config))
        return SimpleNamespace(text='{"persona": "Technical Expert", "confidence": 0.9, "reasoning": "x"}')


@pytest.fixture
def fake(monkeypatch):
    client = FakeGemini()
    for module in (rag_pipeline, generator, classifier):
        monkeypatch.setattr(module, "get_client", lambda: client)
    return client


@pytest.fixture
def pipeline(fake, tmp_path):
    return LocalRAGPipeline(db_dir=str(tmp_path))


def answer(query="How do I reset it?", **changes):
    options = {"persona": "Technical Expert", "context_chunks": [CHUNK], **changes}
    return generator.generate_adaptive_response(query, **options)


def test_document_is_embedded_in_one_request_and_found(pipeline, fake):
    count = pipeline.ingest_document("a.md", "webhook setup\n\n" * 60 + "refund rules\n\n" * 60)
    assert count > 3 and len(fake.embedded) == 1
    best = pipeline.retrieve_context("refund")[0]
    assert "refund" in best["text"] and best["source"] == "a.md"


def test_index_is_kept_after_restart(pipeline, tmp_path):
    pipeline.ingest_document("a.md", "password help")
    assert LocalRAGPipeline(db_dir=str(tmp_path)).retrieve_context("password")[0]["text"] == "password help"


def test_failed_embedding_leaves_no_passage_without_a_vector(pipeline, fake):
    fake.fail = True
    with pytest.raises(RuntimeError):
        pipeline.ingest_document("a.md", "refund rules")
    assert pipeline.documents == [] and pipeline.index is None


def test_earlier_messages_are_sent_with_a_follow_up(fake):
    answer("And how long does that take?", chat_history=[
        {"role": "user", "content": "How do I reset it?"}, {"role": "assistant", "content": "In Settings."}])
    contents = fake.generated[0][0]
    assert [(m["role"], m["parts"][0]["text"]) for m in contents] == [
        ("user", "How do I reset it?"), ("model", "In Settings."), ("user", "And how long does that take?")]


@pytest.mark.parametrize("persona", list(generator.PERSONA_INSTRUCTIONS))
def test_prompt_uses_the_persona_and_the_passages(fake, persona):
    answer(persona=persona)
    prompt = fake.generated[0][1].system_instruction
    assert generator.PERSONA_INSTRUCTIONS[persona] in prompt and CHUNK["text"] in prompt


@pytest.mark.parametrize("query, score, persona, turns, reason", [
    ("How do I reset it?", 0.9, "Technical Expert", 0, None),
    ("Who won the cricket world cup?", 0.5, "Technical Expert", 0, "Low retrieval"),
    ("I want a REFUND", 0.9, "Technical Expert", 0, "Sensitive topic"),
    ("Still broken!", 0.9, "Frustrated User", 2, None),
    ("Still broken!", 0.9, "Frustrated User", 3, "Repeated frustration"),
])
def test_escalation_triggers(query, score, persona, turns, reason):
    result = should_escalate(query, score, persona, turns, [CHUNK])
    assert result is None if reason is None else result.startswith(reason)


def test_escalated_case_has_a_json_summary_and_skips_the_model(fake):
    result = answer("I want a refund")
    summary = json.loads(result["handoff_summary"])
    assert result["escalated"] and fake.generated == []
    assert summary["handoff_metadata"]["assigned_priority"] == "HIGH"
    assert summary["retrieval_diagnostics"]["knowledge_sources_consulted"] == ["guide.md"]


def test_classifier_returns_the_structured_result(fake):
    assert classifier.classify_customer_persona("401 on /v1")["persona"] == "Technical Expert"


def test_classifier_sees_the_earlier_conversation(fake):
    classifier.classify_customer_persona("How long does that take?", [{"role": "user", "content": "Refund rules?"}])
    assert "user: Refund rules?" in fake.generated[0][0]


def test_key_pasted_after_startup_is_used(monkeypatch):
    seen = []
    monkeypatch.setattr(gemini.genai, "Client", lambda api_key: seen.append(api_key))
    monkeypatch.setenv("GEMINI_API_KEY", "pasted-later")
    gemini.get_client()
    assert seen == ["pasted-later"]
