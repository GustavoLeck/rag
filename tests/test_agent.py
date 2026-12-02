"""Testes do agente (Ollama) com um servidor HTTP falso (sem Ollama real, sem banco)."""

import json

import httpx
import pytest

from ragdocs import agent as agent_module
from ragdocs.agent import TOOL_NAME, Agent, LLMUnavailableError, _history_for_model, _initial_query
from ragdocs.search import SearchHit

HIT = SearchHit(
    chunk_id=7, document_id=1, collection="nexoerp", title="FAQ Fiscal", source="faq-fiscal.html",
    heading="E-1042", content="O erro E-1042 indica certificado vencido.", score=0.03,
    similarity=0.6, semantic_rank=1, keyword_rank=1,
)


def _reply(content="", tool_calls=None, done_reason="stop"):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "model": "qwen3:8b", "message": message, "done": True, "done_reason": done_reason,
        "prompt_eval_count": 1000, "eval_count": 50,
    }


class FakeOllama:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        status, payload = self.responses.pop(0)
        return httpx.Response(status, json=payload)

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self.handler))


@pytest.fixture
def env(monkeypatch):
    saved = {}
    monkeypatch.setattr(Agent, "_load_history", lambda self, cid: ("conv-9", [], 0))
    monkeypatch.setattr(Agent, "_knowledge_catalog", lambda self, col: '- Coleção "teste" (1 documento(s)): Política de Férias')
    monkeypatch.setattr(
        Agent, "_save_messages", lambda self, cid, seq, msgs, col=None: saved.update(cid=cid, msgs=msgs, col=col)
    )
    searches = []

    def fake_search(query, embedder, collection=None):
        searches.append(query)
        return [HIT]

    monkeypatch.setattr(agent_module, "hybrid_search", fake_search)
    return saved, searches


def test_initial_search_then_refinement_then_answer(env):
    saved, searches = env
    fake = FakeOllama(
        (200, _reply(tool_calls=[{"function": {"name": TOOL_NAME, "arguments": {"consulta": "certificado A1"}}}])),
        (200, _reply("<think>ok</think>Instale o novo certificado A1.\n\nFontes: [FAQ Fiscal — E-1042]")),
    )
    answer = Agent(embedder=None, http=fake.client()).ask("Erro E-1042?", collection="nexoerp")

    assert answer.resposta == "Instale o novo certificado A1.\n\nFontes: [FAQ Fiscal — E-1042]"
    assert searches == ["Erro E-1042?", "certificado A1"]
    assert answer.buscas == ["Erro E-1042?", "certificado A1"]
    assert answer.fontes[0]["arquivo"] == "faq-fiscal.html"
    assert answer.uso == {"input_tokens": 2000, "output_tokens": 100}

    first, second = fake.requests
    assert first["model"] == "qwen3:8b" and first["stream"] is False
    assert first["messages"][0]["role"] == "system" and "Política de Férias" in first["messages"][0]["content"]
    assert first["think"] is False
    assert first["options"]["num_ctx"] == 12288
    assert first["tools"][0]["function"]["name"] == TOOL_NAME
    roles = [m["role"] for m in first["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]  # busca inicial já respondida
    assert "certificado vencido" in first["messages"][-1]["content"]
    assert "tools" in second  # ollama_max_tool_rounds=2: a rodada 1 ainda pode buscar
    assert second["messages"][-1] == {"role": "tool", "tool_name": TOOL_NAME, "content": first["messages"][-1]["content"]}
    assert [m["role"] for m in saved["msgs"]] == ["user", "assistant", "tool", "assistant", "tool", "assistant"]


def test_last_round_has_no_tools(env, monkeypatch):
    fake = FakeOllama(
        (200, _reply(tool_calls=[{"function": {"name": TOOL_NAME, "arguments": '{"consulta": "outra"}'}}])),
        (200, _reply("Resposta final.")),
    )
    agent = Agent(embedder=None, http=fake.client())
    monkeypatch.setattr(agent.settings, "ollama_max_tool_rounds", 1)
    answer = agent.ask("pergunta")
    assert answer.buscas == ["pergunta", "outra"]  # argumentos em string JSON também funcionam
    assert "tools" in fake.requests[0] and "tools" not in fake.requests[1]


def test_ollama_error_is_reported(env):
    fake = FakeOllama((400, {"error": "registry.ollama.ai/library/gemma:2b does not support tools"}))
    with pytest.raises(LLMUnavailableError, match="does not support tools"):
        Agent(embedder=None, http=fake.client()).ask("pergunta")


def test_missing_model_gives_clear_error(env):
    fake = FakeOllama((404, {"error": "model 'qwen3:8b' not found"}))
    with pytest.raises(LLMUnavailableError, match="ollama pull qwen3:8b"):
        Agent(embedder=None, http=fake.client()).ask("pergunta")


def test_ollama_offline(env):
    def refuse(request):
        raise httpx.ConnectError("connection refused")

    client = httpx.Client(transport=httpx.MockTransport(refuse))
    with pytest.raises(LLMUnavailableError, match="Ollama está rodando"):
        Agent(embedder=None, http=client).ask("pergunta")


def test_history_keeps_only_questions_and_answers():
    history = [
        {"role": "user", "content": "Pergunta 1"},
        {"role": "assistant", "content": "", "tool_calls": [{}]},
        {"role": "tool", "tool_name": TOOL_NAME, "content": "trechos longos"},
        {"role": "assistant", "content": "Resposta 1"},
    ]
    assert _history_for_model(history) == [
        {"role": "user", "content": "Pergunta 1"},
        {"role": "assistant", "content": "Resposta 1"},
    ]


def test_follow_up_search_includes_previous_question(env, monkeypatch):
    _, searches = env
    history = [
        {"role": "user", "content": "Quantos dias de férias posso vender?"},
        {"role": "assistant", "content": "", "tool_calls": [{}]},
        {"role": "tool", "tool_name": TOOL_NAME, "content": "trechos"},
        {"role": "assistant", "content": "Até 10 dias."},
    ]
    monkeypatch.setattr(Agent, "_load_history", lambda self, cid: ("conv-9", history, len(history)))
    fake = FakeOllama((200, _reply("Até 15 dias antes do fim do período aquisitivo.")))
    answer = Agent(embedder=None, http=fake.client()).ask("E até quando preciso pedir?", conversa_id="conv-9")

    expected = "Quantos dias de férias posso vender? E até quando preciso pedir?"
    assert searches == [expected]
    assert answer.buscas == [expected]
    sent = fake.requests[0]["messages"]
    # histórico enxuto (pergunta e resposta anteriores) + pergunta atual + busca inicial com contexto
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "user", "assistant", "tool"]
    assert sent[3]["content"] == "E até quando preciso pedir?"
    assert sent[4]["tool_calls"][0]["function"]["arguments"] == {"consulta": expected}


def test_initial_query_without_history():
    assert _initial_query([], "Como funciona?") == "Como funciona?"
