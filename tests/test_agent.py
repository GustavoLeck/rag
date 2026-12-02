"""Testes do loop do agente com um cliente falso (sem API real, sem banco)."""

import copy
from types import SimpleNamespace

import pytest
from anthropic.types.beta import BetaMessage

from ragdocs import agent as agent_module
from ragdocs.agent import FALLBACK_BETA, TOOL_NAME, SupportAgent, _echo_content
from ragdocs.search import SearchHit


def _message(content, stop_reason, msg_id="msg_1"):
    return BetaMessage.model_validate(
        {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 20},
        }
    )


TOOL_CALL = _message(
    [
        {"type": "thinking", "thinking": "", "signature": "sig-abc"},
        {"type": "tool_use", "id": "toolu_1", "name": TOOL_NAME, "input": {"consulta": "erro E-1042"}},
    ],
    "tool_use",
)
FINAL = _message(
    [{"type": "text", "text": "Instale o novo certificado A1.\n\nFontes: [FAQ Fiscal — E-1042]"}],
    "end_turn",
    "msg_2",
)


class FakeMessages:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        return self.responses.pop(0)


def _fake_client(responses):
    return SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages(responses)))


@pytest.fixture
def agent_env(monkeypatch):
    saved = {}
    monkeypatch.setattr(SupportAgent, "_load_history", lambda self, cid, col: ("conv-1", [], 0))
    monkeypatch.setattr(SupportAgent, "_knowledge_catalog", lambda self, col: '- Coleção "teste" (1 documento(s)): Política de Férias')
    monkeypatch.setattr(
        SupportAgent, "_save_messages", lambda self, cid, seq, msgs, col=None: saved.update(cid=cid, seq=seq, msgs=msgs, col=col)
    )
    hit = SearchHit(
        chunk_id=7, document_id=1, collection="nexoerp", title="FAQ Fiscal", source="faq-fiscal.html",
        heading="E-1042", content="O erro E-1042 indica certificado vencido.", score=0.03,
        similarity=0.6, semantic_rank=1, keyword_rank=1,
    )
    searches = []

    def fake_search(query, embedder, collection=None):
        searches.append((query, collection))
        return [hit]

    monkeypatch.setattr(agent_module, "hybrid_search", fake_search)
    return saved, searches


def test_tool_loop_answers_with_sources(agent_env):
    saved, searches = agent_env
    client = _fake_client([TOOL_CALL, FINAL])
    answer = SupportAgent(embedder=None, client=client).ask("Como resolvo o E-1042?", collection="nexoerp")

    assert answer.resposta.startswith("Instale o novo certificado")
    assert answer.buscas == ["erro E-1042"]
    assert searches == [("erro E-1042", "nexoerp")]
    assert answer.fontes[0]["arquivo"] == "faq-fiscal.html"
    assert answer.uso["input_tokens"] == 200
    assert not answer.recusado and not answer.truncado

    first, second = client.beta.messages.calls
    assert first["betas"] == [FALLBACK_BETA] and first["fallbacks"] == "default"
    assert first["cache_control"] == {"type": "ephemeral"}
    assert "Política de Férias" in first["system"]  # catálogo da base no prompt
    assert first["system"] == second["system"]  # prompt fixo durante o loop (cache)
    assert first["tool_choice"] == {"type": "auto"}
    # O turno do assistente volta intacto (thinking incluído) e seguido do tool_result.
    assistant_turn, tool_turn = second["messages"][-2:]
    assert assistant_turn["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig-abc"}
    assert tool_turn["content"][0]["type"] == "tool_result"
    assert tool_turn["content"][0]["tool_use_id"] == "toolu_1"
    assert "certificado vencido" in tool_turn["content"][0]["content"]

    assert saved["cid"] == "conv-1"
    assert [m["role"] for m in saved["msgs"]] == ["user", "assistant", "user", "assistant"]


def test_last_round_disables_tools(agent_env, monkeypatch):
    client = _fake_client([TOOL_CALL, FINAL])
    agent = SupportAgent(embedder=None, client=client)
    monkeypatch.setattr(agent.settings, "agent_max_tool_rounds", 1)
    agent.ask("pergunta")
    assert client.beta.messages.calls[1]["tool_choice"] == {"type": "none"}


def test_refusal_is_flagged(agent_env):
    client = _fake_client([_message([], "refusal")])
    answer = SupportAgent(embedder=None, client=client).ask("algo fora do escopo")
    assert answer.recusado
    assert "Não consigo ajudar" in answer.resposta


def test_missing_credentials(monkeypatch):
    for var in agent_module._CREDENTIAL_VARS:
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(agent_module.AgentConfigError):
        SupportAgent(embedder=None).ask("oi")


def test_echo_content_drops_model_internal_blocks_before_fallback():
    blocks = [
        {"type": "thinking", "thinking": "", "signature": "a"},
        {"type": "text", "text": "parcial"},
        {"type": "fallback", "from": {"model": "x"}, "to": {"model": "y"}},
        {"type": "thinking", "thinking": "", "signature": "b"},
        {"type": "text", "text": "final"},
    ]
    assert [b["type"] for b in _echo_content(blocks)] == ["text", "fallback", "thinking", "text"]
    assert _echo_content(blocks[1:2]) == blocks[1:2]
