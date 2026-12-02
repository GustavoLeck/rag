"""Agente com modelo local via Ollama (gratuito, roda na sua GPU/CPU).

Diferenças em relação ao Claude, pensadas para modelos menores:
- a primeira busca é feita sempre, com a própria pergunta, e entra no histórico como
  uma chamada de ferramenta já respondida; o modelo pode refinar com novas buscas;
- no histórico enviado ao modelo, os resultados de buscas de turnos anteriores são
  omitidos (ficam só perguntas e respostas), para caber na janela de contexto;
- se o modelo não suportar ferramentas, responde apenas com a busca inicial.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx

from embedding import EmbeddingClient

from .agent import (
    TOOL_DESCRIPTION,
    TOOL_NAME,
    TOOL_PARAMETERS,
    AgentAnswer,
    BaseAgent,
    LLMUnavailableError,
    sources_payload,
)
from .search import SearchHit

log = logging.getLogger(__name__)

OLLAMA_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {"name": TOOL_NAME, "description": TOOL_DESCRIPTION, "parameters": TOOL_PARAMETERS},
}

_THINK_TAGS_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_NO_ANSWER = (
    "Não consegui gerar uma resposta agora. Tente reformular a pergunta."
)


class _ToolsNotSupported(Exception):
    pass


def _tool_call(consulta: str) -> dict:
    return {"type": "function", "function": {"name": TOOL_NAME, "arguments": {"consulta": consulta}}}


def _parse_arguments(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {"consulta": raw}
    return {}


def _history_for_model(history: list[dict]) -> list[dict]:
    """Turnos anteriores: só perguntas e respostas finais (sem chamadas/resultados de busca)."""
    messages = []
    for record in history:
        message = record["content"]
        if message.get("role") in ("user", "assistant") and not message.get("tool_calls") and message.get("content"):
            messages.append({"role": message["role"], "content": message["content"]})
    return messages


class OllamaAgent(BaseAgent):
    provider = "ollama"

    def __init__(self, embedder: EmbeddingClient | None, http: httpx.Client | None = None) -> None:
        super().__init__(embedder)
        self.base_url = self.settings.ollama_url.rstrip("/")
        self._http = http or httpx.Client(timeout=self.settings.ollama_timeout)
        self._tools_supported = True

    # ------------------------------------------------------------------ Ollama HTTP
    def _chat(self, system: str, messages: list[dict], with_tools: bool) -> dict:
        settings = self.settings
        payload: dict[str, Any] = {
            "model": settings.ollama_model,
            "messages": [{"role": "system", "content": system}, *messages],
            "stream": False,
            "keep_alive": settings.ollama_keep_alive,
            "options": {"num_ctx": settings.ollama_num_ctx, "temperature": settings.ollama_temperature},
        }
        if with_tools:
            payload["tools"] = [OLLAMA_TOOL]
        think = settings.ollama_think_value
        if think is not None:
            payload["think"] = think
        try:
            response = self._http.post(f"{self.base_url}/api/chat", json=payload)
        except httpx.TransportError as exc:
            raise LLMUnavailableError(
                f"Ollama indisponível em {self.base_url} ({exc.__class__.__name__}). O Ollama está rodando?"
            ) from exc
        if response.status_code == 200:
            return response.json()
        error = self._error_text(response)
        if response.status_code == 400 and with_tools and "tools" in error.lower():
            raise _ToolsNotSupported(error)
        if response.status_code == 404:
            raise LLMUnavailableError(
                f"Modelo '{settings.ollama_model}' não encontrado no Ollama. Rode: ollama pull {settings.ollama_model}"
            )
        raise LLMUnavailableError(f"Ollama respondeu {response.status_code}: {error}")

    @staticmethod
    def _error_text(response: httpx.Response) -> str:
        try:
            return str(response.json().get("error", response.text))
        except ValueError:
            return response.text[:300]

    def health(self) -> str:
        model = self.settings.ollama_model
        try:
            tags = self._http.get(f"{self.base_url}/api/tags", timeout=5).json()
        except (httpx.HTTPError, ValueError) as exc:
            return f"erro: Ollama indisponível em {self.base_url} ({exc.__class__.__name__})"
        names = {m.get("name") for m in tags.get("models", [])} | {m.get("model") for m in tags.get("models", [])}
        if model not in names and f"{model}:latest" not in names:
            return f"erro: modelo '{model}' não baixado (ollama pull {model})"
        return f"ok (ollama {model})"

    # ------------------------------------------------------------------ loop
    def ask(self, pergunta: str, collection: str | None = None, conversa_id: str | None = None) -> AgentAnswer:
        settings = self.settings
        conversa_id, history, next_seq = self._load_history(conversa_id, collection)
        system = self._system_prompt(collection)
        fontes: dict[int, SearchHit] = {}
        buscas = [pergunta]
        uso = {"input_tokens": 0, "output_tokens": 0}

        # Busca inicial obrigatória, registrada como uma chamada de ferramenta já respondida.
        first_results, _ = self._run_search(pergunta, collection, fontes)
        new_messages: list[dict] = [
            {"role": "user", "content": pergunta},
            {"role": "assistant", "content": "", "tool_calls": [_tool_call(pergunta)]},
            {"role": "tool", "tool_name": TOOL_NAME, "content": first_results},
        ]
        messages = _history_for_model(history) + list(new_messages)

        data: dict = {}
        max_rounds = settings.ollama_max_tool_rounds
        for round_number in range(max_rounds + 1):
            with_tools = self._tools_supported and round_number < max_rounds
            try:
                data = self._chat(system, messages, with_tools)
            except _ToolsNotSupported as exc:
                log.warning("Modelo sem suporte a ferramentas (%s); respondendo só com a busca inicial.", exc)
                self._tools_supported = False
                data = self._chat(system, messages, with_tools=False)
            uso["input_tokens"] += data.get("prompt_eval_count", 0) or 0
            uso["output_tokens"] += data.get("eval_count", 0) or 0

            reply = data.get("message", {})
            tool_calls = reply.get("tool_calls") or []
            assistant: dict[str, Any] = {"role": "assistant", "content": reply.get("content", "") or ""}
            if tool_calls:
                assistant["tool_calls"] = tool_calls
            messages.append(assistant)
            new_messages.append(assistant)
            if not tool_calls:
                break

            for call in tool_calls:
                function = call.get("function", {})
                name = function.get("name", "")
                if name == TOOL_NAME:
                    consulta = str(_parse_arguments(function.get("arguments")).get("consulta", ""))
                    buscas.append(consulta)
                    text, _ = self._run_search(consulta, collection, fontes)
                else:
                    text = f"Erro: ferramenta desconhecida '{name}'."
                tool_message = {"role": "tool", "tool_name": name or TOOL_NAME, "content": text}
                messages.append(tool_message)
                new_messages.append(tool_message)

        last = new_messages[-1]
        text = _THINK_TAGS_RE.sub("", last.get("content", "")).strip() or _NO_ANSWER
        if last.get("tool_calls"):
            new_messages.append({"role": "assistant", "content": text})
        else:
            last["content"] = text

        self._save_messages(
            conversa_id, next_seq, [{"role": m["role"], "content": m} for m in new_messages], collection
        )
        done_reason = data.get("done_reason")
        return AgentAnswer(
            resposta=text,
            conversa_id=conversa_id,
            fontes=sources_payload(fontes),
            modelo=data.get("model", settings.ollama_model),
            stop_reason=done_reason,
            truncado=done_reason == "length",
            buscas=buscas,
            uso=uso,
        )
