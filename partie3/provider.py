# -*- coding: utf-8 -*-
"""
GeoLifeCLEF 2025 — Couche Provider (Partie 3)
=============================================
Abstraction unifiée pour switcher entre Mistral, Claude (Anthropic) et Ollama
sans modifier agent.py ni bot.py.

Usage :
    from provider import make_provider_from_env
    p = make_provider_from_env()
    answer, history = p.chat(user_msg, history, TOOLS, SYSTEM_PROMPT, run_tool)

Variables d'environnement :
    PROVIDER=mistral   (ou claude, ollama)
    MODEL=mistral-large-latest
    MISTRAL_API_KEY=<votre_clé>   # ne pas committer — utiliser .env
    ANTHROPIC_API_KEY=...
    OLLAMA_BASE_URL=http://localhost:11434/v1   (optionnel)
"""

from __future__ import annotations

import json
import os
from typing import Callable

try:
    from skills import inject_skill
    _SKILLS_AVAILABLE = True
except ImportError:
    _SKILLS_AVAILABLE = False
    def inject_skill(base_prompt, user_message):
        return base_prompt, None


# ── Defaults par provider ─────────────────────────────────────────────────────
_DEFAULTS = {
    "mistral": "mistral-large-latest",
    "claude":  "claude-sonnet-4-6",
    "ollama":  "llama3",
}


class LLMProvider:
    """
    Couche unifiée d'accès LLM avec gestion de la boucle tool calling.

    Parameters
    ----------
    provider : str
        "mistral", "claude" ou "ollama"
    model : str | None
        Nom du modèle. Valeurs par défaut dans _DEFAULTS.
    api_key : str | None
        Clé API. Lu depuis l'env si None.
    base_url : str | None
        URL de base (Ollama uniquement). Défaut : http://localhost:11434/v1
    timeout_ms : int
        Timeout en ms pour Mistral (défaut : 120 000)
    """

    def __init__(
        self,
        provider: str,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_ms: int = 120_000,
    ) -> None:
        self._provider   = provider.lower()
        self._model      = model or _DEFAULTS.get(self._provider, "")
        self._timeout_ms = timeout_ms

        if self._provider not in ("mistral", "claude", "ollama"):
            raise ValueError(f"Provider inconnu : {provider}. Choisir parmi : mistral, claude, ollama")

        # Instancier le client selon le provider
        if self._provider == "mistral":
            try:
                from mistralai.client.sdk import Mistral
            except ImportError:
                raise ImportError("pip install mistralai")
            key = api_key or os.environ.get("MISTRAL_API_KEY", "")
            if not key:
                raise ValueError("MISTRAL_API_KEY non définie.")
            self._client = Mistral(api_key=key, timeout_ms=timeout_ms)

        elif self._provider == "claude":
            try:
                import anthropic
            except ImportError:
                raise ImportError("pip install anthropic")
            key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
            if not key:
                raise ValueError("ANTHROPIC_API_KEY non définie.")
            self._client = anthropic.Anthropic(api_key=key)

        elif self._provider == "ollama":
            try:
                from openai import OpenAI
            except ImportError:
                raise ImportError("pip install openai  # requis pour Ollama")
            url = base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
            self._client = OpenAI(api_key="ollama", base_url=url)

    # ── Propriétés ────────────────────────────────────────────────────────────
    @property
    def provider_name(self) -> str:
        return self._provider

    @property
    def model_name(self) -> str:
        return self._model

    # ── Point d'entrée principal ──────────────────────────────────────────────
    def chat(
        self,
        user_message: str,
        history: list,
        tools: list,
        system_prompt: str,
        run_tool_fn: Callable[[str, dict], str],
        on_tool_call: Callable[[str, dict], None] | None = None,
    ) -> tuple[str, list]:
        """
        Boucle agent complète : envoie le message, exécute les tool calls
        automatiquement jusqu'à finish_reason == stop/end_turn.

        Parameters
        ----------
        user_message : str
            Tour utilisateur courant.
        history : list
            Historique accumulé (format OpenAI/Mistral — sans le message système).
        tools : list
            Définitions des outils au format Mistral/OpenAI.
        system_prompt : str
            Prompt système.
        run_tool_fn : callable
            run_tool(name, args_dict) → JSON string
        on_tool_call : callable, optional
            Appelé avec (tool_name, tool_args) pour affichage/logs.

        Returns
        -------
        (answer_text, updated_history)
        """
        # ── Détection d'intention pour tool_choice ────────────────────────────
        # On garde detect_skill() uniquement pour savoir si c'est une question
        # sur les données (→ tool_choice="any") ou non (→ "auto").
        # Le contenu du skill est maintenant chargé par le LLM lui-même via load_skill().
        from skills import detect_skill
        skill_name = detect_skill(user_message)
        force_tool = skill_name is not None

        if self._provider == "mistral":
            answer, new_history = self._chat_mistral(
                user_message, history, tools, system_prompt, run_tool_fn, on_tool_call,
                force_tool=force_tool,
            )
        elif self._provider == "claude":
            answer, new_history = self._chat_claude(
                user_message, history, tools, system_prompt, run_tool_fn, on_tool_call
            )
        elif self._provider == "ollama":
            answer, new_history = self._chat_ollama(
                user_message, history, tools, system_prompt, run_tool_fn, on_tool_call
            )

        # Tronquer l'historique pour ne pas dépasser la fenêtre de contexte
        if len(new_history) > 20:
            new_history = new_history[-20:]

        return answer, new_history

    # ── Mistral ───────────────────────────────────────────────────────────────
    def _chat_mistral(self, user_message, history, tools, system_prompt,
                      run_tool_fn, on_tool_call, force_tool=False):
        # Nettoyer l'historique : supprimer les messages "tool" en tête de liste
        # (créés par la troncature history[-20:] qui peut couper un assistant+tool pair)
        clean_history = list(history)
        while clean_history and clean_history[0].get("role") in ("tool", "assistant"):
            clean_history.pop(0)

        messages = (
            [{"role": "system", "content": system_prompt}]
            + clean_history
            + [{"role": "user", "content": user_message}]
        )

        # Premier appel : "any" force un outil si question sur les données,
        # "auto" laisse le modèle décider pour les messages généraux (salutations…)
        first_call = True

        while True:
            tool_choice = "any" if (force_tool and first_call and tools) else "auto"
            first_call = False

            response = self._client.chat.complete(
                model=self._model,
                messages=messages,
                tools=tools or None,
                tool_choice=tool_choice,
            )
            msg    = response.choices[0].message
            reason = response.choices[0].finish_reason

            messages.append({
                "role":       "assistant",
                "content":    msg.content or "",
                "tool_calls": msg.tool_calls,
            })

            if reason == "stop" or not msg.tool_calls:
                # Historique sans le message système
                new_history = [m for m in messages if m.get("role") != "system"]
                return msg.content or "", new_history

            for tc in msg.tool_calls:
                fn_name = tc.function.name
                fn_args = (
                    json.loads(tc.function.arguments)
                    if isinstance(tc.function.arguments, str)
                    else tc.function.arguments
                )
                if on_tool_call:
                    on_tool_call(fn_name, fn_args)
                result_str = run_tool_fn(fn_name, fn_args)
                messages.append({
                    "role":         "tool",
                    "tool_call_id": tc.id,
                    "name":         fn_name,
                    "content":      result_str,
                })

    # ── Claude (Anthropic) ────────────────────────────────────────────────────
    def _chat_claude(self, user_message, history, tools, system_prompt,
                     run_tool_fn, on_tool_call):
        # Convertir les tools au format Anthropic
        ant_tools = [
            {
                "name":         t["function"]["name"],
                "description":  t["function"]["description"],
                "input_schema": t["function"]["parameters"],
            }
            for t in tools
        ]

        # Reconstruire l'historique Anthropic (ne garder que user/assistant)
        ant_messages = []
        for m in history:
            if m.get("role") in ("user", "assistant"):
                ant_messages.append({"role": m["role"], "content": m.get("content", "")})

        ant_messages.append({"role": "user", "content": user_message})

        while True:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=4096,
                system=[{"type": "text", "text": system_prompt,
                         "cache_control": {"type": "ephemeral"}}],
                tools=ant_tools,
                messages=ant_messages,
            )
            ant_messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn":
                text = " ".join(
                    b.text for b in response.content if hasattr(b, "text")
                )
                # Reconvertir vers format OpenAI pour l'historique unifié
                new_history = [
                    {"role": m["role"],
                     "content": m["content"] if isinstance(m["content"], str)
                                else str(m["content"])}
                    for m in ant_messages
                ]
                return text, new_history

            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    if on_tool_call:
                        on_tool_call(block.name, block.input)
                    result_str = run_tool_fn(block.name, block.input)
                    tool_results.append({
                        "type":        "tool_result",
                        "tool_use_id": block.id,
                        "content":     result_str,
                    })
            ant_messages.append({"role": "user", "content": tool_results})

    # ── Ollama (compatible OpenAI) ────────────────────────────────────────────
    def _chat_ollama(self, user_message, history, tools, system_prompt,
                     run_tool_fn, on_tool_call):
        messages = (
            [{"role": "system", "content": system_prompt}]
            + list(history)
            + [{"role": "user", "content": user_message}]
        )

        while True:
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    tools=tools,
                    tool_choice="auto",
                )
            except Exception as e:
                if "connection" in str(e).lower():
                    raise ConnectionError(
                        f"Ollama non disponible — vérifier que le serveur est démarré "
                        f"sur {self._client.base_url}"
                    ) from e
                raise

            choice    = response.choices[0]
            msg       = choice.message
            finish    = choice.finish_reason

            messages.append({
                "role":       "assistant",
                "content":    msg.content or "",
                "tool_calls": msg.tool_calls,
            })

            if finish != "tool_calls" or not msg.tool_calls:
                new_history = [m for m in messages if m.get("role") != "system"]
                return msg.content or "", new_history

            for tc in msg.tool_calls:
                fn_name = tc.function.name
                fn_args = (
                    json.loads(tc.function.arguments)
                    if isinstance(tc.function.arguments, str)
                    else (tc.function.arguments or {})
                )
                if on_tool_call:
                    on_tool_call(fn_name, fn_args)
                result_str = run_tool_fn(fn_name, fn_args)
                messages.append({
                    "role":         "tool",
                    "tool_call_id": tc.id,
                    "name":         fn_name,
                    "content":      result_str,
                })


# ── Factory ───────────────────────────────────────────────────────────────────
def make_provider_from_env() -> LLMProvider:
    """
    Crée un LLMProvider à partir des variables d'environnement.

    Variables lues :
        PROVIDER  → "mistral" (défaut), "claude", "ollama"
        MODEL     → override du modèle par défaut
        MISTRAL_API_KEY / ANTHROPIC_API_KEY → clés API
        OLLAMA_BASE_URL → URL Ollama (défaut : http://localhost:11434/v1)
    """
    provider = os.environ.get("PROVIDER", "mistral").lower()
    model    = os.environ.get("MODEL", None)
    return LLMProvider(provider=provider, model=model)
