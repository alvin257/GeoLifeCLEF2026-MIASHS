# -*- coding: utf-8 -*-
"""
GeoLifeCLEF 2025 — Bot Discord (Partie 3)
==========================================
Interface Discord pour l'agent LLM (Mistral / Claude / Ollama).
Connecte les messages Discord aux outils MCP de mcp_server.py.

Prérequis :
  pip install discord.py
  export DISCORD_TOKEN="..."
  export PROVIDER=mistral        # ou claude, ollama
  export MISTRAL_API_KEY="..."   # si PROVIDER=mistral
  export ANTHROPIC_API_KEY="..." # si PROVIDER=claude

Lancement :
    cd /home/grp2/alvin
    python bot.py

Le bot répond :
  - En message privé (DM)
  - Quand il est mentionné dans un canal : @BotName ta question
  - "reset" ou "!reset" pour effacer l'historique du canal
"""

import os
import sys
import json
import asyncio
from datetime import date

import discord

sys.path.insert(0, '/home/grp2/alvin')

# ── Importer outils + provider ────────────────────────────────────────────────
try:
    from agent import TOOLS, run_tool, _DATA_AVAILABLE
    from provider import make_provider_from_env
except ImportError as e:
    print(f"Erreur import : {e}\nVérifier que agent.py et provider.py sont dans /home/grp2/alvin/")
    sys.exit(1)

# ── System Prompt Discord (markdown autorisé) ─────────────────────────────────
_TODAY = date.today().strftime('%d/%m/%Y')
_DATA_STATUS = (
    "Données précalculées disponibles."
    if _DATA_AVAILABLE else
    "DONNÉES NON DISPONIBLES — precalcul.py n'a pas encore été lancé. "
    "Si on te demande des statistiques, dis clairement que les données ne sont pas disponibles."
)

SYSTEM_PROMPT_DISCORD = f"""Tu es un assistant expert en biodiversité et machine learning pour GeoLifeCLEF 2025.
Date : {_TODAY}
État des données : {_DATA_STATUS}

Le modèle (ModelV12 — EfficientNet-B0 + TCN + TabEncoder) prédit les espèces végétales européennes
à partir de Sentinel-2, Landsat et 64 variables environnementales.
Métrique : F1 score sample-averaged. Val set : ~20 259 surveys. Val F1 : ~0.32.

Règles anti-hallucination :
- Ne jamais inventer de statistiques, noms d'espèces ou régions
- Si {{"error": "..."}} retourné par un outil → lire et expliquer le message
- Les species_ids sont des entiers numériques, pas des noms latins

Tu réponds sur Discord — utilise le markdown Discord :
- **texte** pour le gras
- `valeur` pour les chiffres
- Listes avec - ou 1.
Sois concis et direct."""

# ── Provider LLM ──────────────────────────────────────────────────────────────
try:
    _provider = make_provider_from_env()
except (ValueError, ImportError) as e:
    print(f"Erreur provider : {e}")
    print("  export PROVIDER=mistral  MISTRAL_API_KEY=...")
    sys.exit(1)


def _on_tool_call(name: str, args: dict) -> None:
    print(f"  [tool] {name}({json.dumps(args, ensure_ascii=False)[:60]})")


def _chat_sync(user_message: str, history: list) -> tuple:
    """Wrapper synchrone pour asyncio.run_in_executor."""
    return _provider.chat(
        user_message, history, TOOLS, SYSTEM_PROMPT_DISCORD, run_tool, _on_tool_call
    )


# ── Bot Discord ───────────────────────────────────────────────────────────────
TOKEN = os.environ.get("DISCORD_TOKEN")
if not TOKEN:
    print("DISCORD_TOKEN non défini.\n  export DISCORD_TOKEN='...'")
    sys.exit(1)

intents = discord.Intents.default()
intents.message_content = True
bot = discord.Client(intents=intents)

# Historique par canal (channel_id → list of messages)
_histories: dict = {}


def _split_message(text: str, limit: int = 1900) -> list:
    """Découpe un message trop long pour Discord (limite 2000 chars)."""
    if len(text) <= limit:
        return [text]
    chunks = []
    while text:
        chunks.append(text[:limit])
        text = text[limit:]
    return chunks


@bot.event
async def on_ready():
    print(f"Bot connecté : {bot.user}  |  LLM : {_provider.provider_name} ({_provider.model_name})")
    print("Répond en DM ou quand mentionné (@bot). Commande : reset")


@bot.event
async def on_message(message: discord.Message):
    if message.author.bot:
        return

    is_dm        = isinstance(message.channel, discord.DMChannel)
    is_mentioned = bot.user in message.mentions

    if not is_dm and not is_mentioned:
        return

    content = message.content
    if is_mentioned:
        content = content.replace(f"<@{bot.user.id}>", "").strip()
    content = content.strip()

    if not content:
        return

    # Commande reset
    if content.lower() in ("reset", "!reset"):
        _histories[message.channel.id] = []
        await message.reply("Historique effacé.")
        return

    channel_id = message.channel.id
    history    = _histories.get(channel_id, [])

    async with message.channel.typing():
        loop = asyncio.get_event_loop()
        try:
            answer, new_history = await loop.run_in_executor(
                None, _chat_sync, content, history
            )
            _histories[channel_id] = new_history  # tronqué par provider.chat()

            chunks = _split_message(answer)
            await message.reply(chunks[0])
            for chunk in chunks[1:]:
                await message.channel.send(chunk)

        except Exception as e:
            await message.reply(f"Erreur : `{e}`")


bot.run(TOKEN)
