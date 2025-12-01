# llm.py
# Ollama streaming-compatible LLM wrapper.
# - Supporte accumulation token-by-token (parsing des lignes JSON renvoyées par Ollama)
# - Optionnel: appel d'un callback on_token(token) pour traitement streaming immédiat
#
# Usage:
#   llm = OllamaLLM(model="llama3.2:3b")
#   full = llm.generate("Bonjour", max_tokens=200)  # attend la réponse complète
#
#   # Streaming:
#   def on_token(t): print("TOKEN:", t, end="", flush=True)
#   full = llm.generate("Bonjour", max_tokens=200, on_token=on_token)

import requests
import json
from typing import Callable, Optional

class LocalLLM:
    def __init__(self, model: str = "llama3.2:3b", temperature: float = 0.2, host: str = "http://localhost:11434"):
        """
        :param model: nom du modèle Ollama (ex: "llama3.2:3b")
        :param temperature: température de génération
        :param host: url d'ollama (par défaut http://localhost:11434)
        """
        self.model = model
        self.temperature = temperature
        self.base_url = host.rstrip("/")
        self.generate_url = f"{self.base_url}/api/generate"

    def _parse_stream_line(self, raw_line: bytes) -> Optional[dict]:
        """
        Parse une ligne renvoyée par Ollama en streaming.
        Ollama renvoie souvent des lignes JSON séparées par des sauts de ligne.
        On retourne None si la ligne est vide ou non-JSON.
        """
        if not raw_line:
            return None
        try:
            # Décoder bytes -> str, strip whitespace
            s = raw_line.decode("utf-8").strip()
            if not s:
                return None
            # Parfois la sortie peut être préfixée par "data: " (SSE-like) -> strip si présent
            if s.startswith("data:"):
                s = s[len("data:"):].strip()
            # Il arrive qu'il y ait plusieurs objets JSON sur une même ligne séparés par espaces; on essaie de charger le premier JSON complet
            return json.loads(s)
        except Exception:
            # Non-JSON ou décodage échoué
            return None

    def generate(self, prompt: str, max_tokens: int = 256, on_token: Optional[Callable[[str], None]] = None, timeout: int = 120) -> str:
        """
        Génère une réponse en utilisant Ollama.
        - Si on_token est fourni, l'appelera pour chaque token (ou fragment) reçu.
        - Retourne la réponse complète à la fin.

        :param prompt: texte d'entrée
        :param max_tokens: nombre maximal de tokens prédits (paramètre "num_predict")
        :param on_token: fonction(token_str) appelée à chaque fragment reçu (optionnel)
        :param timeout: timeout request en secondes
        :return: réponse complète (string)
        """
        payload = {
            "model": self.model,
            "prompt": prompt,
            "temperature": self.temperature,
            "num_predict": max_tokens,
            # NOTE: Ollama peut renvoyer streaming chunked JSON. on the server side "stream" param is sometimes available;
            # On many Ollama versions, streaming is enabled by default when you read response.iter_lines(stream=True).
            "stream": True
        }

        # Requête en stream
        try:
            with requests.post(self.generate_url, json=payload, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                full_text_parts = []
                # itert_lines permet d'itérer par ligne; decode_unicode False -> bytes
                for raw_line in resp.iter_lines(decode_unicode=False):
                    if raw_line is None:
                        continue
                    parsed = self._parse_stream_line(raw_line)
                    if not parsed:
                        continue

                    # Ollama streaming JSON lines ont souvent: {"model": "...", "created_at": "...", "response": "...", "done": false}
                    # On extrait 'response' si présent.
                    token_fragment = parsed.get("response") if isinstance(parsed, dict) else None
                    if token_fragment is None:
                        # Parfois la structure est différente — essayons les clés alternatives
                        if isinstance(parsed, dict):
                            # join non-empty string values
                            token_fragment = ""
                            for v in (parsed.get(k) for k in ("response", "text", "token")):
                                if isinstance(v, str) and v:
                                    token_fragment = v
                                    break

                    if token_fragment:
                        # Append to accumulator and call callback if demandé
                        full_text_parts.append(token_fragment)
                        if on_token:
                            try:
                                on_token(token_fragment)
                            except Exception:
                                # ne laisse pas une exception de callback interrompre la génération
                                pass

                    # Si le JSON contient "done": true (ou "finished": true), on peut arrêter proprement
                    done_flag = parsed.get("done") if isinstance(parsed, dict) else None
                    if done_flag is True:
                        break

                # Concaténation finale — on nettoie espaces multiples sur les frontières
                full = "".join(full_text_parts)
                return full.strip()
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Ollama request failed: {e}") from e


def build_prompt(context_history, user_text):
    """
    Construit le prompt simple (tu peux l'adapter selon ton format de system / user / assistant).
    context_history : list of (role, text), par ex. [("System","..."),("User","...")]
    """
    # System prompt to ensure French responses
    system_prompt = """Tu es un assistant téléphonique virtuel francophone. Tu réponds TOUJOURS en français.
Tu es poli, concis et serviable. Tes réponses doivent être courtes et naturelles pour une conversation vocale.
Ne fais pas de listes à puces. Réponds de manière conversationnelle."""

    prompt = f"System: {system_prompt}\n"
    for role, txt in context_history:
        if role != "System":  # Skip any existing system prompts
            prompt += f"{role}: {txt}\n"
    prompt += f"User: {user_text}\nAssistant:"
    return prompt
