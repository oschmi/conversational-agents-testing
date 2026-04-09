from __future__ import annotations

import uuid

import httpx

from bdd_framework.models import TurnResult
from bdd_framework.settings import BDDSettings


class AgentHTTPError(Exception):
    def __init__(self, status_code: int, body: str) -> None:
        super().__init__(f"Agent returned HTTP {status_code}: {body}")
        self.status_code = status_code
        self.body = body


class AgentTimeoutError(Exception):
    pass


class SessionIdMissingError(Exception):
    pass


def _extract_response_text(data: dict) -> str:
    """Extract the assistant text from an OpenAI Responses API payload.

    Handles three shapes:
    - Responses API (Ollama): output[] array with type=message items
    - Responses API (OpenAI SDK): top-level output_text shorthand
    - Chat completions fallback: choices[0].message.content
    """
    # Responses API — iterate output array, find message item, extract text
    for item in data.get("output", []):
        if item.get("type") == "message":
            for content in item.get("content", []):
                if content.get("type") == "output_text":
                    text = content.get("text", "")
                    if text:
                        return text

    # OpenAI SDK shorthand
    if data.get("output_text"):
        return data["output_text"]

    # Chat completions fallback
    return data.get("choices", [{}])[0].get("message", {}).get("content", "") or ""


class AgentClient:
    def __init__(self, settings: BDDSettings) -> None:
        self._settings = settings
        self._history: list[dict] = []
        self._session_id: str | None = None

    async def send_turn(self, message: str, turn_index: int) -> TurnResult:
        self._history.append({"role": "user", "content": message})

        payload = {
            "model": self._settings.agent_model,
            "input": list(self._history),
            "think": False,
        }

        headers: dict[str, str] = {}
        if self._session_id:
            headers["X-Session-Id"] = self._session_id

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(
                    f"{self._settings.agent_base_url}/v1/responses",
                    json=payload,
                    headers=headers,
                )
        except httpx.TimeoutException as exc:
            raise AgentTimeoutError(f"Agent timed out on turn {turn_index}.") from exc

        if response.status_code >= 400:
            raise AgentHTTPError(response.status_code, response.text)

        if "x-session-id" in response.headers:
            self._session_id = response.headers["x-session-id"]
        elif turn_index == 0:
            # Agent (e.g. Ollama) does not issue session IDs — generate one locally.
            self._session_id = str(uuid.uuid4())

        data = response.json()
        agent_response = _extract_response_text(data)

        self._history.append({"role": "assistant", "content": agent_response})

        return TurnResult(
            turn_index=turn_index,
            human_message=message,
            agent_response=agent_response,
            history=list(self._history),
        )

    @property
    def session_id(self) -> str | None:
        return self._session_id
