"""Google Antigravity provider profile, driven through the official ``agy acp`` server.

The agy CLI owns the Google sign-in on this machine (``agy login``); Hermes only spawns it
and speaks ACP over stdio, so Gemini runs on the signed-in account's Google AI plan.
"""

from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

from .constants import (
    ANTIGRAVITY_ACP_BASE_URL,
    ANTIGRAVITY_ACP_PROVIDER,
    ARGS_ENV_VAR,
    COMMAND_ENV_VARS,
    DEFAULT_ARGS,
    DEFAULT_COMMAND,
    FALLBACK_MODELS,
)


class AntigravityACPProfile(ProviderProfile):
    """Antigravity over ACP: external process, models come from ``session/new``."""

    def create_client(self, **client_kwargs: Any) -> Any:
        from .client import AntigravityACPClient

        return AntigravityACPClient(**client_kwargs)

    def fetch_models(
        self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 15.0
    ) -> list[str] | None:
        from hermes_cli.auth import resolve_external_process_provider_credentials

        try:
            creds = resolve_external_process_provider_credentials(self.name)
            if not str(creds.get("base_url") or "").startswith("acp://"):
                return None
            client = self.create_client(
                api_key=creds.get("api_key"), base_url=creds.get("base_url"),
                command=creds.get("command"), args=creds.get("args"))
            return client.list_models(timeout_seconds=timeout) or None
        except Exception:
            return None


antigravity_acp = AntigravityACPProfile(
    name=ANTIGRAVITY_ACP_PROVIDER,
    aliases=("antigravity-acp-agent",),
    display_name="Google Antigravity (ACP)",
    api_mode="chat_completions",
    env_vars=(),
    base_url=ANTIGRAVITY_ACP_BASE_URL,
    auth_type="external_process",
    process_command=DEFAULT_COMMAND,
    process_args=DEFAULT_ARGS,
    process_command_env_vars=COMMAND_ENV_VARS,
    process_args_env_var=ARGS_ENV_VAR,
    fallback_models=FALLBACK_MODELS,
)

register_provider(antigravity_acp)
