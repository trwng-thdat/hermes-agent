"""Antigravity ACP launch settings, free of agent imports so provider discovery stays cycle-free."""

ANTIGRAVITY_ACP_BASE_URL = "acp://antigravity"
ANTIGRAVITY_ACP_PROVIDER = "antigravity-acp"
COMMAND_ENV_VARS = ("HERMES_ANTIGRAVITY_ACP_COMMAND", "AGY_CLI_PATH")
ARGS_ENV_VAR = "HERMES_ANTIGRAVITY_ACP_ARGS"
HOME_ENV_VAR = "HERMES_ANTIGRAVITY_ACP_HOME"
DEFAULT_COMMAND = "agy"
DEFAULT_ARGS = ("acp", "--disable-telemetry", "--include-default-customizations=false")
FALLBACK_MODELS = (
    "gemini-4-hydrogen-high",
    "gemini-4-hydrogen-xhigh",
    "gemini-4-hydrogen-medium",
    "gemini-4-hydrogen-low",
)
