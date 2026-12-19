"""Names shared by configuration and CLI help, without importing provider code."""

from enum import StrEnum

DEFAULT_CONFIG_NAME = "myagentrun.toml"


class ProfileName(StrEnum):
    DEEPSEEK = "deepseek"
    DEEPSEEK_V4_PRO = "deepseek-v4-pro"
    OPENAI = "openai"
    OLLAMA = "ollama"
    LLAMA_CPP = "llama_cpp"
