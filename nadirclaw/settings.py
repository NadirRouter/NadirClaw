"""Minimal env-based configuration for NadirClaw."""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

_settings_logger = logging.getLogger(__name__)

# Load .env from ~/.nadirclaw/.env if it exists
_nadirclaw_dir = Path.home() / ".nadirclaw"
_env_file = _nadirclaw_dir / ".env"
if _env_file.exists():
    load_dotenv(_env_file)
else:
    # Fallback to current directory .env
    load_dotenv()


class Settings:
    """All configuration from environment variables."""

    @property
    def AUTH_TOKEN(self) -> str:
        return os.getenv("NADIRCLAW_AUTH_TOKEN", "")

    @property
    def SIMPLE_MODEL(self) -> str:
        """Model for simple prompts. Falls back to last model in MODELS list."""
        explicit = os.getenv("NADIRCLAW_SIMPLE_MODEL", "")
        if explicit:
            return explicit
        models = self.MODELS
        return models[-1] if models else "gemini-3-flash-preview"

    @property
    def COMPLEX_MODEL(self) -> str:
        """Model for complex prompts. Falls back to first model in MODELS list."""
        explicit = os.getenv("NADIRCLAW_COMPLEX_MODEL", "")
        if explicit:
            return explicit
        models = self.MODELS
        return models[0] if models else "openai-codex/gpt-5.3-codex"

    @property
    def MODELS(self) -> list[str]:
        raw = os.getenv(
            "NADIRCLAW_MODELS",
            "openai-codex/gpt-5.3-codex,gemini-3-flash-preview",
        )
        return [m.strip() for m in raw.split(",") if m.strip()]

    @property
    def ANTHROPIC_API_KEY(self) -> str:
        return os.getenv("ANTHROPIC_API_KEY", "")

    @property
    def OPENAI_API_KEY(self) -> str:
        return os.getenv("OPENAI_API_KEY", "")

    @property
    def GEMINI_API_KEY(self) -> str:
        return os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")

    @property
    def OLLAMA_API_BASE(self) -> str:
        return os.getenv("OLLAMA_API_BASE", "http://localhost:11434")

    @property
    def API_BASE(self) -> str:
        """Custom base URL for OpenAI-compatible endpoints (vLLM, LocalAI, etc.).

        When set, passed as api_base to all LiteLLM calls except Ollama,
        Gemini and Anthropic models, which keep their own endpoints.
        """
        return os.getenv("NADIRCLAW_API_BASE", "")

    @property
    def CONFIDENCE_THRESHOLD(self) -> float:
        return float(os.getenv("NADIRCLAW_CONFIDENCE_THRESHOLD", "0.06"))

    @property
    def MID_MODEL(self) -> str:
        """Model for mid-complexity prompts. Falls back to SIMPLE_MODEL."""
        return os.getenv("NADIRCLAW_MID_MODEL", "") or self.SIMPLE_MODEL

    @property
    def TIER_THRESHOLDS(self) -> tuple[float, float]:
        """Score thresholds for 3-tier routing: (simple_max, complex_min).

        Prompts with score <= simple_max → simple tier.
        Prompts with score >= complex_min → complex tier.
        Prompts in between → mid tier.

        Set NADIRCLAW_TIER_THRESHOLDS=0.35,0.65 to customize.
        Default: (0.35, 0.65).
        """
        raw = os.getenv("NADIRCLAW_TIER_THRESHOLDS", "")
        if raw:
            parts = [p.strip() for p in raw.split(",")]
            if len(parts) == 2:
                try:
                    return (float(parts[0]), float(parts[1]))
                except ValueError:
                    _settings_logger.warning(
                        "Invalid NADIRCLAW_TIER_THRESHOLDS=%r — expected two floats "
                        "(e.g. '0.35,0.65'). Falling back to defaults.",
                        raw,
                    )
            else:
                _settings_logger.warning(
                    "Invalid NADIRCLAW_TIER_THRESHOLDS=%r — expected two comma-separated "
                    "values. Falling back to defaults.",
                    raw,
                )
        return (0.35, 0.65)

    @property
    def has_mid_tier(self) -> bool:
        """True if MID_MODEL is explicitly set via env."""
        return bool(os.getenv("NADIRCLAW_MID_MODEL"))

    @property
    def PORT(self) -> int:
        return int(os.getenv("NADIRCLAW_PORT", "8856"))

    @property
    def LOG_RAW(self) -> bool:
        """When True, log full raw request messages and response content."""
        return os.getenv("NADIRCLAW_LOG_RAW", "").lower() in ("1", "true", "yes")

    @property
    def LOG_DIR(self) -> Path:
        return Path(os.getenv("NADIRCLAW_LOG_DIR", "~/.nadirclaw/logs")).expanduser()

    @property
    def LOG_MAX_SIZE_MB(self) -> int:
        """Max size of requests.jsonl before rotation (MB)."""
        return int(os.getenv("NADIRCLAW_LOG_MAX_SIZE_MB", "50"))

    @property
    def LOG_RETENTION_DAYS(self) -> int:
        """Days to keep old log archives and SQLite rows."""
        return int(os.getenv("NADIRCLAW_LOG_RETENTION_DAYS", "30"))

    @property
    def LOG_COMPRESS(self) -> bool:
        """Gzip rotated JSONL files."""
        val = os.getenv("NADIRCLAW_LOG_COMPRESS", "true").lower()
        return val in ("1", "true", "yes")

    @property
    def CREDENTIALS_FILE(self) -> Path:
        return Path.home() / ".nadirclaw" / "credentials.json"

    @property
    def REASONING_MODEL(self) -> str:
        """Model for reasoning tasks. Falls back to COMPLEX_MODEL."""
        return os.getenv("NADIRCLAW_REASONING_MODEL", "") or self.COMPLEX_MODEL

    @property
    def FREE_MODEL(self) -> str:
        """Free fallback model. Falls back to SIMPLE_MODEL."""
        return os.getenv("NADIRCLAW_FREE_MODEL", "") or self.SIMPLE_MODEL

    @property
    def COMPLEXITY_ANALYZER_TYPE(self) -> str:
        """Which classifier to use for smart routing.

          - "binary"     (default) — fast 2-class centroid classifier (~10ms, 22MB)
          - "distilbert"           — 3-class fine-tuned DistilBERT (~30ms, 256MB)
                                     produces simple/mid/complex tiers natively.
          - "morph"                — Morph hosted Model Router (remote). Requires
                                     MORPH_API_KEY. Fails closed to "binary" on any
                                     error/timeout/missing key.
          - "laya"                 - Laya typed-decisions model, local CPU (~1s,
                                     ~843MB weights). Requires `nadirclaw[laya]`.
                                     Fails closed to "binary".

        Set via NADIRCLAW_COMPLEXITY_ANALYZER. The DistilBERT artifact is not
        shipped in the package — install separately or train via
        `nadir.distilbert_classifier.DistilBertClassifier()`.
        """
        return os.getenv("NADIRCLAW_COMPLEXITY_ANALYZER", "binary").strip().lower()

    @property
    def LAYA_CUTOFF(self) -> float:
        """Risk cutoff for the Laya classifier (NADIRCLAW_LAYA_CUTOFF, default 0.40).

        Lower routes more prompts up a tier. Raises on a value outside (0, 1], so
        the classifier falls back to binary instead of routing on a typo.
        """
        raw = os.getenv("NADIRCLAW_LAYA_CUTOFF", "").strip()
        if not raw:
            return 0.40
        value = float(raw)
        if not 0.0 < value <= 1.0:
            raise ValueError(f"NADIRCLAW_LAYA_CUTOFF must be in (0, 1], got {raw!r}")
        return value

    @property
    def LAYA_PATH(self) -> str:
        """Local Laya snapshot directory (NADIRCLAW_LAYA_PATH). Empty = pinned HF revision."""
        return os.getenv("NADIRCLAW_LAYA_PATH", "").strip()

    @property
    def MORPH_API_KEY(self) -> str:
        """API key for the Morph router classifier (NADIRCLAW_COMPLEXITY_ANALYZER=morph).

        Read from MORPH_API_KEY. Empty means the morph classifier is unavailable
        and routing falls back to the local binary classifier.
        """
        return os.getenv("MORPH_API_KEY", "").strip()

    @property
    def MORPH_API_BASE(self) -> str:
        """Base URL for Morph's OpenAI-style router API (no trailing /router/...)."""
        return os.getenv("MORPH_API_BASE", "https://api.morphllm.com/v1").strip()

    @property
    def MORPH_TIMEOUT_MS(self) -> int:
        """Per-request timeout budget for the Morph router call (default 200ms).

        A CLI on residential internet sees tail latency well above Morph's ~50ms
        median; past this budget we fail closed to the local classifier rather
        than stall the request.
        """
        try:
            return max(1, int(os.getenv("MORPH_TIMEOUT_MS", "200")))
        except ValueError:
            return 200

    @property
    def PROVIDER_TIMEOUT(self) -> float:
        """Seconds a LiteLLM provider call may stall before it counts as failed.

        Streaming: the longest gap between chunks (a stream that keeps flowing
        is never cut). Non-streaming: the time until the full response arrives.
        On timeout the fallback chain takes over. LiteLLM's own default is
        600 s, plus SDK retries. 0 disables it (LiteLLM defaults apply).
        Default 120, matching the native Gemini path.
        """
        try:
            return max(0.0, float(os.getenv("NADIRCLAW_PROVIDER_TIMEOUT", "120")))
        except ValueError:
            return 120.0

    @property
    def FALLBACK_CHAIN(self) -> list[str]:
        """Ordered fallback chain. When a model fails, try the next one.

        Defaults to [COMPLEX_MODEL, SIMPLE_MODEL] (existing behavior).
        Set NADIRCLAW_FALLBACK_CHAIN to customize, e.g.:
          NADIRCLAW_FALLBACK_CHAIN=gpt-6-luna,claude-sonnet-5-5,gemini-2.5-flash
        """
        raw = os.getenv("NADIRCLAW_FALLBACK_CHAIN", "")
        if raw:
            return [m.strip() for m in raw.split(",") if m.strip()]
        # Default: deduplicated list of all configured tier models
        chain = []
        for m in [self.COMPLEX_MODEL, self.MID_MODEL, self.SIMPLE_MODEL, self.REASONING_MODEL, self.FREE_MODEL]:
            if m and m not in chain:
                chain.append(m)
        return chain

    def get_tier_fallback_chain(self, tier: str) -> list[str]:
        """Get the fallback chain for a specific tier.

        Per-tier chains are configured via env vars:
          NADIRCLAW_SIMPLE_FALLBACK=gemini-2.5-flash,gemini-3-flash-preview
          NADIRCLAW_MID_FALLBACK=gpt-6-luna,gemini-2.5-flash
          NADIRCLAW_COMPLEX_FALLBACK=claude-sonnet-5-5,gpt-6-luna

        When a per-tier chain is set, it is used instead of the global chain.
        If no per-tier chain is configured, falls back to the global FALLBACK_CHAIN.
        """
        env_key = f"NADIRCLAW_{tier.upper()}_FALLBACK"
        raw = os.getenv(env_key, "")
        if raw:
            return [m.strip() for m in raw.split(",") if m.strip()]
        return self.FALLBACK_CHAIN

    @property
    def MODEL_RATE_LIMITS(self) -> str:
        """Per-model rate limits. Format: model=rpm,model2=rpm2."""
        return os.getenv("NADIRCLAW_MODEL_RATE_LIMITS", "")

    @property
    def DEFAULT_MODEL_RPM(self) -> int:
        """Default max requests/minute per model. 0 = unlimited."""
        try:
            return max(0, int(os.getenv("NADIRCLAW_DEFAULT_MODEL_RPM", "0")))
        except ValueError:
            return 0

    @property
    def PROVIDER_HEALTH(self) -> bool:
        """Enable health-aware fallback routing."""
        return os.getenv("NADIRCLAW_PROVIDER_HEALTH", "").lower() in ("1", "true", "yes")

    @property
    def PROVIDER_HEALTH_COOLDOWN_SECONDS(self) -> int:
        """Seconds to skip unhealthy fallback candidates before re-admitting them."""
        try:
            return max(1, int(os.getenv("NADIRCLAW_PROVIDER_HEALTH_COOLDOWN_SECONDS", "60")))
        except ValueError:
            return 60

    @property
    def PROVIDER_HEALTH_FAILURE_THRESHOLD(self) -> int:
        """Consecutive health failures before a fallback candidate enters cooldown."""
        try:
            return max(1, int(os.getenv("NADIRCLAW_PROVIDER_HEALTH_FAILURE_THRESHOLD", "2")))
        except ValueError:
            return 2

    @property
    def OPTIMIZE(self) -> str:
        """Context optimization mode: off, safe, aggressive, progressive. Default: off.

        ``off`` disables compression entirely. ``safe``/``aggressive`` run the
        single-pass pipeline; ``progressive`` runs the staged ladder that
        escalates to Headroom only until the token budget is met.
        """
        val = os.getenv("NADIRCLAW_OPTIMIZE", "off").lower()
        if val not in ("off", "safe", "aggressive", "progressive"):
            _settings_logger.warning(
                "Invalid NADIRCLAW_OPTIMIZE=%r — expected off|safe|aggressive|progressive. "
                "Falling back to 'off'.",
                val,
            )
            return "off"
        return val

    @property
    def OPTIMIZE_MAX_TURNS(self) -> int:
        """Max conversation turns to keep when trimming. Default: 40."""
        try:
            return max(4, int(os.getenv("NADIRCLAW_OPTIMIZE_MAX_TURNS", "40")))
        except ValueError:
            return 40

    @property
    def OPTIMIZE_BACKEND(self) -> str:
        """Optimizer backend: native (default) or headroom (opt-in).

        ``native`` runs the built-in stdlib transform pipeline. ``headroom``
        delegates to the optional ``headroom-ai`` package and transparently
        falls back to native when it is not installed. Default: native.
        """
        val = os.getenv("NADIRCLAW_OPTIMIZE_BACKEND", "native").lower()
        if val not in ("native", "headroom"):
            _settings_logger.warning(
                "Invalid NADIRCLAW_OPTIMIZE_BACKEND=%r — expected native|headroom. "
                "Falling back to 'native'.",
                val,
            )
            return "native"
        return val

    @property
    def OPTIMIZE_PROGRESSIVE(self) -> bool:
        """Use progressive (staged) compression that escalates to Headroom only
        when a token budget is still unmet after native transforms. Default: off."""
        return os.getenv("NADIRCLAW_OPTIMIZE_PROGRESSIVE", "false").lower() in ("true", "1", "yes", "on")

    @property
    def OPTIMIZE_TARGET_TOKENS(self):
        """Token budget for progressive compression. When set, escalation stops
        as soon as the message set fits. Unset (default) → native stages only."""
        raw = os.getenv("NADIRCLAW_OPTIMIZE_TARGET_TOKENS", "").strip()
        if not raw:
            return None
        try:
            return max(1, int(raw))
        except ValueError:
            return None

    @property
    def OPTIMIZE_ALLOW_LOSSY(self) -> bool:
        """Allow the lossy ML prose stage (Headroom Kompress) in progressive
        compression. Default: off (escalation stops at lossless/structural)."""
        return os.getenv("NADIRCLAW_OPTIMIZE_ALLOW_LOSSY", "false").lower() in ("true", "1", "yes", "on")

    @property
    def OPTIMIZE_ALLOW_OFFLOAD(self) -> bool:
        """Allow the native CCR offload stage (move oversized content behind a
        ``nadir_retrieve`` handle) in progressive compression. Default: off.

        NOTE: offload is only safe when the caller injects the retrieve tool
        (``nadirclaw.ccr.retrieve_tool_def``) and serves the fetch-back loop
        (``nadirclaw.ccr.resolve_loop``). The built-in server does NOT yet run
        that loop, so this setting is currently consumed only by direct library
        callers of ``compress_progressive(allow_offload=True)`` — not by
        ``nadirclaw serve``. Enabling it without a retrieve path means the model
        sees a marker it cannot resolve."""
        return os.getenv("NADIRCLAW_OPTIMIZE_ALLOW_OFFLOAD", "false").lower() in ("true", "1", "yes", "on")

    @property
    def OPTIMIZE_MAX_STAGE(self) -> str:
        """Cap on the progressive escalation ladder. Default: headroom_structural."""
        val = os.getenv("NADIRCLAW_OPTIMIZE_MAX_STAGE", "headroom_structural").lower()
        allowed = ("native_safe", "native_aggressive", "headroom_structural", "headroom_ml", "offload")
        if val not in allowed:
            _settings_logger.warning(
                "Invalid NADIRCLAW_OPTIMIZE_MAX_STAGE=%r — expected one of %s. "
                "Falling back to 'headroom_structural'.",
                val, "|".join(allowed),
            )
            return "headroom_structural"
        return val

    @property
    def CORS_ORIGINS(self) -> list[str]:
        """Allowed CORS origins (comma-separated). Empty = local-only regex default."""
        raw = os.getenv("NADIRCLAW_CORS_ORIGINS", "")
        return [o.strip() for o in raw.split(",") if o.strip()] if raw else []

    @property
    def LOG_SYSTEM_PROMPTS(self) -> bool:
        """When True, log (redacted+truncated) system prompts to the request log."""
        return os.getenv("NADIRCLAW_LOG_SYSTEM_PROMPTS", "").lower() in ("1", "true", "yes")

    @property
    def CLAUDE_CODE_IDENTITY(self) -> bool:
        """When True, prepend the Claude Code identity system block to Anthropic
        OAuth (subscription / ``sk-ant-oat*``) requests.

        Anthropic gates premium models (Sonnet/Opus) behind subscription tokens
        unless the request's first system block is the official Claude Code
        identity string — the real client always sends it, raw API callers don't.
        Opt-in because it changes the system prompt seen by the model. No effect
        on API-key (``sk-ant-api*``) credentials. See issue #74.
        """
        return os.getenv("NADIRCLAW_CLAUDE_CODE_IDENTITY", "").lower() in ("1", "true", "yes", "on")

    @property
    def HSTS(self) -> bool:
        """When True, emit Strict-Transport-Security header. Opt-in for HTTPS deployments."""
        return os.getenv("NADIRCLAW_HSTS", "").lower() in ("1", "true", "yes")

    @property
    def LOG_PROMPT_TRUNCATE(self) -> int:
        """Max chars of `prompt` stored in the SQLite request log. Default: 500."""
        try:
            return max(0, int(os.getenv("NADIRCLAW_LOG_PROMPT_TRUNCATE", "500")))
        except ValueError:
            return 500

    @property
    def PROMPT_GUARD_ACTION(self) -> str:
        """Prompt injection guard action: log, warn, block. Default: log."""
        val = os.getenv("NADIRCLAW_PROMPT_GUARD", "log").lower()
        if val not in ("log", "warn", "block"):
            _settings_logger.warning(
                "Invalid NADIRCLAW_PROMPT_GUARD=%r — expected log|warn|block. "
                "Falling back to 'log'.",
                val,
            )
            return "log"
        return val

    @property
    def PII_REDACTION_MODE(self) -> str:
        """PII redaction mode: none, log_only, redact. Default: none."""
        val = os.getenv("NADIRCLAW_PII_REDACTION", "none").lower()
        if val not in ("none", "log_only", "redact"):
            _settings_logger.warning(
                "Invalid NADIRCLAW_PII_REDACTION=%r — expected none|log_only|redact. "
                "Falling back to 'none'.",
                val,
            )
            return "none"
        return val

    @property
    def has_explicit_tiers(self) -> bool:
        """True if SIMPLE_MODEL and COMPLEX_MODEL are explicitly set via env."""
        return bool(
            os.getenv("NADIRCLAW_SIMPLE_MODEL") and os.getenv("NADIRCLAW_COMPLEX_MODEL")
        )

    @property
    def tier_models(self) -> list[str]:
        """Deduplicated list of tier models: [COMPLEX, MID, SIMPLE]."""
        models = [self.COMPLEX_MODEL]
        if self.has_mid_tier and self.MID_MODEL not in models:
            models.append(self.MID_MODEL)
        if self.SIMPLE_MODEL not in models:
            models.append(self.SIMPLE_MODEL)
        return models

    @property
    def CONTEXT_COMPRESSION(self) -> bool:
        """Enable context compression for long conversations."""
        return os.getenv("NADIRCLAW_CONTEXT_COMPRESSION", "false").lower() in ("true", "1", "yes")

    @property
    def COMPRESS_MIN_MESSAGES(self) -> int:
        """Minimum message count before compression kicks in."""
        return int(os.getenv("NADIRCLAW_COMPRESS_MIN_MESSAGES", "30"))

    @property
    def COMPRESS_RECENT_WINDOW(self) -> int:
        """Number of recent messages to preserve intact."""
        return int(os.getenv("NADIRCLAW_COMPRESS_RECENT_WINDOW", "20"))

    @property
    def COMPRESS_TOOL_OUTPUT_MAX(self) -> int:
        """Max characters for truncated tool output."""
        return int(os.getenv("NADIRCLAW_COMPRESS_TOOL_MAX", "500"))

    @property
    def AGENT_ROLE_DETECTION(self) -> bool:
        """Enable agent role detection for coding agents (opt-in)."""
        return os.getenv("NADIRCLAW_AGENT_ROLE_DETECTION", "false").lower() in ("true", "1", "yes")

    # ------------------------------------------------------------------
    # Embedding backend configuration
    # ------------------------------------------------------------------

    @property
    def EMBEDDING_BACKEND(self) -> str:
        """Embedding backend for the complexity classifier.

        Supported values:
          sentence-transformers  — local model via sentence-transformers library (default)
          ollama                 — local Ollama server via /api/embed

        Set via NADIRCLAW_EMBEDDING_BACKEND.
        Default: sentence-transformers
        """
        return os.getenv("NADIRCLAW_EMBEDDING_BACKEND", "sentence-transformers")

    @property
    def EMBEDDING_MODEL(self) -> str:
        """Embedding model ID used by the classifier.

        For sentence-transformers: any HuggingFace model ID.
        For ollama: the model name to pass to /api/embed.

        Set via NADIRCLAW_EMBEDDING_MODEL.
        Default: all-MiniLM-L6-v2
        """
        return os.getenv("NADIRCLAW_EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    @property
    def EMBEDDING_API_BASE(self) -> str:
        """Base URL for the embedding API endpoint (used by the ollama backend).

        Set via NADIRCLAW_EMBEDDING_API_BASE.
        Default: same as OLLAMA_API_BASE (http://localhost:11434)
        """
        return os.getenv("NADIRCLAW_EMBEDDING_API_BASE", self.OLLAMA_API_BASE)

    # ------------------------------------------------------------------
    # N-tier configuration (see nadirclaw.tier_config)
    # ------------------------------------------------------------------

    @property
    def TIERS_PROFILE(self) -> str:
        """Name or absolute path of the active N-tier profile.

        - Unset (default) → bundled ``n2_default.yaml`` (cheap + strong).
        - Bare name (e.g. ``n3_legacy``) → bundled profile under
          ``nadirclaw/tier_config/profiles/<name>.yaml``.
        - Absolute path ending in ``.yaml``/``.yml`` → user profile.

        Existing 3-tier callers that rely on ``NADIRCLAW_SIMPLE_MODEL`` /
        ``NADIRCLAW_MID_MODEL`` / ``NADIRCLAW_COMPLEX_MODEL`` should set
        ``NADIRCLAW_TIERS_PROFILE=n3_legacy`` (or leave the env var unset
        and call the migration helper to write an auto-profile that
        embeds those env values).
        """
        return os.getenv("NADIRCLAW_TIERS_PROFILE", "").strip()

    @property
    def CENTROID_DIR(self) -> "Path | None":
        """Custom directory for centroid .npy and metadata files.

        When set, the classifier loads centroids from this directory and
        requires a centroid_metadata.json file for safety validation.
        When unset (default), the package directory is used and metadata
        is optional for backward compatibility.

        Set via NADIRCLAW_CENTROID_DIR.
        Default: None (use package directory)
        """
        val = os.getenv("NADIRCLAW_CENTROID_DIR", "")
        if val:
            return Path(val).expanduser()
        return None

    @property
    def CLASSIFIER_STRIP_PATTERNS(self) -> str:
        """Regex patterns to strip from user prompts *before* classification.

        Agent frameworks often wrap the human's actual prompt in a structured
        envelope (metadata, memory context, system notes, etc.) that does not
        reflect the complexity of the request.  Stripping these blocks lets
        the classifier see the user's actual intent.

        Set this to a regex using Python's ``re`` syntax; ``re.DOTALL`` is
        applied internally.  Example for typical envelope patterns::

            <envelope>.*?(?:</envelope>|\\Z)|\\[system note:.*?\\]

        Default: empty string = no stripping.
        """
        return os.getenv("NADIRCLAW_CLASSIFIER_STRIP_PATTERNS", "")




settings = Settings()
