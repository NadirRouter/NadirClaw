# Routing NadirClaw tiers through AI API (a gateway key with a monthly limit)

This page is a worked example of pointing every NadirClaw tier at a single
independent OpenAI-compatible gateway, using
[AI API (aiapi.network)](https://aiapi.network) as the concrete case. It is
**not an endorsement**. AI API is operated independently from the model labs it
serves. The general recipe is the same as in the
[Starveri example](starveri.md) and the [MartLLM example](uberllm.md); what
this page adds is how to handle a gateway whose model IDs have no vendor
segment, and what NadirClaw does when the gateway key reaches its monthly
limit.

No NadirClaw code change is needed for this. Everything below is configuration
you already control.

## Transport: environment variables

```bash
OPENAI_API_KEY=<your AI API key> \
NADIRCLAW_API_BASE=https://api.aiapi.network/v1 \
NADIRCLAW_SIMPLE_MODEL=openai/deepseek-v4.1-flash \
NADIRCLAW_MID_MODEL=openai/deepseek-v4.1-flash \
NADIRCLAW_COMPLEX_MODEL=openai/gpt-6.1-terra \
nadirclaw serve --verbose
```

Keys are created at <https://aiapi.network/keys>. The key goes in
`OPENAI_API_KEY` (or `nadirclaw auth add --provider openai`) because these are
`openai/` models.

AI API model IDs are bare names (`deepseek-v4.1-flash`, `gpt-6.1-terra`). Keep
NadirClaw's `openai/` prefix in front of every one of them: LiteLLM strips it
and sends the bare name to the gateway. Without the prefix the name alone
decides which provider and which credential are used.

The model list is at `GET https://api.aiapi.network/v1/models` and needs the
key (`Authorization: Bearer <your AI API key>`). Swap any tier for another text
model from it, for example `openai/glm-5.3-flash`.

## Pricing & capabilities: `models.local.json`

So the cost tracker and savings report use the gateway's prices, add the tier
models to `~/.nadirclaw/models.local.json`. The numbers below are the USD per
1M token prices that <https://aiapi.network/pricing.md> published on
2026-12-31. **`GET /v1/models` (authenticated) is the source of truth.** Its
`price_usd.input_per_1m` and `price_usd.output_per_1m` fields are
`cost_per_m_input` and `cost_per_m_output`.

```json
{
  "models": {
    "openai/deepseek-v4.1-flash": {
      "cost_per_m_input": 0.0648,
      "cost_per_m_output": 0.2304,
      "has_vision": true
    },
    "openai/gpt-6.1-terra": {
      "cost_per_m_input": 0.69,
      "cost_per_m_output": 3.45,
      "has_vision": true
    }
  }
}
```

## Verifying the setup

1. **`nadirclaw test` per tier.** With the `NADIRCLAW_API_BASE` set above, the
   probe goes to the gateway, the same as `nadirclaw serve`. (NadirClaw 0.25.3
   and earlier ignored it in `nadirclaw test`; on those versions also
   `export OPENAI_API_BASE=https://api.aiapi.network/v1` for the run.)

   ```bash
   nadirclaw test    # simple + complex tiers; mid uses the simple model here
   ```

   `deepseek-v4.1-flash` is a reasoning model, so it can use up the 10-token
   probe before it replies. `nadirclaw test` then reports `OK` with an empty
   reply and a note that says so.
2. **One routed request with a non-zero cost.** Start `nadirclaw serve` with
   the env vars above and the `models.local.json` snippet in place, send one
   request with `"model": "auto"`, then run `nadirclaw savings --since 24h`.
   The routed model should show a cost from the prices above. The report rounds
   to four decimals, so one short answer on the simple tier can still show
   `$0.0000`; use a complex prompt or a longer answer for this check.

## Caveats

- **Independent gateway.** AI API is not DeepSeek or OpenAI; the IDs are the
  gateway's labels for the models it serves.
- **A reached key limit is not a rate limit.** An AI API key can have a monthly
  limit. When a request could cost more than what is left, the gateway answers
  402 `key_limit_reached`, not 429. The following was seen on 2026-12-31 with
  NadirClaw 0.26.3 and `nadirclaw serve --verbose` against a local server that
  returns the gateway's documented refusal, not with a real key at its limit:
  - NadirClaw treats it as an ordinary failure and tries the fallback chain.
    Every tier here uses the same key, so each call is refused, and the log ends
    with `All models in fallback chain exhausted` (`All streaming models
    exhausted` for a stream).
  - Without streaming, the client gets a 500 with `An internal error occurred`
    and a request ID. The gateway's message, which names the limit, is only in
    the log.
  - With streaming, the client gets a 200 with the text "All configured models
    are currently unavailable. Please try again shortly." and
    `finish_reason: stop`. This is easy to misread: trying again does not help,
    and these log lines do not name the limit.

  When its probe is refused, `nadirclaw test` shows the gateway's message. The
  fix is on the key, not in the fallback chain: raise its limit, or wait for the
  reset at 00:00 UTC on the 1st.
- **Send `max_tokens`.** The gateway sets aside the most a request could cost
  before it starts, so a large `max_tokens` is refused earlier. Without
  `max_tokens`, an answer can be cut to what is left on the key
  (`finish_reason: length`), and it is refused when that covers fewer than 4,000
  tokens.
- **Keep every tier on gateway models.** From the release after 0.26.3,
  Anthropic models (`claude-*`, `anthropic/`) keep Anthropic's endpoint, like
  Ollama and Gemini, so a Claude tier next to these gateway tiers uses your
  Anthropic key only with Anthropic. On 0.26.3 and earlier,
  `NADIRCLAW_API_BASE` applies to all non-Ollama, non-Gemini LiteLLM calls, and
  a tier set to `claude-sonnet-5-5` would also go to this address, with your
  Anthropic key. Other providers' models still go to this address.
- **Prices drift; `/v1/models` is the source of truth.** Re-pull it and update
  `models.local.json` from time to time.
- **Cached-input fees are not modeled.** The gateway also has cached-input
  prices; NadirClaw's metadata schema only has `cost_per_m_input` and
  `cost_per_m_output`, so treat the savings figure as a close estimate, not an
  invoice.
- **Prepaid.** Usage is billed from prepaid credit.

## See also

- [Usage with Custom OpenAI-Compatible Endpoints](../../README.md#usage-with-custom-openai-compatible-endpoints):
  the general recipe this page specializes.
- [Starveri example](starveri.md), [MartLLM example](uberllm.md) and
  [Hopscotch example](hopscotch.md): the same recipe with other gateways.
- [Multi-provider routing](../multi-provider-routing.md): routing across more
  than one vendor and the failure modes that introduces.
- AI API docs: <https://docs.aiapi.network>.
