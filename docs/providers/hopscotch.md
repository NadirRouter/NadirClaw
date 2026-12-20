# Routing NadirClaw tiers through Hopscotch (provider-pinned model IDs)

This page is a worked example of pointing every NadirClaw tier at a single
independent OpenAI-compatible gateway, using [Hopscotch](https://hopscotchlabs.ai)
as the concrete case. It is **not an endorsement**. Hopscotch is operated
independently from the model labs it serves. The general recipe is the same as
in the [Starveri example](starveri.md) and the
[MartLLM example](uberllm.md); what this page adds is how to handle a gateway
whose model IDs must name the serving provider, whose model list needs a key,
and which has no embeddings endpoint.

No NadirClaw code change is needed for this. Everything below is configuration
you already control.

## Transport: environment variables

```bash
OPENAI_API_KEY=<your Hopscotch key> \
NADIRCLAW_API_BASE=https://api.hopscotchlabs.ai/v1 \
NADIRCLAW_SIMPLE_MODEL=openai/z-ai/glm-5.3 \
NADIRCLAW_MID_MODEL=openai/z-ai/glm-5.3 \
NADIRCLAW_COMPLEX_MODEL=openai/anthropic/claude-sonnet-5-5 \
nadirclaw serve --verbose
```

Keys are created at <https://platform.hopscotchlabs.ai/keys>. The key goes in
`OPENAI_API_KEY` (or `nadirclaw auth add --provider openai`) because these are
`openai/` models.

Hopscotch model IDs are provider-pinned: the part before the first slash names
the provider that serves the model (`z-ai/glm-5.3`,
`anthropic/claude-sonnet-5-5`). Keep NadirClaw's `openai/` prefix in front of
it: LiteLLM strips the first `openai/` and sends `z-ai/glm-5.3` to the gateway.
A bare ID such as `openai/glm-5.3` reaches the gateway as `glm-5.3` and is
refused with HTTP 400 `model_id_not_pinned`.

The model list is at `GET https://api.hopscotchlabs.ai/v1/models`. Unlike the
Starveri and MartLLM lists it needs the key
(`Authorization: Bearer <your Hopscotch key>`). Swap any tier for another ID
from it.

## Pricing & capabilities: `models.local.json`

So the cost tracker and savings report use the gateway's prices, add the tier
models to `~/.nadirclaw/models.local.json`. The numbers below are the USD per
1M token prices that `GET /v1/models` returned on 2026-12-20.
**`GET /v1/models` (authenticated) is the source of truth.** Its
`uniblock.input_rate_thousandths` and `uniblock.output_rate_thousandths` fields
are thousandths of a US dollar per 1M tokens, so divide by 1000 to get
`cost_per_m_input` and `cost_per_m_output` (`1400` is `1.40`).

```json
{
  "models": {
    "openai/z-ai/glm-5.3": {
      "cost_per_m_input": 1.40,
      "cost_per_m_output": 4.40,
      "has_vision": false
    },
    "openai/anthropic/claude-sonnet-5-5": {
      "cost_per_m_input": 2.00,
      "cost_per_m_output": 10.00,
      "has_vision": true
    }
  }
}
```

## Verifying the setup

1. **`nadirclaw test` per tier.** With the `NADIRCLAW_API_BASE` set above, the
   probe goes to the gateway, the same as `nadirclaw serve`. (NadirClaw 0.25.3
   and earlier ignored it in `nadirclaw test`; on those versions also
   `export OPENAI_API_BASE=https://api.hopscotchlabs.ai/v1` for the run.)

   ```bash
   nadirclaw test                       # simple + complex tiers
   nadirclaw test --simple-model openai/z-ai/glm-5.3 \
                  --complex-model openai/z-ai/glm-5.3   # mid tier
   ```

   On 2026-12-20 with NadirClaw 0.26.3 both tiers answered `ok` (the mid tier
   uses the simple tier's model in this split, so the second command repeats
   the simple probe).
2. **One routed request with a non-zero cost.** Start `nadirclaw serve` with
   the env vars above and the `models.local.json` snippet in place, send one
   request with `"model": "auto"`, then run `nadirclaw savings --since 24h`.
   Each routed model should show a cost from the prices above, not a fallback
   of $0. In a test run a short prompt routed to `openai/z-ai/glm-5.3` and a
   design prompt routed to `openai/anthropic/claude-sonnet-5-5`, and the report
   listed each model with its own cost.

## Caveats

- **Independent gateway.** Hopscotch is not Z.ai or Anthropic; the IDs are the
  gateway's labels for the models it serves.
- **Provider-pinned IDs.** Always keep the provider segment after `openai/`.
  A bare model name returns 400 `model_id_not_pinned`.
- **Some models require `max_tokens`.** A few models on the gateway (Kimi
  models, for example) fail when the request has no `max_tokens`. The example
  tiers use models that work without it, so requests from clients that leave
  it out still go through. If you swap a tier for one of those models, make
  sure your client sends `max_tokens`.
- **Hidden reasoning tokens.** Both example models can spend completion tokens
  on reasoning that is not in the reply. In a test run "What is 2+2?" on the
  simple tier used 214 reasoning tokens out of 222 completion tokens, and a
  complex-tier request with `max_tokens: 300` came back with an empty reply.
  Leave enough `max_tokens` headroom.
- **No embeddings endpoint.** Hopscotch serves chat, not embeddings. Routing
  is unaffected because NadirClaw's classifier runs locally
  (sentence-transformers by default). If you set `NADIRCLAW_EMBEDDING_BACKEND`
  to a remote backend, point it at another provider.
- **Prices drift; `/v1/models` is the source of truth.** Re-pull it and update
  `models.local.json` from time to time.
- **Cached-input fees are not modeled.** Some models also have cached-input
  prices; NadirClaw's metadata schema only has `cost_per_m_input` and
  `cost_per_m_output`, so treat the savings figure as a close estimate, not an
  invoice.

## See also

- [Usage with Custom OpenAI-Compatible Endpoints](../../README.md#usage-with-custom-openai-compatible-endpoints):
  the general recipe this page specializes.
- [Starveri example](starveri.md) and [MartLLM example](uberllm.md): the same
  recipe with other gateways.
- [Multi-provider routing](../multi-provider-routing.md): routing across more
  than one vendor and the failure modes that introduces.
- Hopscotch integration docs: <https://docs.hopscotchlabs.ai/integrations/overview>.
