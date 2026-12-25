# SocratiQ AI gateway

The gateway is a Cloudflare Worker at `https://mlsysbook.ai/api/socratiq`. It
passes chat requests from the book to Groq, so the provider key never reaches a
browser. It keeps no accounts or study data and does not log what readers send.

| File | Purpose |
| --- | --- |
| `worker.mjs` | The gateway |
| `wrangler.toml` | Production configuration |
| `test/` | Unit tests, and a local integration test with a made-up provider |

The Worker is named `socratiq-api`, following the repository's
[naming conventions](../../docs/README.md#cloudflare-service-naming). The local
test uses `socratiq-api-local`. There is no staging Worker.

## Requests

| Route | Request | Response |
| --- | --- | --- |
| `POST /api/socratiq/ai?provider=groq` | Chat JSON without streaming | JSON |
| `POST /api/socratiq/ai/stream?provider=groq` | Chat JSON, streamed unless `stream` is `false` | Server-sent events ending in `[DONE]`, or JSON |
| `OPTIONS` on either route | Browser preflight | CORS headers |
| `GET` or `HEAD /api/socratiq/health` | None | `204`, no content |

Each route also works without the `/api/socratiq` prefix, when the Worker is
called directly. Paths must match exactly.

The health route shows only that the Worker is running. It answers `204` even if
chat is disabled or the provider key is missing.

The body is OpenAI-style chat JSON with ordered `system`, `user` and `assistant`
messages and a `model`. Optional fields are `stream`, `max_tokens`,
`temperature`, `top_p` and `reasoning_effort` (`low`, `medium` or `high`). The
gateway rejects:

- any other JSON field;
- any query parameter except `provider`, and `url` if it holds the fixed Groq
  address;
- tools, and any field meant for a key, such as `api_key`. It does not search the
  text of a message for keys;
- origins that are not in `ALLOWED_ORIGINS`.

Two models are allowed. The reader uses `openai/gpt-oss-120b`. Study tools use
`openai/gpt-oss-20b`, which is also the reader's fallback when the larger model
is busy. Other providers return `501` or `400`, and the gateway never replaces one
with Groq.

A fixed system message, `SCOPE_POLICY`, comes first and limits the service to
learning tasks about the books. A later message can contradict it, so it is not
access control. The rate limits and the on/off switch are.

## Limits

| Limit | Value |
| --- | ---: |
| Request size | 131,072 bytes |
| Messages | 24 |
| Characters in one message | 24,000 |
| Characters in all messages | 32,000 |
| Output tokens | 2,048 |
| Response size | 1,048,576 bytes |
| Time to read the request | 5 seconds |
| Time for the whole request | 40 seconds |

These are set in `LIMITS` in `worker.mjs`.

| Rate limit | Requests per minute | Counted for | Namespace | Response |
| --- | ---: | --- | --- | --- |
| `AI_RATE_LIMITER` | 10 | One reader address | `2001` | `429 rate_limit_exceeded` |
| `GLOBAL_RATE_LIMITER` | 120 | All readers together | `2002` | `429 service_busy` |

Cloudflare counts both at each of its locations separately and approximately. The
second limit is therefore not a worldwide cap, and neither is a spending limit.
Someone with many addresses can fill the shared limit and make other readers at
that location wait. IPv6 readers are counted by `/64` network, since one host
often controls that many addresses. Without `AI_RATE_LIMITER` the gateway refuses
to answer.

## Errors

Errors are JSON with a short code. The gateway removes the provider's own message
from an error response, but passes the contents of a stream on unchanged.

| Status | Meaning |
| --- | --- |
| `400`, `413`, `415` | Invalid or oversized request, not sent to the provider, unless the code is `upstream_rejected` |
| `403` | Origin missing or not allowed, or a browser preflight asked for a method or header the gateway does not accept |
| `404`, `405` | Unknown path, or the wrong method for it |
| `429` | One of the limits above, or `upstream_rate_limited` when Groq is busy |
| `499` | The reader closed the page or stopped the request |
| `501` | A provider the gateway does not support |
| `502` | Groq failed, sent something unreadable or rejected the gateway's key |
| `503` | Disabled (`gateway_disabled`) or not configured |
| `504` | Timed out |

Other client errors from Groq keep their status, with the code
`upstream_rejected`.

If a stream fails after it has started, the gateway sends a last
`data: {"error":{"code":"..."}}` line and closes without `[DONE]`. If Groq itself
ends a stream early, there is no error line either. An answer is complete only if
the stream held a `finish_reason` of `stop` or ended with `[DONE]`, and no error.

## Test

From the repository root, with Wrangler installed for the last test:

```sh
node --test socratiq/cloudflare/test/worker.test.mjs
node --test socratiq/cloudflare/test/production-origins.test.mjs
node --test socratiq/cloudflare/test/local-integration.test.mjs
```

In `socratiq/`, `npm run test:gateway` runs the first two. None of them contacts
an AI provider. `WORKER_TEST_PORT` changes the local port. The workflow uses
Wrangler `4.80.0`.

To try a live provider locally, put a key in an ignored `.dev.vars` file beside
`wrangler.toml` and run `wrangler dev --local --config
socratiq/cloudflare/wrangler.toml`. These requests count against that key's
quota.

## Configuration

`wrangler.toml` sets:

- `ENABLED`: `"true"` answers chat requests. Any other value turns chat off.
- `ALLOWED_ORIGINS`: `https://mlsysbook.ai` and `https://harvard-edge.github.io`.
  The second covers the preview site and every other page on that host.
- the route `mlsysbook.ai/api/socratiq/*`, with `workers.dev` and preview
  addresses off;
- the two rate limits and their namespaces;
- `[observability]`, which is off so that request content is never recorded. If
  you add logs, record only status and error codes.

The publish workflow refuses unknown settings and wrong values. For the namespaces
it checks that they are two different numbers without leading zeros, and not `1001`
or `1002` (reserved by StaffML, a sibling Cloudflare Worker in the parent repository). It cannot see what else the account uses, so check that yourself.

The provider key is a Cloudflare secret. Never put it in this repository, in
GitHub, in a book page or in a command argument. To set it, run this and paste the
key when asked:

```sh
wrangler secret put GROQ_API_KEY --config socratiq/cloudflare/wrangler.toml
```

Use a key made only for SocratiQ, from a Groq organization on the Free plan, and
keep the Worker on Cloudflare's Free plan. Code cannot check either plan.

## Deploy

1. Check in Cloudflare and Groq that both accounts are still on the Free plan and
   that no other Worker uses namespaces `2001` and `2002`.
2. Merge the reviewed change to `main`.
3. Run **💬 SocratiQ Gateway · 🚀 Publish (Live)** on `main` and enter `PUBLISH`.

The workflow tests the gateway, requires that the latest completed **💬
SocratiQ · ✅ Validate (Dev)** run on `dev` passed no more than about 24
hours ago (pull requests and forks do not count), deploys the selected commit and
checks the health
route. It uses the repository secrets `CLOUDFLARE_API_TOKEN` and
`CLOUDFLARE_ACCOUNT_ID`, shared with the repository's sibling StaffML Worker. The token needs permission to edit
Workers scripts on the account and Workers routes on this zone.

## Verify

A green run shows that the Worker is running, not that it can answer. Open a
chapter on the live site with no personal model connected. Ask for an explanation
and check that it has no note about the smaller backup model. Then ask a question
in Study tools. Together these test the key and both models.

## Turn off or roll back

- **Turn chat off:** set `ENABLED = "false"`, merge to `main` and deploy. The
  health route stays up, and the reader reports that the service is unavailable.
- **In an emergency:** remove the route or delete the `GROQ_API_KEY` secret in
  Cloudflare. This needs no deployment.
- **Roll back:** restore the last good version of this folder on `main` and deploy
  again.

## Privacy

The gateway passes on whatever the browser sends it: the selected passage with
nearby text, the conversation, the reader's preferences and the text that Study
tools work on. **Analyze my Progress** sends quiz results with answers and scores,
and the previous AI evaluation. The
[README](../README.md#5-data-privacy-backups-and-student-updates) has the full list. Groq's terms
decide how long it keeps them.

References:

- [Groq rate limits](https://console.groq.com/docs/rate-limits)
- [Groq billing](https://console.groq.com/docs/billing-faqs)
- [Workers pricing](https://developers.cloudflare.com/workers/platform/pricing/)
- [Workers rate limits](https://developers.cloudflare.com/workers/runtime-apis/bindings/rate-limit/)
- [Workers secrets](https://developers.cloudflare.com/workers/configuration/secrets/)
- [Wrangler configuration](https://developers.cloudflare.com/workers/wrangler/configuration/)
