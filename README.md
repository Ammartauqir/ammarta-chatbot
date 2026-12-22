---
title: Ammar Resume Assistant
sdk: docker
app_port: 7860
---

# Public resume assistant (Phase 5)

The original Hugging Face Space and GPT-4o-mini model remain the host and model.
Docker runs a single FastAPI server on port 7860; the native Gradio SDK reserved
the same port during startup, so a custom Docker runtime avoids the conflict.
The new FastAPI endpoint streams real OpenAI responses to the portfolio's Vercel
proxy. The standalone landing page links to the website: no unauthenticated
generation callback. No Pushover, lead collection, PDF loading, external tools or
application-side conversation persistence.

Only `data/public_portfolio.json` is loaded. It is a reviewed snapshot of the
published portfolio; update it whenever published professional facts change.
Prior AI turns are untrusted context, not sources. The model may still make
mistakes; verify claims against the source pages. Provider processing/retention
may apply despite requesting `store: false`.

## Release (owner approval required)

1. Review the public snapshot and both Phase 5 PRs. Merge this PR to master.
2. In HF Space Settings, retain the existing `OPENAI_API_KEY` secret and add
   `RESUME_PROXY_TOKEN` (a randomly generated secret of at least 32 characters).
   Leave `RESUME_AI_ENABLED` unset initially. Remove obsolete Pushover secrets.
3. Create a fine-grained HF write token scoped to this Space, add it as GitHub
   Actions secret `HF_TOKEN`, then run **Sync public Space** from master. The first owner-approved merge
   also triggers the one-time release automatically after tests; later syncs are manual.
   Alternatively upload the files in the workflow allowlist manually and remove
   obsolete PDF/profile/summary files from the active Space tree. Old Git history
   is not rewritten; review historical data exposure separately.
4. Confirm the new Space builds and its root links to the website. Authenticated
   GET /api/resume-chat/health verifies configuration without generating text.
5. Review the OpenAI project spending controls and use a dedicated key before
   enabling. Set HF `RESUME_AI_ENABLED=true` and configure the same
   `RESUME_PROXY_TOKEN` and `RESUME_AI_ENABLED=true` in Vercel (server only).
   Deploy the matching website PR. Test English/German, unknown/private questions,
   follow-ups, cancellation, fallback, and source links with a bounded live budget.
6. Disable either enable flag and redeploy/restart to roll back to the local guide.
   Never send the shared token to a browser or paste secrets in chat.

The endpoint enforces 600-character questions, at most three previous AI turns,
450 completion tokens, five requests/client/minute, two concurrent requests,
and 25 generation attempts per rolling 24h **per running process**. Restarts,
replicas or sleep reset/partition in-memory limits; these are not a hard spend cap.
HF cold starts may exceed the frontend deadline. User IP is not sent to HF;
the proxy forwards only a keyed pseudonymous identifier for the short-lived quota.

## Offline verification

`python -m unittest discover -s tests -v` uses mocked provider streams; no paid
requests are made. HF runtime/build and live-provider responses require a separate
release smoke test.
