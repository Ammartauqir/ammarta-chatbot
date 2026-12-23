---
title: Ammar Resume Assistant
sdk: docker
app_port: 7860
---

# Public resume assistant (Phase 6)

The existing Hugging Face Docker Space hosts the authenticated FastAPI
streaming service, using GPT-4o-mini behind the website's Vercel proxy.
The standalone landing page links to ammarta.com. There is no unauthenticated
generation callback, PDF loading, notification/contact-collection tooling, or
application-side conversation persistence.

## Public knowledge and answer policy

Only `data/public_portfolio.json` is loaded. It is generated from the matching
owner-approved public website revision (see `portfolioCommit` and `version`).
Phase 6 aligns the professional timeline, education, technical tooling, research
and additional engineering projects with the approved CV inventory. It excludes
private CV files, private contact/referee data, confidential employer details,
unconfirmed dates, unsupported results and unverified status claims.

Bilingual lexical retrieval supplies bounded relevant records to the existing
model. Current questions outrank previous-user-question hints. Prior turns and
job descriptions cannot create facts. Explicit private-data and prompt/secret
disclosure requests receive a deterministic refusal without a provider call.
Only selected known source IDs become clickable source links; raw record markers
are removed from visible streamed prose. Uncited answers are flagged by the
website. The model may still make mistakes; retrieval and refusal rules are not
a comprehensive defense against prompt injection or hallucinations. Provider
processing/retention may apply despite requesting `store: false`.

## Release (owner approval required)

1. Review the matching website PR and public knowledge diff. Deploy the website
   first so new citation links resolve. The export script resides in the website
   repository at `frontend/scripts/export-resume-knowledge.mjs`; generate from
   a reviewed exact website revision, then review the resulting JSON.
2. Merge the reviewed bot PR to master. The single approved Phase 6 merge also
   starts **Sync public Space**; subsequent releases use manual workflow dispatch.
   The workflow runs offline tests, syncs only reviewed runtime files, and
   verifies that the **new** public knowledge version answers unauthenticated
   health requests with 401. It does not change application enable flags.
3. Retain the already-configured scoped `HF_TOKEN` GitHub secret, HF
   `OPENAI_API_KEY` and shared server-only `RESUME_PROXY_TOKEN`. Do not paste
   secrets into code, logs, or chat. Remove obsolete notification secrets manually
   after review; historical Git data is not rewritten.
4. Review provider spending controls before authorizing a bounded production
   smoke test. Verify English/German, recruiter fit, unknown/private questions,
   follow-up, source links, and fallback. To roll back, disable either
   `RESUME_AI_ENABLED` flag and redeploy/restart; the local guide still works.

The endpoint enforces 600-character questions, at most three previous AI turns,
450 completion tokens, five requests/client/minute, two concurrent requests,
and 25 accepted requests per rolling 24h **per running process**. Explicit
refusals consume a request slot but make no provider call. Restarts, replicas
and sleeping reset/partition in-memory limits; these are not a hard spend cap.
HF cold starts may exceed the frontend deadline. Raw IP is not sent to HF;
the proxy forwards only a keyed pseudonymous identifier for the short-lived quota.

## Offline verification

`python -m unittest discover -s tests -v` checks retrieval coverage, source
selection, privacy refusals, chunked citation handling, bounds, and mocked
provider streams; no paid requests are made. Actual model-answer quality and
HF runtime must still be verified through an owner-approved live release test.
