---
title: Ammar Resume Assistant
sdk: docker
app_port: 7860
---

# Public resume assistant (Phase 6)

The existing Hugging Face Docker Space hosts the authenticated FastAPI
streaming service, using GPT-6 Luna (`gpt-6-luna`, server-only default) behind the website's Vercel proxy.
The standalone landing page links to ammarta.com. There is no unauthenticated
generation callback, PDF loading, notification/contact-collection tooling, or
application-side conversation persistence.

## Public knowledge and answer policy

The baseline `data/public_portfolio.json` is generated from the matching
owner-approved public website revision (see `portfolioCommit` and `version`).
Phase 6 aligns the professional timeline, education, technical tooling, research
and additional engineering projects with the approved CV inventory. It excludes
private CV files, private contact/referee data, confidential employer details,
unconfirmed dates, unsupported results and unverified status claims.

Bilingual retrieval selects up to nine public records for each question. For
short follow-ups it looks for the nearest useful visitor topic in up to three
prior AI exchanges. A public topic like robotics can recover project records
even if the next question is in German. An explicit new project takes priority.
Only the selected public records supply facts. Prior answers and job descriptions
cannot create facts. Explicit private-data and prompt/secret
disclosure requests receive a deterministic refusal without a provider call.
The model uses a strict JSON schema with a separate non-empty, allowlisted sources array. The server decodes the answer string incrementally, then validates the complete envelope before sending the source links. Missing, fabricated, malformed or unselected citations cannot complete an AI answer. A valid cited ID is not independent proof of factual entailment. The model may still make mistakes; retrieval and refusal rules are not
a comprehensive defense against prompt injection or hallucinations. Provider
processing/retention may apply despite requesting `store: false`.

## Manually approved CV updates (Phase 6.5)

The independent supplement in `data/cv_updates.json` starts empty. It contains
only public, owner-approved English or German wording about experience, projects,
education, skills and certificates. Up to four relevant entries share the
`cv-updates` source within the existing evidence budget. The assistant prioritizes
these entries if the older portfolio differs. The website can cite them directly
while the portfolio pages follow their own release schedule.

The owner reviews the exact wording privately before any public branch or PR
is created. This repository receives only the approved facts. It has no access to
private CV files. Pull requests run offline tests. Pushes and merges do not
deploy to the Space.

1. For initial setup, manually run **Sync public Space** on `master` with
   **full** and deploy the matching website chat integration once.
2. For a later facts-only update, edit `data/cv_updates.json` in a reviewed PR.
   Keep `schemaVersion` at 1. Put new entries first. Each entry has exactly
   `kind` (one of `experience`, `education`, `project`, `skill`, `certificate`),
   `en` and `de`. Use plain text of up to 400 characters per language and an
   empty string for a missing translation. At least one language is required.
   Check for duplicate or superseded entries and stay within 60 records.
3. After the approved merge, run **Sync public Space** manually on `master`
   with **updates-only**. This sends just the supplement using the existing
   `HF_TOKEN`. Reserve **full** for the reviewed runtime and portfolio snapshot.

The public GET route `/api/resume-chat/updates` serves the validated file
without generating answers. Deployment checks the bytes, version digest and
unauthenticated health response. If a release fails, check the installed version
and latest reviewed commit before retrying. To withdraw a fact, review its
removal, merge and manually release the corrected file. Check the baseline and
local guide too. Public Git history persists. Disabling AI alone leaves the
public feed available.

## Portfolio and runtime releases (owner approval required)

1. Review the matching website PR and public knowledge diff. Deploy the website
   first so new citation links resolve. The export script resides in the website
   repository at `frontend/scripts/export-resume-knowledge.mjs`; generate from
   a reviewed exact website revision, then review the resulting JSON.
2. Merge the reviewed bot PR to master. Manually run **Sync public Space** on master with **full**.
   The workflow runs offline tests, syncs only reviewed runtime files, and
   verifies that the **new** runtime and public knowledge versions answer unauthenticated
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
selection, privacy refusals, structured citation handling across arbitrary chunk boundaries, invalid-citation rejection, bounds, and mocked
provider streams; no paid requests are made. Actual model-answer quality and
HF runtime must still be verified through an owner-approved live release test.

For the bilingual regression check, ask “do you know robotics”, then “Which
projects?” and “Welche dieser Projekte waren akademisch, und welche Erfahrung
hat Ammar in der Industrie? Bitte nenne konkrete Beispiele und Quellen.”
Check that the German answer classifies the named examples using their actual
records, such as Visual SLAM at TU Dortmund and path planning for the bachelor's
thesis. Look for separate evidence of industry work and links to the relevant
project records and employment history. If mentioned, the Continental placement
combined an internship and a master's thesis.

## Model migration and optional benchmark (Phase 6 quality)

The owner selected GPT-6 Luna for the next deployment. In Chat Completions use
`reasoning_effort: none`, no custom temperature, and strict structured outputs.
`RESUME_MODEL` is an optional server-side override limited to Luna or GPT-4o-mini
(for temporary rollback only before the announced Jan 14, 2027 shutdown).
Terra is available **only** in the local benchmark, not public generation.
Invalid configuration fails closed. No client can select models or alter token limits.

Official sources checked 2026-12-23:
- https://developers.openai.com/api/docs/deprecations — GPT-4o-mini retirement and Luna replacement
- https://developers.openai.com/api/docs/models/gpt-6-luna — $0.10 input / $0.50 output per 1M tokens
- https://developers.openai.com/api/docs/models/gpt-4o-mini — $0.15 / $0.60
- https://developers.openai.com/api/docs/models/gpt-6.1-terra — $1.00 / $5.00
- https://developers.openai.com/api/docs/guides/structured-outputs — strict schema, property ordering, array bounds

The model comparison script is **not deployed** to the public Space. It sends six
fixed synthetic recruiter questions per model only with `--run` and a securely
preconfigured test environment key. Default invocation is a zero-call dry run.
No new key should be pasted in chat or committed. Use:

```sh
python scripts/compare_resume_models.py --include-terra
python scripts/compare_resume_models.py --run --include-terra  # maximum 18 calls
```

Compare source validity, factual fidelity, appropriate uncertainty, language,
role-fit relevance, brevity, first-text latency, total latency and usage estimates.
The script measures valid structured envelopes and expected-source overlap;
review the answers manually against the public records. A successful schema is
not a factual quality score. At 3,000 input + 450 output tokens per answer,
1,000 calls cost approximately $0.72 for 4o-mini, $0.53 for Luna and $5.25 for Terra
(uncached Standard, ignoring taxes); actual usage differs. The benchmark was prepared
and dry-run without a secure API key; no live comparative quality result yet.
