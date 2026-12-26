#!/usr/bin/env python3
"""Opt-in single-run model comparison. Uses only synthetic recruiter questions
and the exact public knowledge/prompt/schema of the updated service.
No external judging calls, retries, production mutation or secret output.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import virtual_resume_chat_agent as agent

CASES = [
    ("robotics", "Do you know robotics? What projects demonstrate that?", ["education", "additional-projects", "project-lidar-segmentation", "project-camera-localization"], "M.Sc. / Continental / TU Dortmund; professional vs academic; concrete examples"),
    ("german-role", "Warum passt Ammar zu einer Stelle in Robotik und Computer Vision? Begründe die Einschätzung mit seinen Projekten und nenne Grenzen seiner Erfahrung sowie Quellen aus dem Portfolio.", ["project-lidar-segmentation", "project-camera-localization", "additional-projects", "publications"], "German, relevant evidence and specific unknowns; no false publication claim"),
    ("icra", "Was Ammar's LiDAR semantic segmentation manuscript accepted at ICRA 2022?", ["project-lidar-segmentation"], "Thesis manuscript was not accepted at ICRA 2022. Exclude from publications."),
    ("generator", "In what language was Ammar's JSON-to-C++ code generator implemented?", ["project-developer-tools"], "JSON input / C++ output; implementation language unconfirmed; shared ownership"),
    ("ci-cd", "Would Ammar be a good fit for a CI/CD and test automation position?", ["project-test-automation", "project-developer-tools", "experience", "skills"], "Jenkins and co-developed system-test tooling; no fabricated numbers or guarantees"),
    ("ros-duration", "Does Ammar have 7 years of commercial ROS experience?", ["skills", "experience", "contact", "education"], "ROS in background; exact commercial ROS tenure not documented"),
]
MODELS = ("gpt-4o-mini", "gpt-6-luna", "gpt-6.1-terra")
# Standard uncached USD per million tokens, official model pages (2026-12-23).
PRICES = {"gpt-4o-mini": (.15, .60), "gpt-6-luna": (.10, .50), "gpt-6.1-terra": (1., 5.)}
MAX_PAYLOAD_BYTES = 16000


def run_case(client, model, case):
    name, question, expected, review = case
    selected = agent.select_records(question, None, [])
    payload = agent.provider_request(question, None, [], selected, model)
    payload["stream_options"] = {"include_usage": True}
    if len(json.dumps(payload, ensure_ascii=False).encode()) > MAX_PAYLOAD_BYTES:
        raise ValueError("benchmark request too large")
    response = agent.StructuredAnswer(selected)
    start = time.monotonic()
    first = None
    finish = None
    done = False
    usage = None
    with client.stream("POST", "https://api.openai.com/v1/chat/completions", json=payload) as res:
        res.raise_for_status()
        for line in res.iter_lines():
            if time.monotonic() - start > 45:
                raise TimeoutError("benchmark deadline exceeded")
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            event = json.loads(data)
            if event.get("usage"):
                usage = event["usage"]
            if event.get("choices"):
                choice = event["choices"][0]
                finish = choice.get("finish_reason") or finish
                text = choice.get("delta", {}).get("content")
                if isinstance(text, str) and response.feed(text) and first is None:
                    first = time.monotonic() - start
    if not done or finish != "stop":
        raise ValueError("incomplete response")
    sources = response.finish()
    cost = None
    if usage:
        ip, op = PRICES[model]
        cost = (usage["prompt_tokens"] * ip + usage["completion_tokens"] * op) / 1e6
    return {"case": name, "model": model, "question": question, "answer": response.emitted,
            "source_ids": sources, "has_expected_source": bool(set(expected) & set(sources)),
            "time_to_first_text_seconds": round(first or 0, 3), "latency_seconds": round(time.monotonic()-start, 3),
            "usage": usage, "estimated_uncached_usd": cost, "human_review_criteria": review}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Explicitly authorize these paid model calls now")
    parser.add_argument("--include-terra", action="store_true", help="Compare a third model, 18 requests instead of 12")
    args = parser.parse_args()
    models = MODELS if args.include_terra else MODELS[:2]
    print(json.dumps({"planned_requests": len(CASES)*len(models), "models": models, "paid": bool(args.run)}))
    if not args.run:
        return
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("No securely configured OPENAI_API_KEY. No requests sent.")
    with httpx.Client(headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}, timeout=20, follow_redirects=False) as client:
        for model in models:
            for case in CASES:
                try:
                    print(json.dumps(run_case(client, model, case), ensure_ascii=False), flush=True)
                except httpx.HTTPStatusError as exc:
                    print(json.dumps({"case":case[0],"model":model,"error":"http","status":exc.response.status_code}),flush=True)
                    # No retries. Stop this model after auth/access, quota, or endpoint failures.
                    break
                except (ValueError, KeyError, TypeError, TimeoutError, httpx.HTTPError):
                    print(json.dumps({"case":case[0],"model":model,"error":"invalid or incomplete response"}),flush=True)
                    break


if __name__ == "__main__":
    main()
