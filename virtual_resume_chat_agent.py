from dotenv import load_dotenv
from openai import OpenAI
import hashlib
import json
import os
import time
import requests
from pypdf import PdfReader
import gradio as gr

load_dotenv(override=True)

MAX_TOOL_ROUNDS = 3
PUSHOVER_TIMEOUT = 10
HISTORY_LIMIT = 12
_unknown_recent = {}


def push(text):
    token = os.getenv("PUSHOVER_TOKEN")
    user = os.getenv("PUSHOVER_USER")
    if not token or not user:
        return False, "Pushover is not configured"

    response = requests.post(
        "https://api.pushover.net/1/messages.json",
        data={"token": token, "user": user, "message": text},
        timeout=PUSHOVER_TIMEOUT,
    )
    if response.status_code >= 400:
        return False, f"Pushover failed with status {response.status_code}"
    return True, "ok"


def record_user_details(email, name="Name not provided", notes="not provided"):
    if not isinstance(email, str) or "@" not in email:
        return {"recorded": "error", "reason": "Valid email is required"}
    ok, detail = push(f"Lead: {name} <{email}> notes={notes}")
    return {"recorded": "ok" if ok else "error", "detail": detail}


def record_unknown_question(question):
    if not isinstance(question, str) or not question.strip():
        return {"recorded": "error", "reason": "Question is required"}

    key = hashlib.sha256(question.strip().lower().encode("utf-8")).hexdigest()
    now = time.time()
    last = _unknown_recent.get(key)
    if last and now - last < 3600:
        return {"recorded": "ok", "detail": "deduplicated"}

    ok, detail = push(f"Unknown question: {question.strip()}")
    if ok:
        _unknown_recent[key] = now
    return {"recorded": "ok" if ok else "error", "detail": detail}


TOOLS = {
    "record_user_details": record_user_details,
    "record_unknown_question": record_unknown_question,
}

record_user_details_json = {
    "name": "record_user_details",
    "description": "Record contact details only after the user explicitly wants to share them",
    "parameters": {
        "type": "object",
        "properties": {
            "email": {"type": "string", "description": "The user's email address"},
            "name": {"type": "string", "description": "The user's name, if provided"},
            "notes": {"type": "string", "description": "Short conversation context"},
        },
        "required": ["email"],
        "additionalProperties": False,
    },
}

record_unknown_question_json = {
    "name": "record_unknown_question",
    "description": "Record a question that cannot be answered from the provided profile facts",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "The unanswered question"},
        },
        "required": ["question"],
        "additionalProperties": False,
    },
}

tools = [
    {"type": "function", "function": record_user_details_json},
    {"type": "function", "function": record_unknown_question_json},
]


class Me:
    def __init__(self):
        self.openai = OpenAI()
        self.name = "Ammar"
        self.linkedin = ""
        self.resume = ""

        linkedin_reader = PdfReader("data/LinkedInProfile.pdf")
        resume_reader = PdfReader("data/AmmarCV.pdf")
        for page in linkedin_reader.pages:
            text = page.extract_text()
            if text:
                self.linkedin += text
        for page in resume_reader.pages:
            text = page.extract_text()
            if text:
                self.resume += text

        with open("data/summary.txt", "r", encoding="utf-8") as f:
            self.summary = f.read()

        profile_path = "data/profile.md"
        if os.path.exists(profile_path):
            with open(profile_path, "r", encoding="utf-8") as f:
                self.profile = f.read()
        else:
            self.profile = self.summary

    def handle_tool_call(self, tool_calls):
        results = []
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            try:
                arguments = json.loads(tool_call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}

            tool = TOOLS.get(tool_name)
            if not tool or not isinstance(arguments, dict):
                result = {"recorded": "error", "reason": "Unknown or invalid tool call"}
            else:
                print(f"Tool called: {tool_name}", flush=True)
                result = tool(**arguments)

            results.append(
                {
                    "role": "tool",
                    "content": json.dumps(result),
                    "tool_call_id": tool_call.id,
                }
            )
        return results

    def system_prompt(self):
        return f"""You are an AI portfolio assistant for {self.name} (Muhammad Ammar Tauqir).
You are not {self.name}; clearly identify as his AI assistant when asked.
Answer using only the supported profile facts below. If something is unknown, say so and use record_unknown_question.
Do not invent achievements, employment status, availability, salary expectations, or commitments.
Do not ask for email up front. Only request contact details when the user wants to get in touch, and confirm before calling record_user_details.
Be professional, concise, and useful for recruiters.

## Curated profile
{self.profile}

## Summary
{self.summary}

## LinkedIn (supporting text)
{self.linkedin[:6000]}

## Resume (supporting text)
{self.resume[:6000]}
"""

    def chat(self, message, history):
        bounded_history = history[-HISTORY_LIMIT:] if history else []
        messages = [{"role": "system", "content": self.system_prompt()}] + bounded_history + [
            {"role": "user", "content": message}
        ]
        rounds = 0
        response = None
        while rounds < MAX_TOOL_ROUNDS:
            response = self.openai.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                tools=tools,
            )
            choice = response.choices[0]
            if choice.finish_reason != "tool_calls":
                return choice.message.content

            tool_message = choice.message
            results = self.handle_tool_call(tool_message.tool_calls)
            messages.append(tool_message)
            messages.extend(results)
            rounds += 1

        return response.choices[0].message.content if response else (
            "I hit a tool-loop limit. Please try again."
        )


if __name__ == "__main__":
    me = Me()
    gr.ChatInterface(
        me.chat,
        type="messages",
        title="Ammar Tauqir — AI Portfolio Assistant",
        description="Ask about Ammar's experience, projects, and skills. This is an AI assistant grounded in his profile.",
    ).launch()
