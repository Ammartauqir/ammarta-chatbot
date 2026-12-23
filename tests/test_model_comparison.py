"""Exercise the bounded benchmark with a fake provider (no paid calls)."""
import json
from pathlib import Path
import sys
import unittest
import httpx
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import compare_resume_models as bench


class BenchmarkTests(unittest.TestCase):
    def test_six_cases_and_three_models_use_public_bounded_structured_payloads(self):
        calls=[]
        def provider(req):
            body=json.loads(req.content)
            calls.append(body)
            enum=body["response_format"]["json_schema"]["schema"]["properties"]["sources"]["items"]["enum"]
            text=json.dumps({"answer":"Public evidence only.","sources":[enum[0]]})
            events=[{"choices":[{"delta":{"content":text[:10]},"finish_reason":None}]},
                    {"choices":[{"delta":{"content":text[10:]},"finish_reason":"stop"}]},
                    {"choices":[],"usage":{"prompt_tokens":3000,"completion_tokens":450}}]
            return httpx.Response(200,text="".join("data: "+json.dumps(e)+"\n\n" for e in events)+"data: [DONE]\n\n")
        with httpx.Client(transport=httpx.MockTransport(provider)) as client:
            for model in bench.MODELS:
                for case in bench.CASES:
                    result=bench.run_case(client,model,case)
                    self.assertEqual(result["answer"],"Public evidence only.")
                    self.assertIsNotNone(result["estimated_uncached_usd"])
        self.assertEqual(len(calls),18)
        self.assertTrue(all(not call["store"] and call["max_completion_tokens"]==450 and "tools" not in call for call in calls))
