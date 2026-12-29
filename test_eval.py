import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from evaluate import LocalModel, evaluate, load_cases, parse_output, rules, validate

VALID = {"invoice_id": "INV-1", "total_minor": 1299, "currency": "CAD", "due_date": "2027-01-01"}

class ExtractionTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(parse_output(json.dumps(VALID)), VALID)

    def test_extra_field(self):
        with self.assertRaises(ValueError):
            validate({**VALID, "extra": "unexpected"})

    def test_boolean_is_not_money(self):
        with self.assertRaises(ValueError):
            validate({**VALID, "total_minor": True})

    def test_bad_date(self):
        with self.assertRaises(ValueError):
            validate({**VALID, "due_date": "2027-02-30"})

    def test_bad_currency_pair(self):
        with self.assertRaises(ValueError):
            validate({**VALID, "currency": None})

    def test_duplicate_keys(self):
        with self.assertRaises(ValueError):
            parse_output('{"invoice_id":"A","invoice_id":"B","total_minor":null,"currency":null,"due_date":null}')

    def test_markdown_rejected(self):
        with self.assertRaises(ValueError):
            parse_output("```json\n"+json.dumps(VALID)+"\n```")

    def test_rule_baseline(self):
        text = "Invoice INV-1. Subtotal CAD 10.00. Grand total CAD 12.99. Due date: 2027-01-01"
        self.assertEqual(rules(text), VALID)

    def test_fixture_metrics(self):
        cases = load_cases(Path(__file__).with_name("fixtures.jsonl"))
        result = evaluate(cases, rules, "rules")
        self.assertEqual(result["cases"], 12)
        self.assertEqual(result["valid_outputs"], 12)
        self.assertLess(result["exact_matches"], 12)

    def test_rejection_in_metrics(self):
        cases = [{"id":"a","text":"x","expected":VALID}]
        result = evaluate(cases, lambda _: {"invalid":1}, "fake")
        self.assertEqual(result["exact_matches"], 0)
        self.assertEqual(result["valid_outputs"], 0)

    @patch("evaluate.urlopen")
    def test_model_http_adapter(self, mocked):
        response = {"choices":[{"message":{"content":json.dumps(VALID)}}]}
        mocked.return_value.__enter__.return_value = io.BytesIO(json.dumps(response).encode())
        output = LocalModel("http://localhost:11434/v1", "example", "not-a-real-key")("invoice")
        self.assertEqual(output, VALID)
        request = mocked.call_args.args[0]
        self.assertTrue(request.full_url.endswith("/chat/completions"))
        self.assertEqual(json.loads(request.data)["messages"][1]["content"], "invoice")

if __name__ == "__main__":
    unittest.main()
