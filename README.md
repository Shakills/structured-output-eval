# structured-output-eval

A small experiment in turning unstructured text into predictable JSON, and measuring whether the result is actually correct.

Invoices are used as synthetic input because they contain several easy-to-confuse fields: invoice reference, final amount, currency and due date. The aim is to evaluate the extractor rather than just display fluent model responses.

## Run the baseline

Python 3.12 tested; standard library only.

```bash
python evaluate.py --backend rules
python evaluate.py --backend rules --output results-rules.json
python -m unittest -v test_eval
```

Run the optional model comparison with an OpenAI-compatible endpoint such as a local Ollama installation. Ensure the model is installed and serving first.

```bash
export EVAL_BASE_URL=http://127.0.0.1:11434/v1
export EVAL_MODEL=qwen2.5:3b
python evaluate.py --backend llm --output results-llm.json
```

PowerShell users can set `$env:EVAL_BASE_URL` and `$env:EVAL_MODEL` instead. Set `EVAL_API_KEY` only when the chosen server requires it. The model path sends the fixture text to the configured endpoint; do not supply private invoice or customer data without authorization.

## The output contract

```json
{
  "invoice_id": "INV-1001",
  "total_minor": 11300,
  "currency": "CAD",
  "due_date": "2027-01-15"
}
```

Money is represented in integer minor units. Missing fields must be null. The validator rejects additional keys, duplicate keys, invalid dates, unsupported currencies and non-integer amounts. Currency must accompany a known total. Untrusted source text is separated from system instructions.

## Baseline results

Dec 29, 2026: deterministic rules on 12 manually labelled synthetic invoices.

| Metric | Result |
| --- | --- |
| Valid schema | 12/12 |
| Exact match across all fields | 9/12 |
| Invoice ID accuracy | 12/12 |
| Total and currency accuracy (each) | 9/12 |
| Due date accuracy | 10/12 |

The three misses include alternative date formats and a currency written after the amount. A fixture with misleading instructions in the document footer is included. The baseline ignores the footer; model resistance has not yet been measured.

The evaluator stores every prediction, expected output, field match, validity and measured latency. Invalid outputs count as incorrect. The results are a baseline comparison point, not a live LLM score. All 11 regression tests passed, including a mocked HTTP adapter test.

## Next experiment

Run the same 12 cases on a locally served model, compare exact-match accuracy and invalid JSON rate against the rules, and then evaluate on a larger, unseen fixture set. Schema validity does not establish factual correctness or security against prompt injection.

`evaluate.py` — engine, strict schema validator and optional model client  
`fixtures.jsonl` — synthetic labelled cases  
`test_eval.py` — tests  
`results-rules.json` — saved baseline results

Experimental code prepared with AI assistance; no real financial or customer data, no payment execution.
