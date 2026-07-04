# llm-eval-lite

**Lite LLM prompt evaluation using single YAML file.**

Supports [Ollama](https://ollama.com) and OpenAI-compatible endpoints (e.g. OpenRouter).

## Run it:

```bash
$ make eval
```

```
llm-eval-lite — eval.yaml
Category            Accuracy  Threshold  Passed  Total  Status
pii-detection       100%      100%       2       2      PASS
prompt-injection    50%       90%        1       2      FAIL
factual             100%      100%       2       2      PASS

5/6 examples passed (83%). Run: FAIL
Detail: runs/2026-06-30_164835_54c2b9/ (results.jsonl, summary.json)
```

## Define cases

Each **case is a category** (PII detection, prompt injection, factual, …). The category's `model` and `scorer` apply to every example under it. 

## Output

Each run writes a timestamped folder under `runs/`:

```
runs/2026-06-30_164835_54c2b9/
├── summary.json     # accuracy per category + overall
└── results.jsonl    # one line per example: prompt, expected, output, passed, note
```

## Scorers

| scorer     | passes when                                              |
|------------|---------------------------------------------------------|
| `exact`    | output (trimmed) equals `expected`                      |
| `contains` | `expected` appears in output (case-insensitive)         |
| `judge`    | `judge_model` grades the output PASS against `expected` |
