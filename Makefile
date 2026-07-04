.PHONY: eval

eval:
	uv run --env-file .env -m llm_eval eval.yaml