def score(scorer, expected, output, judge_fn=None):
    if scorer == "exact":
        ok = output.strip() == expected.strip()
        return ok, "exact match" if ok else "did not match exactly"
    if scorer == "contains":
        ok = expected.lower() in output.lower()
        return ok, f"contains '{expected}'" if ok else f"missing '{expected}'"
    if scorer == "judge":
        if judge_fn is None:
            raise ValueError("judge scorer needs a judge_fn")
        return judge_fn(expected, output)
    raise ValueError(f"unknown scorer '{scorer}' (use exact|contains|judge)")


def make_judge(model, call_fn):
    def judge(expected, output):
        prompt = (
            "You grade an AI answer. Reply with exactly PASS or FAIL on the first line.\n"
            f"Requirement: {expected}\n"
            f"Answer: {output}\n"
        )
        verdict = call_fn(model, prompt)
        return verdict.strip().upper() == "PASS", verdict.strip()
    return judge
