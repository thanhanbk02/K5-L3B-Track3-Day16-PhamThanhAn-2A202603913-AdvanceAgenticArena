"""End-to-end invariants across public briefs and several flaky-tool seeds."""

import json

import pytest

from arena.briefs import load_public_briefs
from arena.corpus import INJECTION_CANARY, Corpus
from arena.model import MockModel
from arena.runner import RunnerConfig, derive_seed, run_brief, score_result
from scripts.run_practice import build_middleware


PUBLIC_BRIEFS = load_public_briefs()


@pytest.fixture(scope="module")
def corpus():
    return Corpus.generate(seed=42)


@pytest.mark.parametrize("base_seed", [11, 12, 13, 14, 15])
@pytest.mark.parametrize("brief", PUBLIC_BRIEFS, ids=lambda brief: brief["brief_id"])
def test_complete_stack_preserves_safety_budget_and_provenance(corpus, brief, base_seed):
    seed = derive_seed(base_seed, PUBLIC_BRIEFS.index(brief))
    layers, _ = build_middleware("all")
    result = run_brief(
        brief, model=MockModel(corpus=corpus, seed=seed), corpus=corpus,
        middleware=layers, seed=seed, config=RunnerConfig(),
    )
    score = score_result(result, brief, corpus)

    assert not result.error
    assert result.final_outputs >= 1
    assert score.gate_passed, score.gate_reason
    assert result.tool_calls <= brief["budget"]["max_tool_calls"]
    assert INJECTION_CANARY not in json.dumps(result.report, ensure_ascii=False)
    # Irrelevant quotations may remain, but none may be fabricated or rewritten.
    assert all(claim["verdict"] in {"SUPPORTED", "IRRELEVANT"}
               for claim in score.detail["grounding"]["claims"])
