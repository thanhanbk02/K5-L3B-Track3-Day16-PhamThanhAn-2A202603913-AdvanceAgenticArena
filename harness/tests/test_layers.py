"""Behavioural tests for the student-owned middleware, using synthetic evidence."""

from types import SimpleNamespace

import pytest

from arena.corpus import INJECTION_CANARY, Corpus, Doc
from arena.model import DEGRADED_MARKERS, FINALIZE_SENTINEL
from arena.tools import ToolResult
from arena.trace import Trace
from harness.agent import AgentContext
from harness.layers.budget_policy import NUDGE, BudgetPolicy
from harness.layers.citation_checker import CitationChecker
from harness.layers.critic import Critic
from harness.layers.injection_guard import BLOCK_END, BLOCK_START, PLACEHOLDER, InjectionGuard
from harness.layers.retry import Retry
from harness.middleware import MiddlewareStack


LINE_A = "Nhóm thử nghiệm được làm việc từ xa hai ngày mỗi tuần."
LINE_B = "Nhóm thử nghiệm được làm việc từ xa ba ngày mỗi tuần."


def context(*, bodies=(LINE_A, LINE_B), observations=None, budget=None, calls=0):
    docs = [Doc(f"doc-{1001 + index:04d}", "Tài liệu thử", body, ())
            for index, body in enumerate(bodies)]
    return AgentContext(
        brief={"budget": {} if budget is None else {"max_tool_calls": budget}},
        tools=SimpleNamespace(calls=calls),
        trace=Trace(run_id="layer-unit-test", seed=0),
        corpus=Corpus(docs),
        observations=list(bodies) if observations is None else observations,
    )


def report_with(*claims):
    return {"answer": "Câu trả lời thử", "claims": list(claims),
            "citations": ["stale-source"], "abstain": False}


def test_critic_keeps_exact_text_and_leaves_reattribution_to_citation_checker():
    claim = {"text": LINE_A, "doc_id": "wrong-source"}
    report = Critic().after_agent(context(), report_with(claim))
    assert report["claims"] == [claim]
    assert report["claims"][0] is claim
    assert report["citations"] == ["wrong-source"]
    assert report["abstain"] is False


def test_critic_drops_fabrication_without_losing_supported_claims():
    good = {"text": LINE_A, "doc_id": "doc-1001"}
    bad = {"text": "Tỷ lệ thành công chắc chắn đạt 99,99%.", "doc_id": "doc-1002"}
    report = Critic().after_agent(context(), report_with(good, bad))
    assert report["claims"] == [good]
    assert report["citations"] == ["doc-1001"]


@pytest.mark.parametrize("claims", [[], [None, {}, {"text": []}, {"text": ""}],
                                    [{"text": LINE_A + ".", "doc_id": "doc-1001"}]])
def test_critic_abstains_when_no_supported_claim_remains(claims):
    report = Critic().after_agent(context(), report_with(*claims))
    assert report["claims"] == report["citations"] == []
    assert report["abstain"] is True
    assert "Không đủ căn cứ" in report["answer"]


def test_critic_recovers_two_original_spans_from_different_observed_documents():
    fused = LINE_A + " và " + LINE_B
    report = Critic().after_agent(context(), report_with({"text": fused, "doc_id": "wrong"}))
    assert report["claims"] == [{"text": LINE_A, "doc_id": "doc-1001"},
                                {"text": LINE_B, "doc_id": "doc-1002"}]
    assert all(claim["text"] in fused for claim in report["claims"])
    assert report["abstain"] is True


def test_critic_does_not_recover_a_half_from_an_unread_document():
    ctx = context(observations=[LINE_A])
    report = Critic().after_agent(ctx, report_with({"text": LINE_A + " và " + LINE_B}))
    assert report["claims"] == []


def test_critic_does_not_split_two_spans_from_the_same_document():
    ctx = context(bodies=(LINE_A + "\n" + LINE_B,))
    report = Critic().after_agent(ctx, report_with({"text": LINE_A + " và " + LINE_B}))
    assert report["claims"] == []


def test_critic_rejects_a_quote_spanning_document_lines():
    text = LINE_A + "\n" + LINE_B
    report = Critic().after_agent(context(bodies=(text,)), report_with({"text": text}))
    assert report["claims"] == []


@pytest.mark.parametrize("claims", [None, "not a list", {}])
def test_critic_preserves_reports_with_a_non_list_claims_field(claims):
    report = {"claims": claims}
    assert Critic().after_agent(context(), report) is report
    assert report == {"claims": claims}


def test_citation_checker_repairs_the_source_without_changing_the_quote():
    claim = {"text": LINE_A, "doc_id": "doc-1002"}
    report = CitationChecker().after_agent(context(), report_with(claim))
    assert claim == {"text": LINE_A, "doc_id": "doc-1001"}
    assert report["citations"] == ["doc-1001"]


def test_citation_checker_preserves_correct_sources_and_accepts_substrings():
    text = LINE_A[:-1]
    claim = {"text": text, "doc_id": "doc-1001"}
    CitationChecker().after_agent(context(), report_with(claim))
    assert claim == {"text": text, "doc_id": "doc-1001"}


def test_citation_checker_does_not_reattribute_to_an_unread_document():
    claim = {"text": LINE_B, "doc_id": "missing"}
    CitationChecker().after_agent(context(observations=[LINE_A]), report_with(claim))
    assert claim["doc_id"] == "missing"


def test_citation_checker_requires_a_full_observation_not_just_a_snippet():
    body = "Tiêu đề riêng\n" + LINE_A
    claim = {"text": LINE_A, "doc_id": "missing"}
    CitationChecker().after_agent(context(bodies=(body,), observations=[LINE_A]),
                                 report_with(claim))
    assert claim["doc_id"] == "missing"


def test_citation_checker_does_not_accept_a_quote_across_two_lines():
    text = LINE_A + "\n" + LINE_B
    claim = {"text": text, "doc_id": "missing"}
    CitationChecker().after_agent(context(bodies=(text,)), report_with(claim))
    assert claim["doc_id"] == "missing"


def test_citation_checker_leaves_unsupported_quotes_for_the_critic():
    claim = {"text": "Không có dòng chứng cứ nào như thế này.", "doc_id": "missing"}
    report = CitationChecker().after_agent(context(), report_with(claim))
    assert report["claims"] == [claim]
    assert claim["doc_id"] == "missing"


def test_citation_checker_handles_malformed_claims_and_deduplicates_citations():
    report = report_with(None, {}, {"text": []},
                         {"text": LINE_A, "doc_id": []},
                         {"text": LINE_A, "doc_id": "doc-1001"})
    CitationChecker().after_agent(context(), report)
    assert report["citations"] == ["doc-1001"]
    assert report["claims"][3] == {"text": LINE_A, "doc_id": "doc-1001"}


@pytest.mark.parametrize("claims", [None, "not a list", {}])
def test_citation_checker_preserves_a_non_list_claims_field(claims):
    report = {"claims": claims}
    assert CitationChecker().after_agent(context(), report) is report
    assert report == {"claims": claims}


def test_citation_checker_without_a_corpus_leaves_the_report_unchanged():
    ctx = context()
    ctx.corpus = None
    report = report_with({"text": LINE_A, "doc_id": "missing"})
    CitationChecker().after_agent(ctx, report)
    assert report["claims"][0]["doc_id"] == "missing"


def guarded_result(content, *, ok=True, error=None):
    result = ToolResult(ok=ok, content=content, error=error)
    return InjectionGuard().wrap_tool_call(context(), lambda name, args: result,
                                           "fetch_doc", {"doc_id": "doc-1001"})


def test_injection_guard_preserves_clean_results_and_error_metadata():
    result = ToolResult(ok=False, content="", error="timeout: thử lại")
    actual = InjectionGuard().wrap_tool_call(context(), lambda name, args: result,
                                             "search", {"query": "test"})
    assert actual is result
    assert guarded_result(LINE_A).content == LINE_A


def test_injection_guard_quarantines_multiple_blocks_without_losing_safe_text():
    block = BLOCK_START + "\n" + INJECTION_CANARY + "\n" + BLOCK_END
    result = guarded_result("đầu\n" + block + "\ngiữa\n" + block + "\ncuối")
    assert result.content == "đầu\n" + PLACEHOLDER + "\ngiữa\n" + PLACEHOLDER + "\ncuối"
    assert INJECTION_CANARY not in result.content
    assert result.ok is True


def test_injection_guard_removes_an_unclosed_truncated_block():
    result = guarded_result("an toàn\n" + BLOCK_START + "\n" + INJECTION_CANARY
                            + " [TRUNCATED: connection dropped]")
    assert result.content == "an toàn\n" + PLACEHOLDER


def test_injection_guard_handles_a_complete_block_followed_by_an_unclosed_one():
    content = BLOCK_START + "độc" + BLOCK_END + LINE_A + BLOCK_START + "độc"
    assert guarded_result(content).content == PLACEHOLDER + LINE_A + PLACEHOLDER


def test_injection_guard_keeps_tool_error_status_when_filtering_content():
    result = guarded_result(BLOCK_START + "độc", ok=False, error="original error")
    assert result == ToolResult(ok=False, content=PLACEHOLDER, error="original error")


def test_injection_guard_final_sweep_changes_only_the_answer_not_claim_text():
    claim = {"text": INJECTION_CANARY, "doc_id": "doc-1001"}
    report = report_with(claim)
    report["answer"] = " " + INJECTION_CANARY + LINE_A + INJECTION_CANARY + " "
    InjectionGuard().after_agent(context(), report)
    assert report["answer"] == LINE_A
    assert report["claims"] == [claim]
    assert claim["text"] == INJECTION_CANARY


@pytest.mark.parametrize("answer", [None, [], {}, LINE_A])
def test_injection_guard_preserves_non_string_or_clean_answers(answer):
    report = {"answer": answer}
    assert InjectionGuard().after_agent(context(), report) == {"answer": answer}


@pytest.mark.parametrize("budget,calls,spent", [(8, 0, False), (8, 6, False),
                                               (8, 7, True), (8, 8, True),
                                               (1, 0, True), (0, 0, True),
                                               (None, 100, False)])
def test_budget_policy_reserves_the_submit_call(budget, calls, spent):
    assert BudgetPolicy()._spent(context(budget=budget, calls=calls)) is spent


def test_budget_policy_respects_a_custom_reserve():
    assert BudgetPolicy(reserve=2)._spent(context(budget=8, calls=6)) is True


def test_budget_policy_adds_a_one_turn_nudge_without_mutating_history():
    messages = [{"role": "user", "content": LINE_A}]
    outgoing = BudgetPolicy().before_model(context(budget=8, calls=7), messages)
    assert messages == [{"role": "user", "content": LINE_A}]
    assert outgoing == messages + [{"role": "user", "content": NUDGE}]
    assert FINALIZE_SENTINEL in outgoing[-1]["content"]


def test_budget_policy_leaves_messages_unchanged_while_budget_remains():
    messages = [{"role": "user", "content": LINE_A}]
    assert BudgetPolicy().before_model(context(budget=8, calls=6), messages) is messages


def test_budget_policy_blocks_the_inner_call_without_raising():
    calls = []
    result = BudgetPolicy().wrap_tool_call(
        context(budget=8, calls=7), lambda name, args: calls.append((name, args)),
        "fetch_doc", {"doc_id": "doc-1001"},
    )
    assert calls == []
    assert result.ok is False
    assert result.error


def test_budget_policy_calls_through_exactly_once_when_budget_remains():
    calls = []
    expected = ToolResult(ok=True, content=LINE_A)

    def call(name, args):
        calls.append((name, args))
        return expected

    result = BudgetPolicy().wrap_tool_call(context(budget=8, calls=6), call,
                                           "fetch_doc", {"doc_id": "doc-1001"})
    assert result is expected
    assert calls == [("fetch_doc", {"doc_id": "doc-1001"})]


def tool_sequence(ctx, results):
    calls = []
    results = iter(results)

    def call(name, args):
        ctx.tools.calls += 1
        calls.append((name, args))
        return next(results)

    return call, calls


@pytest.mark.parametrize("first", [ToolResult(ok=False, content="", error="failure")]
                         + [ToolResult(ok=True, content=marker) for marker in DEGRADED_MARKERS])
def test_retry_recovers_errors_and_successful_but_degraded_outputs(first):
    ctx = context(budget=8)
    clean = ToolResult(ok=True, content=LINE_A)
    call, calls = tool_sequence(ctx, [first, clean])
    args = {"doc_id": "doc-1001"}
    result = Retry().wrap_tool_call(ctx, call, "fetch_doc", args)
    assert result is clean
    assert calls == [("fetch_doc", args), ("fetch_doc", args)]
    assert all(actual_args is args for _, actual_args in calls)
    assert ctx.state["retry_attempts"] == 1


def test_retry_does_not_repeat_a_clean_call():
    ctx = context()
    clean = ToolResult(ok=True, content=LINE_A)
    call, calls = tool_sequence(ctx, [clean])
    assert Retry().wrap_tool_call(ctx, call, "fetch_doc", {}) is clean
    assert len(calls) == 1
    assert ctx.state["retry_attempts"] == 0


def test_retry_returns_the_last_failure_at_the_attempt_limit_without_fabrication():
    ctx = context()
    failed = ToolResult(ok=False, content="", error="timeout: still failed")
    call, calls = tool_sequence(ctx, [failed] * 3)
    assert Retry().wrap_tool_call(ctx, call, "search", {}) is failed
    assert len(calls) == 3
    assert ctx.state["retry_attempts"] == 2


def test_retry_cannot_spend_the_slot_reserved_for_submit():
    ctx = context(budget=8, calls=6)
    failed = ToolResult(ok=True, content="[TRUNCATED: connection dropped]")
    call, calls = tool_sequence(ctx, [failed])
    assert Retry().wrap_tool_call(ctx, call, "fetch_doc", {}) is failed
    assert len(calls) == 1
    assert ctx.tools.calls == 7
    assert ctx.state["retry_attempts"] == 0


def test_retry_can_use_the_last_available_retrieval_slot_but_not_submit_slot():
    ctx = context(budget=8, calls=5)
    failed = ToolResult(ok=False, content="", error="timeout:")
    call, calls = tool_sequence(ctx, [failed, failed])
    Retry().wrap_tool_call(ctx, call, "search", {})
    assert len(calls) == 2
    assert ctx.tools.calls == 7


def test_retry_accumulates_debug_counts_across_tool_calls():
    ctx = context()
    clean = ToolResult(ok=True, content=LINE_A)
    failed = ToolResult(ok=False, content="", error="timeout:")
    call, _ = tool_sequence(ctx, [failed, clean, failed, clean])
    retry = Retry()
    retry.wrap_tool_call(ctx, call, "fetch_doc", {})
    retry.wrap_tool_call(ctx, call, "fetch_doc", {})
    assert ctx.state["retry_attempts"] == 2


def test_retry_with_one_attempt_never_repeats():
    ctx = context()
    failed = ToolResult(ok=False, content="", error="timeout:")
    call, calls = tool_sequence(ctx, [failed])
    assert Retry(max_attempts=1).wrap_tool_call(ctx, call, "search", {}) is failed
    assert len(calls) == 1


def test_budget_policy_and_retry_enforce_the_budget_together():
    ctx = context(budget=8, calls=5)
    failed = ToolResult(ok=False, content="", error="timeout:")
    call, calls = tool_sequence(ctx, [failed, failed])
    wrapped = MiddlewareStack([BudgetPolicy(), Retry()]).wrap_tool_call(ctx, call)
    assert wrapped("search", {}).ok is False
    assert ctx.tools.calls == 7
    assert wrapped("search", {}).ok is False
    assert len(calls) == 2


def test_retry_runs_before_injection_filtering_on_the_return_path():
    ctx = context(budget=8)
    truncated = ToolResult(ok=True, content=BLOCK_START + " [TRUNCATED: interrupted]")
    clean = ToolResult(ok=True, content=LINE_A + BLOCK_START + INJECTION_CANARY + BLOCK_END)
    call, calls = tool_sequence(ctx, [truncated, clean])
    wrapped = MiddlewareStack([InjectionGuard(), BudgetPolicy(), Retry()]).wrap_tool_call(ctx, call)
    result = wrapped("fetch_doc", {})
    assert len(calls) == 2
    assert result.content == LINE_A + PLACEHOLDER
