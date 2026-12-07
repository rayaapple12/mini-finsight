from unittest.mock import Mock

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
import pytest

import graph as graph_module
from graph import FALLBACK_ANSWER, build_graph


def _report(
    company: str,
    source: str,
    company_name: str,
    *,
    revenue_2023: int,
    revenue_2024: int,
    profit_2024: int,
) -> Document:
    return Document(
        page_content=(
            f"# {company_name} - Financial Report\n"
            "Financial Year: 2024\n"
            f"FY2023 Revenue: ₹{revenue_2023} crore\n"
            f"FY2024 Revenue: ₹{revenue_2024} crore\n"
            f"FY2024 Net Profit: ₹{profit_2024} crore\n"
            "The net profit declined mainly because of increased raw material costs."
        ),
        metadata={"company": company, "source": source},
    )


def _store(*documents: Document) -> Mock:
    store = Mock()
    store.similarity_search.return_value = list(documents)
    return store


def test_extracts_financial_facts_from_original_natural_language_reports() -> None:
    alpha = Document(
        page_content=(
            "Alpha Traders reported revenue of ₹480 crore in FY2024, compared "
            "to ₹400 crore in FY2023. Net profit for FY2024 was ₹48 crore, "
            "down from ₹50 crore in FY2023. The decline in profit was mainly "
            "due to a sharp increase in raw material costs."
        ),
        metadata={"company": "alpha_traders", "source": "alpha_traders.txt"},
    )
    beta = Document(
        page_content=(
            "Beta Foods reported revenue of ₹300 crore in FY2024, up from "
            "₹250 crore in FY2023. Net profit rose to ₹36 crore from ₹25 crore "
            "in the previous year. Growth was driven by the launch of three "
            "new products."
        ),
        metadata={"company": "beta_foods", "source": "beta_foods.txt"},
    )

    facts = graph_module._extract_report_facts([alpha, beta])
    facts_by_company = {fact["company_key"]: fact for fact in facts}

    assert facts_by_company["alpha_traders"]["revenue_fy2023"] == 400
    assert facts_by_company["alpha_traders"]["revenue_fy2024"] == 480
    assert facts_by_company["alpha_traders"]["net_profit_fy2023"] == 50
    assert facts_by_company["alpha_traders"]["net_profit_fy2024"] == 48
    assert facts_by_company["beta_foods"]["revenue_fy2023"] == 250
    assert facts_by_company["beta_foods"]["revenue_fy2024"] == 300
    assert facts_by_company["beta_foods"]["net_profit_fy2023"] == 25
    assert facts_by_company["beta_foods"]["net_profit_fy2024"] == 36


def test_extracts_financial_facts_from_existing_labelled_format() -> None:
    report = Document(
        page_content=(
            "FY2023 Revenue: ₹400 crore\n"
            "FY2024 Revenue: ₹480 crore\n"
            "FY2023 Net Profit: ₹50 crore\n"
            "FY2024 Net Profit: ₹48 crore"
        ),
        metadata={"company": "alpha_traders", "source": "alpha_traders.txt"},
    )

    facts = graph_module._extract_report_facts([report])[0]

    assert facts["revenue_fy2023"] == 400
    assert facts["revenue_fy2024"] == 480
    assert facts["net_profit_fy2023"] == 50
    assert facts["net_profit_fy2024"] == 48


@pytest.mark.parametrize(
    ("text", "year", "metric"),
    [
        ("No financial figures are stated.", 2024, "Revenue"),
        ("FY2024 Revenue is not available.", 2024, "Revenue"),
        (
            "Revenue was ₹300 crore in FY2024, but later revised to "
            "₹310 crore in FY2024.",
            2024,
            "Revenue",
        ),
    ],
)
def test_amount_extraction_returns_none_for_missing_or_ambiguous_figures(
    text: str,
    year: int,
    metric: str,
) -> None:
    assert graph_module._extract_amount(text, year, metric) is None


def _llm(*responses: str) -> Mock:
    model = Mock()
    model.invoke.side_effect = [AIMessage(content=response) for response in responses]
    return model


def test_invoke_model_extracts_string_response() -> None:
    model = Mock()
    model.invoke.return_value = AIMessage(content="  SUPPORTED\n")

    result = graph_module._invoke_model(model, "prompt")

    assert result == "SUPPORTED"


def test_invoke_model_extracts_text_content_blocks() -> None:
    model = Mock()
    model.invoke.return_value = AIMessage(
        content=[
            {"type": "text", "text": "SUP"},
            {"type": "text", "text": "PORTED"},
        ]
    )

    result = graph_module._invoke_model(model, "prompt")

    assert result == "SUPPORTED"


@pytest.mark.parametrize("content", ["", "  ", []])
def test_invoke_model_rejects_empty_response(content: object) -> None:
    model = Mock()
    model.invoke.return_value = Mock(content=content)

    with pytest.raises(ValueError, match="empty text content"):
        graph_module._invoke_model(model, "prompt")


@pytest.mark.parametrize(
    "content",
    [
        None,
        123,
        [{"type": "image", "url": "not-used"}],
        [{"type": "text", "text": 123}],
        [object()],
    ],
)
def test_invoke_model_rejects_unsupported_response(content: object) -> None:
    model = Mock()
    model.invoke.return_value = Mock(content=content)

    with pytest.raises(TypeError, match="text"):
        graph_module._invoke_model(model, "prompt")


def test_google_provider_uses_configured_model_without_api_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = Mock()
    constructor = Mock(return_value=model)
    monkeypatch.setattr(graph_module, "LLM_PROVIDER", "google")
    monkeypatch.setattr(graph_module, "LLM_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("GOOGLE_API_KEY", "unit-test-placeholder")
    monkeypatch.setattr(
        "langchain_google_genai.ChatGoogleGenerativeAI",
        constructor,
    )

    result = graph_module._create_chat_model()

    assert result is model
    constructor.assert_called_once_with(model="gemini-2.5-flash")


def test_google_provider_requires_key_without_showing_key_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(graph_module, "LLM_PROVIDER", "google")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GOOGLE_API_KEY is not configured"):
        graph_module._create_chat_model()


def test_revenue_growth_uses_python_calculation_and_cites_report() -> None:
    alpha = _report(
        "alpha_traders",
        "alpha_traders.txt",
        "Alpha Traders Pvt Ltd",
        revenue_2023=400,
        revenue_2024=480,
        profit_2024=48,
    )
    model = _llm()

    result = build_graph(store=_store(alpha), llm=model).invoke(
        {"question": "By what percentage did Alpha Traders' revenue grow?"}
    )

    assert result["answer"] == (
        "Alpha Traders Pvt Ltd revenue grew by 20% from FY2023 to FY2024.\n"
        "Sources: Alpha Traders Pvt Ltd (alpha_traders.txt)"
    )
    model.invoke.assert_not_called()


@pytest.mark.parametrize(
    "question",
    [
        "How much higher was Alpha's revenue than Beta's in FY2024?",
        "What was the difference between Alpha and Beta's revenue?",
        "How much more revenue did Alpha generate than Beta?",
    ],
)
def test_revenue_difference_uses_python_calculation_and_cites_both_reports(
    question: str,
) -> None:
    alpha = _report(
        "alpha_traders",
        "alpha_traders.txt",
        "Alpha Traders Pvt Ltd",
        revenue_2023=400,
        revenue_2024=480,
        profit_2024=48,
    )
    beta = _report(
        "beta_foods",
        "beta_foods.txt",
        "Beta Foods Ltd",
        revenue_2023=250,
        revenue_2024=300,
        profit_2024=36,
    )
    model = _llm()

    result = build_graph(store=_store(alpha, beta), llm=model).invoke(
        {"question": question}
    )

    assert result["answer"] == (
        "Alpha Traders Pvt Ltd generated ₹180 crore more revenue than "
        "Beta Foods Ltd in FY2024.\n"
        "Sources: Alpha Traders Pvt Ltd (alpha_traders.txt); "
        "Beta Foods Ltd (beta_foods.txt)"
    )
    model.invoke.assert_not_called()


def test_revenue_difference_uses_absolute_difference_when_beta_is_higher() -> None:
    alpha = _report(
        "alpha_traders",
        "alpha_traders.txt",
        "Alpha Traders Pvt Ltd",
        revenue_2023=400,
        revenue_2024=480,
        profit_2024=48,
    )
    beta = _report(
        "beta_foods",
        "beta_foods.txt",
        "Beta Foods Ltd",
        revenue_2023=250,
        revenue_2024=500,
        profit_2024=36,
    )
    model = _llm()

    result = build_graph(store=_store(beta, alpha), llm=model).invoke(
        {"question": "What was the difference between Alpha and Beta's revenue?"}
    )

    assert result["answer"] == (
        "Beta Foods Ltd generated ₹20 crore more revenue than "
        "Alpha Traders Pvt Ltd in FY2024.\n"
        "Sources: Beta Foods Ltd (beta_foods.txt); "
        "Alpha Traders Pvt Ltd (alpha_traders.txt)"
    )
    model.invoke.assert_not_called()


def test_revenue_difference_with_missing_company_revenue_returns_fallback() -> None:
    alpha = _report(
        "alpha_traders",
        "alpha_traders.txt",
        "Alpha Traders Pvt Ltd",
        revenue_2023=400,
        revenue_2024=480,
        profit_2024=48,
    )
    beta = Document(
        page_content=(
            "# Beta Foods Ltd - Financial Report\n"
            "FY2024 Net Profit: ₹36 crore\n"
        ),
        metadata={"company": "beta_foods", "source": "beta_foods.txt"},
    )
    model = _llm()

    result = build_graph(store=_store(alpha, beta), llm=model).invoke(
        {"question": "What was the difference between Alpha and Beta's revenue?"}
    )

    assert result["answer"] == FALLBACK_ANSWER
    model.invoke.assert_not_called()


def test_margin_comparison_uses_python_tools_for_both_companies() -> None:
    alpha = _report(
        "alpha_traders",
        "alpha_traders.txt",
        "Alpha Traders Pvt Ltd",
        revenue_2023=400,
        revenue_2024=480,
        profit_2024=48,
    )
    beta = _report(
        "beta_foods",
        "beta_foods.txt",
        "Beta Foods Ltd",
        revenue_2023=250,
        revenue_2024=300,
        profit_2024=36,
    )
    model = _llm()

    result = build_graph(store=_store(alpha, beta), llm=model).invoke(
        {"question": "Which company had the higher net profit margin in FY2024?"}
    )

    assert result["answer"] == (
        "Beta Foods Ltd had the higher FY2024 net profit margin "
        "(12% versus Alpha Traders Pvt Ltd at 10%).\n"
        "Sources: Alpha Traders Pvt Ltd (alpha_traders.txt); "
        "Beta Foods Ltd (beta_foods.txt)"
    )
    model.invoke.assert_not_called()


def test_supported_factual_answer_uses_evidence_and_cites_source() -> None:
    alpha = _report(
        "alpha_traders",
        "alpha_traders.txt",
        "Alpha Traders Pvt Ltd",
        revenue_2023=400,
        revenue_2024=480,
        profit_2024=48,
    )
    model = _llm(
        "SUPPORTED",
        "A sharp increase in raw material costs was the main reason.",
        "GROUNDED",
    )

    result = build_graph(store=_store(alpha), llm=model).invoke(
        {"question": "Why did Alpha Traders' net profit decline?"}
    )

    assert result["answer"] == (
        "A sharp increase in raw material costs was the main reason.\n"
        "Sources: Alpha Traders Pvt Ltd (alpha_traders.txt)"
    )
    assert model.invoke.call_count == 3


def test_factual_answer_cites_only_the_named_company_report() -> None:
    alpha = _report(
        "alpha_traders",
        "alpha_traders.txt",
        "Alpha Traders Pvt Ltd",
        revenue_2023=400,
        revenue_2024=480,
        profit_2024=48,
    )
    beta = _report(
        "beta_foods",
        "beta_foods.txt",
        "Beta Foods Ltd",
        revenue_2023=250,
        revenue_2024=300,
        profit_2024=36,
    )
    answer = (
        "The decline was mainly due to a sharp increase in raw material costs."
    )
    model = _llm("SUPPORTED", answer, "GROUNDED")

    result = build_graph(store=_store(alpha, beta), llm=model).invoke(
        {"question": "Why did Alpha Traders' net profit decline in FY2024?"}
    )

    assert result["answer"] == (
        f"{answer}\nSources: Alpha Traders Pvt Ltd (alpha_traders.txt)"
    )


def test_named_company_without_matching_retrieved_document_returns_fallback(
    monkeypatch,
    tmp_path,
) -> None:
    (tmp_path / "alpha_traders.txt").write_text("", encoding="utf-8")
    monkeypatch.setattr(graph_module, "REPORTS_DIR", tmp_path)
    beta = _report(
        "beta_foods",
        "beta_foods.txt",
        "Beta Foods Ltd",
        revenue_2023=250,
        revenue_2024=300,
        profit_2024=36,
    )
    model = _llm()

    result = build_graph(store=_store(beta), llm=model).invoke(
        {"question": "Why did Alpha Traders' net profit decline?"}
    )

    assert result["answer"] == FALLBACK_ANSWER
    model.invoke.assert_not_called()


def test_margin_comparison_with_more_than_two_unselected_reports_returns_fallback() -> None:
    reports = [
        _report(
            "alpha_traders",
            "alpha_traders.txt",
            "Alpha Traders Pvt Ltd",
            revenue_2023=400,
            revenue_2024=480,
            profit_2024=48,
        ),
        _report(
            "beta_foods",
            "beta_foods.txt",
            "Beta Foods Ltd",
            revenue_2023=250,
            revenue_2024=300,
            profit_2024=36,
        ),
        _report(
            "gamma_capital",
            "gamma_capital.txt",
            "Gamma Capital Ltd",
            revenue_2023=200,
            revenue_2024=240,
            profit_2024=24,
        ),
    ]
    model = _llm()

    result = build_graph(store=_store(*reports), llm=model).invoke(
        {"question": "Which company had the higher net profit margin in FY2024?"}
    )

    assert result["answer"] == FALLBACK_ANSWER
    model.invoke.assert_not_called()


def test_margin_comparison_selects_two_explicitly_named_reports() -> None:
    alpha = _report(
        "alpha_traders",
        "alpha_traders.txt",
        "Alpha Traders Pvt Ltd",
        revenue_2023=400,
        revenue_2024=480,
        profit_2024=48,
    )
    beta = _report(
        "beta_foods",
        "beta_foods.txt",
        "Beta Foods Ltd",
        revenue_2023=250,
        revenue_2024=300,
        profit_2024=36,
    )
    gamma = _report(
        "gamma_capital",
        "gamma_capital.txt",
        "Gamma Capital Ltd",
        revenue_2023=200,
        revenue_2024=240,
        profit_2024=24,
    )
    model = _llm()

    result = build_graph(store=_store(alpha, beta, gamma), llm=model).invoke(
        {"question": "Compare Alpha Traders and Beta Foods net profit margins."}
    )

    assert result["answer"] == (
        "Beta Foods Ltd had the higher FY2024 net profit margin "
        "(12% versus Alpha Traders Pvt Ltd at 10%).\n"
        "Sources: Alpha Traders Pvt Ltd (alpha_traders.txt); "
        "Beta Foods Ltd (beta_foods.txt)"
    )
    model.invoke.assert_not_called()


def test_factual_answer_not_supported_by_evidence_returns_fallback() -> None:
    alpha = _report(
        "alpha_traders",
        "alpha_traders.txt",
        "Alpha Traders Pvt Ltd",
        revenue_2023=400,
        revenue_2024=480,
        profit_2024=48,
    )
    model = _llm(
        "SUPPORTED",
        "The company is headquartered in Mumbai.",
        "UNSUPPORTED",
    )

    result = build_graph(store=_store(alpha), llm=model).invoke(
        {"question": "Why did Alpha Traders' net profit decline?"}
    )

    assert result["answer"] == FALLBACK_ANSWER
    assert model.invoke.call_count == 3


def test_unsupported_factual_question_returns_exact_fallback() -> None:
    alpha = _report(
        "alpha_traders",
        "alpha_traders.txt",
        "Alpha Traders Pvt Ltd",
        revenue_2023=400,
        revenue_2024=480,
        profit_2024=48,
    )
    model = _llm("UNSUPPORTED")

    result = build_graph(store=_store(alpha), llm=model).invoke(
        {"question": "Who is the CEO of Alpha Traders?"}
    )

    assert result["answer"] == FALLBACK_ANSWER
    model.invoke.assert_called_once()


def test_unexpected_evidence_check_response_returns_fallback() -> None:
    alpha = _report(
        "alpha_traders",
        "alpha_traders.txt",
        "Alpha Traders Pvt Ltd",
        revenue_2023=400,
        revenue_2024=480,
        profit_2024=48,
    )
    model = _llm("The answer is probably supported.")

    result = build_graph(store=_store(alpha), llm=model).invoke(
        {"question": "Why did Alpha Traders' net profit decline?"}
    )

    assert result["answer"] == FALLBACK_ANSWER
    model.invoke.assert_called_once()


def test_no_retrieved_documents_returns_fallback_without_model_call() -> None:
    model = _llm()

    result = build_graph(store=_store(), llm=model).invoke(
        {"question": "What is the CEO's name?"}
    )

    assert result["answer"] == FALLBACK_ANSWER
    model.invoke.assert_not_called()


def test_calculation_missing_required_values_returns_fallback() -> None:
    incomplete_report = Document(
        page_content="# Alpha Traders Pvt Ltd - Financial Report\nFY2024 Revenue: ₹480 crore",
        metadata={"company": "alpha_traders", "source": "alpha_traders.txt"},
    )
    model = _llm()

    result = build_graph(store=_store(incomplete_report), llm=model).invoke(
        {"question": "By what percentage did Alpha Traders' revenue grow?"}
    )

    assert result["answer"] == FALLBACK_ANSWER
    model.invoke.assert_not_called()
