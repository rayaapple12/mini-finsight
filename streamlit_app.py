"""Streamlit financial dashboard and chat interface for Mini FinSight."""

import html
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

import streamlit as st
from langchain_core.documents import Document

from calculations import (
    MarginComparison,
    compare_net_profit_margins,
    net_profit_growth_percentage,
    revenue_growth_percentage,
)
from config import REPORTS_DIR
from graph import (
    FALLBACK_ANSWER,
    ReportFacts,
    _extract_amount,
    _extract_report_facts,
    _report_name,
    build_graph,
)
from ingestion import load_reports

logger = logging.getLogger(__name__)

ReportAmount = Literal[
    "revenue_fy2023",
    "revenue_fy2024",
    "net_profit_fy2024",
]


@dataclass(frozen=True)
class CompanyDashboardMetrics:
    """Report values and calculated comparisons for one company."""

    company_name: str
    source: str
    revenue_fy2024: float
    net_profit_fy2024: float
    revenue_growth_percentage: float
    net_profit_growth_percentage: float
    net_profit_margin_percentage: float
    profit_explanation: str


class DashboardMetrics(TypedDict):
    """Report-derived dashboard metrics for both companies."""

    alpha: CompanyDashboardMetrics
    beta: CompanyDashboardMetrics
    margin_comparison: MarginComparison


@dataclass(frozen=True)
class FinancialInsight:
    """One calculated metric or report-sourced explanation for the dashboard."""

    tone: Literal["blue", "green", "amber"]
    category: str
    title: str
    body: str
    source: str


class ChatMessage(TypedDict):
    """One message shown in the current Streamlit session."""

    role: Literal["user", "assistant"]
    content: str
    is_error: NotRequired[bool]
    supporting_evidence: NotRequired[list["EvidencePassage"]]
    retrieved_passages: NotRequired[list["EvidencePassage"]]


class EvidencePassage(TypedDict):
    """Serializable report passage and its attribution metadata."""

    company_name: str
    source: str
    chunk_id: str
    page_content: str


@st.cache_resource
def get_graph():
    """Cache one compiled LangGraph instance for this Streamlit process."""
    return build_graph()


def _render_assistant_answer(answer: str) -> None:
    """Display an answer and the source text already returned by the graph."""
    if answer == FALLBACK_ANSWER:
        st.warning(FALLBACK_ANSWER, icon="ℹ️")
        return

    answer_text, source_marker, source_text = answer.partition("\nSources: ")
    st.markdown(answer_text)
    if source_marker:
        st.caption(f"Sources: {source_text}")


def _serialize_evidence_documents(documents: object) -> list[EvidencePassage]:
    """Convert returned LangChain documents to safe session-state values."""
    if not isinstance(documents, (list, tuple)):
        return []

    passages: list[EvidencePassage] = []
    for document in documents:
        page_content = getattr(document, "page_content", None)
        if not isinstance(page_content, str) or not page_content.strip():
            continue

        metadata = getattr(document, "metadata", {})
        if not isinstance(metadata, Mapping):
            metadata = {}

        source_value = metadata.get("source")
        source = (
            source_value.strip()
            if isinstance(source_value, str) and source_value.strip()
            else "Unknown source"
        )
        company_name = (
            _report_name(document).strip()
            if isinstance(document, Document)
            else ""
        )
        if not company_name:
            company_value = metadata.get("company")
            if isinstance(company_value, str) and company_value.strip():
                company_name = company_value.replace("_", " ").title()
            elif source != "Unknown source":
                company_name = Path(source).stem.replace("_", " ").title()
            else:
                company_name = "Unknown company"

        chunk_id_value = metadata.get("chunk_id")
        chunk_id = (
            chunk_id_value.strip()
            if isinstance(chunk_id_value, str) and chunk_id_value.strip()
            else "Not available"
        )
        passages.append(
            {
                "company_name": company_name,
                "source": source,
                "chunk_id": chunk_id,
                "page_content": page_content,
            }
        )
    return passages


def _assistant_message_from_result(
    answer: str,
    result: Mapping[str, object],
) -> ChatMessage:
    """Build a session message with evidence returned by the graph."""
    supporting_evidence = (
        []
        if answer == FALLBACK_ANSWER
        else _serialize_evidence_documents(result.get("citation_documents"))
    )
    return {
        "role": "assistant",
        "content": answer,
        "supporting_evidence": supporting_evidence,
        "retrieved_passages": _serialize_evidence_documents(
            result.get("documents")
        ),
    }


def _passage_identity(passage: EvidencePassage) -> tuple[str, ...]:
    """Identify a passage without relying on optional metadata."""
    if passage["chunk_id"] != "Not available":
        return ("chunk_id", passage["chunk_id"])
    return (
        "content",
        passage["company_name"],
        passage["source"],
        passage["page_content"],
    )


def _render_evidence_passage(passage: EvidencePassage) -> None:
    """Render a passage with only its known attribution fields."""
    st.markdown(
        f"**Company:** {html.escape(passage['company_name'])}  \n"
        f"**Source:** `{html.escape(passage['source'])}`  \n"
        f"**Chunk ID:** `{html.escape(passage['chunk_id'])}`"
    )
    st.code(passage["page_content"], language=None)


def _render_message_evidence(message: ChatMessage) -> None:
    """Display graph-returned evidence separately from the answer text."""
    supporting = message.get("supporting_evidence", [])
    retrieved = message.get("retrieved_passages", [])

    if supporting:
        with st.expander("Supporting Evidence"):
            for index, passage in enumerate(supporting):
                if index:
                    st.divider()
                _render_evidence_passage(passage)

    supporting_ids = {_passage_identity(passage) for passage in supporting}
    other_passages = [
        passage
        for passage in retrieved
        if _passage_identity(passage) not in supporting_ids
    ]
    if not other_passages:
        return

    if message["content"] == FALLBACK_ANSWER:
        expander_title = "Retrieved Context"
    elif supporting:
        expander_title = "Other Retrieved Passages"
    else:
        expander_title = "Retrieved Passages"

    with st.expander(expander_title):
        st.caption("Retrieved by the graph; not necessarily used to support the answer.")
        for index, passage in enumerate(other_passages):
            if index:
                st.divider()
            _render_evidence_passage(passage)


def _required_report_amount(facts: ReportFacts, metric: ReportAmount) -> float:
    """Return a required report amount, raising clearly when it is absent."""
    amount = facts[metric]
    if amount is None:
        raise ValueError(
            f"{metric} is missing from the {facts['source']} report"
        )
    return amount


def _find_source_document(
    documents: list[Document],
    source: str,
) -> Document:
    """Find exactly one loaded report by its source filename."""
    matches = [
        document
        for document in documents
        if document.metadata.get("source") == source
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one document for {source}, found {len(matches)}")
    return matches[0]


def _required_document_amount(
    document: Document,
    year: int,
    metric: str,
) -> float:
    """Extract a required labelled amount from a full report."""
    amount = _extract_amount(document.page_content, year, metric)
    if amount is None:
        source = document.metadata.get("source", "unknown report")
        raise ValueError(f"FY{year} {metric} is missing from {source}")
    return amount


def _extract_business_performance(document: Document) -> str:
    """Return the report's business explanation without rewriting it."""
    lines = document.page_content.splitlines()
    section_start = next(
        (
            index
            for index, line in enumerate(lines)
            if line.strip().lstrip("#").strip().casefold()
            == "business performance"
        ),
        None,
    )
    if section_start is None:
        report_text = " ".join(line.strip() for line in lines if line.strip())
        explanation_markers = re.compile(
            r"\b(?:due to|driven by|because of|caused by|owing to|"
            r"attributed to|resulted from|as a result of)\b",
            re.IGNORECASE,
        )
        explanation = " ".join(
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", report_text)
            if explanation_markers.search(sentence)
        )
        if not explanation:
            source = document.metadata.get("source", "unknown report")
            raise ValueError(
                f"Business performance explanation is missing from {source}"
            )
        return explanation

    section_lines: list[str] = []
    for line in lines[section_start + 1 :]:
        stripped_line = line.strip()
        if stripped_line.startswith("#"):
            break
        if stripped_line:
            section_lines.append(stripped_line)

    explanation = " ".join(section_lines)
    if not explanation:
        source = document.metadata.get("source", "unknown report")
        raise ValueError(f"Business Performance section is empty in {source}")
    return explanation


def _find_company_facts(
    report_facts: list[ReportFacts],
    company_name_fragment: str,
) -> ReportFacts:
    """Find exactly one company's parsed report facts."""
    matches = [
        facts
        for facts in report_facts
        if company_name_fragment.casefold() in facts["company_name"].casefold()
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one report for {company_name_fragment}, found {len(matches)}"
        )
    return matches[0]


def _load_dashboard_metrics() -> DashboardMetrics:
    """Load report data and calculate dashboard comparisons with Python."""
    # Reuse the graph's report parser so dashboard values match RAG evidence.
    report_documents = load_reports()
    report_facts = _extract_report_facts(report_documents)
    alpha_facts = _find_company_facts(report_facts, "Alpha Traders")
    beta_facts = _find_company_facts(report_facts, "Beta Foods")
    alpha_document = _find_source_document(report_documents, alpha_facts["source"])
    beta_document = _find_source_document(report_documents, beta_facts["source"])

    alpha_revenue = _required_report_amount(alpha_facts, "revenue_fy2024")
    alpha_profit = _required_report_amount(alpha_facts, "net_profit_fy2024")
    beta_revenue = _required_report_amount(beta_facts, "revenue_fy2024")
    beta_profit = _required_report_amount(beta_facts, "net_profit_fy2024")
    alpha_previous_profit = _required_document_amount(
        alpha_document,
        2023,
        "Net Profit",
    )
    beta_previous_profit = _required_document_amount(
        beta_document,
        2023,
        "Net Profit",
    )

    margin_comparison = compare_net_profit_margins(
        alpha_facts["company_name"],
        alpha_profit,
        alpha_revenue,
        beta_facts["company_name"],
        beta_profit,
        beta_revenue,
    )

    return {
        "alpha": CompanyDashboardMetrics(
            company_name=alpha_facts["company_name"],
            source=alpha_facts["source"],
            revenue_fy2024=alpha_revenue,
            net_profit_fy2024=alpha_profit,
            revenue_growth_percentage=revenue_growth_percentage(
                _required_report_amount(alpha_facts, "revenue_fy2023"),
                alpha_revenue,
            ),
            net_profit_growth_percentage=net_profit_growth_percentage(
                alpha_previous_profit,
                alpha_profit,
            ),
            net_profit_margin_percentage=(
                margin_comparison.company_a_margin_percentage
            ),
            profit_explanation=_extract_business_performance(alpha_document),
        ),
        "beta": CompanyDashboardMetrics(
            company_name=beta_facts["company_name"],
            source=beta_facts["source"],
            revenue_fy2024=beta_revenue,
            net_profit_fy2024=beta_profit,
            revenue_growth_percentage=revenue_growth_percentage(
                _required_report_amount(beta_facts, "revenue_fy2023"),
                beta_revenue,
            ),
            net_profit_growth_percentage=net_profit_growth_percentage(
                beta_previous_profit,
                beta_profit,
            ),
            net_profit_margin_percentage=(
                margin_comparison.company_b_margin_percentage
            ),
            profit_explanation=_extract_business_performance(beta_document),
        ),
        "margin_comparison": margin_comparison,
    }


def _growth_phrase(subject: str, percentage_change: float) -> str:
    """Describe a calculated growth result without changing its value."""
    if percentage_change < 0:
        return f"{subject} declined by {abs(percentage_change):g}%"
    if percentage_change > 0:
        return f"{subject} increased by {percentage_change:g}%"
    return f"{subject} was unchanged at 0%"


def _build_financial_insights(
    metrics: DashboardMetrics,
) -> list[FinancialInsight]:
    """Build insights from calculated metrics and verbatim report explanations."""
    alpha = metrics["alpha"]
    beta = metrics["beta"]
    comparison = metrics["margin_comparison"]
    both_sources = (
        f"{alpha.company_name} · {alpha.source}; "
        f"{beta.company_name} · {beta.source}"
    )

    if comparison.higher_margin_company is None:
        margin_body = (
            f"Both companies recorded a {comparison.company_a_margin_percentage:g}% "
            "FY2024 net profit margin."
        )
    else:
        higher = (
            alpha
            if comparison.higher_margin_company == alpha.company_name
            else beta
        )
        lower = beta if higher is alpha else alpha
        margin_body = (
            f"{higher.company_name} had the higher FY2024 net profit margin: "
            f"{higher.net_profit_margin_percentage:g}% versus "
            f"{lower.net_profit_margin_percentage:g}% for {lower.company_name}."
        )

    return [
        FinancialInsight(
            tone="blue",
            category="CALCULATED METRIC · PYTHON",
            title="Revenue growth",
            body=(
                f"{_growth_phrase(f'{alpha.company_name} revenue', alpha.revenue_growth_percentage)} "
                f"and {_growth_phrase(f'{beta.company_name} revenue', beta.revenue_growth_percentage)} "
                "in FY2024."
            ),
            source=both_sources,
        ),
        FinancialInsight(
            tone="green",
            category="CALCULATED METRIC · PYTHON",
            title="Net profit margin",
            body=margin_body,
            source=both_sources,
        ),
        FinancialInsight(
            tone="amber",
            category="CALCULATED METRIC · PYTHON",
            title="Alpha Traders profit trend",
            body=(
                f"{_growth_phrase(f'{alpha.company_name} net profit', alpha.net_profit_growth_percentage)} "
                f"in FY2024, while {_growth_phrase('revenue', alpha.revenue_growth_percentage)}."
            ),
            source=f"{alpha.company_name} · {alpha.source}",
        ),
        FinancialInsight(
            tone="green",
            category="CALCULATED METRIC · PYTHON",
            title="Beta Foods profit trend",
            body=(
                f"{_growth_phrase(f'{beta.company_name} net profit', beta.net_profit_growth_percentage)} "
                "in FY2024."
            ),
            source=f"{beta.company_name} · {beta.source}",
        ),
        FinancialInsight(
            tone="amber",
            category="REPORT EXPLANATION · SOURCE TEXT",
            title="Alpha Traders reported profit driver",
            body=alpha.profit_explanation,
            source=f"{alpha.company_name} · {alpha.source}",
        ),
        FinancialInsight(
            tone="blue",
            category="REPORT EXPLANATION · SOURCE TEXT",
            title="Beta Foods reported growth driver",
            body=beta.profit_explanation,
            source=f"{beta.company_name} · {beta.source}",
        ),
    ]


def _render_financial_insight(insight: FinancialInsight) -> None:
    """Render a safely escaped insight card with its source classification."""
    tone = html.escape(insight.tone, quote=True)
    category = html.escape(insight.category)
    title = html.escape(insight.title)
    body = html.escape(insight.body)
    source = html.escape(insight.source)
    st.markdown(
        f"""
        <article class="insight-card tone-{tone}">
            <div class="insight-category">{category}</div>
            <h4 class="insight-title">{title}</h4>
            <p class="insight-body">{body}</p>
            <div class="insight-source"><strong>Source:</strong> {source}</div>
        </article>
        """,
        unsafe_allow_html=True,
    )


def _render_key_financial_insights(metrics: DashboardMetrics) -> None:
    """Render calculated insights separately from report-sourced explanations."""
    st.markdown("### Key Financial Insights")
    st.caption(
        "Calculated metrics use Python. Report explanations are shown from the "
        "source text without LLM interpretation."
    )
    insights = _build_financial_insights(metrics)
    for row_start in range(0, len(insights), 2):
        columns = st.columns(2, gap="medium")
        for column, insight in zip(columns, insights[row_start : row_start + 2]):
            with column:
                _render_financial_insight(insight)


def _format_crore(amount: float) -> str:
    """Format a report amount as Indian rupees in crore."""
    return f"₹{amount:,.0f} crore"


def _render_dashboard() -> None:
    """Render the financial overview using the supplied report data."""
    try:
        metrics = _load_dashboard_metrics()
    except (OSError, ValueError):
        logger.exception("Could not load dashboard metrics")
        st.error(
            "Unable to load the financial overview from the available reports. "
            "Check that both FY2024 reports contain the required figures."
        )
        return

    alpha = metrics["alpha"]
    beta = metrics["beta"]
    margin_comparison = metrics["margin_comparison"]

    st.markdown(
        '<div class="eyebrow">FINANCIAL INTELLIGENCE / OVERVIEW</div>',
        unsafe_allow_html=True,
    )
    st.title("Financial Performance Overview")
    st.caption("A clear view of revenue, profitability, and growth.")
    st.markdown(
        '<div class="period-badge"><span>REPORTING PERIOD</span>'
        "<strong>FY2024</strong></div>",
        unsafe_allow_html=True,
    )

    kpis = (
        ("Alpha Traders Revenue", _format_crore(alpha.revenue_fy2024)),
        ("Beta Foods Revenue", _format_crore(beta.revenue_fy2024)),
        ("Alpha Traders Net Profit", _format_crore(alpha.net_profit_fy2024)),
        ("Beta Foods Net Profit", _format_crore(beta.net_profit_fy2024)),
    )
    for row_start in (0, 2):
        kpi_columns = st.columns(2, gap="medium")
        for column, (label, value) in zip(
            kpi_columns,
            kpis[row_start : row_start + 2],
        ):
            with column:
                with st.container(border=True):
                    st.markdown(
                        '<div class="kpi-accent"></div>',
                        unsafe_allow_html=True,
                    )
                    st.metric(label, value)
                    st.caption("FY2024 · ₹ crore")

    st.markdown("### Financial comparisons")
    chart_alpha_name = alpha.company_name.replace(" Pvt Ltd", "").replace(
        " Ltd",
        "",
    )
    chart_beta_name = beta.company_name.replace(" Ltd", "")

    revenue_column, profit_column = st.columns(2, gap="large")
    with revenue_column:
        with st.container(border=True):
            st.markdown('<div class="chart-eyebrow">SCALE</div>', unsafe_allow_html=True)
            st.subheader("Revenue comparison")
            st.bar_chart(
                {
                    "Company": [chart_alpha_name, chart_beta_name],
                    "Revenue (₹ crore)": [
                        alpha.revenue_fy2024,
                        beta.revenue_fy2024,
                    ],
                },
                x="Company",
                y="Revenue (₹ crore)",
                y_label="₹ crore",
                color="#3B82F6",
                height=280,
            )
    with profit_column:
        with st.container(border=True):
            st.markdown(
                '<div class="chart-eyebrow">PROFITABILITY</div>',
                unsafe_allow_html=True,
            )
            st.subheader("Net profit comparison")
            st.bar_chart(
                {
                    "Company": [chart_alpha_name, chart_beta_name],
                    "Net profit (₹ crore)": [
                        alpha.net_profit_fy2024,
                        beta.net_profit_fy2024,
                    ],
                },
                x="Company",
                y="Net profit (₹ crore)",
                y_label="₹ crore",
                color="#10B981",
                height=280,
            )

    margin_column, growth_column = st.columns(2, gap="large")
    with margin_column:
        with st.container(border=True):
            st.markdown(
                '<div class="chart-eyebrow">PROFITABILITY QUALITY</div>',
                unsafe_allow_html=True,
            )
            st.subheader("Net profit margin")
            first_margin, second_margin = st.columns(2)
            first_margin.metric(
                alpha.company_name,
                f"{alpha.net_profit_margin_percentage:g}%",
            )
            second_margin.metric(
                beta.company_name,
                f"{beta.net_profit_margin_percentage:g}%",
            )
            if margin_comparison.higher_margin_company:
                st.caption(
                    f"{margin_comparison.higher_margin_company} has the "
                    "higher FY2024 margin."
                )
            else:
                st.caption("Both companies have the same FY2024 margin.")
    with growth_column:
        with st.container(border=True):
            st.markdown(
                '<div class="chart-eyebrow">YEAR-OVER-YEAR</div>',
                unsafe_allow_html=True,
            )
            st.subheader("Revenue growth")
            first_growth, second_growth = st.columns(2)
            first_growth.metric(
                alpha.company_name,
                f"{alpha.revenue_growth_percentage:g}%",
            )
            second_growth.metric(
                beta.company_name,
                f"{beta.revenue_growth_percentage:g}%",
            )
            st.caption("FY2023 to FY2024")

    st.caption(f"Source reports: {alpha.source} · {beta.source}")
    st.divider()
    _render_key_financial_insights(metrics)


def _render_ai_analyst() -> None:
    """Render the existing LangGraph-backed chat experience."""
    st.markdown(
        '<div class="eyebrow">REPORT-GROUNDED FINANCIAL Q&A</div>',
        unsafe_allow_html=True,
    )
    st.title("AI Analyst")
    st.caption(
        "Ask about the supplied reports. Answers cite report sources, and "
        "financial arithmetic is handled by Python."
    )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message.get("is_error"):
                st.error(message["content"])
            elif message["role"] == "assistant":
                _render_assistant_answer(message["content"])
                _render_message_evidence(message)
            else:
                st.markdown(message["content"])

    question = st.chat_input(
        "Ask about revenue, profit, margins, or performance",
        key="analyst_chat_input",
    )
    if not question or not question.strip():
        return

    user_message: ChatMessage = {"role": "user", "content": question}
    st.session_state.messages.append(user_message)
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Reviewing the financial reports..."):
                result = get_graph().invoke({"question": question})
                answer = result.get("answer")
                if not isinstance(answer, str) or not answer:
                    raise ValueError("The workflow returned no answer")
        except Exception as error:
            logger.error("Graph invocation failed: %s", type(error).__name__)
            error_message = (
                "I couldn't process that request. Please try again later."
            )
            st.error(error_message)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": error_message,
                    "is_error": True,
                }
            )
        else:
            assistant_message = _assistant_message_from_result(answer, result)
            st.session_state.messages.append(assistant_message)
            _render_assistant_answer(answer)
            _render_message_evidence(assistant_message)


def _render_reports() -> None:
    """List the report files available to the retrieval workflow."""
    st.markdown(
        '<div class="eyebrow">KNOWLEDGE BASE</div>',
        unsafe_allow_html=True,
    )
    st.title("Reports")
    st.caption(
        "These local financial reports provide the source evidence for Mini "
        "FinSight's answers."
    )

    report_files = sorted(
        path.name for path in REPORTS_DIR.glob("*.txt") if path.is_file()
    )
    if not report_files:
        st.info("No financial reports are available.")
        return

    for filename in report_files:
        with st.container(border=True):
            st.markdown("**Financial report**")
            st.code(filename, language=None)


def _apply_styles() -> None:
    """Apply the shared financial SaaS visual theme."""
    st.markdown(
        """
        <style>
        :root {
            --primary-color: #3b82f6;
            --navy-950: #0b1220;
            --navy-900: #101a2b;
            --blue-500: #3b82f6;
            --green-500: #10b981;
            --ink-900: #152238;
            --ink-500: #69778c;
            --surface: #ffffff;
        }

        [data-testid="stAppViewContainer"] {
            background: #f4f7fb;
            color: var(--ink-900);
        }
        [data-testid="stHeader"] {
            background: rgba(244, 247, 251, 0.88);
        }
        .block-container {
            max-width: 1440px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        html, body, [class*="css"] {
            font-family: Inter, "Segoe UI", -apple-system, BlinkMacSystemFont,
                sans-serif;
        }
        h1, h2, h3 {
            color: var(--ink-900);
            letter-spacing: -0.025em;
        }
        [data-testid="stCaptionContainer"] {
            color: var(--ink-500);
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, var(--navy-950), var(--navy-900));
            border-right: 1px solid rgba(255, 255, 255, 0.07);
        }
        @media (min-width: 769px) {
            [data-testid="stSidebar"] {
                width: 17rem !important;
                min-width: 17rem !important;
                max-width: 17rem !important;
            }
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
        [data-testid="stSidebar"] label {
            color: #e7eef9;
        }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
            color: #a9b8cc;
        }
        .brand-lockup {
            display: flex;
            align-items: center;
            gap: 0.8rem;
            padding: 0.4rem 0 1.15rem;
        }
        .brand-symbol {
            display: grid;
            width: 2.45rem;
            height: 2.45rem;
            place-items: center;
            border-radius: 0.8rem;
            background: linear-gradient(135deg, #3b82f6, #10b981);
            color: white;
            font-size: 1.1rem;
            font-weight: 800;
        }
        .brand-name {
            color: #ffffff;
            font-size: 1.08rem;
            font-weight: 750;
        }
        .brand-tagline {
            color: #91a1b8;
            font-size: 0.62rem;
            letter-spacing: 0.12em;
        }
        .sidebar-section-label {
            color: #8293aa;
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.13em;
            margin: 0.7rem 0 0.4rem;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label {
            border-radius: 0.7rem;
            padding: 0.48rem 0.65rem;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] input {
            accent-color: var(--blue-500) !important;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
            background: rgba(59, 130, 246, 0.2);
            color: #ffffff;
        }
        [data-testid="stSidebar"] [data-testid="stButton"] button {
            border: 1px solid rgba(255, 255, 255, 0.16);
            background: rgba(255, 255, 255, 0.06);
            color: #e7eef9;
        }
        [data-testid="stSidebar"] [data-testid="stButton"] button:hover {
            border-color: rgba(96, 165, 250, 0.8);
            color: #ffffff;
        }

        .eyebrow, .chart-eyebrow {
            color: #64748b;
            font-size: 0.68rem;
            font-weight: 750;
            letter-spacing: 0.13em;
            margin-bottom: 0.25rem;
        }
        .period-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.55rem;
            margin-top: 0.1rem;
            padding: 0.72rem 0.9rem;
            border: 1px solid #dce5f0;
            border-radius: 0.8rem;
            background: #ffffff;
        }
        .period-badge span {
            color: #718096;
            font-size: 0.6rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            white-space: nowrap;
        }
        .period-badge strong {
            color: #1d4ed8;
            font-size: 1.05rem;
            white-space: nowrap;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-color: #e4eaf2;
            border-radius: 1rem;
            background: var(--surface);
            box-shadow: 0 4px 16px rgba(20, 40, 70, 0.035);
        }
        .kpi-accent {
            width: 2.2rem;
            height: 0.22rem;
            margin-bottom: 0.55rem;
            border-radius: 1rem;
            background: linear-gradient(90deg, var(--blue-500), #7db2ff);
        }
        [data-testid="stMetricLabel"] p {
            color: #65748b;
            font-size: 0.82rem;
            font-weight: 600;
        }
        [data-testid="stMetricValue"] {
            color: var(--ink-900);
            font-size: 1.35rem;
            font-weight: 750;
        }
        [data-testid="stChatMessage"] {
            border: 1px solid #e4eaf2;
            border-radius: 1rem;
            background: #ffffff;
        }
        .insight-card {
            --insight-accent: #3b82f6;
            min-height: 11rem;
            height: 100%;
            padding: 1.1rem 1.2rem;
            border: 1px solid #e4eaf2;
            border-left: 4px solid var(--insight-accent);
            border-radius: 0.95rem;
            background: linear-gradient(180deg, #ffffff, #fbfdff);
            box-shadow: 0 4px 16px rgba(20, 40, 70, 0.035);
        }
        .insight-card.tone-green {
            --insight-accent: #10b981;
            background: linear-gradient(180deg, #ffffff, #f8fdfb);
        }
        .insight-card.tone-amber {
            --insight-accent: #d97706;
            background: linear-gradient(180deg, #ffffff, #fffdf8);
        }
        .insight-category {
            color: var(--insight-accent);
            font-size: 0.65rem;
            font-weight: 750;
            letter-spacing: 0.11em;
        }
        .insight-title {
            margin: 0.6rem 0 0.45rem;
            color: var(--ink-900);
            font-size: 1rem;
            font-weight: 700;
            line-height: 1.35;
        }
        .insight-body {
            margin: 0;
            color: #53647b;
            font-size: 0.9rem;
            line-height: 1.55;
        }
        .insight-source {
            margin-top: 0.85rem;
            color: #748197;
            font-size: 0.73rem;
            line-height: 1.4;
            overflow-wrap: anywhere;
        }

        @media (max-width: 768px) {
            .block-container {
                padding: 1.25rem 1rem 2rem;
            }
            .period-badge {
                margin-top: 0;
            }
            [data-testid="stSidebar"] {
                min-width: min(82vw, 17rem);
                max-width: min(82vw, 17rem);
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Render the Mini FinSight dashboard and section navigation."""
    st.set_page_config(
        page_title="Mini FinSight",
        page_icon="📈",
        layout="wide",
    )
    _apply_styles()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.markdown(
            """
            <div class="brand-lockup">
                <div class="brand-symbol">M</div>
                <div>
                    <div class="brand-name">Mini FinSight</div>
                    <div class="brand-tagline">FINANCIAL INTELLIGENCE</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()
        st.markdown(
            '<div class="sidebar-section-label">WORKSPACE</div>',
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigation",
            options=["Dashboard", "AI Analyst", "Reports"],
            format_func=lambda option: {
                "Dashboard": "◈   Dashboard",
                "AI Analyst": "✦   AI Analyst",
                "Reports": "▤   Reports",
            }[option],
            key="active_page",
            label_visibility="collapsed",
        )

        st.divider()
        st.caption("Reporting period · FY2024")
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if page == "Dashboard":
        _render_dashboard()
    elif page == "AI Analyst":
        _render_ai_analyst()
    else:
        _render_reports()


if __name__ == "__main__":
    main()
