"""Pure-Python financial calculations used by Mini FinSight."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class MarginComparison:
    """Net profit margins and the company with the higher margin, if any."""

    company_a: str
    company_a_margin_percentage: float
    company_b: str
    company_b_margin_percentage: float
    higher_margin_company: str | None


def _finite_number(value: int | float | None, name: str) -> float:
    """Validate a numeric input and return it as a finite float."""
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")

    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be a finite number") from error

    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def revenue_growth_percentage(
    previous_revenue: int | float | None,
    current_revenue: int | float | None,
) -> float:
    """Calculate revenue growth from a previous period to the current period.

    Revenues must be finite and non-negative. Previous revenue must be greater
    than zero because it is the denominator of the growth calculation.
    """
    previous = _finite_number(previous_revenue, "previous_revenue")
    current = _finite_number(current_revenue, "current_revenue")

    if previous <= 0:
        raise ValueError("previous_revenue must be greater than zero")
    if current < 0:
        raise ValueError("current_revenue must not be negative")

    return _percentage_change(previous, current)


def net_profit_growth_percentage(
    previous_net_profit: int | float | None,
    current_net_profit: int | float | None,
) -> float:
    """Calculate net profit percentage change between two periods.

    Previous net profit must be positive so the percentage change has a
    meaningful denominator. Current net profit may be negative to represent a
    loss.
    """
    previous = _finite_number(previous_net_profit, "previous_net_profit")
    current = _finite_number(current_net_profit, "current_net_profit")

    if previous <= 0:
        raise ValueError("previous_net_profit must be greater than zero")

    return _percentage_change(previous, current)


def absolute_revenue_difference(
    revenue_a: int | float | None,
    revenue_b: int | float | None,
) -> float:
    """Calculate the absolute difference between two non-negative revenues."""
    first_revenue = _finite_number(revenue_a, "revenue_a")
    second_revenue = _finite_number(revenue_b, "revenue_b")

    if first_revenue < 0:
        raise ValueError("revenue_a must not be negative")
    if second_revenue < 0:
        raise ValueError("revenue_b must not be negative")

    return abs(first_revenue - second_revenue)


def net_profit_margin_percentage(
    net_profit: int | float | None,
    revenue: int | float | None,
) -> float:
    """Calculate net profit as a percentage of revenue.

    Net profit may be negative to represent a loss. Revenue must be finite and
    greater than zero.
    """
    profit_value = _finite_number(net_profit, "net_profit")
    revenue_value = _finite_number(revenue, "revenue")

    if revenue_value <= 0:
        raise ValueError("revenue must be greater than zero")

    return profit_value / revenue_value * 100


def compare_net_profit_margins(
    company_a: str,
    net_profit_a: int | float | None,
    revenue_a: int | float | None,
    company_b: str,
    net_profit_b: int | float | None,
    revenue_b: int | float | None,
) -> MarginComparison:
    """Calculate and compare two companies' net profit margins.

    ``higher_margin_company`` is ``None`` when the calculated margins are
    equal.
    """
    company_a = _validated_company_name(company_a, "company_a")
    company_b = _validated_company_name(company_b, "company_b")
    margin_a = net_profit_margin_percentage(net_profit_a, revenue_a)
    margin_b = net_profit_margin_percentage(net_profit_b, revenue_b)

    if margin_a > margin_b:
        higher_margin_company = company_a
    elif margin_b > margin_a:
        higher_margin_company = company_b
    else:
        higher_margin_company = None

    return MarginComparison(
        company_a=company_a,
        company_a_margin_percentage=margin_a,
        company_b=company_b,
        company_b_margin_percentage=margin_b,
        higher_margin_company=higher_margin_company,
    )


def _validated_company_name(value: str, name: str) -> str:
    """Return a non-empty, trimmed company name."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _percentage_change(previous: float, current: float) -> float:
    """Calculate percentage change using an already-validated positive base."""
    return (current - previous) / previous * 100
