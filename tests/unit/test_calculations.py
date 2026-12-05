import pytest

from calculations import (
    absolute_revenue_difference,
    compare_net_profit_margins,
    net_profit_growth_percentage,
    net_profit_margin_percentage,
    revenue_growth_percentage,
)


def test_alpha_traders_revenue_growth_from_report_figures() -> None:
    growth = revenue_growth_percentage(previous_revenue=400, current_revenue=480)

    assert growth == pytest.approx(20.0)


def test_net_profit_growth_from_report_figures() -> None:
    alpha_growth = net_profit_growth_percentage(
        previous_net_profit=50,
        current_net_profit=48,
    )
    beta_growth = net_profit_growth_percentage(
        previous_net_profit=25,
        current_net_profit=36,
    )

    assert alpha_growth == pytest.approx(-4.0)
    assert beta_growth == pytest.approx(44.0)


def test_net_profit_growth_supports_current_period_loss() -> None:
    assert net_profit_growth_percentage(10, -5) == pytest.approx(-150.0)


def test_absolute_revenue_difference_from_fy2024_report_figures() -> None:
    difference = absolute_revenue_difference(revenue_a=480, revenue_b=300)

    assert difference == pytest.approx(180.0)


def test_absolute_revenue_difference_is_order_independent() -> None:
    assert absolute_revenue_difference(300, 480) == pytest.approx(180.0)
    assert absolute_revenue_difference(300, 300) == 0


def test_company_margins_from_fy2024_report_figures() -> None:
    alpha_margin = net_profit_margin_percentage(net_profit=48, revenue=480)
    beta_margin = net_profit_margin_percentage(net_profit=36, revenue=300)

    assert alpha_margin == pytest.approx(10.0)
    assert beta_margin == pytest.approx(12.0)


def test_beta_foods_has_higher_fy2024_margin() -> None:
    comparison = compare_net_profit_margins(
        company_a="Alpha Traders",
        net_profit_a=48,
        revenue_a=480,
        company_b="Beta Foods",
        net_profit_b=36,
        revenue_b=300,
    )

    assert comparison.higher_margin_company == "Beta Foods"
    assert comparison.company_a_margin_percentage == pytest.approx(10.0)
    assert comparison.company_b_margin_percentage == pytest.approx(12.0)


@pytest.mark.parametrize(
    ("function", "arguments"),
    [
        (absolute_revenue_difference, (None, 300)),
        (absolute_revenue_difference, (-1, 300)),
        (absolute_revenue_difference, (300, float("nan"))),
        (revenue_growth_percentage, (None, 480)),
        (revenue_growth_percentage, (0, 480)),
        (revenue_growth_percentage, (400, -1)),
        (revenue_growth_percentage, (400, float("nan"))),
        (net_profit_growth_percentage, (None, 48)),
        (net_profit_growth_percentage, (0, 48)),
        (net_profit_growth_percentage, (25, float("nan"))),
        (net_profit_margin_percentage, (48, None)),
        (net_profit_margin_percentage, (48, 0)),
        (net_profit_margin_percentage, (float("inf"), 480)),
        (net_profit_margin_percentage, ("48", 480)),
    ],
)
def test_calculations_reject_invalid_inputs(function, arguments) -> None:
    with pytest.raises(ValueError):
        function(*arguments)


def test_revenue_falling_to_zero_is_a_100_percent_decline() -> None:
    assert revenue_growth_percentage(previous_revenue=400, current_revenue=0) == -100


def test_negative_profit_is_a_valid_negative_margin() -> None:
    assert net_profit_margin_percentage(net_profit=-12, revenue=300) == pytest.approx(-4)


def test_equal_margins_have_no_higher_margin_company() -> None:
    comparison = compare_net_profit_margins(
        company_a="Alpha Traders",
        net_profit_a=48,
        revenue_a=480,
        company_b="Equal Margin Ltd",
        net_profit_b=30,
        revenue_b=300,
    )

    assert comparison.higher_margin_company is None


def test_margin_comparison_rejects_empty_company_name() -> None:
    with pytest.raises(ValueError, match="company_a"):
        compare_net_profit_margins("", 48, 480, "Beta Foods", 36, 300)
