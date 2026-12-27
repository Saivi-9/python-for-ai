# helpers.py
from typing import Dict, List, Union


def calculate_total(quantity: Union[int, float], price: Union[int, float]) -> float:
    """Calculate total for a single item with non-negative input validation."""
    if quantity < 0 or price < 0:
        raise ValueError("quantity and price must be non-negative")
    return round(float(quantity * price), 2)


def format_currency(amount: Union[int, float]) -> str:
    """Format number as currency."""
    return f"${amount:,.2f}"


def apply_discount(amount: Union[int, float], discount_pct: float) -> float:
    """Apply a percentage discount in [0.0, 100.0] to a non-negative amount."""
    if amount < 0:
        raise ValueError("amount must be non-negative")
    if discount_pct < 0.0 or discount_pct > 100.0:
        raise ValueError("discount_pct must be between 0.0 and 100.0")
    return round(float(amount) * (1.0 - discount_pct / 100.0), 2)



def summarize_sales_records(records: List[Dict[str, Union[int, float, str]]]) -> Dict[str, object]:
    """Aggregate grand total, total units, average order value, and top product by revenue."""
    if not records:
        return {
            "grand_total": 0.0,
            "total_units": 0,
            "average_order_value": 0.0,
            "top_product": None,
        }

    grand_total = 0.0
    total_units = 0
    best_product = None
    best_revenue = -1.0

    for row in records:
        qty = int(row.get("quantity", 0))
        price = float(row.get("price", 0.0))
        rev = calculate_total(qty, price)
        grand_total += rev
        total_units += qty
        if rev > best_revenue:
            best_revenue = rev
            best_product = str(row.get("product", ""))

    return {
        "grand_total": round(grand_total, 2),
        "total_units": total_units,
        "average_order_value": round(grand_total / len(records), 2),
        "top_product": best_product,
    }


def apply_bulk_discount(
    total: Union[int, float],
    quantity: int,
    threshold_qty: int = 10,
    discount_pct: float = 10.0,
) -> float:
    """Apply a percentage discount when order quantity meets or exceeds threshold_qty."""
    if total < 0 or quantity < 0:
        raise ValueError("total and quantity must be non-negative")
    if not (0.0 <= discount_pct <= 100.0):
        raise ValueError("discount_pct must be between 0 and 100")
    if quantity >= threshold_qty:
        return round(float(total) * (1.0 - discount_pct / 100.0), 2)
    return round(float(total), 2)


def calculate_tax_and_grand_total(
    subtotal: Union[int, float],
    tax_rate_pct: float = 18.0,
) -> Dict[str, float]:
    """Compute sales tax amount and grand total for a non-negative subtotal and tax rate percentage."""
    if subtotal < 0:
        raise ValueError("subtotal must be non-negative")
    if tax_rate_pct < 0.0 or tax_rate_pct > 100.0:
        raise ValueError("tax_rate_pct must be between 0.0 and 100.0")
    sub = round(float(subtotal), 2)
    tax = round(sub * (tax_rate_pct / 100.0), 2)
    return {
        "subtotal": sub,
        "tax_amount": tax,
        "grand_total": round(sub + tax, 2),
    }


def calculate_profit_margin(
    revenue: Union[int, float],
    cost: Union[int, float],
) -> Dict[str, float]:
    """Compute net profit and gross profit margin percentage for non-negative revenue and cost."""
    if revenue < 0 or cost < 0:
        raise ValueError("revenue and cost must be non-negative")
    rev = round(float(revenue), 2)
    cst = round(float(cost), 2)
    net_profit = round(rev - cst, 2)
    margin_pct = round((net_profit / rev) * 100.0, 2) if rev > 0 else 0.0
    return {
        "revenue": rev,
        "cost": cst,
        "net_profit": net_profit,
        "margin_pct": margin_pct,
    }


def calculate_return_on_investment(
    gain_from_investment: Union[int, float],
    cost_of_investment: Union[int, float],
) -> Dict[str, float]:
    """Compute net return and Return on Investment (ROI) percentage for a positive investment cost."""
    if cost_of_investment <= 0:
        raise ValueError("cost_of_investment must be positive")
    if gain_from_investment < 0:
        raise ValueError("gain_from_investment must be non-negative")
    gain = round(float(gain_from_investment), 2)
    cost = round(float(cost_of_investment), 2)
    net_return = round(gain - cost, 2)
    roi_pct = round((net_return / cost) * 100.0, 2)
    return {
        "gain": gain,
        "cost": cost,
        "net_return": net_return,
        "roi_pct": roi_pct,
    }


def calculate_compound_annual_growth_rate(
    beginning_value: Union[int, float],
    ending_value: Union[int, float],
    years: Union[int, float],
) -> float:
    """Compute Compound Annual Growth Rate (CAGR) as a percentage over a positive number of years."""
    if beginning_value <= 0 or ending_value < 0 or years <= 0:
        raise ValueError("beginning_value and years must be positive, and ending_value non-negative")
    cagr = ((float(ending_value) / float(beginning_value)) ** (1.0 / float(years))) - 1.0
    return round(cagr * 100.0, 2)


def calculate_break_even_units(
    fixed_costs: Union[int, float],
    unit_price: Union[int, float],
    unit_variable_cost: Union[int, float],
) -> int:
    """Compute ceiling break-even unit volume given fixed costs, unit price, and unit variable cost."""
    if fixed_costs < 0 or unit_price <= 0 or unit_variable_cost < 0:
        raise ValueError("fixed_costs and unit_variable_cost must be non-negative and unit_price positive")
    contribution_margin = float(unit_price) - float(unit_variable_cost)
    if contribution_margin <= 0:
        raise ValueError("unit_price must exceed unit_variable_cost")
    raw_units = float(fixed_costs) / contribution_margin
    whole_units = int(raw_units)
    return whole_units if raw_units == whole_units else whole_units + 1


def calculate_markup_percentage(
    cost: Union[int, float],
    selling_price: Union[int, float],
) -> float:
    """Compute markup percentage ((selling_price - cost) / cost * 100) for a positive unit cost."""
    if cost <= 0 or selling_price < 0:
        raise ValueError("cost must be positive and selling_price non-negative")
    return round(((float(selling_price) - float(cost)) / float(cost)) * 100.0, 2)


def calculate_unit_contribution_margin(
    unit_price: Union[int, float],
    unit_variable_cost: Union[int, float],
) -> Dict[str, float]:
    """Compute unit contribution margin and contribution margin ratio (%) for a positive unit price."""
    if unit_price <= 0 or unit_variable_cost < 0:
        raise ValueError("unit_price must be positive and unit_variable_cost non-negative")
    price = round(float(unit_price), 2)
    var_cost = round(float(unit_variable_cost), 2)
    margin = round(price - var_cost, 2)
    ratio_pct = round((margin / price) * 100.0, 2)
    return {
        "unit_price": price,
        "unit_variable_cost": var_cost,
        "contribution_margin": margin,
        "contribution_margin_ratio_pct": ratio_pct,
    }


def calculate_selling_price_for_target_margin(
    cost: Union[int, float],
    target_margin_pct: float,
) -> float:
    """Compute selling price needed to achieve target gross margin % in [0.0, 100.0)."""
    if cost < 0:
        raise ValueError("cost must be non-negative")
    if target_margin_pct < 0.0 or target_margin_pct >= 100.0:
        raise ValueError("target_margin_pct must be in [0.0, 100.0)")
    margin_fraction = float(target_margin_pct) / 100.0
    return round(float(cost) / (1.0 - margin_fraction), 2)


def calculate_discounted_profit_margin(
    unit_price: Union[int, float],
    unit_cost: Union[int, float],
    discount_pct: float = 0.0,
) -> Dict[str, float]:
    """Compute discounted selling price, net unit profit, and realized margin % after discount."""
    if unit_price <= 0 or unit_cost < 0:
        raise ValueError("unit_price must be positive and unit_cost non-negative")
    if discount_pct < 0.0 or discount_pct >= 100.0:
        raise ValueError("discount_pct must be in [0.0, 100.0)")
    discounted_price = round(float(unit_price) * (1.0 - float(discount_pct) / 100.0), 2)
    net_profit = round(discounted_price - float(unit_cost), 2)
    margin_pct = round((net_profit / discounted_price) * 100.0, 2) if discounted_price > 0 else 0.0
    return {
        "discounted_price": discounted_price,
        "net_profit": net_profit,
        "margin_pct": margin_pct,
    }


def calculate_gross_margin_roi(
    gross_margin_dollars: Union[int, float],
    average_inventory_cost: Union[int, float],
) -> Dict[str, float]:
    """Compute Gross Margin Return on Investment (GMROI) ratio and percentage."""
    if average_inventory_cost <= 0:
        raise ValueError("average_inventory_cost must be positive")
    gm = round(float(gross_margin_dollars), 2)
    inv_cost = round(float(average_inventory_cost), 2)
    gmroi_ratio = round(float(gross_margin_dollars) / float(average_inventory_cost), 2)
    gmroi_pct = round((float(gross_margin_dollars) / float(average_inventory_cost)) * 100.0, 2)
    return {
        "gross_margin_dollars": gm,
        "average_inventory_cost": inv_cost,
        "gmroi_ratio": gmroi_ratio,
        "gmroi_pct": gmroi_pct,
    }


def calculate_net_revenue_after_returns(
    gross_revenue: Union[int, float],
    returns_amount: Union[int, float],
    discounts_amount: Union[int, float] = 0.0,
) -> Dict[str, float]:
    """Compute net revenue, total deductions, and return rate % from gross sales figures."""
    if gross_revenue < 0 or returns_amount < 0 or discounts_amount < 0:
        raise ValueError("gross_revenue, returns_amount, and discounts_amount must be non-negative")
    gross = round(float(gross_revenue), 2)
    returns = round(float(returns_amount), 2)
    discounts = round(float(discounts_amount), 2)
    deductions = round(returns + discounts, 2)
    if deductions > gross:
        raise ValueError("Total returns and discounts cannot exceed gross_revenue")
    net_rev = round(gross - deductions, 2)
    return_rate_pct = round((returns / gross) * 100.0, 2) if gross > 0 else 0.0
    return {
        "gross_revenue": gross,
        "total_deductions": deductions,
        "net_revenue": net_rev,
        "return_rate_pct": return_rate_pct,
    }


def calculate_customer_lifetime_value(
    average_order_value: Union[int, float],
    purchase_frequency_per_year: Union[int, float],
    retention_years: Union[int, float],
    gross_margin_pct: float = 100.0,
) -> Dict[str, float]:
    """Compute annual customer revenue, gross CLV, and gross-margin-adjusted CLV."""
    if average_order_value < 0 or purchase_frequency_per_year < 0 or retention_years < 0:
        raise ValueError("average_order_value, purchase_frequency_per_year, and retention_years must be non-negative")
    if gross_margin_pct < 0.0 or gross_margin_pct > 100.0:
        raise ValueError("gross_margin_pct must be between 0.0 and 100.0")
    annual_rev = round(float(average_order_value) * float(purchase_frequency_per_year), 2)
    gross_clv = round(annual_rev * float(retention_years), 2)
    margin_clv = round(gross_clv * (float(gross_margin_pct) / 100.0), 2)
    return {
        "annual_revenue": annual_rev,
        "gross_clv": gross_clv,
        "margin_adjusted_clv": margin_clv,
    }


def calculate_cac_payback_months(
    customer_acquisition_cost: Union[int, float],
    monthly_revenue_per_customer: Union[int, float],
    gross_margin_pct: float = 100.0,
) -> float:
    """Compute CAC payback period in months given monthly revenue per customer and gross margin %."""
    if customer_acquisition_cost < 0:
        raise ValueError("customer_acquisition_cost must be non-negative")
    if monthly_revenue_per_customer <= 0:
        raise ValueError("monthly_revenue_per_customer must be positive")
    if gross_margin_pct <= 0.0 or gross_margin_pct > 100.0:
        raise ValueError("gross_margin_pct must be in (0.0, 100.0]")
    monthly_gross_profit = float(monthly_revenue_per_customer) * (float(gross_margin_pct) / 100.0)
    return round(float(customer_acquisition_cost) / monthly_gross_profit, 2)


def calculate_net_revenue_retention(
    starting_mrr: Union[int, float],
    expansion_mrr: Union[int, float] = 0.0,
    contraction_mrr: Union[int, float] = 0.0,
    churned_mrr: Union[int, float] = 0.0,
) -> Dict[str, float]:
    """Compute ending MRR, Gross Revenue Retention (GRR %), and Net Revenue Retention (NRR %)."""
    if starting_mrr <= 0:
        raise ValueError("starting_mrr must be positive")
    if expansion_mrr < 0 or contraction_mrr < 0 or churned_mrr < 0:
        raise ValueError("expansion_mrr, contraction_mrr, and churned_mrr must be non-negative")
    start = round(float(starting_mrr), 2)
    expansion = round(float(expansion_mrr), 2)
    contraction = round(float(contraction_mrr), 2)
    churned = round(float(churned_mrr), 2)
    if contraction + churned > start:
        raise ValueError("contraction_mrr + churned_mrr cannot exceed starting_mrr")

    ending = round(start + expansion - contraction - churned, 2)
    net_expansion = round(ending - start, 2)
    grr_pct = round(((start - contraction - churned) / start) * 100.0, 2)
    nrr_pct = round((ending / start) * 100.0, 2)
    return {
        "starting_mrr": start,
        "ending_mrr": ending,
        "net_expansion_mrr": net_expansion,
        "grr_pct": grr_pct,
        "nrr_pct": nrr_pct,
    }


def calculate_ltv_to_cac_ratio(
    customer_lifetime_value: Union[int, float],
    customer_acquisition_cost: Union[int, float],
) -> Dict[str, Union[float, str]]:
    """Compute the LTV:CAC ratio and classify SaaS unit-economics health."""
    if customer_lifetime_value < 0:
        raise ValueError("customer_lifetime_value must be non-negative")
    if customer_acquisition_cost <= 0:
        raise ValueError("customer_acquisition_cost must be positive")

    ltv = round(float(customer_lifetime_value), 2)
    cac = round(float(customer_acquisition_cost), 2)
    ratio = round(ltv / cac, 2)

    if ratio >= 5.0:
        health = "UNDERINVESTING"
    elif ratio >= 3.0:
        health = "HEALTHY"
    elif ratio >= 1.0:
        health = "BORDERLINE"
    else:
        health = "UNSUSTAINABLE"

    return {
        "customer_lifetime_value": ltv,
        "customer_acquisition_cost": cac,
        "ltv_to_cac_ratio": ratio,
        "unit_economics_health": health,
    }


def calculate_saas_quick_ratio(
    new_mrr: Union[int, float],
    expansion_mrr: Union[int, float] = 0.0,
    contraction_mrr: Union[int, float] = 0.0,
    churned_mrr: Union[int, float] = 0.0,
) -> Dict[str, Union[float, str, None]]:
    """Compute the SaaS Quick Ratio = (New + Expansion MRR) / (Contraction + Churned MRR)."""
    if min(new_mrr, expansion_mrr, contraction_mrr, churned_mrr) < 0:
        raise ValueError("MRR components must be non-negative")

    gained = round(float(new_mrr) + float(expansion_mrr), 2)
    lost = round(float(contraction_mrr) + float(churned_mrr), 2)
    net_new = round(gained - lost, 2)

    if lost == 0.0:
        ratio = None
        efficiency = "ZERO_CHURN" if gained > 0.0 else "FLAT"
    else:
        ratio = round(gained / lost, 2)
        if ratio >= 4.0:
            efficiency = "HYPERGROWTH"
        elif ratio >= 2.0:
            efficiency = "HEALTHY"
        elif ratio >= 1.0:
            efficiency = "STRUGGLING"
        else:
            efficiency = "SHRINKING"

    return {
        "gained_mrr": gained,
        "lost_mrr": lost,
        "net_new_mrr": net_new,
        "quick_ratio": ratio,
        "growth_efficiency": efficiency,
    }


def calculate_burn_multiple(
    net_burn: Union[int, float],
    net_new_arr: Union[int, float],
) -> Dict[str, Union[float, str, None]]:
    """Compute the SaaS Burn Multiple = Net Burn / Net New ARR to assess capital efficiency."""
    if net_burn < 0:
        raise ValueError("net_burn must be non-negative")

    burn = round(float(net_burn), 2)
    arr = round(float(net_new_arr), 2)

    if burn == 0.0:
        multiple = 0.0
        rating = "PROFITABLE" if arr > 0.0 else "BREAKEVEN"
    elif arr <= 0.0:
        multiple = None
        rating = "UNSUSTAINABLE"
    else:
        multiple = round(burn / arr, 2)
        if multiple < 1.0:
            rating = "AMAZING"
        elif multiple <= 1.5:
            rating = "GREAT"
        elif multiple <= 2.0:
            rating = "GOOD"
        elif multiple <= 3.0:
            rating = "SUSPECT"
        else:
            rating = "BAD"

    return {
        "net_burn": burn,
        "net_new_arr": arr,
        "burn_multiple": multiple,
        "efficiency_rating": rating,
    }


def calculate_rule_of_40(
    revenue_growth_pct: Union[int, float],
    profit_margin_pct: Union[int, float],
) -> Dict[str, Union[float, bool, str]]:
    """Compute the SaaS Rule of 40 score (Revenue Growth % + Profit Margin %) and performance tier."""
    growth = round(float(revenue_growth_pct), 2)
    margin = round(float(profit_margin_pct), 2)
    score = round(growth + margin, 2)

    if score >= 60.0:
        tier = "ELITE"
    elif score >= 40.0:
        tier = "HEALTHY"
    elif score >= 20.0:
        tier = "BELOW_BENCHMARK"
    else:
        tier = "STRUGGLING"

    return {
        "revenue_growth_pct": growth,
        "profit_margin_pct": margin,
        "rule_of_40_score": score,
        "meets_rule_of_40": score >= 40.0,
        "performance_tier": tier,
    }


def calculate_magic_number(
    net_new_arr: Union[int, float],
    prior_quarter_sales_marketing_spend: Union[int, float],
) -> Dict[str, Union[float, str]]:
    """Compute the SaaS Magic Number = (Net New Quarterly ARR * 4) / Prior-Quarter S&M Spend."""
    spend = round(float(prior_quarter_sales_marketing_spend), 2)
    if spend <= 0.0:
        raise ValueError("prior_quarter_sales_marketing_spend must be positive")

    net_arr = round(float(net_new_arr), 2)
    magic_number = round((net_arr * 4.0) / spend, 2)

    if magic_number >= 1.0:
        efficiency = "EFFICIENT_SCALE"
    elif magic_number >= 0.75:
        efficiency = "HEALTHY"
    elif magic_number >= 0.5:
        efficiency = "MODERATE"
    else:
        efficiency = "INEFFICIENT"

    return {
        "net_new_arr": net_arr,
        "prior_quarter_sales_marketing_spend": spend,
        "magic_number": magic_number,
        "gtm_efficiency": efficiency,
    }


def calculate_arr_concentration_risk(
    customer_arrs: List[Union[int, float]],
    top_n: int = 1,
) -> Dict[str, Union[float, int, str]]:
    """Evaluate customer ARR revenue concentration via top-N share % and Herfindahl-Hirschman Index (HHI)."""
    if not customer_arrs:
        raise ValueError("customer_arrs must be non-empty")
    if top_n <= 0:
        raise ValueError("top_n must be positive")

    cleaned = [float(v) for v in customer_arrs]
    if any(v < 0.0 for v in cleaned):
        raise ValueError("customer_arrs values must be non-negative")

    total_arr = round(sum(cleaned), 2)
    if total_arr <= 0.0:
        raise ValueError("total ARR must be positive")

    sorted_desc = sorted(cleaned, reverse=True)
    effective_n = min(int(top_n), len(sorted_desc))
    top_n_arr = round(sum(sorted_desc[:effective_n]), 2)
    top_n_share_pct = round((top_n_arr / total_arr) * 100.0, 2)
    hhi = round(sum(((v / total_arr) * 100.0) ** 2 for v in sorted_desc), 2)

    if top_n_share_pct >= 50.0 or hhi >= 2500.0:
        risk_tier = "HIGH_CONCENTRATION"
    elif top_n_share_pct >= 25.0 or hhi >= 1500.0:
        risk_tier = "MODERATE_CONCENTRATION"
    else:
        risk_tier = "DIVERSIFIED"

    return {
        "customer_count": len(sorted_desc),
        "total_arr": total_arr,
        "top_n": effective_n,
        "top_n_arr": top_n_arr,
        "top_n_share_pct": top_n_share_pct,
        "hhi_index": hhi,
        "concentration_risk_tier": risk_tier,
    }


def calculate_cohort_expansion_velocity(
    starting_arr: Union[int, float],
    expansion_arr: Union[int, float],
    contraction_arr: Union[int, float] = 0.0,
    churned_arr: Union[int, float] = 0.0,
) -> Dict[str, Union[float, str]]:
    """Measure net cohort ARR expansion velocity %, gross expansion rate %, and retention posture."""
    start = round(float(starting_arr), 2)
    if start <= 0.0:
        raise ValueError("starting_arr must be positive")
    if min(expansion_arr, contraction_arr, churned_arr) < 0:
        raise ValueError("expansion, contraction, and churned ARR must be non-negative")

    exp = round(float(expansion_arr), 2)
    cont = round(float(contraction_arr), 2)
    churn = round(float(churned_arr), 2)
    if cont + churn > start:
        raise ValueError("contraction_arr + churned_arr cannot exceed starting_arr")

    net_expansion = round(exp - cont - churn, 2)
    ending = round(start + net_expansion, 2)
    gross_expansion_pct = round((exp / start) * 100.0, 2)
    net_expansion_pct = round((net_expansion / start) * 100.0, 2)

    if net_expansion_pct >= 20.0:
        posture = "COMPOUNDING_EXPANSION"
    elif net_expansion_pct > 0.0:
        posture = "POSITIVE_NET_EXPANSION"
    elif net_expansion_pct == 0.0:
        posture = "FLAT_RETENTION"
    else:
        posture = "NET_CONTRACTION"

    return {
        "starting_arr": start,
        "ending_arr": ending,
        "net_expansion_arr": net_expansion,
        "gross_expansion_rate_pct": gross_expansion_pct,
        "net_expansion_velocity_pct": net_expansion_pct,
        "cohort_retention_posture": posture,
    }


def calculate_sales_velocity(
    qualified_opportunities: int,
    avg_deal_value: Union[int, float],
    win_rate_pct: Union[int, float],
    sales_cycle_days: Union[int, float],
) -> Dict[str, Union[float, int, str]]:
    """Compute daily and monthly pipeline sales velocity from opportunity count, ACV, win rate %, and cycle length."""
    if qualified_opportunities < 0:
        raise ValueError("qualified_opportunities must be non-negative")
    acv = float(avg_deal_value)
    win_pct = float(win_rate_pct)
    cycle = float(sales_cycle_days)
    if acv < 0.0:
        raise ValueError("avg_deal_value must be non-negative")
    if not (0.0 <= win_pct <= 100.0):
        raise ValueError("win_rate_pct must be between 0 and 100")
    if cycle <= 0.0:
        raise ValueError("sales_cycle_days must be positive")

    daily_velocity = round((qualified_opportunities * acv * (win_pct / 100.0)) / cycle, 2)
    monthly_velocity = round(daily_velocity * 30.0, 2)
    weighted_pipeline = round(qualified_opportunities * acv * (win_pct / 100.0), 2)

    if daily_velocity >= 2_500.0:
        tier = "HIGH_VELOCITY"
    elif daily_velocity >= 750.0:
        tier = "STEADY_VELOCITY"
    elif daily_velocity > 0.0:
        tier = "DEVELOPING_VELOCITY"
    else:
        tier = "IDLE_PIPELINE"

    return {
        "qualified_opportunities": qualified_opportunities,
        "weighted_pipeline_value": weighted_pipeline,
        "daily_sales_velocity": daily_velocity,
        "monthly_sales_velocity": monthly_velocity,
        "velocity_tier": tier,
    }


def calculate_pipeline_coverage_ratio(
    open_pipeline_value: Union[int, float],
    remaining_quota: Union[int, float],
    historical_win_rate_pct: Union[int, float] = 25.0,
) -> Dict[str, Union[float, bool, str]]:
    """Compute open pipeline coverage multiple against remaining quota and expected win-rate coverage."""
    pipeline = round(float(open_pipeline_value), 2)
    quota = round(float(remaining_quota), 2)
    win_pct = float(historical_win_rate_pct)
    if pipeline < 0.0:
        raise ValueError("open_pipeline_value must be non-negative")
    if quota <= 0.0:
        raise ValueError("remaining_quota must be positive")
    if not (0.0 < win_pct <= 100.0):
        raise ValueError("historical_win_rate_pct must be in (0, 100]")

    coverage_ratio = round(pipeline / quota, 2)
    required_ratio = round(100.0 / win_pct, 2)
    expected_bookings = round(pipeline * (win_pct / 100.0), 2)
    expected_attainment_pct = round((expected_bookings / quota) * 100.0, 2)

    if coverage_ratio >= required_ratio * 1.2:
        health = "SURPLUS_COVERAGE"
    elif coverage_ratio >= required_ratio:
        health = "HEALTHY_COVERAGE"
    elif coverage_ratio >= required_ratio * 0.7:
        health = "TIGHT_COVERAGE"
    else:
        health = "COVERAGE_DEFICIT"

    return {
        "open_pipeline_value": pipeline,
        "remaining_quota": quota,
        "coverage_ratio": coverage_ratio,
        "required_coverage_ratio": required_ratio,
        "expected_bookings": expected_bookings,
        "expected_quota_attainment_pct": expected_attainment_pct,
        "meets_required_coverage": coverage_ratio >= required_ratio,
        "coverage_health": health,
    }





