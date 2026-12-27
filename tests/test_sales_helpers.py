import pytest
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "data" / "sales-analysis"))

from helpers import (
    apply_bulk_discount,
    apply_discount,
    calculate_break_even_units,
    calculate_arr_concentration_risk,
    calculate_burn_multiple,
    calculate_cac_payback_months,
    calculate_cohort_expansion_velocity,
    calculate_compound_annual_growth_rate,
    calculate_customer_lifetime_value,
    calculate_discounted_profit_margin,
    calculate_gross_margin_roi,
    calculate_ltv_to_cac_ratio,
    calculate_magic_number,
    calculate_markup_percentage,
    calculate_net_revenue_after_returns,
    calculate_net_revenue_retention,
    calculate_pipeline_coverage_ratio,
    calculate_profit_margin,
    calculate_return_on_investment,
    calculate_rule_of_40,
    calculate_saas_quick_ratio,
    calculate_sales_velocity,
    calculate_selling_price_for_target_margin,
    calculate_tax_and_grand_total,
    calculate_total,
    calculate_unit_contribution_margin,
    format_currency,
    summarize_sales_records,
)
from leetcode import (
    analyze_student_grades,
    binary_cross_entropy_1d,
    brier_score_1d,
    celu_1d,
    chebyshev_distance_1d,
    cosine_annealing_lr,
    cosine_distance_1d,
    cosine_similarity_1d,
    cross_entropy_1d,
    dice_coefficient_sets,
    dice_loss_1d,
    dot_product_1d,
    elu_1d,
    euclidean_distance_1d,
    filter_negative_numbers,
    find_largest_without_max,
    focal_loss_1d,
    gelu_1d,
    gini_impurity_1d,
    hard_sigmoid_1d,
    hard_swish_1d,
    hard_tanh_1d,
    hinge_loss_1d,
    huber_loss_1d,
    jaccard_similarity_sets,
    jensen_shannon_divergence_1d,
    kl_divergence_1d,
    layer_norm_1d,
    leaky_relu_1d,
    log_cosh_loss_1d,
    log_sigmoid_1d,
    log_softmax_1d,
    manhattan_distance_1d,
    max_customer_wealth,
    mean_absolute_error,
    min_max_normalize,
    mish_1d,
    moving_average,
    multiply,
    pearson_correlation_1d,
    relu_1d,
    relu6_1d,
    rms_norm_1d,
    root_mean_squared_error,
    running_sum_1d,
    selu_1d,
    shannon_entropy_1d,
    sigmoid_1d,
    softmax_1d,
    softplus_1d,
    softsign_1d,
    squared_hinge_loss_1d,
    swish_1d,
    tanh_1d,
    tversky_loss_1d,
    two_sum_indices,
    z_score_standardize,
)


def test_calculate_total():
    assert calculate_total(3, 19.99) == 59.97
    assert calculate_total(0, 100.0) == 0.0


def test_format_currency():
    assert format_currency(1234.5) == "$1,234.50"
    assert format_currency(0) == "$0.00"


def test_leetcode_algorithms():
    assert running_sum_1d([1, 4, 6, 8, 11, 16]) == [1, 5, 11, 19, 30, 46]
    assert max_customer_wealth([[2, 8], [5, 5], [1, 20]]) == 21
    assert filter_negative_numbers([-3, 7, 0, 15, -8, 9, 2]) == [-3, -8]
    assert find_largest_without_max([12, 7, 25, 3, 18, 40, 9]) == 40
    assert multiply(6, 7) == 42

    grades = [
        [85, 90, 78],
        [60, 72, 68],
        [95, 88, 91],
        [70, 75, 80],
    ]
    summary = analyze_student_grades(grades)
    assert summary["totals"] == [253, 200, 274, 225]
    assert summary["best_student"] == 3
    assert summary["highest_total"] == 274

    assert min_max_normalize([10.0, 20.0, 30.0]) == [0.0, 0.5, 1.0]
    assert min_max_normalize([5.0, 5.0]) == [0.0, 0.0]
    assert two_sum_indices([2, 7, 11, 15], 9) == [0, 1]


def test_summarize_sales_records():
    records = [
        {"product": "Laptop", "quantity": 2, "price": 1200.0},
        {"product": "Mouse", "quantity": 5, "price": 25.0},
    ]
    summary = summarize_sales_records(records)
    assert summary["grand_total"] == 2525.0
    assert summary["total_units"] == 7
    assert summary["average_order_value"] == 1262.5
    assert summary["top_product"] == "Laptop"
    assert apply_discount(200.0, 15.0) == 170.0
    assert z_score_standardize([10.0, 20.0, 30.0]) == [-1.2247, 0.0, 1.2247]
    assert cosine_similarity_1d([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine_similarity_1d([1.0, 0.0], [0.0, 1.0]) == 0.0

    assert apply_bulk_discount(200.0, quantity=12, threshold_qty=10, discount_pct=15.0) == 170.0
    assert apply_bulk_discount(200.0, quantity=5, threshold_qty=10, discount_pct=15.0) == 200.0


def test_z_score_and_moving_average():
    z = z_score_standardize([10.0, 20.0, 30.0])
    assert z == [-1.2247, 0.0, 1.2247]
    assert z_score_standardize([4.0, 4.0]) == [0.0, 0.0]
    assert moving_average([2.0, 4.0, 6.0, 8.0, 10.0], window=3) == [4.0, 6.0, 8.0]


def test_softmax_mae_and_tax():
    probs = softmax_1d([1.0, 1.0, 1.0, 1.0])
    assert probs == [0.25, 0.25, 0.25, 0.25]
    assert mean_absolute_error([10.0, 20.0, 30.0], [12.0, 19.0, 27.0]) == 2.0

    tax_info = calculate_tax_and_grand_total(200.0, tax_rate_pct=18.0)
    assert tax_info["subtotal"] == 200.0
    assert tax_info["tax_amount"] == 36.0
    assert tax_info["grand_total"] == 236.0


def test_rmse_sigmoid_and_profit_margin():
    assert root_mean_squared_error([10.0, 20.0, 30.0], [10.0, 23.0, 34.0]) == 2.8868
    assert sigmoid_1d([0.0]) == [0.5]
    margin = calculate_profit_margin(500.0, 350.0)
    assert margin["net_profit"] == 150.0
    assert margin["margin_pct"] == 30.0


def test_relu_dot_product_and_roi():
    assert relu_1d([-3.5, 0.0, 2.25, -0.1, 7.0]) == [0.0, 0.0, 2.25, 0.0, 7.0]
    assert dot_product_1d([1.5, 2.0, 3.0], [4.0, 0.5, 2.0]) == 13.0
    roi = calculate_return_on_investment(1500.0, 1200.0)
    assert roi["net_return"] == 300.0
    assert roi["roi_pct"] == 25.0


def test_euclidean_distance_leaky_relu_and_cagr():
    assert euclidean_distance_1d([0.0, 0.0], [3.0, 4.0]) == 5.0
    assert leaky_relu_1d([-10.0, 0.0, 4.5], alpha=0.1) == [-1.0, 0.0, 4.5]
    assert calculate_compound_annual_growth_rate(1000.0, 1331.0, 3) == 10.0


def test_manhattan_distance_tanh_and_break_even():
    assert manhattan_distance_1d([1.0, 2.0, 3.0], [4.0, 0.0, 5.0]) == 7.0
    assert tanh_1d([0.0]) == [0.0]
    assert calculate_break_even_units(1000.0, unit_price=50.0, unit_variable_cost=30.0) == 50


def test_jaccard_similarity_elu_and_markup():
    assert jaccard_similarity_sets(["py", "cpp", "ts"], ["py", "ts", "rust"]) == 0.5
    assert elu_1d([0.0, 2.5], alpha=1.0) == [0.0, 2.5]
    assert calculate_markup_percentage(80.0, 120.0) == 50.0


def test_dice_swish_and_unit_contribution_margin():
    assert dice_coefficient_sets(["py", "cpp", "ts"], ["py", "ts", "rust"]) == 0.6667
    assert dice_coefficient_sets([], []) == 1.0
    assert swish_1d([0.0, 2.0], beta=1.0) == [0.0, 1.7616]
    ucm = calculate_unit_contribution_margin(unit_price=80.0, unit_variable_cost=52.0)
    assert ucm["contribution_margin"] == 28.0
    assert ucm["contribution_margin_ratio_pct"] == 35.0


def test_cosine_distance_gelu_and_target_margin():
    assert cosine_distance_1d([1.0, 0.0], [1.0, 0.0]) == 0.0
    assert cosine_distance_1d([1.0, 0.0], [0.0, 1.0]) == 1.0
    assert cosine_distance_1d([1.0, 0.0], [-1.0, 0.0]) == 2.0
    with pytest.raises(ValueError):
        cosine_distance_1d([0.0, 0.0], [1.0, 0.0])
    with pytest.raises(ValueError):
        cosine_distance_1d([1.0], [1.0, 2.0])

    assert gelu_1d([]) == []
    assert gelu_1d([-1.0, 0.0, 1.0]) == [-0.1587, 0.0, 0.8413]

    assert calculate_selling_price_for_target_margin(60.0, 25.0) == 80.0
    assert calculate_selling_price_for_target_margin(0.0, 20.0) == 0.0
    assert calculate_selling_price_for_target_margin(50.0, 0.0) == 50.0
    with pytest.raises(ValueError):
        calculate_selling_price_for_target_margin(-5.0, 20.0)
    with pytest.raises(ValueError):
        calculate_selling_price_for_target_margin(50.0, 100.0)


def test_chebyshev_mish_and_discounted_profit_margin():
    assert chebyshev_distance_1d([1.0, 5.0, -2.0], [4.0, 1.0, 0.0]) == 4.0
    with pytest.raises(ValueError):
        chebyshev_distance_1d([], [])
    with pytest.raises(ValueError):
        chebyshev_distance_1d([1.0], [1.0, 2.0])

    assert mish_1d([]) == []
    assert mish_1d([0.0, 1.0, -1.0, 25.0, -25.0]) == [0.0, 0.8651, -0.3034, 25.0, -0.0]

    margin = calculate_discounted_profit_margin(unit_price=100.0, unit_cost=60.0, discount_pct=20.0)
    assert margin["discounted_price"] == 80.0
    assert margin["net_profit"] == 20.0
    assert margin["margin_pct"] == 25.0
    with pytest.raises(ValueError):
        calculate_discounted_profit_margin(0.0, 10.0, 10.0)
    with pytest.raises(ValueError):
        calculate_discounted_profit_margin(100.0, 50.0, 100.0)


def test_kl_divergence_selu_and_gross_margin_roi():
    assert kl_divergence_1d([0.5, 0.5], [0.5, 0.5]) == 0.0
    assert kl_divergence_1d([0.5, 0.5], [0.25, 0.75]) == 0.1438
    assert kl_divergence_1d([0.0, 1.0], [0.5, 0.5]) == 0.6931
    with pytest.raises(ValueError):
        kl_divergence_1d([], [])
    with pytest.raises(ValueError):
        kl_divergence_1d([0.5, 0.5], [0.5])
    with pytest.raises(ValueError):
        kl_divergence_1d([-0.1, 1.1], [0.5, 0.5])
    with pytest.raises(ValueError):
        kl_divergence_1d([0.4, 0.4], [0.5, 0.5])
    with pytest.raises(ValueError):
        kl_divergence_1d([0.5, 0.5], [0.0, 1.0])

    assert selu_1d([]) == []
    assert selu_1d([-100.0, -1.0, 0.0, 1.0]) == [-1.7581, -1.1113, 0.0, 1.0507]

    gmroi = calculate_gross_margin_roi(gross_margin_dollars=18000.0, average_inventory_cost=6000.0)
    assert gmroi["gross_margin_dollars"] == 18000.0
    assert gmroi["average_inventory_cost"] == 6000.0
    assert gmroi["gmroi_ratio"] == 3.0
    assert gmroi["gmroi_pct"] == 300.0
    loss_gmroi = calculate_gross_margin_roi(-1500.0, 5000.0)
    assert loss_gmroi["gmroi_ratio"] == -0.3
    assert loss_gmroi["gmroi_pct"] == -30.0
    with pytest.raises(ValueError):
        calculate_gross_margin_roi(1000.0, 0.0)
    with pytest.raises(ValueError):
        calculate_gross_margin_roi(1000.0, -250.0)


def test_softplus_huber_and_net_revenue():
    assert softplus_1d([]) == []
    assert softplus_1d([0.0, 25.0, -25.0]) == [0.6931, 25.0, 0.0]

    assert huber_loss_1d([1.0, 2.0, 5.0], [1.0, 2.5, 2.0], delta=1.0) == 0.875
    with pytest.raises(ValueError):
        huber_loss_1d([], [])
    with pytest.raises(ValueError):
        huber_loss_1d([1.0], [1.0], delta=0.0)

    net = calculate_net_revenue_after_returns(1000.0, returns_amount=150.0, discounts_amount=50.0)
    assert net["gross_revenue"] == 1000.0
    assert net["total_deductions"] == 200.0
    assert net["net_revenue"] == 800.0
    assert net["return_rate_pct"] == 15.0
    with pytest.raises(ValueError):
        calculate_net_revenue_after_returns(100.0, returns_amount=80.0, discounts_amount=30.0)


def test_hard_swish_jsd_and_clv():
    assert hard_swish_1d([]) == []
    assert hard_swish_1d([-4.0, -3.0, 0.0, 3.0, 6.0]) == [-0.0, -0.0, 0.0, 3.0, 6.0]

    assert jensen_shannon_divergence_1d([0.5, 0.5], [0.5, 0.5]) == 0.0
    assert jensen_shannon_divergence_1d([1.0, 0.0], [0.0, 1.0]) == 0.6931
    with pytest.raises(ValueError):
        jensen_shannon_divergence_1d([0.5, 0.5], [0.5])
    with pytest.raises(ValueError):
        jensen_shannon_divergence_1d([0.3, 0.3], [0.5, 0.5])

    clv = calculate_customer_lifetime_value(120.0, 4.0, 3.0, gross_margin_pct=40.0)
    assert clv["annual_revenue"] == 480.0
    assert clv["gross_clv"] == 1440.0
    assert clv["margin_adjusted_clv"] == 576.0
    with pytest.raises(ValueError):
        calculate_customer_lifetime_value(-10.0, 2.0, 2.0)
    with pytest.raises(ValueError):
        calculate_customer_lifetime_value(50.0, 2.0, 2.0, gross_margin_pct=120.0)


def test_hard_sigmoid_brier_and_cac_payback():
    assert hard_sigmoid_1d([]) == []
    assert hard_sigmoid_1d([-4.0, -3.0, 0.0, 3.0, 5.0]) == [0.0, 0.0, 0.5, 1.0, 1.0]

    assert brier_score_1d([1, 0, 1, 0], [1.0, 0.0, 1.0, 0.0]) == 0.0
    assert brier_score_1d([1, 0], [0.8, 0.2]) == 0.04
    with pytest.raises(ValueError):
        brier_score_1d([], [])
    with pytest.raises(ValueError):
        brier_score_1d([2], [0.5])
    with pytest.raises(ValueError):
        brier_score_1d([1], [1.2])

    assert calculate_cac_payback_months(600.0, 100.0, gross_margin_pct=80.0) == 7.5
    assert calculate_cac_payback_months(0.0, 50.0, gross_margin_pct=50.0) == 0.0
    with pytest.raises(ValueError):
        calculate_cac_payback_months(-10.0, 50.0)
    with pytest.raises(ValueError):
        calculate_cac_payback_months(100.0, 0.0)
    with pytest.raises(ValueError):
        calculate_cac_payback_months(100.0, 50.0, gross_margin_pct=0.0)


def test_softsign_bce_and_nrr():
    assert softsign_1d([]) == []
    assert softsign_1d([-3.0, -1.0, 0.0, 1.0, 3.0]) == [-0.75, -0.5, 0.0, 0.5, 0.75]

    assert binary_cross_entropy_1d([1, 0], [1.0, 0.0]) == 0.0
    assert binary_cross_entropy_1d([1, 0], [0.8, 0.2]) == 0.2231
    with pytest.raises(ValueError):
        binary_cross_entropy_1d([], [])
    with pytest.raises(ValueError):
        binary_cross_entropy_1d([2], [0.5])
    with pytest.raises(ValueError):
        binary_cross_entropy_1d([1], [1.2])
    with pytest.raises(ValueError):
        binary_cross_entropy_1d([1], [0.5], eps=0.5)

    nrr = calculate_net_revenue_retention(
        10000.0,
        expansion_mrr=2000.0,
        contraction_mrr=500.0,
        churned_mrr=500.0,
    )
    assert nrr["starting_mrr"] == 10000.0
    assert nrr["ending_mrr"] == 11000.0
    assert nrr["net_expansion_mrr"] == 1000.0
    assert nrr["grr_pct"] == 90.0
    assert nrr["nrr_pct"] == 110.0

    with pytest.raises(ValueError):
        calculate_net_revenue_retention(0.0)
    with pytest.raises(ValueError):
        calculate_net_revenue_retention(1000.0, expansion_mrr=-50.0)
    with pytest.raises(ValueError):
        calculate_net_revenue_retention(1000.0, contraction_mrr=600.0, churned_mrr=500.0)


def test_relu6_log_cosh_and_ltv_cac():
    assert relu6_1d([]) == []
    assert relu6_1d([-2.5, 0.0, 3.25, 6.0, 9.5]) == [0.0, 0.0, 3.25, 6.0, 6.0]

    assert log_cosh_loss_1d([1.0, 2.0], [1.0, 2.0]) == 0.0
    assert log_cosh_loss_1d([0.0, 1.0], [1.0, 3.0]) == 0.8794
    assert log_cosh_loss_1d([0.0], [50.0]) == 49.3069
    with pytest.raises(ValueError):
        log_cosh_loss_1d([], [])
    with pytest.raises(ValueError):
        log_cosh_loss_1d([1.0, 2.0], [1.0])

    healthy = calculate_ltv_to_cac_ratio(1800.0, 500.0)
    assert healthy["ltv_to_cac_ratio"] == 3.6
    assert healthy["unit_economics_health"] == "HEALTHY"
    assert calculate_ltv_to_cac_ratio(3000.0, 500.0)["unit_economics_health"] == "UNDERINVESTING"
    assert calculate_ltv_to_cac_ratio(750.0, 500.0)["unit_economics_health"] == "BORDERLINE"
    assert calculate_ltv_to_cac_ratio(400.0, 500.0)["unit_economics_health"] == "UNSUSTAINABLE"

    with pytest.raises(ValueError):
        calculate_ltv_to_cac_ratio(-100.0, 500.0)
    with pytest.raises(ValueError):
        calculate_ltv_to_cac_ratio(1000.0, 0.0)


def test_celu_hinge_and_saas_quick_ratio():
    assert celu_1d([]) == []
    assert celu_1d([-2.0, 0.0, 1.5], alpha=1.0) == [-0.8647, 0.0, 1.5]
    assert celu_1d([-2.0, 2.0], alpha=2.0) == [-1.2642, 2.0]
    with pytest.raises(ValueError):
        celu_1d([1.0], alpha=0.0)

    assert hinge_loss_1d([1, -1], [1.5, -1.2]) == 0.0
    assert hinge_loss_1d([1, -1], [0.5, 0.5]) == 1.0
    with pytest.raises(ValueError):
        hinge_loss_1d([], [])
    with pytest.raises(ValueError):
        hinge_loss_1d([1, -1], [0.5])
    with pytest.raises(ValueError):
        hinge_loss_1d([0, 1], [0.5, 0.5])

    hyper = calculate_saas_quick_ratio(new_mrr=8000.0, expansion_mrr=2000.0, contraction_mrr=500.0, churned_mrr=1500.0)
    assert hyper["gained_mrr"] == 10000.0
    assert hyper["lost_mrr"] == 2000.0
    assert hyper["net_new_mrr"] == 8000.0
    assert hyper["quick_ratio"] == 5.0
    assert hyper["growth_efficiency"] == "HYPERGROWTH"

    assert calculate_saas_quick_ratio(3000.0, 0.0, 500.0, 500.0)["growth_efficiency"] == "HEALTHY"
    assert calculate_saas_quick_ratio(1500.0, 0.0, 500.0, 500.0)["growth_efficiency"] == "STRUGGLING"
    assert calculate_saas_quick_ratio(500.0, 0.0, 500.0, 500.0)["growth_efficiency"] == "SHRINKING"

    zero_churn = calculate_saas_quick_ratio(2000.0, 500.0, 0.0, 0.0)
    assert zero_churn["quick_ratio"] is None
    assert zero_churn["growth_efficiency"] == "ZERO_CHURN"

    flat = calculate_saas_quick_ratio(0.0, 0.0, 0.0, 0.0)
    assert flat["quick_ratio"] is None
    assert flat["growth_efficiency"] == "FLAT"

    with pytest.raises(ValueError):
        calculate_saas_quick_ratio(-100.0)


def test_hard_tanh_squared_hinge_and_burn_multiple():
    assert hard_tanh_1d([-2.5, -1.0, 0.25, 1.0, 3.2]) == [-1.0, -1.0, 0.25, 1.0, 1.0]
    assert hard_tanh_1d([-5.0, 0.0, 5.0], min_val=-2.0, max_val=2.0) == [-2.0, 0.0, 2.0]
    assert hard_tanh_1d([]) == []
    with pytest.raises(ValueError):
        hard_tanh_1d([0.0], min_val=1.0, max_val=1.0)

    assert squared_hinge_loss_1d([1, -1], [1.5, -1.2]) == 0.0
    assert squared_hinge_loss_1d([1, -1], [0.5, 0.5]) == 1.25
    with pytest.raises(ValueError):
        squared_hinge_loss_1d([], [])
    with pytest.raises(ValueError):
        squared_hinge_loss_1d([0], [0.5])

    amazing = calculate_burn_multiple(net_burn=80_000.0, net_new_arr=100_000.0)
    assert amazing["burn_multiple"] == 0.8
    assert amazing["efficiency_rating"] == "AMAZING"

    good = calculate_burn_multiple(net_burn=180_000.0, net_new_arr=100_000.0)
    assert good["burn_multiple"] == 1.8
    assert good["efficiency_rating"] == "GOOD"

    unsustainable = calculate_burn_multiple(net_burn=50_000.0, net_new_arr=0.0)
    assert unsustainable["burn_multiple"] is None
    assert unsustainable["efficiency_rating"] == "UNSUSTAINABLE"

    profitable = calculate_burn_multiple(net_burn=0.0, net_new_arr=75_000.0)
    assert profitable["burn_multiple"] == 0.0
    assert profitable["efficiency_rating"] == "PROFITABLE"

    with pytest.raises(ValueError):
        calculate_burn_multiple(net_burn=-10.0, net_new_arr=50_000.0)


def test_log_sigmoid_focal_loss_and_rule_of_40():
    assert log_sigmoid_1d([]) == []
    assert log_sigmoid_1d([-50.0, 0.0, 50.0]) == [-50.0, -0.6931, -0.0]
    assert log_sigmoid_1d([-2.0, 2.0]) == [-2.1269, -0.1269]

    assert focal_loss_1d([1, 0], [1.0, 0.0]) == 0.0
    assert focal_loss_1d([1, 0], [0.8, 0.2], alpha=0.25, gamma=2.0) == 0.0045
    assert focal_loss_1d([1, 0], [0.8, 0.2], alpha=0.5, gamma=0.0) == 0.1116
    with pytest.raises(ValueError):
        focal_loss_1d([], [])
    with pytest.raises(ValueError):
        focal_loss_1d([1, 0], [0.5])
    with pytest.raises(ValueError):
        focal_loss_1d([2], [0.5])
    with pytest.raises(ValueError):
        focal_loss_1d([1], [1.2])
    with pytest.raises(ValueError):
        focal_loss_1d([1], [0.5], alpha=1.0)
    with pytest.raises(ValueError):
        focal_loss_1d([1], [0.5], gamma=-0.5)
    with pytest.raises(ValueError):
        focal_loss_1d([1], [0.5], eps=0.5)

    elite = calculate_rule_of_40(revenue_growth_pct=55.0, profit_margin_pct=12.5)
    assert elite["rule_of_40_score"] == 67.5
    assert elite["meets_rule_of_40"] is True
    assert elite["performance_tier"] == "ELITE"

    healthy = calculate_rule_of_40(revenue_growth_pct=30.0, profit_margin_pct=10.0)
    assert healthy["rule_of_40_score"] == 40.0
    assert healthy["meets_rule_of_40"] is True
    assert healthy["performance_tier"] == "HEALTHY"

    below = calculate_rule_of_40(revenue_growth_pct=35.0, profit_margin_pct=-10.0)
    assert below["rule_of_40_score"] == 25.0
    assert below["meets_rule_of_40"] is False
    assert below["performance_tier"] == "BELOW_BENCHMARK"

    struggling = calculate_rule_of_40(revenue_growth_pct=15.0, profit_margin_pct=-5.0)
    assert struggling["rule_of_40_score"] == 10.0
    assert struggling["meets_rule_of_40"] is False
    assert struggling["performance_tier"] == "STRUGGLING"


def test_cosine_annealing_tversky_and_magic_number():
    assert cosine_annealing_lr(base_lr=0.01, step=0, total_steps=10, min_lr=0.001) == 0.01
    assert cosine_annealing_lr(base_lr=0.01, step=5, total_steps=10, min_lr=0.001) == 0.0055
    assert cosine_annealing_lr(base_lr=0.01, step=12, total_steps=10, min_lr=0.001) == 0.001
    with pytest.raises(ValueError):
        cosine_annealing_lr(base_lr=0.0, step=0, total_steps=10)
    with pytest.raises(ValueError):
        cosine_annealing_lr(base_lr=0.01, step=0, total_steps=10, min_lr=0.02)
    with pytest.raises(ValueError):
        cosine_annealing_lr(base_lr=0.01, step=-1, total_steps=10)

    assert tversky_loss_1d([1, 0], [1.0, 0.0]) == 0.0
    assert tversky_loss_1d([1, 0], [0.8, 0.2], alpha=0.3, beta=0.7) == 0.2
    with pytest.raises(ValueError):
        tversky_loss_1d([], [])
    with pytest.raises(ValueError):
        tversky_loss_1d([1, 0], [0.5])
    with pytest.raises(ValueError):
        tversky_loss_1d([2], [0.5])
    with pytest.raises(ValueError):
        tversky_loss_1d([1], [1.2])
    with pytest.raises(ValueError):
        tversky_loss_1d([1], [0.5], alpha=0.0, beta=0.0)

    scale = calculate_magic_number(net_new_arr=300_000.0, prior_quarter_sales_marketing_spend=1_000_000.0)
    assert scale["magic_number"] == 1.2
    assert scale["gtm_efficiency"] == "EFFICIENT_SCALE"
    assert calculate_magic_number(200_000.0, 1_000_000.0)["gtm_efficiency"] == "HEALTHY"
    assert calculate_magic_number(150_000.0, 1_000_000.0)["gtm_efficiency"] == "MODERATE"
    assert calculate_magic_number(100_000.0, 1_000_000.0)["gtm_efficiency"] == "INEFFICIENT"
    with pytest.raises(ValueError):
        calculate_magic_number(100_000.0, 0.0)


def test_layer_norm_dice_loss_and_arr_concentration():
    assert layer_norm_1d([]) == []
    assert layer_norm_1d([5.0, 5.0, 5.0]) == [0.0, 0.0, 0.0]
    normed = layer_norm_1d([1.0, 2.0, 3.0])
    assert normed == [-1.2247, 0.0, 1.2247]
    with pytest.raises(ValueError):
        layer_norm_1d([1.0, 2.0], eps=0.0)

    assert dice_loss_1d([1, 0], [1.0, 0.0]) == 0.0
    assert dice_loss_1d([1, 1, 0], [0.8, 0.6, 0.2]) == 0.2222
    with pytest.raises(ValueError):
        dice_loss_1d([], [])
    with pytest.raises(ValueError):
        dice_loss_1d([1, 0], [0.5])
    with pytest.raises(ValueError):
        dice_loss_1d([2], [0.5])
    with pytest.raises(ValueError):
        dice_loss_1d([1], [1.5])
    with pytest.raises(ValueError):
        dice_loss_1d([1], [0.5], smooth=0.0)

    concentrated = calculate_arr_concentration_risk([60_000.0, 25_000.0, 15_000.0], top_n=1)
    assert concentrated["total_arr"] == 100_000.0
    assert concentrated["top_n_share_pct"] == 60.0
    assert concentrated["hhi_index"] == 4450.0
    assert concentrated["concentration_risk_tier"] == "HIGH_CONCENTRATION"

    diversified = calculate_arr_concentration_risk([20_000.0] * 5, top_n=1)
    assert diversified["top_n_share_pct"] == 20.0
    assert diversified["hhi_index"] == 2000.0
    assert diversified["concentration_risk_tier"] == "MODERATE_CONCENTRATION"

    broad = calculate_arr_concentration_risk([10_000.0] * 10, top_n=2)
    assert broad["top_n_share_pct"] == 20.0
    assert broad["hhi_index"] == 1000.0
    assert broad["concentration_risk_tier"] == "DIVERSIFIED"

    with pytest.raises(ValueError):
        calculate_arr_concentration_risk([])
    with pytest.raises(ValueError):
        calculate_arr_concentration_risk([100.0], top_n=0)
    with pytest.raises(ValueError):
        calculate_arr_concentration_risk([0.0, 0.0])


def test_rms_norm_pearson_and_cohort_expansion():
    assert rms_norm_1d([]) == []
    assert rms_norm_1d([0.0, 0.0]) == [0.0, 0.0]
    assert rms_norm_1d([3.0, 4.0]) == [0.8485, 1.1314]
    with pytest.raises(ValueError):
        rms_norm_1d([1.0, 2.0], eps=0.0)

    assert pearson_correlation_1d([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == 1.0
    assert pearson_correlation_1d([1.0, 2.0, 3.0], [6.0, 4.0, 2.0]) == -1.0
    with pytest.raises(ValueError):
        pearson_correlation_1d([1.0], [1.0])
    with pytest.raises(ValueError):
        pearson_correlation_1d([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        pearson_correlation_1d([5.0, 5.0], [1.0, 2.0])

    compounding = calculate_cohort_expansion_velocity(
        starting_arr=100_000.0,
        expansion_arr=30_000.0,
        contraction_arr=2_000.0,
        churned_arr=3_000.0,
    )
    assert compounding["ending_arr"] == 125_000.0
    assert compounding["net_expansion_arr"] == 25_000.0
    assert compounding["gross_expansion_rate_pct"] == 30.0
    assert compounding["net_expansion_velocity_pct"] == 25.0
    assert compounding["cohort_retention_posture"] == "COMPOUNDING_EXPANSION"

    assert calculate_cohort_expansion_velocity(100_000.0, 10_000.0, 2_000.0, 2_000.0)["cohort_retention_posture"] == "POSITIVE_NET_EXPANSION"
    assert calculate_cohort_expansion_velocity(100_000.0, 5_000.0, 2_000.0, 3_000.0)["cohort_retention_posture"] == "FLAT_RETENTION"
    assert calculate_cohort_expansion_velocity(100_000.0, 2_000.0, 3_000.0, 5_000.0)["cohort_retention_posture"] == "NET_CONTRACTION"

    with pytest.raises(ValueError):
        calculate_cohort_expansion_velocity(0.0, 100.0)
    with pytest.raises(ValueError):
        calculate_cohort_expansion_velocity(100.0, 10.0, contraction_arr=60.0, churned_arr=50.0)


def test_log_softmax_entropy_and_sales_velocity():
    assert log_softmax_1d([]) == []
    uniform_lsm = log_softmax_1d([2.0, 2.0])
    assert uniform_lsm == [-0.6931, -0.6931]
    shifted_lsm = log_softmax_1d([1000.0, 1001.0])
    assert shifted_lsm[1] > shifted_lsm[0]

    assert shannon_entropy_1d([1.0, 0.0]) == 0.0
    assert shannon_entropy_1d([0.5, 0.5], base=2.0) == 1.0
    with pytest.raises(ValueError):
        shannon_entropy_1d([])
    with pytest.raises(ValueError):
        shannon_entropy_1d([0.6, 0.6])
    with pytest.raises(ValueError):
        shannon_entropy_1d([-0.1, 1.1])

    high_vel = calculate_sales_velocity(
        qualified_opportunities=40,
        avg_deal_value=15_000.0,
        win_rate_pct=25.0,
        sales_cycle_days=50.0,
    )
    assert high_vel["weighted_pipeline_value"] == 150_000.0
    assert high_vel["daily_sales_velocity"] == 3_000.0
    assert high_vel["monthly_sales_velocity"] == 90_000.0
    assert high_vel["velocity_tier"] == "HIGH_VELOCITY"

    assert calculate_sales_velocity(0, 10_000.0, 20.0, 30.0)["velocity_tier"] == "IDLE_PIPELINE"
    with pytest.raises(ValueError):
        calculate_sales_velocity(5, 10_000.0, 110.0, 30.0)
    with pytest.raises(ValueError):
        calculate_sales_velocity(5, 10_000.0, 20.0, 0.0)


def test_cross_entropy_gini_and_pipeline_coverage():
    assert cross_entropy_1d([1.0, 0.0], [1.0, 0.0]) == 0.0
    assert cross_entropy_1d([0.5, 0.5], [0.5, 0.5]) == 0.6931
    with pytest.raises(ValueError):
        cross_entropy_1d([], [])
    with pytest.raises(ValueError):
        cross_entropy_1d([0.7, 0.7], [0.5, 0.5])

    assert gini_impurity_1d([1.0, 0.0]) == 0.0
    assert gini_impurity_1d([0.5, 0.5]) == 0.5
    with pytest.raises(ValueError):
        gini_impurity_1d([])
    with pytest.raises(ValueError):
        gini_impurity_1d([0.6, 0.6])

    surplus = calculate_pipeline_coverage_ratio(
        open_pipeline_value=500_000.0,
        remaining_quota=100_000.0,
        historical_win_rate_pct=25.0,
    )
    assert surplus["coverage_ratio"] == 5.0
    assert surplus["required_coverage_ratio"] == 4.0
    assert surplus["expected_bookings"] == 125_000.0
    assert surplus["meets_required_coverage"] is True
    assert surplus["coverage_health"] == "SURPLUS_COVERAGE"

    deficit = calculate_pipeline_coverage_ratio(150_000.0, 100_000.0, 25.0)
    assert deficit["meets_required_coverage"] is False
    assert deficit["coverage_health"] == "COVERAGE_DEFICIT"

    with pytest.raises(ValueError):
        calculate_pipeline_coverage_ratio(-10.0, 100_000.0)
    with pytest.raises(ValueError):
        calculate_pipeline_coverage_ratio(100_000.0, 0.0)
    with pytest.raises(ValueError):
        calculate_pipeline_coverage_ratio(100_000.0, 50_000.0, 0.0)






