from typing import Dict, List
import math


def running_sum_1d(nums: List[int]) -> List[int]:
    """Compute the cumulative 1D running sum of an integer array."""
    result: List[int] = []
    acc = 0
    for val in nums:
        acc += val
        result.append(acc)
    return result


def max_customer_wealth(accounts: List[List[int]]) -> int:
    """Return the maximum wealth across all customer bank accounts."""
    if not accounts:
        return 0
    return max(sum(account) for account in accounts)


def filter_negative_numbers(numbers: List[int]) -> List[int]:
    """Return all strictly negative numbers in the input list."""
    return [num for num in numbers if num < 0]


def find_largest_without_max(nums: List[int]) -> int:
    """Find the largest integer in a non-empty list without calling built-in max()."""
    if not nums:
        raise ValueError("nums must not be empty")
    largest = nums[0]
    for item in nums:
        if item > largest:
            largest = item
    return largest


def analyze_student_grades(grades: List[List[int]]) -> Dict[str, object]:
    """Calculate per-student totals and identify the 1-indexed top student without built-in max()."""
    if not grades:
        raise ValueError("grades must not be empty")

    grade_totals: List[int] = []
    for student_scores in grades:
        student_sum = 0
        for score in student_scores:
            student_sum += score
        grade_totals.append(student_sum)

    highest_total = grade_totals[0]
    for total in grade_totals:
        if highest_total < total:
            highest_total = total

    best_student = grade_totals.index(highest_total) + 1
    return {
        "totals": grade_totals,
        "best_student": best_student,
        "highest_total": highest_total,
    }


def greet(name: str) -> str:
    msg = f"Hello! {name}"
    print(msg)
    return msg


def multiply(a: int, b: int) -> int:
    product = a * b
    print(f"The product of {a} and {b} is {product}")
    return product


def min_max_normalize(values: List[float]) -> List[float]:
    """Scale numeric feature values into the [0.0, 1.0] range for AI/ML preprocessing."""
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if hi == lo:
        return [0.0 for _ in values]
    span = hi - lo
    return [round((v - lo) / span, 4) for v in values]


def two_sum_indices(nums: List[int], target: int) -> List[int]:
    """Return 0-based indices of two numbers in nums that add up to target in O(n) time."""
    seen: Dict[int, int] = {}
    for idx, val in enumerate(nums):
        complement = target - val
        if complement in seen:
            return [seen[complement], idx]
        seen[val] = idx
    return []


def z_score_standardize(values: List[float]) -> List[float]:
    """Standardize numeric features to zero mean and unit population variance."""
    if not values:
        return []
    mean_val = sum(values) / len(values)
    variance = sum((v - mean_val) ** 2 for v in values) / len(values)
    std_val = math.sqrt(variance)
    if std_val == 0.0:
        return [0.0 for _ in values]
    return [round((v - mean_val) / std_val, 4) for v in values]


def cosine_similarity_1d(vec_a: List[float], vec_b: List[float]) -> float:
    """Compute cosine similarity between two equal-length 1D embedding vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        raise ValueError("Vectors must be non-empty and of equal length")
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return round(dot / (norm_a * norm_b), 4)


def moving_average(values: List[float], window: int) -> List[float]:
    """Compute simple sliding-window moving averages over a 1D numeric series."""
    if window <= 0:
        raise ValueError("window must be positive")
    if not values or window > len(values):
        return []
    out: List[float] = []
    window_sum = sum(values[:window])
    out.append(round(window_sum / window, 4))
    for i in range(window, len(values)):
        window_sum += values[i] - values[i - window]
        out.append(round(window_sum / window, 4))
    return out


def softmax_1d(logits: List[float]) -> List[float]:
    """Compute numerically stable softmax probabilities over a 1D logit vector."""
    if not logits:
        return []
    max_logit = max(logits)
    exps = [math.exp(x - max_logit) for x in logits]
    denom = sum(exps)
    return [round(v / denom, 4) for v in exps]


def mean_absolute_error(y_true: List[float], y_pred: List[float]) -> float:
    """Compute Mean Absolute Error (MAE) between two equal-length numeric prediction vectors."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and of equal length")
    total_err = sum(abs(t - p) for t, p in zip(y_true, y_pred))
    return round(total_err / len(y_true), 4)


def root_mean_squared_error(y_true: List[float], y_pred: List[float]) -> float:
    """Compute Root Mean Squared Error (RMSE) between two equal-length numeric vectors."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and of equal length")
    mse = sum((t - p) ** 2 for t, p in zip(y_true, y_pred)) / len(y_true)
    return round(math.sqrt(mse), 4)


def sigmoid_1d(values: List[float]) -> List[float]:
    """Apply the logistic sigmoid activation function 1 / (1 + exp(-x)) element-wise."""
    return [round(1.0 / (1.0 + math.exp(-x)), 4) for x in values]


def relu_1d(values: List[float]) -> List[float]:
    """Apply the Rectified Linear Unit (ReLU) activation max(0.0, x) element-wise."""
    return [round(max(0.0, float(x)), 4) for x in values]


def dot_product_1d(vec_a: List[float], vec_b: List[float]) -> float:
    """Compute the scalar dot product between two equal-length 1D vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        raise ValueError("vec_a and vec_b must be non-empty and of equal length")
    return round(sum(float(a) * float(b) for a, b in zip(vec_a, vec_b)), 4)


def euclidean_distance_1d(vec_a: List[float], vec_b: List[float]) -> float:
    """Compute the L2 Euclidean distance between two equal-length 1D numeric vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        raise ValueError("vec_a and vec_b must be non-empty and of equal length")
    sq_sum = sum((float(a) - float(b)) ** 2 for a, b in zip(vec_a, vec_b))
    return round(math.sqrt(sq_sum), 4)


def leaky_relu_1d(values: List[float], alpha: float = 0.01) -> List[float]:
    """Apply the Leaky ReLU activation function element-wise with negative slope alpha."""
    if alpha < 0.0:
        raise ValueError("alpha must be non-negative")
    return [round(float(x) if float(x) >= 0.0 else alpha * float(x), 4) for x in values]


def manhattan_distance_1d(vec_a: List[float], vec_b: List[float]) -> float:
    """Compute the L1 Manhattan distance between two equal-length 1D numeric vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        raise ValueError("vec_a and vec_b must be non-empty and of equal length")
    return round(sum(abs(float(a) - float(b)) for a, b in zip(vec_a, vec_b)), 4)


def tanh_1d(values: List[float]) -> List[float]:
    """Apply the hyperbolic tangent tanh(x) activation function element-wise."""
    return [round(math.tanh(float(x)), 4) for x in values]


def jaccard_similarity_sets(items_a: List[object], items_b: List[object]) -> float:
    """Compute Jaccard similarity |A ∩ B| / |A ∪ B| between two collections."""
    set_a = set(items_a)
    set_b = set(items_b)
    union_size = len(set_a | set_b)
    if union_size == 0:
        return 1.0
    return round(len(set_a & set_b) / union_size, 4)


def elu_1d(values: List[float], alpha: float = 1.0) -> List[float]:
    """Apply the Exponential Linear Unit (ELU) activation function element-wise."""
    if alpha < 0.0:
        raise ValueError("alpha must be non-negative")
    return [
        round(float(x) if float(x) >= 0.0 else alpha * (math.exp(float(x)) - 1.0), 4)
        for x in values
    ]


def dice_coefficient_sets(items_a: List[object], items_b: List[object]) -> float:
    """Compute Sorensen-Dice similarity 2|A ∩ B| / (|A| + |B|) between two collections."""
    set_a = set(items_a)
    set_b = set(items_b)
    denom = len(set_a) + len(set_b)
    if denom == 0:
        return 1.0
    return round((2.0 * len(set_a & set_b)) / denom, 4)


def swish_1d(values: List[float], beta: float = 1.0) -> List[float]:
    """Apply the Swish/SiLU activation function x / (1 + exp(-beta * x)) element-wise."""
    if beta <= 0.0:
        raise ValueError("beta must be positive")
    result: List[float] = []
    for raw in values:
        x = float(raw)
        z = -beta * x
        sig = 1.0 / (1.0 + math.exp(z)) if z <= 700.0 else 0.0
        result.append(round(x * sig, 4))
    return result


def cosine_distance_1d(vec_a: List[float], vec_b: List[float]) -> float:
    """Compute cosine distance (1 - cosine_similarity) between two non-zero 1D vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        raise ValueError("vec_a and vec_b must be non-empty and of equal length")
    norm_a = math.sqrt(sum(float(a) * float(a) for a in vec_a))
    norm_b = math.sqrt(sum(float(b) * float(b) for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("vec_a and vec_b must have non-zero norms")
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    similarity = max(-1.0, min(1.0, dot / (norm_a * norm_b)))
    return round(1.0 - similarity, 4)


def gelu_1d(values: List[float]) -> List[float]:
    """Apply the exact Gaussian Error Linear Unit (GELU) activation element-wise."""
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    return [
        round(0.5 * float(x) * (1.0 + math.erf(float(x) * inv_sqrt2)), 4)
        for x in values
    ]


def chebyshev_distance_1d(vec_a: List[float], vec_b: List[float]) -> float:
    """Compute the L-infinity Chebyshev distance max(|a_i - b_i|) between two equal-length vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        raise ValueError("vec_a and vec_b must be non-empty and of equal length")
    return round(max(abs(float(a) - float(b)) for a, b in zip(vec_a, vec_b)), 4)


def mish_1d(values: List[float]) -> List[float]:
    """Apply the Mish activation function x * tanh(ln(1 + exp(x))) element-wise."""
    result: List[float] = []
    for raw in values:
        x = float(raw)
        if x > 20.0:
            softplus = x
        elif x < -20.0:
            softplus = math.exp(x)
        else:
            softplus = math.log1p(math.exp(x))
        result.append(round(x * math.tanh(softplus), 4))
    return result


def kl_divergence_1d(p: List[float], q: List[float]) -> float:
    """Compute discrete Kullback-Leibler divergence sum(p_i * ln(p_i / q_i)) in nats."""
    if len(p) != len(q) or not p:
        raise ValueError("p and q must be non-empty and of equal length")
    p_vals = [float(x) for x in p]
    q_vals = [float(y) for y in q]
    if any(x < 0.0 for x in p_vals) or any(y < 0.0 for y in q_vals):
        raise ValueError("p and q must contain non-negative probabilities")
    if abs(sum(p_vals) - 1.0) > 1e-3 or abs(sum(q_vals) - 1.0) > 1e-3:
        raise ValueError("p and q must each sum to 1.0")
    total = 0.0
    for pi, qi in zip(p_vals, q_vals):
        if pi == 0.0:
            continue
        if qi <= 0.0:
            raise ValueError("q must be strictly positive wherever p is positive")
        total += pi * math.log(pi / qi)
    return round(total, 4)


def selu_1d(values: List[float]) -> List[float]:
    """Apply the Scaled Exponential Linear Unit (SELU) activation element-wise."""
    lam = 1.0507009873554804934193349852946
    alpha = 1.6732632423543772848170429916717
    result: List[float] = []
    for raw in values:
        x = float(raw)
        if x >= 0.0:
            val = lam * x
        else:
            val = lam * alpha * math.expm1(x)
        result.append(round(val, 4))
    return result


def softplus_1d(values: List[float]) -> List[float]:
    """Apply the numerically stable Softplus activation ln(1 + exp(x)) element-wise."""
    result: List[float] = []
    for raw in values:
        x = float(raw)
        if x > 20.0:
            val = x
        elif x < -20.0:
            val = math.exp(x)
        else:
            val = math.log1p(math.exp(x))
        result.append(round(val, 4))
    return result


def huber_loss_1d(y_true: List[float], y_pred: List[float], delta: float = 1.0) -> float:
    """Compute mean Huber regression loss with transition threshold delta > 0."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and of equal length")
    if delta <= 0.0:
        raise ValueError("delta must be positive")
    total = 0.0
    for t, p in zip(y_true, y_pred):
        err = abs(float(t) - float(p))
        if err <= delta:
            total += 0.5 * err * err
        else:
            total += delta * (err - 0.5 * delta)
    return round(total / len(y_true), 4)


def hard_swish_1d(values: List[float]) -> List[float]:
    """Apply the MobileNetV3 Hard-Swish activation x * min(max(x + 3, 0), 6) / 6 element-wise."""
    result: List[float] = []
    for raw in values:
        x = float(raw)
        gate = min(max(x + 3.0, 0.0), 6.0) / 6.0
        result.append(round(x * gate, 4))
    return result


def jensen_shannon_divergence_1d(p: List[float], q: List[float]) -> float:
    """Compute symmetric Jensen-Shannon divergence 0.5 * KL(P||M) + 0.5 * KL(Q||M) in nats."""
    if len(p) != len(q) or not p:
        raise ValueError("p and q must be non-empty and of equal length")
    p_vals = [float(x) for x in p]
    q_vals = [float(y) for y in q]
    if any(x < 0.0 for x in p_vals) or any(y < 0.0 for y in q_vals):
        raise ValueError("p and q must contain non-negative probabilities")
    if abs(sum(p_vals) - 1.0) > 1e-3 or abs(sum(q_vals) - 1.0) > 1e-3:
        raise ValueError("p and q must each sum to 1.0")
    m_vals = [0.5 * (pi + qi) for pi, qi in zip(p_vals, q_vals)]
    total = 0.0
    for pi, qi, mi in zip(p_vals, q_vals, m_vals):
        if pi > 0.0:
            total += 0.5 * pi * math.log(pi / mi)
        if qi > 0.0:
            total += 0.5 * qi * math.log(qi / mi)
    return round(total, 4)


def hard_sigmoid_1d(values: List[float]) -> List[float]:
    """Apply the piecewise-linear Hard-Sigmoid activation min(max((x + 3) / 6, 0), 1) element-wise."""
    return [round(min(max((float(x) + 3.0) / 6.0, 0.0), 1.0), 4) for x in values]


def brier_score_1d(y_true: List[int], y_prob: List[float]) -> float:
    """Compute Brier probability calibration score mean((y_prob - y_true)^2) for binary targets."""
    if len(y_true) != len(y_prob) or not y_true:
        raise ValueError("y_true and y_prob must be non-empty and of equal length")
    total = 0.0
    for y, p in zip(y_true, y_prob):
        if y not in (0, 1):
            raise ValueError("y_true must contain only binary values 0 or 1")
        pf = float(p)
        if pf < 0.0 or pf > 1.0:
            raise ValueError("y_prob values must be in [0.0, 1.0]")
        total += (pf - float(y)) ** 2
    return round(total / len(y_true), 4)


def softsign_1d(values: List[float]) -> List[float]:
    """Apply the smooth saturating Softsign activation x / (1 + |x|) element-wise."""
    return [round(float(x) / (1.0 + abs(float(x))), 4) for x in values]


def binary_cross_entropy_1d(y_true: List[int], y_prob: List[float], eps: float = 1e-12) -> float:
    """Compute mean binary cross-entropy (log loss) with probability clipping in [eps, 1 - eps]."""
    if len(y_true) != len(y_prob) or not y_true:
        raise ValueError("y_true and y_prob must be non-empty and of equal length")
    if eps <= 0.0 or eps >= 0.5:
        raise ValueError("eps must be in (0.0, 0.5)")
    total = 0.0
    for y, p in zip(y_true, y_prob):
        if y not in (0, 1):
            raise ValueError("y_true must contain only binary values 0 or 1")
        pf = float(p)
        if pf < 0.0 or pf > 1.0:
            raise ValueError("y_prob values must be in [0.0, 1.0]")
        clipped = min(max(pf, eps), 1.0 - eps)
        if y == 1:
            total -= math.log(clipped)
        else:
            total -= math.log(1.0 - clipped)
    return round(total / len(y_true), 4)


def relu6_1d(values: List[float]) -> List[float]:
    """Apply the bounded ReLU6 activation min(max(0, x), 6) element-wise."""
    return [round(min(max(0.0, float(x)), 6.0), 4) for x in values]


def log_cosh_loss_1d(y_true: List[float], y_pred: List[float]) -> float:
    """Compute mean smooth Log-Cosh regression loss in a numerically stable form."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and of equal length")
    total = 0.0
    log_two = math.log(2.0)
    for yt, yp in zip(y_true, y_pred):
        diff = abs(float(yp) - float(yt))
        total += diff + math.log1p(math.exp(-2.0 * diff)) - log_two
    return round(total / len(y_true), 4)


def celu_1d(values: List[float], alpha: float = 1.0) -> List[float]:
    """Apply the Continuously Differentiable ELU (CELU) activation element-wise."""
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    a = float(alpha)
    result = []
    for x in values:
        xf = float(x)
        val = xf if xf >= 0.0 else a * (math.exp(xf / a) - 1.0)
        result.append(round(val, 4))
    return result


def hinge_loss_1d(y_true: List[int], y_score: List[float]) -> float:
    """Compute mean binary SVM hinge loss for labels in {-1, 1}."""
    if len(y_true) != len(y_score) or not y_true:
        raise ValueError("y_true and y_score must be non-empty and of equal length")
    total = 0.0
    for yt, ys in zip(y_true, y_score):
        if yt not in (-1, 1):
            raise ValueError("y_true labels must be -1 or 1")
        total += max(0.0, 1.0 - float(yt) * float(ys))
    return round(total / len(y_true), 4)


def hard_tanh_1d(values: List[float], min_val: float = -1.0, max_val: float = 1.0) -> List[float]:
    """Apply the HardTanh activation element-wise, clamping values to [min_val, max_val]."""
    if min_val >= max_val:
        raise ValueError("min_val must be strictly less than max_val")
    lo = float(min_val)
    hi = float(max_val)
    return [round(max(lo, min(hi, float(x))), 4) for x in values]


def squared_hinge_loss_1d(y_true: List[int], y_score: List[float]) -> float:
    """Compute mean squared binary SVM hinge loss for labels in {-1, 1}."""
    if len(y_true) != len(y_score) or not y_true:
        raise ValueError("y_true and y_score must be non-empty and of equal length")
    total = 0.0
    for yt, ys in zip(y_true, y_score):
        if yt not in (-1, 1):
            raise ValueError("y_true labels must be -1 or 1")
        margin = max(0.0, 1.0 - float(yt) * float(ys))
        total += margin * margin
    return round(total / len(y_true), 4)


def log_sigmoid_1d(values: List[float]) -> List[float]:
    """Apply the numerically stable LogSigmoid activation ln(1 / (1 + exp(-x))) element-wise."""
    result: List[float] = []
    for raw in values:
        x = float(raw)
        if x >= 0.0:
            val = -math.log1p(math.exp(-x))
        else:
            val = x - math.log1p(math.exp(x))
        result.append(round(val, 4))
    return result


def focal_loss_1d(
    y_true: List[int],
    y_prob: List[float],
    alpha: float = 0.25,
    gamma: float = 2.0,
    eps: float = 1e-12,
) -> float:
    """Compute mean binary focal loss -alpha_t * (1 - p_t)^gamma * ln(p_t) for imbalanced classification."""
    if len(y_true) != len(y_prob) or not y_true:
        raise ValueError("y_true and y_prob must be non-empty and of equal length")
    if alpha <= 0.0 or alpha >= 1.0:
        raise ValueError("alpha must be in (0.0, 1.0)")
    if gamma < 0.0:
        raise ValueError("gamma must be non-negative")
    if eps <= 0.0 or eps >= 0.5:
        raise ValueError("eps must be in (0.0, 0.5)")

    total = 0.0
    for yt, yp in zip(y_true, y_prob):
        if yt not in (0, 1):
            raise ValueError("y_true must contain only binary values 0 or 1")
        pf = float(yp)
        if pf < 0.0 or pf > 1.0:
            raise ValueError("y_prob values must be in [0.0, 1.0]")
        clipped = min(max(pf, eps), 1.0 - eps)
        pt = clipped if yt == 1 else (1.0 - clipped)
        alpha_t = float(alpha) if yt == 1 else (1.0 - float(alpha))
        total += -alpha_t * ((1.0 - pt) ** float(gamma)) * math.log(pt)
    return round(total / len(y_true), 4)


def cosine_annealing_lr(
    base_lr: float,
    step: int,
    total_steps: int,
    min_lr: float = 0.0,
) -> float:
    """Compute cosine-annealed learning rate at `step` over `total_steps`."""
    if base_lr <= 0.0:
        raise ValueError("base_lr must be positive")
    if min_lr < 0.0 or min_lr >= base_lr:
        raise ValueError("min_lr must be non-negative and less than base_lr")
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if step < 0:
        raise ValueError("step must be non-negative")

    clamped_step = min(step, total_steps)
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * clamped_step / total_steps))
    lr = float(min_lr) + (float(base_lr) - float(min_lr)) * cosine_decay
    return round(lr, 6)


def tversky_loss_1d(
    y_true: List[int],
    y_prob: List[float],
    alpha: float = 0.3,
    beta: float = 0.7,
    smooth: float = 1e-6,
) -> float:
    """Compute binary Tversky loss 1 - TP / (TP + alpha*FP + beta*FN + smooth) for imbalanced targets."""
    if len(y_true) != len(y_prob) or not y_true:
        raise ValueError("y_true and y_prob must be non-empty and of equal length")
    if alpha < 0.0 or beta < 0.0 or (alpha == 0.0 and beta == 0.0):
        raise ValueError("alpha and beta must be non-negative with at least one positive")
    if smooth <= 0.0:
        raise ValueError("smooth must be positive")

    tp = 0.0
    fp = 0.0
    fn = 0.0
    for yt, yp in zip(y_true, y_prob):
        if yt not in (0, 1):
            raise ValueError("y_true must contain only binary values 0 or 1")
        pf = float(yp)
        if pf < 0.0 or pf > 1.0:
            raise ValueError("y_prob values must be in [0.0, 1.0]")
        yf = float(yt)
        tp += yf * pf
        fp += (1.0 - yf) * pf
        fn += yf * (1.0 - pf)

    tversky_index = (tp + float(smooth)) / (tp + float(alpha) * fp + float(beta) * fn + float(smooth))
    return round(1.0 - tversky_index, 4)


def layer_norm_1d(values: List[float], eps: float = 1e-5) -> List[float]:
    """Apply 1D Layer Normalization (x - mean) / sqrt(var + eps) across a feature vector."""
    if eps <= 0.0:
        raise ValueError("eps must be positive")
    if not values:
        return []
    floats = [float(x) for x in values]
    mean = sum(floats) / len(floats)
    variance = sum((x - mean) ** 2 for x in floats) / len(floats)
    denom = math.sqrt(variance + float(eps))
    return [round((x - mean) / denom, 4) for x in floats]


def dice_loss_1d(
    y_true: List[int],
    y_prob: List[float],
    smooth: float = 1e-6,
) -> float:
    """Compute soft binary Dice loss 1 - (2 * intersection + smooth) / (sum(y_true) + sum(y_prob) + smooth)."""
    if len(y_true) != len(y_prob) or not y_true:
        raise ValueError("y_true and y_prob must be non-empty and of equal length")
    if smooth <= 0.0:
        raise ValueError("smooth must be positive")

    intersection = 0.0
    true_sum = 0.0
    prob_sum = 0.0
    for yt, yp in zip(y_true, y_prob):
        if yt not in (0, 1):
            raise ValueError("y_true must contain only binary values 0 or 1")
        pf = float(yp)
        if pf < 0.0 or pf > 1.0:
            raise ValueError("y_prob values must be in [0.0, 1.0]")
        yf = float(yt)
        intersection += yf * pf
        true_sum += yf
        prob_sum += pf

    dice_coeff = (2.0 * intersection + float(smooth)) / (true_sum + prob_sum + float(smooth))
    return round(1.0 - dice_coeff, 4)


def rms_norm_1d(values: List[float], eps: float = 1e-6) -> List[float]:
    """Apply 1D Root Mean Square Normalization x / sqrt(mean(x^2) + eps) used in modern transformers."""
    if eps <= 0.0:
        raise ValueError("eps must be positive")
    if not values:
        return []
    floats = [float(x) for x in values]
    mean_sq = sum(x * x for x in floats) / len(floats)
    denom = math.sqrt(mean_sq + float(eps))
    return [round(x / denom, 4) for x in floats]


def pearson_correlation_1d(vec_a: List[float], vec_b: List[float]) -> float:
    """Compute Pearson linear correlation coefficient r in [-1.0, 1.0] between two equal-length vectors."""
    if len(vec_a) != len(vec_b) or len(vec_a) < 2:
        raise ValueError("vec_a and vec_b must have equal length >= 2")
    xa = [float(x) for x in vec_a]
    xb = [float(y) for y in vec_b]
    mean_a = sum(xa) / len(xa)
    mean_b = sum(xb) / len(xb)
    da = [x - mean_a for x in xa]
    db = [y - mean_b for y in xb]
    denom = math.sqrt(sum(u * u for u in da) * sum(v * v for v in db))
    if denom == 0.0:
        raise ValueError("vec_a and vec_b must each have non-zero variance")
    r = sum(u * v for u, v in zip(da, db)) / denom
    return round(max(-1.0, min(1.0, r)), 4)


def log_softmax_1d(logits: List[float]) -> List[float]:
    """Compute numerically stable 1D log-softmax values log(exp(x_i) / sum(exp(x)))."""
    if not logits:
        return []
    floats = [float(x) for x in logits]
    max_val = max(floats)
    shifted = [x - max_val for x in floats]
    log_sum_exp = math.log(sum(math.exp(v) for v in shifted))
    return [round(v - log_sum_exp, 4) for v in shifted]


def shannon_entropy_1d(probs: List[float], base: float = math.e) -> float:
    """Compute Shannon information entropy -sum(p * log_base(p)) for a discrete probability distribution."""
    if not probs:
        raise ValueError("probs must not be empty")
    if base <= 0.0 or base == 1.0:
        raise ValueError("base must be positive and not equal to 1")
    floats = [float(p) for p in probs]
    if any(p < 0.0 for p in floats):
        raise ValueError("probabilities must be non-negative")
    total = sum(floats)
    if not math.isclose(total, 1.0, rel_tol=1e-4, abs_tol=1e-4):
        raise ValueError("probabilities must sum to 1.0")
    entropy = 0.0
    log_base = math.log(base)
    for p in floats:
        if p > 0.0:
            entropy -= p * (math.log(p) / log_base)
    return round(max(0.0, entropy), 4)


def cross_entropy_1d(target_probs: List[float], pred_probs: List[float], eps: float = 1e-12) -> float:
    """Compute multi-class cross-entropy -sum(p_i * ln(clip(q_i, eps, 1.0))) for two discrete distributions."""
    if not target_probs or len(target_probs) != len(pred_probs):
        raise ValueError("target_probs and pred_probs must be non-empty and equal length")
    if eps <= 0.0 or eps >= 0.5:
        raise ValueError("eps must be in (0, 0.5)")
    p_vals = [float(p) for p in target_probs]
    q_vals = [float(q) for q in pred_probs]
    if any(p < 0.0 for p in p_vals) or any(q < 0.0 or q > 1.0 for q in q_vals):
        raise ValueError("probabilities must be valid in [0, 1]")
    if not math.isclose(sum(p_vals), 1.0, rel_tol=1e-4, abs_tol=1e-4):
        raise ValueError("target_probs must sum to 1.0")
    loss = 0.0
    for p, q in zip(p_vals, q_vals):
        if p > 0.0:
            clipped_q = max(eps, min(1.0, q))
            loss -= p * math.log(clipped_q)
    return round(max(0.0, loss), 4)


def gini_impurity_1d(probs: List[float]) -> float:
    """Compute Gini impurity 1 - sum(p_i^2) for a discrete class probability distribution."""
    if not probs:
        raise ValueError("probs must not be empty")
    floats = [float(p) for p in probs]
    if any(p < 0.0 for p in floats):
        raise ValueError("probabilities must be non-negative")
    if not math.isclose(sum(floats), 1.0, rel_tol=1e-4, abs_tol=1e-4):
        raise ValueError("probabilities must sum to 1.0")
    impurity = 1.0 - sum(p * p for p in floats)
    return round(max(0.0, impurity), 4)








if __name__ == "__main__":
    nums = [1, 4, 6, 8, 11, 16]
    print(sum(nums))
    print(running_sum_1d(nums))

    accounts = [[2, 8], [5, 5], [1, 20]]
    accounts_total = [sum(acc) for acc in accounts]
    print(accounts_total)
    print("Max customer wealth:", max_customer_wealth(accounts))

    numbers = [-3, 7, 0, 15, -8, 9, 2]
    less_than_zero = filter_negative_numbers(numbers)
    print(len(less_than_zero))
    print(less_than_zero)

    num = [12, 7, 25, 3, 18, 40, 9]
    print(find_largest_without_max(num))

    grades = [
        [85, 90, 78],
        [60, 72, 68],
        [95, 88, 91],
        [70, 75, 80],
    ]
    summary = analyze_student_grades(grades)
    print(summary["totals"])
    for idx, total in enumerate(summary["totals"], start=1):
        print(f"Student {idx} Total: {total}")
    print(f"Best Student: Student {summary['best_student']}")
    print(f"Highest Total: {summary['highest_total']}")



