# ============================================================
# TRUTHGUARD - TRUTH PROBABILITY SCORE (TPS)
# ============================================================

"""
Truth Probability Score (TPS)

Formula:

    TPS = 0.5 * Semantic Similarity
        + 0.3 * Self Consistency
        + 0.2 * (1 - Entropy)

Decision Rules:

    TPS >= 0.70       -> RELIABLE / ACCEPT
    0.40 <= TPS < 0.70 -> WARNING / UNCERTAIN
    TPS < 0.40        -> REJECT / HALLUCINATION

TPS is always represented as a value between 0 and 1.
"""


# ============================================================
# 1. CALCULATE TPS
# ============================================================

def calculate_tps(
    semantic_similarity,
    self_consistency,
    entropy
):
    """
    Calculate Truth Probability Score.

    Parameters
    ----------
    semantic_similarity : float
        Similarity between generated claim/answer
        and supporting evidence. Range: 0 to 1.

    self_consistency : float
        Consistency between multiple generated answers.
        Range: 0 to 1.

    entropy : float
        Normalized uncertainty/entropy.
        Range: 0 to 1.

    Returns
    -------
    float
        TPS value between 0 and 1.
    """

    # --------------------------------------------------------
    # Convert inputs to float
    # --------------------------------------------------------

    semantic_similarity = float(
        semantic_similarity
    )

    self_consistency = float(
        self_consistency
    )

    entropy = float(
        entropy
    )

    # --------------------------------------------------------
    # Keep all inputs inside 0-1
    # --------------------------------------------------------

    semantic_similarity = max(
        0.0,
        min(
            1.0,
            semantic_similarity
        )
    )

    self_consistency = max(
        0.0,
        min(
            1.0,
            self_consistency
        )
    )

    entropy = max(
        0.0,
        min(
            1.0,
            entropy
        )
    )

    # --------------------------------------------------------
    # Convert entropy into confidence
    #
    # Low entropy  -> high confidence
    # High entropy -> low confidence
    #
    # Example:
    #
    # entropy = 0.10
    # confidence = 1 - 0.10 = 0.90
    # --------------------------------------------------------

    entropy_confidence = (
        1.0 - entropy
    )

    # --------------------------------------------------------
    # TPS FORMULA
    # --------------------------------------------------------

    tps = (

        0.5 * semantic_similarity

        +

        0.3 * self_consistency

        +

        0.2 * entropy_confidence

    )

    # --------------------------------------------------------
    # Final safety clamp
    # --------------------------------------------------------

    tps = max(
        0.0,
        min(
            1.0,
            tps
        )
    )

    return tps


# ============================================================
# 2. TPS DECISION ENGINE
# ============================================================

def get_tps_verdict(tps):
    """
    Convert TPS into the decision defined in the methodology.

    TPS >= 0.70
        -> RELIABLE / ACCEPT

    0.40 <= TPS < 0.70
        -> WARNING / UNCERTAIN

    TPS < 0.40
        -> REJECT / HALLUCINATION
    """

    tps = float(tps)

    # Keep TPS between 0 and 1

    tps = max(
        0.0,
        min(
            1.0,
            tps
        )
    )

    if tps >= 0.70:

        return "RELIABLE"

    elif tps >= 0.40:

        return "WARNING"

    else:

        return "REJECT"


# ============================================================
# 3. COMPLETE TPS RESULT
# ============================================================

def calculate_tps_result(
    semantic_similarity,
    self_consistency,
    entropy
):
    """
    Calculate TPS and return all intermediate values.
    """

    # Calculate entropy confidence

    entropy_confidence = (
        1.0 - float(entropy)
    )

    entropy_confidence = max(
        0.0,
        min(
            1.0,
            entropy_confidence
        )
    )

    # Calculate TPS

    tps = calculate_tps(

        semantic_similarity=
            semantic_similarity,

        self_consistency=
            self_consistency,

        entropy=
            entropy

    )

    # Calculate verdict

    verdict = get_tps_verdict(
        tps
    )

    return {

        "semantic_similarity":
            float(semantic_similarity),

        "self_consistency":
            float(self_consistency),

        "entropy":
            float(entropy),

        "entropy_confidence":
            entropy_confidence,

        "tps":
            tps,

        "verdict":
            verdict
    }


# ============================================================
# 4. TEST CASE DISPLAY
# ============================================================

def print_tps_result(
    test_name,
    result
):
    """
    Display TPS result in 0-1 format.
    """

    print()
    print(test_name)
    print("------------------------------------------")

    print(
        f"Semantic Similarity : "
        f"{result['semantic_similarity']:.3f}"
    )

    print(
        f"Self Consistency    : "
        f"{result['self_consistency']:.3f}"
    )

    print(
        f"Entropy             : "
        f"{result['entropy']:.3f}"
    )

    print(
        f"Entropy Confidence  : "
        f"{result['entropy_confidence']:.3f}"
    )

    print(
        f"TPS                 : "
        f"{result['tps']:.3f}"
    )

    print(
        f"Verdict             : "
        f"{result['verdict']}"
    )


# ============================================================
# 5. STANDALONE TPS TEST
# ============================================================

if __name__ == "__main__":

    print()
    print("==========================================")
    print("       TRUTHGUARD TPS TEST")
    print("==========================================")

    # ========================================================
    # TEST 1 - STRONG / RELIABLE ANSWER
    # ========================================================

    strong_result = calculate_tps_result(

        semantic_similarity=0.86,

        self_consistency=0.93,

        entropy=0.10

    )

    print_tps_result(
        "TEST 1 - Strong Answer",
        strong_result
    )

    # ========================================================
    # TEST 2 - MEDIUM / WARNING ANSWER
    # ========================================================

    medium_result = calculate_tps_result(

        semantic_similarity=0.60,

        self_consistency=0.65,

        entropy=0.40

    )

    print_tps_result(
        "TEST 2 - Medium Answer",
        medium_result
    )

    # ========================================================
    # TEST 3 - WEAK / REJECT ANSWER
    # ========================================================

    weak_result = calculate_tps_result(

        semantic_similarity=0.30,

        self_consistency=0.35,

        entropy=0.80

    )

    print_tps_result(
        "TEST 3 - Weak Answer",
        weak_result
    )

    # ========================================================
    # TEST 4 - PERFECT ANSWER
    # ========================================================

    perfect_result = calculate_tps_result(

        semantic_similarity=1.00,

        self_consistency=1.00,

        entropy=0.00

    )

    print_tps_result(
        "TEST 4 - Perfect Answer",
        perfect_result
    )

    # ========================================================
    # TEST 5 - COMPLETELY UNCERTAIN
    # ========================================================

    uncertain_result = calculate_tps_result(

        semantic_similarity=0.00,

        self_consistency=0.00,

        entropy=1.00

    )

    print_tps_result(
        "TEST 5 - Completely Uncertain",
        uncertain_result
    )

    # ========================================================
    # FINAL
    # ========================================================

    print()
    print("==========================================")
    print("          TPS TEST COMPLETE")
    print("==========================================")

    print()
    print("TPS Range : 0.000 - 1.000")

    print("Decision Rules:")
    print("TPS >= 0.70       -> RELIABLE / ACCEPT")
    print("0.40 <= TPS < 0.70 -> WARNING / UNCERTAIN")
    print("TPS < 0.40        -> REJECT / HALLUCINATION")

    print()