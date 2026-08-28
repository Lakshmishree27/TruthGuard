# ============================================================
# TRUTHGUARD - SELF CONSISTENCY VERIFICATION
# ============================================================

import re


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    if not text:
        return ""

    text = str(text).lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# TOKEN EXTRACTION
# ============================================================

def get_tokens(text):

    normalized = normalize_text(text)

    if not normalized:
        return set()

    stop_words = {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "of",
        "in",
        "on",
        "to",
        "for",
        "and",
        "or",
        "with",
        "from",
        "based",
        "provided",
        "provide",
        "evidence",
        "answer",
        "according",
        "current"
    }

    return {
        word
        for word in normalized.split()
        if len(word) > 2
        and word not in stop_words
    }


# ============================================================
# JACCARD SIMILARITY
# ============================================================

def jaccard_similarity(
    response_a,
    response_b
):

    tokens_a = get_tokens(
        response_a
    )

    tokens_b = get_tokens(
        response_b
    )

    if not tokens_a or not tokens_b:
        return 0.0

    intersection = tokens_a.intersection(
        tokens_b
    )

    union = tokens_a.union(
        tokens_b
    )

    if not union:
        return 0.0

    return (
        len(intersection)
        /
        len(union)
    )


# ============================================================
# PAIRWISE CONSISTENCY
# ============================================================

def calculate_pairwise_consistency(
    responses
):

    if not responses:
        return 0.0

    if len(responses) == 1:
        return 1.0

    scores = []

    print()
    print(
        "Pairwise response comparison:"
    )

    for i in range(
        len(responses)
    ):

        for j in range(
            i + 1,
            len(responses)
        ):

            score = jaccard_similarity(
                responses[i],
                responses[j]
            )

            scores.append(
                score
            )

            print(
                f"Response {i + 1} "
                f"vs Response {j + 1}: "
                f"{score:.4f}"
            )

    if not scores:
        return 0.0

    return (
        sum(scores)
        /
        len(scores)
    )


# ============================================================
# FINAL SELF-CONSISTENCY
# ============================================================

def calculate_self_consistency(
    responses
):

    if not responses:
        return 0.0

    if len(responses) == 1:
        return 1.0

    pairwise_score = (
        calculate_pairwise_consistency(
            responses
        )
    )

    return round(
        max(
            0.0,
            min(
                1.0,
                pairwise_score
            )
        ),
        4
    )


# ============================================================
# REPORT
# ============================================================

def print_self_consistency_report(
    responses
):

    print()
    print(
        "=========================================="
    )

    print(
        "TRUTHGUARD SELF-CONSISTENCY"
    )

    print(
        "=========================================="
    )

    print(
        "Generated responses:",
        len(responses)
    )

    for index, response in enumerate(
        responses,
        start=1
    ):

        print()
        print(
            f"Response {index}:"
        )

        print(
            response
        )

    score = calculate_self_consistency(
        responses
    )

    print()
    print(
        "=========================================="
    )

    print(
        "SELF-CONSISTENCY SCORE"
    )

    print(
        "=========================================="
    )

    print(
        f"Self-Consistency : {score:.4f}"
    )

    print(
        f"Self-Consistency : {score * 100:.2f}%"
    )


# ============================================================
# DIRECT TEST
# ============================================================

if __name__ == "__main__":

    test_responses = [

        """
        Based on the evidence provided,
        the answer is:

        Narendra Modi is the Prime Minister
        of India.
        """,

        """
        Based on the evidence provided,
        the current prime minister of India
        is Narendra Modi.
        """,

        """
        Based on the provided evidence,
        the current prime minister of India is:

        Narendra Modi.
        """
    ]

    print_self_consistency_report(
        test_responses
    )