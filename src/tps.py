def calculate_tps(
    semantic_similarity,
    self_consistency,
    token_probability,
    contradiction
):
    """
    Calculate a preliminary Truth Probability Score.

    All numerical values should be between 0 and 1.
    """

    # Apply a penalty when the answer contradicts
    # or is not sufficiently supported by the evidence.
    if contradiction == "CONTRADICTED":
        contradiction_penalty = 0.50

    elif contradiction == "UNCERTAIN":
        contradiction_penalty = 0.15

    else:
        contradiction_penalty = 0.0

    # Calculate the base score.
    base_score = (
        semantic_similarity * 0.40
        + self_consistency * 0.35
        + token_probability * 0.25
    )

    # Apply contradiction/uncertainty penalty.
    tps = base_score - contradiction_penalty

    # Keep TPS between 0 and 1.
    return max(0.0, min(1.0, tps))


if __name__ == "__main__":

    # ---------------------------------
    # Supported answer
    # ---------------------------------

    supported_score = calculate_tps(
        semantic_similarity=0.86,
        self_consistency=0.93,
        token_probability=0.74,
        contradiction="SUPPORTED"
    )

    # ---------------------------------
    # Contradicted answer
    # ---------------------------------

    contradicted_score = calculate_tps(
        semantic_similarity=0.67,
        self_consistency=1.00,
        token_probability=1.00,
        contradiction="CONTRADICTED"
    )

    # ---------------------------------
    # Uncertain answer
    # ---------------------------------

    uncertain_score = calculate_tps(
        semantic_similarity=0.47,
        self_consistency=1.00,
        token_probability=1.00,
        contradiction="UNCERTAIN"
    )

    # ---------------------------------
    # Display results
    # ---------------------------------

    print("TruthGuard TPS Test")
    print("===================")

    print(
        f"Supported TPS: "
        f"{supported_score * 100:.2f}%"
    )

    print(
        f"Contradicted TPS: "
        f"{contradicted_score * 100:.2f}%"
    )

    print(
        f"Uncertain TPS: "
        f"{uncertain_score * 100:.2f}%"
    )