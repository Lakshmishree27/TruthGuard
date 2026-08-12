def classify_tps(tps):
    """
    Convert TPS into a preliminary TruthGuard decision.

    TPS should be between 0 and 1.
    """

    if tps >= 0.80:
        return "VERIFIED"

    elif tps >= 0.60:
        return "WARNING"

    else:
        return "REJECT"


if __name__ == "__main__":

    test_scores = [
        0.95,
        0.83,
        0.72,
        0.55,
        0.30
    ]

    print("TruthGuard Decision Engine")
    print("==========================")

    for score in test_scores:

        decision = classify_tps(score)

        print(
            f"TPS: {score * 100:.2f}%"
            f" → {decision}"
        )