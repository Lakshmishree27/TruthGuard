import re
import numpy as np

from transformers import pipeline
from sentence_transformers import SentenceTransformer


# ============================================================
# TRUTHGUARD FINAL ENGINE
# ============================================================

print("Loading TruthGuard Final Engine...")


# ============================================================
# 1. LOAD NLI MODEL
# ============================================================

nli_classifier = pipeline(
    "text-classification",
    model="facebook/bart-large-mnli"
)


# ============================================================
# 2. LOAD SEMANTIC SIMILARITY MODEL
# ============================================================

print("Loading semantic similarity model...")

semantic_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize(text):

    text = text.lower()

    text = re.sub(
        r"[^a-z0-9\s%]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ============================================================
# STRONG CLAIM DETECTION
# ============================================================

def detect_strong_claim(answer):

    text = normalize(answer)

    strong_words = [
        "always",
        "never",
        "exactly",
        "guaranteed",
        "only",
        "best",
        "better",
        "perfect",
        "100%",
        "99%",
        "one million"
    ]

    for word in strong_words:

        if word in text:
            return 1

    return 0


# ============================================================
# NEGATION DETECTION
# ============================================================

def detect_negation(answer):

    text = normalize(answer)

    negation_patterns = [
        "not",
        "never",
        "no",
        "cannot",
        "can't",
        "does not",
        "do not",
        "did not",
        "doesn't",
        "don't"
    ]

    for word in negation_patterns:

        if word in text:
            return 1

    return 0


# ============================================================
# DIRECT CONTRADICTION DETECTION
# ============================================================

def detect_direct_contradiction(
    evidence,
    answer
):

    evidence_text = normalize(evidence)
    answer_text = normalize(answer)

    contradiction_pairs = [

        ("labeled", "unlabeled"),
        ("unlabeled", "labeled"),

        ("ip addresses", "physical addresses"),
        ("physical addresses", "ip addresses"),

        ("last in first out", "first in first out"),
        ("first in first out", "last in first out"),

        ("ordered", "unordered"),
        ("unordered", "ordered"),

        ("reliable", "unreliable"),
        ("unreliable", "reliable"),

        ("connectionless", "connected"),
        ("connected", "connectionless"),

        (
            "continuous numerical values",
            "categorical labels"
        ),

        (
            "categorical labels",
            "continuous numerical values"
        ),

        (
            "query and manipulate relational databases",
            "edit images"
        ),

        (
            "rewards and penalties",
            "labeled examples"
        ),

        (
            "assigns data instances to predefined categories",
            "never assigns data to categories"
        ),

        (
            "predicts continuous numerical values",
            "predicts only categorical labels"
        ),

        (
            "assigns network configuration information",
            "never assigns network configuration information"
        ),

        (
            "connectionless transport communication",
            "requires a connection"
        ),

        (
            "function calls itself",
            "function never calls itself"
        ),

        (
            "divides a sorted search space",
            "never divides the search space"
        ),

        (
            "at most two children",
            "exactly five children"
        ),

        (
            "maps data to a fixed size hash value",
            "never maps data to a hash value"
        ),

        (
            "translates source code",
            "never translates source code"
        ),

        (
            "program in execution",
            "never a program in execution"
        ),

        (
            "references a key in another table",
            "never references a key in another table"
        )
    ]

    for evidence_phrase, answer_phrase in contradiction_pairs:

        if (
            evidence_phrase in evidence_text
            and answer_phrase in answer_text
        ):
            return 1

    return 0


# ============================================================
# NEGATION CONTRADICTION
# ============================================================

def detect_negation_contradiction(
    evidence,
    answer
):

    evidence_text = normalize(evidence)
    answer_text = normalize(answer)


    # --------------------------------------------------------
    # NEVER
    # --------------------------------------------------------

    if "never" in answer_text:

        answer_without_never = answer_text.replace(
            "never",
            ""
        )

        answer_without_never = re.sub(
            r"\s+",
            " ",
            answer_without_never
        ).strip()

        evidence_words = set(
            evidence_text.split()
        )

        answer_words = set(
            answer_without_never.split()
        )

        if len(answer_words) > 0:

            overlap = (
                len(
                    evidence_words.intersection(
                        answer_words
                    )
                )
                /
                len(answer_words)
            )

            if overlap >= 0.60:
                return 1


    # --------------------------------------------------------
    # DOES NOT / DO NOT / CANNOT
    # --------------------------------------------------------

    negation_patterns = [
        "does not",
        "do not",
        "did not",
        "cannot",
        "can't",
        "doesn't",
        "don't"
    ]

    for pattern in negation_patterns:

        if pattern in answer_text:

            answer_without_negation = (
                answer_text.replace(
                    pattern,
                    ""
                )
            )

            answer_without_negation = re.sub(
                r"\s+",
                " ",
                answer_without_negation
            ).strip()

            evidence_words = set(
                evidence_text.split()
            )

            answer_words = set(
                answer_without_negation.split()
            )

            if len(answer_words) > 0:

                overlap = (
                    len(
                        evidence_words.intersection(
                            answer_words
                        )
                    )
                    /
                    len(answer_words)
                )

                if overlap >= 0.60:
                    return 1

    return 0


# ============================================================
# NLI ANALYSIS
# ============================================================

def analyze_nli(
    evidence,
    answer
):

    result = nli_classifier(
        {
            "text": evidence,
            "text_pair": answer
        },
        top_k=None
    )

    scores = {
        item["label"].upper(): item["score"]
        for item in result
    }

    entailment = scores.get(
        "ENTAILMENT",
        0.0
    )

    contradiction = scores.get(
        "CONTRADICTION",
        0.0
    )

    neutral = scores.get(
        "NEUTRAL",
        0.0
    )

    return (
        entailment,
        contradiction,
        neutral
    )


# ============================================================
# SEMANTIC SIMILARITY
# ============================================================

def calculate_semantic_similarity(
    evidence,
    answer
):

    evidence_embedding = semantic_model.encode(
        evidence,
        normalize_embeddings=True
    )

    answer_embedding = semantic_model.encode(
        answer,
        normalize_embeddings=True
    )

    similarity = float(
        np.dot(
            evidence_embedding,
            answer_embedding
        )
    )

    return similarity


# ============================================================
# TRUTH PROBABILITY SCORE
# ============================================================

def calculate_tps(
    relation,
    entailment,
    contradiction,
    neutral,
    semantic_similarity
):

    if relation == "SUPPORTED":

        # For supported answers, use the strongest
        # available support signal.
        tps = max(
            entailment,
            semantic_similarity
        ) * 100

    elif relation == "CONTRADICTED":

        tps = contradiction * 100

    else:

        # TPS here represents confidence in the
        # evidence being insufficient/neutral.
        tps = neutral * 100


    tps = max(
        0.0,
        min(100.0, tps)
    )

    return tps


# ============================================================
# FINAL TRUTHGUARD VERIFICATION
# ============================================================

def verify(
    evidence,
    answer
):

    # --------------------------------------------------------
    # NLI
    # --------------------------------------------------------

    entailment, contradiction, neutral = analyze_nli(
        evidence,
        answer
    )


    # --------------------------------------------------------
    # Additional signals
    # --------------------------------------------------------

    semantic_similarity = calculate_semantic_similarity(
        evidence,
        answer
    )

    strong_claim = detect_strong_claim(
        answer
    )

    negation = detect_negation(
        answer
    )

    direct_conflict = detect_direct_contradiction(
        evidence,
        answer
    )

    negation_conflict = detect_negation_contradiction(
        evidence,
        answer
    )


    # ========================================================
    # SUPPORT SIGNALS
    # ========================================================

    # A semantic similarity of 0.72+ can indicate
    # strong paraphrase-level support when there is
    # no significant contradiction.

    semantic_support = (
        semantic_similarity >= 0.72
        and contradiction < 0.20
    )


    # ========================================================
    # DECISION PRIORITY
    # ========================================================

    # --------------------------------------------------------
    # 1. EXPLICIT CONTRADICTION ALWAYS WINS
    # --------------------------------------------------------

    if direct_conflict == 1:

        relation = "CONTRADICTED"


    elif negation_conflict == 1:

        relation = "CONTRADICTED"


    # --------------------------------------------------------
    # 2. VERY STRONG NLI CONTRADICTION
    # --------------------------------------------------------

    elif (
        contradiction >= 0.90
        and contradiction > entailment
    ):

        relation = "CONTRADICTED"


    # --------------------------------------------------------
    # 3. STRONG NLI ENTAILMENT
    # --------------------------------------------------------

    elif (
        entailment >= 0.70
        and entailment > contradiction
    ):

        relation = "SUPPORTED"


    # --------------------------------------------------------
    # 4. STRONG SEMANTIC PARAPHRASE
    # --------------------------------------------------------

    elif semantic_support:

        relation = "SUPPORTED"


    # --------------------------------------------------------
    # 5. OTHERWISE INSUFFICIENT
    # --------------------------------------------------------

    else:

        relation = "INSUFFICIENT"


    # ========================================================
    # TPS
    # ========================================================

    tps = calculate_tps(
        relation,
        entailment,
        contradiction,
        neutral,
        semantic_similarity
    )


    # ========================================================
    # CONFIDENCE
    # ========================================================

    if relation == "SUPPORTED":

        confidence = max(
            entailment,
            semantic_similarity
        ) * 100


    elif relation == "CONTRADICTED":

        confidence = contradiction * 100


    else:

        confidence = neutral * 100


    confidence = max(
        0.0,
        min(100.0, confidence)
    )


    # ========================================================
    # EXPLANATION
    # ========================================================

    if relation == "SUPPORTED":

        explanation = (
            "The answer is supported by the provided evidence."
        )


    elif relation == "CONTRADICTED":

        explanation = (
            "The answer conflicts with the provided evidence."
        )


    else:

        explanation = (
            "The evidence does not provide enough support "
            "to verify the answer."
        )


    # ========================================================
    # RETURN RESULT
    # ========================================================

    return {

        "relation": relation,

        "entailment": entailment,

        "contradiction": contradiction,

        "neutral": neutral,

        "semantic_similarity": semantic_similarity,

        "strong_claim": strong_claim,

        "negation": negation,

        "direct_conflict": direct_conflict,

        "negation_conflict": negation_conflict,

        "tps": tps,

        "confidence": confidence,

        "explanation": explanation
    }


# ============================================================
# COMMAND LINE TEST
# ============================================================

if __name__ == "__main__":

    print()
    print("================================")
    print("TRUTHGUARD FINAL ENGINE")
    print("================================")


    evidence = input(
        "\nEnter evidence: "
    )


    answer = input(
        "\nEnter answer: "
    )


    print(
        "\nAnalyzing evidence-answer relationship..."
    )


    result = verify(
        evidence,
        answer
    )


    print()
    print("================================")
    print("TRUTHGUARD VERIFICATION RESULT")
    print("================================")


    print(
        f"\nEvidence Relation : "
        f"{result['relation']}"
    )


    print(
        f"\nEntailment       : "
        f"{result['entailment'] * 100:.2f}%"
    )


    print(
        f"Contradiction    : "
        f"{result['contradiction'] * 100:.2f}%"
    )


    print(
        f"Neutral          : "
        f"{result['neutral'] * 100:.2f}%"
    )


    print(
        f"Semantic Similarity : "
        f"{result['semantic_similarity'] * 100:.2f}%"
    )


    print(
        f"\nStrong Claim     : "
        f"{result['strong_claim']}"
    )


    print(
        f"Negation         : "
        f"{result['negation']}"
    )


    print(
        f"Direct Conflict  : "
        f"{result['direct_conflict']}"
    )


    print(
        f"Negation Conflict: "
        f"{result['negation_conflict']}"
    )


    print(
        f"\nTruth Probability Score : "
        f"{result['tps']:.2f}%"
    )


    print(
        f"Confidence              : "
        f"{result['confidence']:.2f}%"
    )


    print(
        f"\nExplanation: "
        f"{result['explanation']}"
    )