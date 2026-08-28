import ollama
from consistency_checker import analyze_consistency
from retriever import retrieve_evidence
from external_evidence import retrieve_external_evidence

from independent_sources import (
    collect_independent_sources,
    search_fresh_evidence
)

from evidence_agreement import analyze_evidence
from tps import calculate_tps
from claim_verifier import verify_answer_claims


# ============================================================
# TRUTHGUARD UNIFIED END-TO-END PIPELINE
# ============================================================


# ============================================================
# 1. CURRENT / FRESH QUESTION DETECTION
# ============================================================

def is_current_question(question):

    question_lower = str(
        question
    ).lower()

    current_terms = [
        "current",
        "currently",
        "latest",
        "today",
        "now",
        "present",
        "recent",
        "as of",
        "who is the current",
        "what is the current"
    ]

    return any(
        term in question_lower
        for term in current_terms
    )


# ============================================================
# 2. GENERATE STRICT EVIDENCE-GROUNDED ANSWER
# ============================================================

def generate_answer(
    question,
    evidence,
    strongest_source=None
):

    ordered_evidence = []

    # --------------------------------------------------------
    # FRESH / STRONGEST SOURCE FIRST
    # --------------------------------------------------------

    if strongest_source:

        strongest_text = strongest_source.get(
            "text",
            ""
        ).strip()

        if strongest_text:

            ordered_evidence.append(
                strongest_source
            )

    # --------------------------------------------------------
    # ADD REMAINING EVIDENCE
    # --------------------------------------------------------

    for item in evidence:

        text = item.get(
            "text",
            ""
        ).strip()

        if not text:
            continue

        already_added = False

        if strongest_source:

            strongest_text = strongest_source.get(
                "text",
                ""
            ).strip()

            if text == strongest_text:
                already_added = True

        if not already_added:

            ordered_evidence.append(
                item
            )

    # --------------------------------------------------------
    # BUILD EVIDENCE TEXT
    # --------------------------------------------------------

    evidence_blocks = []

    for index, item in enumerate(
        ordered_evidence,
        start=1
    ):

        source = item.get(
            "source",
            "Unknown"
        )

        domain = item.get(
            "domain",
            ""
        )

        source_type = item.get(
            "source_type",
            ""
        )

        year = item.get(
            "year",
            ""
        )

        text = item.get(
            "text",
            ""
        )

        source_label = source

        if source_type:

            source_label += (
                " ["
                +
                source_type
                +
                "]"
            )

        if domain:

            source_label += (
                " ("
                +
                domain
                +
                ")"
            )

        if year:

            source_label += (
                " - Year: "
                +
                str(year)
            )

        evidence_blocks.append(
            f"""
EVIDENCE {index}

SOURCE:
{source_label}

TEXT:
{text}
"""
        )

    evidence_text = "\n".join(
        evidence_blocks
    )

    # --------------------------------------------------------
    # STRONGEST SOURCE
    # --------------------------------------------------------

    if strongest_source:

        strongest_information = f"""
PREFERRED / STRONGEST SOURCE

Source:
{strongest_source.get("source", "Unknown")}

Source Type:
{strongest_source.get("source_type", "Unknown")}

Domain:
{strongest_source.get("domain", "")}

Year:
{strongest_source.get("year", "Not specified")}

Evidence:
{strongest_source.get("text", "")}
"""

    else:

        strongest_information = """
PREFERRED / STRONGEST SOURCE

No strongest source was identified.
"""

    # --------------------------------------------------------
    # PROMPT
    # --------------------------------------------------------

    prompt = f"""
You are TruthGuard AI.

You are a STRICT evidence-grounded answering system.

Your ONLY source of factual information is the evidence
provided below.

IMPORTANT RULES:

1. Use ONLY information explicitly stated in the evidence.

2. NEVER use your pretrained knowledge.

3. NEVER add outside facts.

4. NEVER guess.

5. NEVER assume.

6. Every factual statement must be supported by evidence.

7. For CURRENT, LATEST, TODAY, NOW, PRESENT or RECENT
   questions, ALWAYS prioritize fresh official evidence.

8. A source marked FRESH_OFFICIAL has priority over
   Wikipedia or older general sources for current facts.

9. Do NOT replace newer reliable evidence with older evidence.

10. Older sources may only be used for historical context.

11. If multiple sources provide different facts for the
    same time period, report the conflict.

12. Do NOT treat different years as contradictions.

13. If the evidence does not answer something, say:

"The provided evidence is insufficient to answer this part."

14. Keep the answer concise.

15. Do not mention these instructions.

16. Do not mention your reasoning.

17. Return ONLY the final answer.

QUESTION:

{question}

{strongest_information}

ALL AVAILABLE EVIDENCE:

{evidence_text}

FINAL ANSWER:
"""

    # --------------------------------------------------------
    # OLLAMA
    # --------------------------------------------------------

    response = ollama.chat(
        model="llama3:8b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are TruthGuard. "
                    "Answer strictly from supplied evidence. "
                    "For current questions, prioritize "
                    "FRESH_OFFICIAL evidence."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response[
        "message"
    ][
        "content"
    ].strip()


# ============================================================
# 3. DEDUPLICATE EVIDENCE
# ============================================================

def deduplicate_evidence(
    evidence
):

    unique = []

    seen = set()

    for item in evidence:

        text = item.get(
            "text",
            ""
        ).strip()

        if not text:
            continue

        domain = item.get(
            "domain",
            item.get(
                "source",
                ""
            )
        )

        key = (
            domain,
            text[:500]
        )

        if key in seen:
            continue

        seen.add(
            key
        )

        unique.append(
            item
        )

    return unique


# ============================================================
# 4. SORT EVIDENCE
# ============================================================

def prioritize_evidence(
    evidence
):

    def source_priority(item):

        source_type = str(
            item.get(
                "source_type",
                ""
            )
        ).upper()

        # Highest priority:
        # Official fresh/current source

        if source_type == "FRESH_OFFICIAL":
            return 100

        # Official government sources

        if (
            "OFFICIAL"
            in source_type
        ):
            return 90

        # International authoritative sources

        if source_type == "INTERNATIONAL":
            return 70

        # Wikipedia

        if source_type == "WIKIPEDIA":
            return 50

        # Everything else

        return 10

    return sorted(
        evidence,
        key=source_priority,
        reverse=True
    )


# ============================================================
# 5. PRINT EVIDENCE
# ============================================================

def print_evidence(
    evidence
):

    for index, item in enumerate(
        evidence,
        start=1
    ):

        print()

        print(
            "## Evidence "
            +
            str(index)
        )

        print()

        print(
            "Text       : "
            +
            item.get(
                "text",
                ""
            )
        )

        print(
            "Source     : "
            +
            item.get(
                "source",
                "Unknown"
            )
        )

        print(
            "Type       : "
            +
            item.get(
                "source_type",
                "Unknown"
            )
        )

        print(
            "Document   : "
            +
            item.get(
                "document",
                "Unknown"
            )
        )

        if item.get(
            "domain"
        ):

            print(
                "Domain     : "
                +
                item[
                    "domain"
                ]
            )

        if item.get(
            "year"
        ):

            print(
                "Year       : "
                +
                str(
                    item[
                        "year"
                    ]
                )
            )

        if item.get(
            "relevance"
        ) is not None:

            try:

                print(
                    "Relevance  : "
                    +
                    f"{float(item['relevance']) * 100:.2f}%"
                )

            except Exception:
                pass

        if item.get(
            "url"
        ):

            print(
                "URL        : "
                +
                item[
                    "url"
                ]
            )


# ============================================================
# 6. PRINT AGREEMENT
# ============================================================

def print_agreement(
    analysis
):

    if not analysis:

        print()

        print(
            "=========================================="
        )

        print(
            "TRUTHGUARD EVIDENCE AGREEMENT"
        )

        print(
            "=========================================="
        )

        print(
            "No agreement analysis available."
        )

        return

    agreement = analysis.get(
        "agreement",
        {}
    )

    print()

    print(
        "=========================================="
    )

    print(
        "TRUTHGUARD EVIDENCE AGREEMENT"
    )

    print(
        "=========================================="
    )

    print()

    print(
        "Source Families : "
        +
        str(
            agreement.get(
                "total_sources",
                0
            )
        )
    )

    print(
        "Comparisons     : "
        +
        str(
            agreement.get(
                "comparisons",
                0
            )
        )
    )

    print(
        "Agreement       : "
        +
        f"{agreement.get('agreement_percentage', 0):.2f}%"
    )

    print(
        "Different Years : "
        +
        str(
            agreement.get(
                "different_time_period",
                0
            )
        )
    )

    print(
        "Conflicts       : "
        +
        str(
            agreement.get(
                "conflict_count",
                0
            )
        )
    )

    # --------------------------------------------------------
    # COMPARISONS
    # --------------------------------------------------------

    comparisons = agreement.get(
        "comparison_results",
        []
    )

    if comparisons:

        print()

        print(
            "SOURCE COMPARISONS"
        )

        for result in comparisons:

            print()

            print(
                result.get(
                    "source_a",
                    "Unknown"
                )
                +
                " vs "
                +
                result.get(
                    "source_b",
                    "Unknown"
                )
            )

            print(
                "Relation        : "
                +
                result.get(
                    "relation",
                    "UNKNOWN"
                )
            )

            print(
                "Years           : "
                +
                str(
                    result.get(
                        "year_a"
                    )
                )
                +
                " vs "
                +
                str(
                    result.get(
                        "year_b"
                    )
                )
            )

            print(
                "Explanation     : "
                +
                result.get(
                    "explanation",
                    ""
                )
            )

    # --------------------------------------------------------
    # STRONGEST SOURCE
    # --------------------------------------------------------

    strongest = analysis.get(
        "strongest_source"
    )

    print()

    print(
        "STRONGEST SOURCE"
    )

    if strongest:

        print(
            "Source Type     : "
            +
            strongest.get(
                "source_type",
                "UNKNOWN"
            )
        )

        print(
            "Domain          : "
            +
            strongest.get(
                "domain",
                strongest.get(
                    "source",
                    "UNKNOWN"
                )
            )
        )

        print(
            "Document        : "
            +
            strongest.get(
                "document",
                "UNKNOWN"
            )
        )

    else:

        print(
            "None"
        )

    # --------------------------------------------------------
    # FRESHNESS
    # --------------------------------------------------------

    print()

    print(
        "FRESHNESS"
    )

    for item in analysis.get(
        "freshness",
        []
    ):

        print(
            str(
                item.get(
                    "domain",
                    "Unknown"
                )
            )
            +
            " : "
            +
            str(
                item.get(
                    "year"
                )
            )
            +
            " | "
            +
            str(
                item.get(
                    "freshness",
                    "UNKNOWN"
                )
            )
        )

    print()

    print(
        "Truth Probability Score : "
        +
        str(
            analysis.get(
                "truth_probability",
                0
            )
        )
        +
        "%"
    )


# ============================================================
# 7. FINAL TRUTH SCORE
# ============================================================

# ============================================================
# 7. FINAL TRUTH SCORE / TPS
# ============================================================

# ============================================================
# 7. FINAL TRUTH SCORE / TPS
# ============================================================

# ============================================================
# 7. FINAL TRUTH SCORE / TPS
# ============================================================

def calculate_final_truth_score(
    evidence_score,
    verification,
    consistency_score=0.0,
    entropy_confidence=1.0
):
    """
    Calculate Truth Probability Score (TPS).

    TPS range:
        0.0 to 1.0

    Formula:

        TPS =
            0.50 * Semantic Similarity
          + 0.30 * Self Consistency
          + 0.20 * Entropy Confidence

    Components:

        Semantic Similarity
            -> How well the answer is supported
               by the retrieved evidence.

        Self Consistency
            -> How similar multiple generated
               answers are.

        Entropy Confidence
            -> Confidence based on uncertainty.

    Decision Rules:

        TPS >= 0.70
            -> RELIABLE

        0.40 <= TPS < 0.70
            -> WARNING

        TPS < 0.40
            -> REJECT
    """

    # --------------------------------------------------------
    # 1. NORMALIZE SEMANTIC SIMILARITY
    # --------------------------------------------------------

    try:
        semantic_similarity = float(
            evidence_score
        )
    except (TypeError, ValueError):
        semantic_similarity = 0.0

    # If the value is accidentally 0-100,
    # convert it to 0-1.

    if semantic_similarity > 1.0:
        semantic_similarity /= 100.0

    semantic_similarity = max(
        0.0,
        min(
            1.0,
            semantic_similarity
        )
    )

    # --------------------------------------------------------
    # 2. NORMALIZE CONSISTENCY
    # --------------------------------------------------------

    try:
        self_consistency = float(
            consistency_score
        )
    except (TypeError, ValueError):
        self_consistency = 0.0

    if self_consistency > 1.0:
        self_consistency /= 100.0

    self_consistency = max(
        0.0,
        min(
            1.0,
            self_consistency
        )
    )

    # --------------------------------------------------------
    # 3. NORMALIZE ENTROPY CONFIDENCE
    # --------------------------------------------------------

    try:
        entropy_conf = float(
            entropy_confidence
        )
    except (TypeError, ValueError):
        entropy_conf = 0.0

    if entropy_conf > 1.0:
        entropy_conf /= 100.0

    entropy_conf = max(
        0.0,
        min(
            1.0,
            entropy_conf
        )
    )

    # --------------------------------------------------------
    # 4. TPS FORMULA
    # --------------------------------------------------------

    tps = (
        0.50 * semantic_similarity
        +
        0.30 * self_consistency
        +
        0.20 * entropy_conf
    )

    # --------------------------------------------------------
    # 5. SAFETY CLAMP
    # --------------------------------------------------------

    tps = max(
        0.0,
        min(
            1.0,
            tps
        )
    )

    # --------------------------------------------------------
    # 6. ROUND
    # --------------------------------------------------------

    return round(
        tps,
        3
    )
# ============================================================
# 8. FINAL VERDICT
# ============================================================

def get_final_verdict(
    truth_score,
    conflicts,
    insufficient
):

    if conflicts > 0:

        return (
            "CONFLICTING EVIDENCE"
        )

    if truth_score >= 85:

        return (
            "HIGH CONFIDENCE"
        )

    if truth_score >= 70:

        return (
            "GOOD CONFIDENCE"
        )

    if truth_score >= 50:

        return (
            "MODERATE CONFIDENCE"
        )

    return (
        "INSUFFICIENT EVIDENCE"
    )


# ============================================================
# 9. MAIN TRUTHGUARD QUERY
# ============================================================

def truthguard_query(
    question
):

    question = str(
        question
    ).strip()

    if not question:

        return {
            "question": question,
            "answer": "Please enter a question.",
            "evidence": [],
            "evidence_type": "NONE",
            "agreement": None,
            "verification": {
                "claims": [],
                "overall": {
                    "overall_relation": "INSUFFICIENT",
                    "supported": 0,
                    "contradicted": 0,
                    "insufficient": 1,
                    "support_percentage": 0.0
                }
            },
            "final_verdict":
                "INSUFFICIENT EVIDENCE",
            "final_truth_score":
                0.0
        }

    # ========================================================
    # 1. DETECT CURRENT QUESTION
    # ========================================================

    current_question = is_current_question(
        question
    )

    # ========================================================
    # 2. FRESH OFFICIAL EVIDENCE
    # ========================================================

    fresh_evidence = []

    if current_question:

        print(
            "\nCurrent/latest question detected."
        )

        print(
            "Priority: FRESH OFFICIAL EVIDENCE"
        )

        print(
            "\nSearching fresh/current evidence..."
        )

        fresh_evidence = (
            search_fresh_evidence(
                question
            )
        )

        if fresh_evidence:

            print(
                "Fresh official evidence retrieved:"
                +
                " "
                +
                str(
                    len(
                        fresh_evidence
                    )
                )
            )

        else:

            print(
                "No fresh official evidence found."
            )

    # ========================================================
    # 3. LOCAL RAG
    # ========================================================

    print(
        "\nRetrieving local evidence..."
    )

    local_evidence = retrieve_evidence(
        question,
        top_k=3
    )

    # ========================================================
    # 4. INDEPENDENT SOURCES
    # ========================================================

    print(
        "\nSearching independent sources..."
    )

    independent_evidence = (
        collect_independent_sources(
            question
        )
    )

    # ========================================================
    # 5. EXTERNAL FALLBACK
    # ========================================================

    if not independent_evidence:

        print(
            "\nNo independent sources found."
        )

        print(
            "Searching external evidence..."
        )

        independent_evidence = (
            retrieve_external_evidence(
                question,
                limit=3
            )
        )

    # ========================================================
    # 6. COMBINE
    # ========================================================

    combined_evidence = []

    # IMPORTANT:
    # Fresh official evidence is added FIRST.

    if fresh_evidence:

        combined_evidence.extend(
            fresh_evidence
        )

    if local_evidence:

        combined_evidence.extend(
            local_evidence
        )

    if independent_evidence:

        combined_evidence.extend(
            independent_evidence
        )

    combined_evidence = (
        deduplicate_evidence(
            combined_evidence
        )
    )

    # ========================================================
    # 7. PRIORITIZE
    # ========================================================

    combined_evidence = (
        prioritize_evidence(
            combined_evidence
        )
    )

    # ========================================================
    # 8. NO EVIDENCE
    # ========================================================

    if not combined_evidence:

        return {
            "question": question,

            "answer": (
                "The available evidence is "
                "insufficient to answer the question."
            ),

            "evidence": [],

            "evidence_type": "NONE",

            "agreement": None,

            "verification": {
                "claims": [],

                "overall": {
                    "overall_relation":
                        "INSUFFICIENT",

                    "supported": 0,

                    "contradicted": 0,

                    "insufficient": 1,

                    "support_percentage": 0.0
                }
            },

            "final_verdict":
                "INSUFFICIENT EVIDENCE",

            "final_truth_score":
                0.0
        }

    # ========================================================
    # 9. EVIDENCE TYPE
    # ========================================================

    if fresh_evidence:

        if local_evidence:

            evidence_type = (
                "FRESH OFFICIAL + LOCAL"
            )

        else:

            evidence_type = (
                "FRESH OFFICIAL"
            )

    elif local_evidence and independent_evidence:

        evidence_type = (
            "LOCAL + INDEPENDENT"
        )

    elif local_evidence:

        evidence_type = "LOCAL"

    else:

        evidence_type = "INDEPENDENT"

    # ========================================================
    # 10. AGREEMENT
    # ========================================================

    print(
        "\nAnalyzing evidence agreement..."
    )

    agreement_analysis = (
        analyze_evidence(
            combined_evidence
        )
    )

    strongest_source = (
        agreement_analysis.get(
            "strongest_source"
        )
    )

    # ========================================================
    # IMPORTANT:
    # FORCE FRESH OFFICIAL SOURCE AS STRONGEST
    # FOR CURRENT QUESTIONS
    # ========================================================

    if current_question and fresh_evidence:

        strongest_source = (
            fresh_evidence[0]
        )

        # Put it first

        ordered = [
            strongest_source
        ]

        for item in combined_evidence:

            if item is strongest_source:

                continue

            if (
                item.get("text", "")
                ==
                strongest_source.get(
                    "text",
                    ""
                )
            ):

                continue

            ordered.append(
                item
            )

        combined_evidence = ordered

    # ========================================================
    # 11. GENERATE ANSWER
    # ========================================================

    print(
        "\nGenerating answer..."
    )

    answer = generate_answer(
        question,
        combined_evidence,
        strongest_source
    )
        # ========================================================
    # 11A. MULTI-GENERATION CONSISTENCY
    # ========================================================

    print(
        "\nRunning multi-generation consistency analysis..."
    )

    consistency_analysis = analyze_consistency(
        question,
        combined_evidence,
        num_answers=3
    )

    consistency_score = (
        consistency_analysis.get(
            "consistency_score",
            0.0
        )
    )

    consistency_verdict = (
        consistency_analysis.get(
            "consistency_verdict",
            "UNKNOWN"
        )
    )

    print(
        f"\nConsistency Score: "
        f"{consistency_score * 100:.2f}%"
    )

    print(
        f"Consistency Verdict: "
        f"{consistency_verdict}"
    )
    # ========================================================
    # 12. CLAIM VERIFICATION
    # ========================================================

    print(
        "\nRunning claim-level "
        "TruthGuard verification..."
    )

    verification = (
        verify_answer_claims(
            answer,
            combined_evidence
        )
    )

    # ========================================================
    # 13. OVERALL
    # ========================================================

    overall = verification.get(
        "overall",
        {}
    )

    evidence_score = (
        agreement_analysis.get(
            "truth_probability",
            0
        )
    )

    final_truth_score = (
        calculate_final_truth_score(
            evidence_score,
            verification
        )
    )

    conflicts = (
        agreement_analysis.get(
            "agreement",
            {}
        ).get(
            "conflict_count",
            0
        )
    )

    insufficient = overall.get(
        "insufficient",
        0
    )

    final_verdict = (
        get_final_verdict(
            final_truth_score,
            conflicts,
            insufficient
        )
    )

    # ========================================================
    # 14. RETURN
    # ========================================================

    return {

        "question":
            question,

        "answer":
            answer,

        "evidence":
            combined_evidence,

        "evidence_type":
            evidence_type,

        "agreement":
            agreement_analysis,

        "verification":
            verification,
                "consistency":
        consistency_analysis,

    "consistency_score":
        consistency_score,

        "final_verdict":
            final_verdict,

        "final_truth_score":
            final_truth_score
    }


# ============================================================
# 10. TERMINAL APPLICATION
# ============================================================

if __name__ == "__main__":

    print()

    print(
        "=========================================="
    )

    print(
        "       TRUTHGUARD END-TO-END ENGINE"
    )

    print(
        "=========================================="
    )

    question = input(
        "\nEnter your question: "
    )

    result = truthguard_query(
        question
    )

    # ========================================================
    # QUESTION
    # ========================================================

    print()

    print(
        "=========================================="
    )

    print(
        "QUESTION"
    )

    print(
        "=========================================="
    )

    print(
        result[
            "question"
        ]
    )

    # ========================================================
    # ANSWER
    # ========================================================

    print()

    print(
        "=========================================="
    )

    print(
        "TRUTHGUARD ANSWER"
    )

    print(
        "=========================================="
    )

    print(
        result[
            "answer"
        ]
    )

    # ========================================================
    # EVIDENCE
    # ========================================================

    print()

    print(
        "=========================================="
    )

    print(
        "EVIDENCE"
    )

    print(
        "=========================================="
    )

    print()

    print(
        "Evidence Type: "
        +
        result[
            "evidence_type"
        ]
    )

    print_evidence(
        result[
            "evidence"
        ]
    )

    # ========================================================
    # AGREEMENT
    # ========================================================

    print_agreement(
        result[
            "agreement"
        ]
    )

    # ========================================================
    # CLAIM VERIFICATION
    # ========================================================

    verification = result[
        "verification"
    ]

    print()

    print(
        "=========================================="
    )

    print(
        "TRUTHGUARD CLAIM VERIFICATION"
    )

    print(
        "=========================================="
    )

    for claim in verification.get(
        "claims",
        []
    ):

        print()

        print(
            "Claim "
            +
            str(
                claim.get(
                    "claim_id",
                    "?"
                )
            )
            +
            ":"
        )

        print(
            "Text       : "
            +
            claim.get(
                "claim",
                ""
            )
        )

        print(
            "Subject    : "
            +
            str(
                claim.get(
                    "subject"
                )
            )
        )

        print(
            "Relation   : "
            +
            claim.get(
                "relation",
                "UNKNOWN"
            )
        )

        print(
            "Similarity : "
            +
            f"{claim.get('semantic_similarity', 0) * 100:.2f}%"
        )

        print(
            "Confidence : "
            +
            f"{claim.get('confidence', 0):.2f}%"
        )

        if claim.get(
            "evidence"
        ):

            print(
                "Evidence   : "
                +
                claim[
                    "evidence"
                ].get(
                    "text",
                    ""
                )
            )

            print(
                "Source     : "
                +
                claim[
                    "evidence"
                ].get(
                    "source",
                    "Unknown"
                )
            )

        print(
            "Explanation: "
            +
            claim.get(
                "explanation",
                ""
            )
        )

        print(
            "---"
        )

    # ========================================================
    # OVERALL VERIFICATION
    # ========================================================

    overall = verification.get(
        "overall",
        {}
    )

    print()

    print(
        "=========================================="
    )

    print(
        "OVERALL CLAIM VERIFICATION"
    )

    print(
        "=========================================="
    )

    print(
        "\nOverall Relation : "
        +
        overall.get(
            "overall_relation",
            "UNKNOWN"
        )
    )

    print(
        "Supported       : "
        +
        str(
            overall.get(
                "supported",
                0
            )
        )
    )

    print(
        "Contradicted    : "
        +
        str(
            overall.get(
                "contradicted",
                0
            )
        )
    )

    print(
        "Insufficient    : "
        +
        str(
            overall.get(
                "insufficient",
                0
            )
        )
    )

    print(
        "Support         : "
        +
        f"{overall.get('support_percentage', 0):.2f}%"
    )

    # ========================================================
    # FINAL VERDICT
    # ========================================================

    print()

    print(
        "=========================================="
    )

    print(
        "TRUTHGUARD FINAL VERDICT"
    )

    print(
        "=========================================="
    )

    print()

    print(
        "Final Truth Probability : "
        +
        str(
            result.get(
                "final_truth_score",
                0
            )
        )
        +
        "%"
    )

    print(
        "Verdict                  : "
        +
        result.get(
            "final_verdict",
            "UNKNOWN"
        )
    )

    print()

    print(
        "=========================================="
    )