import re

from truthguard_engine import verify


# ============================================================
# TRUTHGUARD CLAIM-LEVEL VERIFIER
# ============================================================


# ============================================================
# CLEAN TEXT
# ============================================================

def clean_text(text):

    if text is None:
        return ""

    text = str(text)

    text = re.sub(
        r"\*\*",
        "",
        text
    )

    text = re.sub(
        r"\*",
        "",
        text
    )

    text = re.sub(
        r"`",
        "",
        text
    )

    text = re.sub(
        r"#+\s*",
        "",
        text
    )

    return text.strip()


# ============================================================
# NORMALIZE TEXT
# ============================================================

def normalize(text):

    text = clean_text(
        text
    ).lower()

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
# DETECT SUBJECT
# ============================================================

def detect_subject(text):

    text = normalize(
        text
    )

    subjects = [

        # AI / ML
        "unsupervised learning",
        "supervised learning",
        "reinforcement learning",
        "deep learning",
        "machine learning",
        "natural language processing",
        "computer vision",

        # Security
        "encryption software",
        "disk encryption",
        "end to end encryption",
        "encryption",

        # General entities
        "india",
        "china",
        "united states",
        "world bank",
        "wikipedia",
        "whatsapp",

        # General topics
        "population"
    ]

    for subject in subjects:

        if subject in text:

            return subject

    return None


# ============================================================
# NEGATIVE CLAIM DETECTION
# ============================================================

def is_negative_claim(text):

    text = normalize(
        text
    )

    negative_patterns = [

        "does not",
        "do not",
        "doesnt",
        "dont",
        "cannot",
        "cant",
        "never",
        "no "
    ]

    for pattern in negative_patterns:

        if pattern in text:

            return True

    return False


# ============================================================
# WORD OVERLAP
# ============================================================

def word_overlap(
    claim,
    evidence
):

    claim_words = set(
        normalize(
            claim
        ).split()
    )

    evidence_words = set(
        normalize(
            evidence
        ).split()
    )

    if not claim_words:

        return 0.0

    common = (
        claim_words
        .intersection(
            evidence_words
        )
    )

    return (
        len(common)
        /
        len(claim_words)
    )


# ============================================================
# EXTRACT NUMBERS
# ============================================================

def extract_numbers(text):

    if not text:

        return []

    return re.findall(
        r"\b\d[\d,]*(?:\.\d+)?\b",
        str(text)
    )


# ============================================================
# EXTRACT YEARS
# ============================================================

def extract_years(text):

    if not text:

        return []

    return re.findall(
        r"\b(?:19|20)\d{2}\b",
        str(text)
    )


# ============================================================
# NUMBER MATCH SCORE
# ============================================================

def number_match_score(
    claim_text,
    evidence_item
):

    claim_numbers = extract_numbers(
        claim_text
    )

    if not claim_numbers:

        return 0.0

    evidence_text = str(
        evidence_item.get(
            "text",
            ""
        )
    )

    evidence_numbers = extract_numbers(
        evidence_text
    )

    if not evidence_numbers:

        return 0.0

    matches = 0

    for claim_number in claim_numbers:

        normalized_claim = (
            claim_number
            .replace(",", "")
        )

        for evidence_number in evidence_numbers:

            normalized_evidence = (
                evidence_number
                .replace(",", "")
            )

            if (
                normalized_claim
                ==
                normalized_evidence
            ):

                matches += 1

                break

    if matches == 0:

        return 0.0

    return min(
        0.50,
        matches * 0.25
    )


# ============================================================
# SOURCE MATCH SCORE
# ============================================================

def source_match_score(
    claim_text,
    evidence_item
):

    claim_lower = (
        claim_text.lower()
    )

    source = str(
        evidence_item.get(
            "source",
            ""
        )
    ).lower()

    domain = str(
        evidence_item.get(
            "domain",
            ""
        )
    ).lower()

    source_checks = [

        (
            "world bank",
            "world bank",
            "worldbank.org"
        ),

        (
            "wikipedia",
            "wikipedia",
            "wikipedia.org"
        ),

        (
            "united nations",
            "united nations",
            "un.org"
        ),

        (
            "u.n.",
            "united nations",
            "un.org"
        )
    ]

    for (
        phrase,
        source_name,
        source_domain
    ) in source_checks:

        if phrase in claim_lower:

            if (
                source_name in source
                or
                source_domain in domain
            ):

                return 0.35

    return 0.0


# ============================================================
# YEAR MATCH SCORE
# ============================================================

def year_match_score(
    claim_text,
    evidence_item
):

    claim_years = extract_years(
        claim_text
    )

    if not claim_years:

        return 0.0

    evidence_text = str(
        evidence_item.get(
            "text",
            ""
        )
    )

    evidence_years = extract_years(
        evidence_text
    )

    item_year = evidence_item.get(
        "year"
    )

    if item_year is not None:

        evidence_years.append(
            str(item_year)
        )

    for year in claim_years:

        if year in evidence_years:

            return 0.35

    return 0.0


# ============================================================
# CLAIM DUPLICATE DETECTION
# ============================================================

def claims_are_similar(
    claim_a,
    claim_b
):

    a = normalize(
        claim_a
    )

    b = normalize(
        claim_b
    )

    if not a or not b:

        return False

    if a == b:

        return True

    words_a = set(
        a.split()
    )

    words_b = set(
        b.split()
    )

    if not words_a or not words_b:

        return False

    overlap = (
        len(
            words_a.intersection(
                words_b
            )
        )
        /
        min(
            len(words_a),
            len(words_b)
        )
    )

    return overlap >= 0.75


# ============================================================
# META EXPLANATION DETECTION
# ============================================================

def is_meta_explanation(text):

    lower = normalize(
        text
    )

    meta_patterns = [

        "this answer is supported",

        "this answer is based",

        "the answer is supported",

        "the answer is based",

        "the evidence supports",

        "the evidence explicitly states",

        "the provided evidence supports",

        "according to the strongest source",

        "according to the preferred source",

        "this is supported by",

        "this is based on",

        "the evidence shows",

        "the evidence indicates",

        "the evidence explicitly"
    ]

    for pattern in meta_patterns:

        if pattern in lower:

            return True

    return False


# ============================================================
# EXTRACT CLAIMS
# ============================================================

def extract_claims(answer):

    answer = clean_text(
        answer
    )

    # --------------------------------------------------------
    # Remove common prefixes
    # --------------------------------------------------------

    answer = re.sub(
        r"\baccording to the evidence[:,]?\s*",
        "",
        answer,
        flags=re.IGNORECASE
    )

    answer = re.sub(
        r"\baccording to the provided evidence[:,]?\s*",
        "",
        answer,
        flags=re.IGNORECASE
    )

    answer = re.sub(
        r"\bbased on the evidence[:,]?\s*",
        "",
        answer,
        flags=re.IGNORECASE
    )

    answer = re.sub(
        r"\bbased on the provided evidence[:,]?\s*",
        "",
        answer,
        flags=re.IGNORECASE
    )

    # --------------------------------------------------------
    # Split sentences
    # --------------------------------------------------------

    sentences = re.split(
        r"(?<=[.!?])\s+",
        answer
    )

    claims = []

    previous_subject = None

    filler_phrases = [

        "i'm happy to help",
        "i am happy to help",
        "i'd be happy to help",
        "i am truthguard",
        "i'm truthguard",
        "i'll do my best",
        "i can help",
        "sure",
        "of course",
        "here is my response",
        "here's my response",
        "let me explain",
        "hope this helps",
        "i'm truthguard ai",
        "i am truthguard ai",
        "i'll provide",
        "i will provide"
    ]

    # --------------------------------------------------------
    # Process sentences
    # --------------------------------------------------------

    for sentence in sentences:

        sentence = sentence.strip()

        if not sentence:

            continue

        # Remove bullets

        sentence = re.sub(
            r"^[-*•]\s*",
            "",
            sentence
        ).strip()

        if not sentence:

            continue

        # Remove markdown

        cleaned_sentence = re.sub(
            r"[*_`]",
            "",
            sentence
        ).strip()

        if not cleaned_sentence:

            continue

        # Ignore questions

        if cleaned_sentence.endswith("?"):

            continue

        # Ignore headings

        if re.match(
            r"^(part\s+\d+|answer|summary|conclusion|final answer)\s*:?\s*$",
            cleaned_sentence,
            flags=re.IGNORECASE
        ):

            continue

        # Ignore filler

        lower_sentence = (
            cleaned_sentence
            .lower()
            .strip()
        )

        if lower_sentence in filler_phrases:

            continue

        # Ignore very short fragments

        if len(
            cleaned_sentence.split()
        ) < 4:

            continue

        # Ignore meta explanations

        if is_meta_explanation(
            cleaned_sentence
        ):

            continue

        # ----------------------------------------------------
        # Remove presentation prefixes
        # ----------------------------------------------------

        claim_text = cleaned_sentence

        claim_text = re.sub(
            r"^according to the evidence[:,]?\s*",
            "",
            claim_text,
            flags=re.IGNORECASE
        )

        claim_text = re.sub(
            r"^according to the provided evidence[:,]?\s*",
            "",
            claim_text,
            flags=re.IGNORECASE
        )

        claim_text = re.sub(
            r"^based on the evidence[:,]?\s*",
            "",
            claim_text,
            flags=re.IGNORECASE
        )

        claim_text = re.sub(
            r"^based on the provided evidence[:,]?\s*",
            "",
            claim_text,
            flags=re.IGNORECASE
        )

        claim_text = re.sub(
            r"^therefore,\s*i\s+(?:can\s+)?conclude\s+that\s+",
            "",
            claim_text,
            flags=re.IGNORECASE
        )

        claim_text = re.sub(
            r"^i\s+(?:can\s+)?confidently\s+(?:say|answer|conclude)\s+that\s+",
            "",
            claim_text,
            flags=re.IGNORECASE
        )

        claim_text = re.sub(
            r"^so,\s*(?:my\s+answer\s+is|the\s+answer\s+is)\s*:?\s*",
            "",
            claim_text,
            flags=re.IGNORECASE
        )

        claim_text = claim_text.strip()

        if not claim_text:

            continue

        # ----------------------------------------------------
        # Detect subject
        # ----------------------------------------------------

        subject = detect_subject(
            claim_text
        )

        # ----------------------------------------------------
        # Resolve pronouns
        # ----------------------------------------------------

        if subject is None:

            if (
                previous_subject is not None
                and
                re.search(
                    r"\b(it|this|that|they)\b",
                    claim_text,
                    flags=re.IGNORECASE
                )
            ):

                subject = previous_subject

        if subject is not None:

            previous_subject = subject

        # ----------------------------------------------------
        # Remove duplicate claims
        # ----------------------------------------------------

        duplicate = False

        for existing in claims:

            if claims_are_similar(
                claim_text,
                existing["text"]
            ):

                duplicate = True

                break

        if duplicate:

            continue

        # ----------------------------------------------------
        # Store claim
        # ----------------------------------------------------

        claims.append({

            "text":
                claim_text,

            "subject":
                subject
        })

    return claims


# ============================================================
# NORMALIZE VERIFICATION RESULT
# ============================================================

def normalize_verification_result(
    result
):

    if not isinstance(
        result,
        dict
    ):

        return {

            "relation":
                "INSUFFICIENT",

            "similarity":
                0.0,

            "confidence":
                0.0
        }

    relation = str(
        result.get(
            "relation",
            "INSUFFICIENT"
        )
    ).upper()

    similarity = result.get(
        "similarity",
        result.get(
            "semantic_similarity",
            0.0
        )
    )

    confidence = result.get(
        "confidence",
        similarity
    )

    try:

        similarity = float(
            similarity
        )

    except:

        similarity = 0.0

    try:

        confidence = float(
            confidence
        )

    except:

        confidence = similarity

    # Some engines return percentages
    # such as 85 instead of 0.85.

    if similarity > 1:

        similarity = (
            similarity / 100.0
        )

    if confidence > 1:

        confidence = (
            confidence / 100.0
        )

    similarity = max(
        0.0,
        min(
            1.0,
            similarity
        )
    )

    confidence = max(
        0.0,
        min(
            1.0,
            confidence
        )
    )

    return {

        "relation":
            relation,

        "similarity":
            similarity,

        "confidence":
            confidence
    }


# ============================================================
# VERIFY ONE CLAIM
# ============================================================

def verify_single_claim(
    claim,
    subject,
    evidence,
    strongest_source=None
):

    candidates = []

    claim_text = clean_text(
        claim
    )

    # --------------------------------------------------------
    # Check every evidence item
    # --------------------------------------------------------

    for item in evidence:

        evidence_text = str(
            item.get(
                "text",
                ""
            )
        ).strip()

        if not evidence_text:

            continue

        # ----------------------------------------------------
        # Semantic verification
        # ----------------------------------------------------

        try:

            raw_result = verify(
                claim_text,
                evidence_text
            )

            verification_result = (
                normalize_verification_result(
                    raw_result
                )
            )

        except Exception:

            verification_result = {

                "relation":
                    "INSUFFICIENT",

                "similarity":
                    0.0,

                "confidence":
                    0.0
            }

        relation = (
            verification_result[
                "relation"
            ]
        )

        similarity = (
            verification_result[
                "similarity"
            ]
        )

        confidence = (
            verification_result[
                "confidence"
            ]
        )

        # ----------------------------------------------------
        # Additional signals
        # ----------------------------------------------------

        overlap = word_overlap(
            claim_text,
            evidence_text
        )

        source_match = (
            source_match_score(
                claim_text,
                item
            )
        )

        year_match = (
            year_match_score(
                claim_text,
                item
            )
        )

        number_match = (
            number_match_score(
                claim_text,
                item
            )
        )

        # ----------------------------------------------------
        # Strongest source bonus
        # ----------------------------------------------------

        strongest_bonus = 0.0

        if strongest_source:

            strongest_domain = str(
                strongest_source.get(
                    "domain",
                    ""
                )
            ).lower()

            strongest_name = str(
                strongest_source.get(
                    "source",
                    ""
                )
            ).lower()

            current_domain = str(
                item.get(
                    "domain",
                    ""
                )
            ).lower()

            current_name = str(
                item.get(
                    "source",
                    ""
                )
            ).lower()

            if (
                strongest_domain
                and
                strongest_domain
                ==
                current_domain
            ):

                strongest_bonus = 0.20

            elif (
                strongest_name
                and
                strongest_name
                ==
                current_name
            ):

                strongest_bonus = 0.20

        # ----------------------------------------------------
        # Negative claim handling
        # ----------------------------------------------------

        if is_negative_claim(
            claim_text
        ):

            if relation == "SUPPORTED":

                relation = "CONTRADICTED"

        # ----------------------------------------------------
        # Ranking score
        # ----------------------------------------------------

        ranking_score = (

            similarity

            +

            overlap

            +

            source_match

            +

            year_match

            +

            number_match

            +

            strongest_bonus
        )

        candidates.append({

            "item":
                item,

            "relation":
                relation,

            "similarity":
                similarity,

            "confidence":
                confidence,

            "overlap":
                overlap,

            "source_match":
                source_match,

            "year_match":
                year_match,

            "number_match":
                number_match,

            "strongest_bonus":
                strongest_bonus,

            "ranking_score":
                ranking_score
        })

    # ========================================================
    # NO EVIDENCE
    # ========================================================

    if not candidates:

        return {

            "relation":
                "INSUFFICIENT",

            "semantic_similarity":
                0.0,

            "confidence":
                0.0,

            "evidence":
                None,

            "explanation":
                (
                    "No relevant evidence was "
                    "available to verify this claim."
                ),

            "subject":
                subject
        }

    # ========================================================
    # SELECT BEST EVIDENCE
    # ========================================================

    candidates.sort(
        key=lambda item:
            item["ranking_score"],
        reverse=True
    )

    best = candidates[0]

    best_item = best[
        "item"
    ]

    relation = best[
        "relation"
    ]

    similarity = best[
        "similarity"
    ]

    confidence = best[
        "confidence"
    ]

    # ========================================================
    # BUILD EXPLANATION
    # ========================================================

    source_name = best_item.get(
        "source",
        best_item.get(
            "domain",
            "the evidence"
        )
    )

    if relation == "SUPPORTED":

        explanation = (
            "The claim is supported by "
            "evidence from "
            +
            str(source_name)
            +
            "."
        )

        if best[
            "source_match"
        ] > 0:

            explanation += (
                " The source named in the "
                "claim matches the supporting "
                "evidence."
            )

        if best[
            "year_match"
        ] > 0:

            explanation += (
                " The evidence also matches "
                "the claim's stated year."
            )

        if best[
            "number_match"
        ] > 0:

            explanation += (
                " The numerical value is also "
                "present in the supporting evidence."
            )

    elif relation == "CONTRADICTED":

        explanation = (
            "The claim conflicts with the "
            "strongest matching evidence."
        )

        if best[
            "number_match"
        ] == 0:

            explanation += (
                " The numerical value does "
                "not match the supporting evidence."
            )

    else:

        explanation = (
            "The available evidence is "
            "insufficient to confidently "
            "verify this claim."
        )

    return {

        "relation":
            relation,

        "semantic_similarity":
            similarity,

        "confidence":
            confidence * 100.0,

        "evidence":
            best_item,

        "explanation":
            explanation,

        "subject":
            subject
    }


# ============================================================
# VERIFY ALL CLAIMS
# ============================================================

def verify_claims(
    answer,
    evidence,
    strongest_source=None
):

    claims = extract_claims(
        answer
    )

    results = []

    supported = 0
    contradicted = 0
    insufficient = 0

    # ========================================================
    # VERIFY EACH CLAIM
    # ========================================================

    for index, claim in enumerate(
        claims,
        start=1
    ):

        result = verify_single_claim(

            claim=claim[
                "text"
            ],

            subject=claim.get(
                "subject"
            ),

            evidence=evidence,

            strongest_source=
                strongest_source
        )

        # IMPORTANT:
        # rag_pipeline.py expects claim_id

        result[
            "claim_id"
        ] = index

        result[
            "claim_number"
        ] = index

        result[
            "claim"
        ] = claim[
            "text"
        ]

        results.append(
            result
        )

        relation = result.get(
            "relation",
            "INSUFFICIENT"
        )

        if relation == "SUPPORTED":

            supported += 1

        elif relation == "CONTRADICTED":

            contradicted += 1

        else:

            insufficient += 1

    # ========================================================
    # NO CLAIMS
    # ========================================================

    if not results:

        return {

            "claims":
                [],

            "overall_relation":
                "INSUFFICIENT",

            "supported":
                0,

            "contradicted":
                0,

            "insufficient":
                0,

            "support_percentage":
                0.0
        }

    # ========================================================
    # OVERALL RESULT
    # ========================================================

    total = len(
        results
    )

    support_percentage = (

        supported
        /
        total

    ) * 100.0

    # --------------------------------------------------------
    # Overall decision
    # --------------------------------------------------------

    if (
        contradicted > 0
        and
        supported > 0
    ):

        overall_relation = (
            "PARTIALLY SUPPORTED"
        )

    elif (
        contradicted > 0
        and
        supported == 0
    ):

        overall_relation = (
            "CONTRADICTED"
        )

    elif (
        supported > 0
        and
        insufficient > 0
    ):

        overall_relation = (
            "PARTIALLY SUPPORTED"
        )

    elif supported == total:

        overall_relation = (
            "SUPPORTED"
        )

    else:

        overall_relation = (
            "INSUFFICIENT"
        )

    return {

        "claims":
            results,

        "overall_relation":
            overall_relation,

        "supported":
            supported,

        "contradicted":
            contradicted,

        "insufficient":
            insufficient,

        "support_percentage":
            support_percentage
    }


# ============================================================
# CALCULATE OVERALL RESULT
# ============================================================

def calculate_overall_result(
    verified_claims
):

    supported = 0
    contradicted = 0
    insufficient = 0

    for claim in verified_claims:

        relation = str(
            claim.get(
                "relation",
                "INSUFFICIENT"
            )
        ).upper()

        if relation == "SUPPORTED":

            supported += 1

        elif relation == "CONTRADICTED":

            contradicted += 1

        else:

            insufficient += 1

    total = (
        supported
        +
        contradicted
        +
        insufficient
    )

    if total == 0:

        support_percentage = 0.0

    else:

        support_percentage = (
            supported
            /
            total
        ) * 100.0

    # --------------------------------------------------------
    # Overall relation
    # --------------------------------------------------------

    if (
        contradicted > 0
        and
        supported > 0
    ):

        overall_relation = (
            "PARTIALLY SUPPORTED"
        )

    elif (
        contradicted > 0
        and
        supported == 0
    ):

        overall_relation = (
            "CONTRADICTED"
        )

    elif (
        supported > 0
        and
        insufficient > 0
    ):

        overall_relation = (
            "PARTIALLY SUPPORTED"
        )

    elif (
        supported > 0
        and
        insufficient == 0
    ):

        overall_relation = (
            "SUPPORTED"
        )

    else:

        overall_relation = (
            "INSUFFICIENT"
        )

    return {

        # Current rag_pipeline.py uses this
        "overall_relation":
            overall_relation,

        # Compatibility with other code
        "relation":
            overall_relation,

        "supported":
            supported,

        "contradicted":
            contradicted,

        "insufficient":
            insufficient,

        "support_percentage":
            support_percentage
    }


# ============================================================
# PUBLIC API
# USED BY rag_pipeline.py
# ============================================================

def verify_answer_claims(
    answer,
    evidence,
    strongest_source=None
):

    """
    Main public function used by rag_pipeline.py.

    Supports both:

        verify_answer_claims(
            answer,
            evidence
        )

    and:

        verify_answer_claims(
            answer,
            evidence,
            strongest_source
        )
    """

    raw_result = verify_claims(

        answer,

        evidence,

        strongest_source
    )

    raw_claims = raw_result.get(
        "claims",
        []
    )

    verified_claims = []

    for index, item in enumerate(
        raw_claims,
        start=1
    ):

        verified_claims.append({

            "claim_id":
                item.get(
                    "claim_id",
                    index
                ),

            "claim_number":
                item.get(
                    "claim_number",
                    index
                ),

            "claim":
                item.get(
                    "claim",
                    ""
                ),

            "subject":
                item.get(
                    "subject"
                ),

            "relation":
                item.get(
                    "relation",
                    "INSUFFICIENT"
                ),

            "semantic_similarity":
                float(
                    item.get(
                        "semantic_similarity",
                        0.0
                    )
                ),

            "confidence":
                float(
                    item.get(
                        "confidence",
                        0.0
                    )
                ),

            "evidence":
                item.get(
                    "evidence"
                ),

            "explanation":
                item.get(
                    "explanation",
                    ""
                )
        })

    # ========================================================
    # CALCULATE OVERALL
    # ========================================================

    overall = calculate_overall_result(
        verified_claims
    )

    # ========================================================
    # IMPORTANT COMPATIBILITY STRUCTURE
    # ========================================================

    return {

        "claims":
            verified_claims,

        "overall":
            overall,

        # Also expose these at the top level
        # for older versions of rag_pipeline.py.

        "overall_relation":
            overall[
                "overall_relation"
            ],

        "supported":
            overall[
                "supported"
            ],

        "contradicted":
            overall[
                "contradicted"
            ],

        "insufficient":
            overall[
                "insufficient"
            ],

        "support_percentage":
            overall[
                "support_percentage"
            ]
    }


# ============================================================
# PRINT CLAIM VERIFICATION
# ============================================================

def print_claim_verification(
    verification
):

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

    claims = verification.get(
        "claims",
        []
    )

    if not claims:

        print(
            "No factual claims were detected."
        )

    else:

        for result in claims:

            print()

            print(
                "Claim "
                +
                str(
                    result.get(
                        "claim_id",
                        result.get(
                            "claim_number",
                            ""
                        )
                    )
                )
                +
                ":"
            )

            print(
                "Text       : "
                +
                str(
                    result.get(
                        "claim",
                        ""
                    )
                )
            )

            print(
                "Subject    : "
                +
                str(
                    result.get(
                        "subject"
                    )
                )
            )

            print(
                "Relation   : "
                +
                str(
                    result.get(
                        "relation",
                        "INSUFFICIENT"
                    )
                )
            )

            print(
                "Similarity : "
                +
                "{:.2f}%".format(
                    float(
                        result.get(
                            "semantic_similarity",
                            0.0
                        )
                    )
                    * 100.0
                )
            )

            print(
                "Confidence : "
                +
                "{:.2f}%".format(
                    float(
                        result.get(
                            "confidence",
                            0.0
                        )
                    )
                )
            )

            evidence = result.get(
                "evidence"
            )

            if evidence:

                print(
                    "Evidence   : "
                    +
                    str(
                        evidence.get(
                            "text",
                            ""
                        )
                    )
                )

                print(
                    "Source     : "
                    +
                    str(
                        evidence.get(
                            "source",
                            evidence.get(
                                "domain",
                                "Unknown"
                            )
                        )
                    )
                )

            else:

                print(
                    "Evidence   : None"
                )

            print(
                "Explanation: "
                +
                str(
                    result.get(
                        "explanation",
                        ""
                    )
                )
            )

            print(
                "---"
            )

    # ========================================================
    # OVERALL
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
        "Overall Relation : "
        +
        str(
            overall.get(
                "overall_relation",
                verification.get(
                    "overall_relation",
                    "INSUFFICIENT"
                )
            )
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
        "{:.2f}%".format(
            float(
                overall.get(
                    "support_percentage",
                    0.0
                )
            )
        )
    )


# ============================================================
# COMMAND LINE TEST
# ============================================================

if __name__ == "__main__":

    print()

    print(
        "=========================================="
    )

    print(
        "TRUTHGUARD CLAIM-LEVEL VERIFIER"
    )

    print(
        "=========================================="
    )

    evidence_text = input(
        "\nEnter evidence: "
    )

    print(
        "\nEnter answer:"
    )

    answer = input()

    evidence = [

        {

            "text":
                evidence_text,

            "source":
                "Manual Test",

            "document":
                "manual",

            "domain":
                "",

            "relevance":
                1.0
        }
    ]

    result = verify_answer_claims(

        answer,

        evidence,

        None
    )

    print_claim_verification(
        result
    )