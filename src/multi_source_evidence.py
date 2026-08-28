import re
import requests
from sentence_transformers import SentenceTransformer


# ============================================================
# TRUTHGUARD MULTI-SOURCE EVIDENCE ENGINE
# ============================================================

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"

WIKIPEDIA_SUMMARY_API = (
    "https://en.wikipedia.org/api/rest_v1/page/summary/"
)

HEADERS = {
    "User-Agent": (
        "TruthGuard/1.0 "
        "(multi-source-evidence-project)"
    )
}


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading multi-source evidence model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ============================================================
# STOP WORDS
# ============================================================

STOP_WORDS = {
    "what", "what's", "who", "when", "where", "which",
    "how", "why", "does", "do", "did", "is", "are",
    "was", "were", "the", "a", "an", "of", "to",
    "for", "in", "on", "and", "or", "with", "about",
    "this", "that", "these", "those", "can", "could",
    "would", "should", "current", "currently",
    "latest", "today", "now", "recent", "recently"
}


# ============================================================
# NORMALIZE TEXT
# ============================================================

def normalize_text(text):

    text = text.lower()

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
# EXTRACT KEYWORDS
# ============================================================

def extract_keywords(text):

    words = normalize_text(
        text
    ).split()

    return {
        word
        for word in words
        if len(word) >= 3
        and word not in STOP_WORDS
    }


# ============================================================
# EXTRACT QUESTION TARGET
# ============================================================

def extract_question_target(question):

    q = normalize_text(
        question
    )

    # --------------------------------------------------------
    # Try to identify the entity after "of"
    # Example:
    # "current population of India"
    # -> India
    # --------------------------------------------------------

    match = re.search(
        r"\bof\s+([a-z0-9\s]+)$",
        q
    )

    if match:

        entity = match.group(1).strip()

        # Remove trailing question words if present
        entity = re.sub(
            r"\b(is|are|was|were|today|now)\b$",
            "",
            entity
        ).strip()

        if entity:

            return entity

    # --------------------------------------------------------
    # Fallback: remove common question phrases
    # --------------------------------------------------------

    patterns = [

        r"^what is the current ",
        r"^what is the latest ",
        r"^what is the ",
        r"^what are the current ",
        r"^what are the latest ",
        r"^what are the ",

        r"^who is the current ",
        r"^who is the latest ",
        r"^who is the ",

        r"^where is the current ",
        r"^where is the ",

        r"^when was the ",
        r"^when is the "
    ]

    for pattern in patterns:

        q = re.sub(
            pattern,
            "",
            q
        )

    return q.strip()
# ============================================================
# KEYWORD OVERLAP
# ============================================================


# ============================================================
# KEYWORD OVERLAP
# ============================================================

def calculate_keyword_overlap(
    question,
    evidence_text,
    title
):

    question_keywords = extract_keywords(
        question
    )

    evidence_keywords = extract_keywords(
        evidence_text + " " + title
    )

    if not question_keywords:
        return 0.0

    matched = question_keywords & evidence_keywords

    return (
        len(matched)
        /
        len(question_keywords)
    )


# ============================================================
# TARGET MATCH
# ============================================================

def calculate_target_match(
    question,
    title,
    text
):

    target = extract_question_target(
        question
    )

    if not target:
        return 0.0

    target_words = extract_keywords(
        target
    )

    title_words = extract_keywords(
        title
    )

    text_words = extract_keywords(
        text
    )

    if not target_words:
        return 0.0

    title_matches = target_words & title_words
    body_matches = target_words & text_words

    title_score = (
        len(title_matches)
        /
        len(target_words)
    )

    body_score = (
        len(body_matches)
        /
        len(target_words)
    )

    return min(
        (
            title_score * 0.75
            +
            body_score * 0.25
        ),
        1.0
    )


# ============================================================
# REQUIRED ENTITY CHECK
# ============================================================

def has_required_entity(
    question,
    title,
    text
):

    entity = extract_question_target(
        question
    )

    if not entity:
        return True

    entity_words = extract_keywords(
        entity
    )

    title_words = extract_keywords(
        title
    )

    text_words = extract_keywords(
        text
    )

    if not entity_words:
        return True

    # Important entity words must occur in the title
    # or in the evidence text.
    matched = (
        entity_words
        &
        (
            title_words
            |
            text_words
        )
    )

    return (
        len(matched)
        ==
        len(entity_words)
    )

# ============================================================
# SEMANTIC RELEVANCE
# ============================================================

def calculate_semantic_relevance(
    question,
    evidence_text
):

    question_embedding = (
        embedding_model.encode(
            question,
            normalize_embeddings=True
        )
    )

    evidence_embedding = (
        embedding_model.encode(
            evidence_text,
            normalize_embeddings=True
        )
    )

    similarity = float(
        question_embedding
        @
        evidence_embedding
    )

    return max(
        0.0,
        min(
            1.0,
            similarity
        )
    )# ============================================================
# QUESTION TYPE
# ============================================================

def detect_question_type(
    question
):

    q = question.lower()

    if (
        "population" in q
        or
        "price" in q
        or
        "cost" in q
        or
        "percentage" in q
        or
        "rate" in q
        or
        "number" in q
        or
        "how many" in q
        or
        "how much" in q
    ):

        return "FACTUAL_VALUE"


    if "who" in q:

        return "PERSON"


    if "where" in q:

        return "LOCATION"


    if (
        "when" in q
        or
        "date" in q
    ):

        return "DATE"


    if (
        "current" in q
        or
        "latest" in q
        or
        "today" in q
        or
        "now" in q
    ):

        return "CURRENT"


    return "GENERAL"


# ============================================================
# FACTUAL PROPERTY MATCH
# ============================================================

def calculate_property_match(
    question,
    text
):

    q = question.lower()
    t = text.lower()

    properties = [

        "population",
        "price",
        "cost",
        "percentage",
        "rate",
        "president",
        "prime minister",
        "ceo",
        "founder",
        "capital",
        "area",
        "population",
        "temperature",
        "score",
        "ranking",
        "rank"
    ]


    matched = 0


    for property_name in properties:

        if property_name in q:

            if property_name in t:

                matched += 1


    requested = sum(
        1
        for property_name in properties
        if property_name in q
    )


    if requested == 0:

        return 0.0


    return min(
        matched / requested,
        1.0
    )


# ============================================================
# NUMERIC VALUE MATCH
# ============================================================

def calculate_numeric_match(
    question,
    text
):

    question_type = (
        detect_question_type(
            question
        )
    )

    if question_type != "FACTUAL_VALUE":

        return 0.0


    if re.search(
        r"\b\d[\d,.]*\b",
        text
    ):

        return 1.0


    return 0.0


# ============================================================
# CURRENTNESS MATCH
# ============================================================

def calculate_currentness(
    question,
    text
):

    q = question.lower()

    if not any(
        word in q
        for word in [
            "current",
            "currently",
            "latest",
            "today",
            "now",
            "recent"
        ]
    ):

        return 0.0


    current_years = [
        "2026",
        "2025",
        "2024"
    ]


    for year in current_years:

        if year in text:

            return 1.0


    return 0.0


# ============================================================
# DIRECT ANSWER SCORE
# ============================================================

def calculate_direct_answer_score(
    question,
    evidence_text
):

    property_score = (
        calculate_property_match(
            question,
            evidence_text
        )
    )

    numeric_score = (
        calculate_numeric_match(
            question,
            evidence_text
        )
    )

    current_score = (
        calculate_currentness(
            question,
            evidence_text
        )
    )


    score = (

        property_score * 0.40

        +

        numeric_score * 0.30

        +

        current_score * 0.30
    )


    return min(
        score,
        1.0
    )


# ============================================================
# SOURCE QUALITY
# ============================================================

def calculate_source_quality(
    source
):

    source_lower = source.lower()

    if (
        "government" in source_lower
        or
        ".gov" in source_lower
    ):

        return 1.00


    if "official" in source_lower:

        return 0.95


    if (
        "research" in source_lower
        or
        "academic" in source_lower
    ):

        return 0.95


    if "news" in source_lower:

        return 0.85


    if "wikipedia" in source_lower:

        return 0.65


    return 0.50


# ============================================================
# FINAL SCORE
# ============================================================

def calculate_final_score(
    question,
    evidence
):

    semantic_score = (
        calculate_semantic_relevance(
            question,
            evidence["text"]
        )
    )


    keyword_score = (
        calculate_keyword_overlap(
            question,
            evidence["text"],
            evidence["document"]
        )
    )


    target_score = (
        calculate_target_match(
            question,
            evidence["document"],
            evidence["text"]
        )
    )


    direct_score = (
        calculate_direct_answer_score(
            question,
            evidence["text"]
        )
    )


    quality_score = (
        calculate_source_quality(
            evidence["source"]
        )
    )


    # --------------------------------------------------------
    # FINAL WEIGHTING
    # --------------------------------------------------------

    final_score = (

        semantic_score * 0.25

        +

        keyword_score * 0.10

        +

        target_score * 0.30

        +

        direct_score * 0.20

        +

        quality_score * 0.15
    )


    return {

        "semantic_relevance":
            semantic_score,

        "keyword_overlap":
            keyword_score,

        "target_match":
            target_score,

        "direct_answer":
            direct_score,

        "source_quality":
            quality_score,

        "final_score":
            final_score
    }


# ============================================================
# RELEVANCE FILTER
# ============================================================

def passes_relevance_filter(
    question,
    title,
    text,
    scores
):

    semantic = (
        scores[
            "semantic_relevance"
        ]
    )

    target = (
        scores[
            "target_match"
        ]
    )

    direct = (
        scores[
            "direct_answer"
        ]
    )

    # --------------------------------------------------------
    # ENTITY CHECK
    # --------------------------------------------------------

    if not has_required_entity(
        question,
        title,
        text
    ):

        return False

    # --------------------------------------------------------
    # Strong semantic evidence
    # --------------------------------------------------------

    if semantic >= 0.75:

        return True

    # --------------------------------------------------------
    # Strong target match
    # --------------------------------------------------------

    if (
        target >= 0.70
        and
        semantic >= 0.40
    ):

        return True

    # --------------------------------------------------------
    # Direct answer + target
    # --------------------------------------------------------

    if (
        direct >= 0.60
        and
        target >= 0.50
    ):

        return True

    # --------------------------------------------------------
    # Moderate evidence
    # --------------------------------------------------------

    if (
        semantic >= 0.55
        and
        target >= 0.50
    ):

        return True

    return False


# ============================================================
# WIKIPEDIA SEARCH
# ============================================================

def search_wikipedia(
    question,
    limit=8
):

    params = {

        "action":
            "query",

        "format":
            "json",

        "list":
            "search",

        "srsearch":
            question,

        "srlimit":
            limit,

        "utf8":
            1
    }


    try:

        response = requests.get(
            WIKIPEDIA_API,
            params=params,
            headers=HEADERS,
            timeout=15
        )

        response.raise_for_status()

        data = response.json()

        return (
            data
            .get(
                "query",
                {}
            )
            .get(
                "search",
                []
            )
        )


    except Exception as error:

        print(
            f"Wikipedia search error: {error}"
        )

        return []


# ============================================================
# WIKIPEDIA PAGE
# ============================================================

def get_wikipedia_summary(
    title
):

    url = (
        WIKIPEDIA_SUMMARY_API
        +
        title.replace(
            " ",
            "_"
        )
    )


    try:

        response = requests.get(
            url,
            headers=HEADERS,
            timeout=15
        )

        response.raise_for_status()

        data = response.json()


        return {

            "title":
                title,

            "text":
                data.get(
                    "extract",
                    ""
                ),

            "url":
                (
                    data
                    .get(
                        "content_urls",
                        {}
                    )
                    .get(
                        "desktop",
                        {}
                    )
                    .get(
                        "page",
                        ""
                    )
                )
        }


    except Exception as error:

        print(
            f"Wikipedia page error: {error}"
        )

        return None


# ============================================================
# RETRIEVE EVIDENCE
# ============================================================

def retrieve_multi_source_evidence(
    question,
    limit=5
):

    print(
        "\nSearching multiple evidence sources..."
    )


    candidates = []


    search_results = (
        search_wikipedia(
            question,
            limit=8
        )
    )


    for result in search_results:

        title = result.get(
            "title",
            ""
        )

        if not title:

            continue


        page = (
            get_wikipedia_summary(
                title
            )
        )


        if not page:

            continue


        text = page.get(
            "text",
            ""
        )


        if not text:

            continue


        evidence = {

            "text":
                text,

            "source":
                "Wikipedia",

            "document":
                title,

            "url":
                page.get(
                    "url",
                    ""
                )
        }


        scores = (
            calculate_final_score(
                question,
                evidence
            )
        )


        # ----------------------------------------------------
        # FILTER
        # ----------------------------------------------------

        if not passes_relevance_filter(
            question,
    title,
    text,
    scores
        ):

            print(
                "\nFiltered irrelevant source: "
                + title
            )

            continue


        evidence.update(
            scores
        )


        candidates.append(
            evidence
        )


    # --------------------------------------------------------
    # SORT
    # --------------------------------------------------------

    candidates.sort(
        key=lambda item:
            item[
                "final_score"
            ],
        reverse=True
    )


    return candidates[
        :limit
    ]


# ============================================================
# DISPLAY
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
            f"## Evidence {index}"
        )

        print(
            "\nSource             : "
            + item["source"]
        )

        print(
            "Document           : "
            + item["document"]
        )

        print(
            "Semantic Relevance : "
            f"{item['semantic_relevance'] * 100:.2f}%"
        )

        print(
            "Keyword Overlap    : "
            f"{item['keyword_overlap'] * 100:.2f}%"
        )

        print(
            "Target Match       : "
            f"{item['target_match'] * 100:.2f}%"
        )

        print(
            "Direct Answer      : "
            f"{item['direct_answer'] * 100:.2f}%"
        )

        print(
            "Source Quality     : "
            f"{item['source_quality'] * 100:.2f}%"
        )

        print(
            "Final Score        : "
            f"{item['final_score'] * 100:.2f}%"
        )

        print(
            "Text               : "
            + item["text"][:500]
            + "..."
        )

        print(
            "URL                : "
            + item["url"]
        )


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print()

    print(
        "=========================================="
    )

    print(
        "TRUTHGUARD MULTI-SOURCE EVIDENCE"
    )

    print(
        "=========================================="
    )


    question = input(
        "\nEnter your question: "
    )


    evidence = (
        retrieve_multi_source_evidence(
            question,
            limit=5
        )
    )


    if not evidence:

        print(
            "\nNo sufficiently relevant "
            "evidence found."
        )

    else:

        print(
            f"\nFound {len(evidence)} "
            "relevant evidence sources."
        )

        print_evidence(
            evidence
        )