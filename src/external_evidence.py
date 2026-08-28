import re
import requests
from sentence_transformers import SentenceTransformer


# ============================================================
# TRUTHGUARD EXTERNAL EVIDENCE RETRIEVER
# ============================================================

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"

WIKIPEDIA_SUMMARY_API = (
    "https://en.wikipedia.org/api/rest_v1/page/summary/"
)


# ============================================================
# LOAD SEMANTIC MODEL
# ============================================================

print("Loading external evidence ranking model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ============================================================
# HTTP HEADERS
# ============================================================

HEADERS = {
    "User-Agent": (
        "TruthGuard/1.0 "
        "(evidence-retrieval-project)"
    )
}


# ============================================================
# TIME-SENSITIVE QUESTION DETECTION
# ============================================================

def is_time_sensitive(question):

    time_words = [
        "current",
        "currently",
        "today",
        "latest",
        "now",
        "recent",
        "recently",
        "this year",
        "this month",
        "this week",
        "2026",
        "2025"
    ]

    question_lower = question.lower()

    return any(
        word in question_lower
        for word in time_words
    )


# ============================================================
# SEARCH WIKIPEDIA
# ============================================================

def search_wikipedia(
    question,
    limit=8
):

    params = {
        "action": "query",
        "format": "json",
        "list": "search",
        "srsearch": question,
        "srlimit": limit,
        "utf8": 1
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
            .get("query", {})
            .get("search", [])
        )

    except Exception as error:

        print(
            f"External search error: {error}"
        )

        return []


# ============================================================
# GET WIKIPEDIA SUMMARY
# ============================================================

def get_wikipedia_summary(
    title
):

    url = (
        WIKIPEDIA_SUMMARY_API
        + title.replace(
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
            f"Page retrieval error: {error}"
        )

        return None


# ============================================================
# NORMALIZE TEXT
# ============================================================

def normalize_words(text):

    return set(
        re.findall(
            r"\b[a-zA-Z]{3,}\b",
            text.lower()
        )
    )


# ============================================================
# EXTRACT IMPORTANT QUESTION WORDS
# ============================================================

def extract_question_keywords(question):

    stop_words = {
        "what",
        "what's",
        "what is",
        "who",
        "who is",
        "when",
        "where",
        "which",
        "how",
        "why",
        "does",
        "do",
        "did",
        "is",
        "are",
        "was",
        "were",
        "the",
        "a",
        "an",
        "of",
        "to",
        "for",
        "in",
        "on",
        "and",
        "or",
        "with",
        "about",
        "current",
        "currently",
        "latest",
        "today",
        "now",
        "recent",
        "recently",
        "this",
        "year",
        "month",
        "week"
    }

    words = normalize_words(
        question
    )

    return {
        word
        for word in words
        if word not in stop_words
    }


# ============================================================
# KEYWORD OVERLAP
# ============================================================

def calculate_keyword_overlap(
    question,
    evidence_text,
    title
):

    question_keywords = (
        extract_question_keywords(
            question
        )
    )

    if not question_keywords:

        return 0.0


    evidence_words = normalize_words(
        evidence_text
        + " "
        + title
    )


    matched = (
        question_keywords
        &
        evidence_words
    )


    return (
        len(matched)
        /
        len(question_keywords)
    )


# ============================================================
# SEMANTIC RELEVANCE
# ============================================================

def calculate_relevance(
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
    )


# ============================================================
# FRESHNESS PENALTY
# ============================================================

def calculate_freshness_penalty(
    question,
    text
):

    if not is_time_sensitive(
        question
    ):

        return 0.0


    current_year = 2026

    years = re.findall(
        r"\b(20\d{2})\b",
        text
    )

    if not years:

        return 0.0


    years = [
        int(year)
        for year in years
    ]


    newest_year = max(
        years
    )


    age = (
        current_year
        -
        newest_year
    )


    if age >= 3:

        return 0.30

    if age == 2:

        return 0.20

    if age == 1:

        return 0.10

    return 0.0


# ============================================================
# TOPIC RELEVANCE GATE
# ============================================================

def passes_relevance_gate(
    question,
    title,
    text,
    semantic_score,
    keyword_overlap
):

    # Strong semantic match.
    if semantic_score >= 0.65:

        return True


    # Strong keyword/topic match.
    if (
        keyword_overlap >= 0.50
        and
        semantic_score >= 0.40
    ):

        return True


    # Moderate semantic match with reasonable
    # keyword overlap.
    if (
        semantic_score >= 0.50
        and
        keyword_overlap >= 0.35
    ):

        return True


    return False


# ============================================================
# RETRIEVE AND RANK EXTERNAL EVIDENCE
# ============================================================

def retrieve_external_evidence(
    question,
    limit=3,
    relevance_threshold=0.25
):

    search_results = search_wikipedia(
        question,
        limit=8
    )

    candidates = []


    for result in search_results:

        title = result.get(
            "title",
            ""
        )

        if not title:

            continue


        page = get_wikipedia_summary(
            title
        )

        if not page:

            continue


        text = page.get(
            "text",
            ""
        )

        if not text:

            continue


        # ====================================================
        # SEMANTIC SCORE
        # ====================================================

        semantic_score = (
            calculate_relevance(
                question,
                text
            )
        )


        # ====================================================
        # KEYWORD SCORE
        # ====================================================

        keyword_overlap = (
            calculate_keyword_overlap(
                question,
                text,
                title
            )
        )


        # ====================================================
        # BASIC THRESHOLD
        # ====================================================

        if (
            semantic_score
            <
            relevance_threshold
        ):

            continue


        # ====================================================
        # TOPIC RELEVANCE GATE
        # ====================================================

        if not passes_relevance_gate(
            question,
            title,
            text,
            semantic_score,
            keyword_overlap
        ):

            continue


        # ====================================================
        # FRESHNESS
        # ====================================================

        freshness_penalty = (
            calculate_freshness_penalty(
                question,
                text
            )
        )


        # ====================================================
        # FINAL SCORE
        #
        # Semantic similarity = main signal
        # Keyword overlap     = topic signal
        # Freshness            = time-sensitive penalty
        # ====================================================

        final_score = (

            (
                semantic_score
                *
                0.70
            )

            +

            (
                keyword_overlap
                *
                0.30
            )

            -

            freshness_penalty
        )


        final_score = max(
            0.0,
            min(
                1.0,
                final_score
            )
        )


        candidates.append({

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
                ),

            "relevance":
                semantic_score,

            "keyword_overlap":
                keyword_overlap,

            "freshness_penalty":
                freshness_penalty,

            "final_score":
                final_score
        })


    # ========================================================
    # SORT
    # ========================================================

    candidates.sort(
        key=lambda item:
            item[
                "final_score"
            ],
        reverse=True
    )


    # ========================================================
    # RETURN TOP RESULTS
    # ========================================================

    return candidates[
        :limit
    ]


# ============================================================
# COMMAND-LINE TEST
# ============================================================

if __name__ == "__main__":

    print()

    print(
        "=========================================="
    )

    print(
        "TRUTHGUARD EXTERNAL EVIDENCE"
    )

    print(
        "=========================================="
    )


    question = input(
        "\nEnter your question: "
    )


    print(
        "\nSearching external evidence..."
    )


    evidence = (
        retrieve_external_evidence(
            question
        )
    )


    if not evidence:

        print(
            "\nNo sufficiently relevant "
            "external evidence found."
        )


    else:

        print(
            f"\nFound {len(evidence)} "
            "relevant sources."
        )


        for i, item in enumerate(
            evidence,
            start=1
        ):

            print()

            print(
                f"## Evidence {i}"
            )

            print(
                "\nSource     : "
                + item[
                    "source"
                ]
            )

            print(
                "Title      : "
                + item[
                    "document"
                ]
            )

            print(
                "Semantic Relevance : "
                f"{item['relevance'] * 100:.2f}%"
            )

            print(
                "Keyword Overlap    : "
                f"{item['keyword_overlap'] * 100:.2f}%"
            )

            print(
                "Freshness Penalty  : "
                f"{item['freshness_penalty'] * 100:.2f}%"
            )

            print(
                "Final Score        : "
                f"{item['final_score'] * 100:.2f}%"
            )

            print(
                "Text       : "
                + item[
                    "text"
                ][:500]
                + "..."
            )

            print(
                "URL        : "
                + item[
                    "url"
                ]
            )