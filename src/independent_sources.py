# ============================================================
# TRUTHGUARD - INDEPENDENT SOURCE COLLECTOR
# ============================================================

import re
import requests
from urllib.parse import quote
from bs4 import BeautifulSoup
from datetime import datetime, timezone


# ============================================================
# CONFIGURATION
# ============================================================

HEADERS = {
    "User-Agent": (
        "TruthGuard/1.0 "
        "(truth-verification-research-project)"
    )
}

REQUEST_TIMEOUT = 15


# ============================================================
# COMMON HELPERS
# ============================================================

def normalize_text(text):
    """
    Normalize text for comparison.
    """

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


def tokenize(text):
    """
    Convert text into useful lowercase words.
    """

    stop_words = {
        "what",
        "who",
        "when",
        "where",
        "why",
        "how",
        "is",
        "are",
        "was",
        "were",
        "the",
        "a",
        "an",
        "of",
        "in",
        "on",
        "for",
        "to",
        "from",
        "and",
        "or",
        "with",
        "about",
        "according",
        "current",
        "latest",
        "please",
        "tell",
        "me",
        "give",
        "does",
        "do",
        "did",
        "can",
        "could",
        "would",
        "should",
        "according"
    }

    words = normalize_text(text).split()

    return {
        word
        for word in words
        if len(word) > 2
        and word not in stop_words
    }


def calculate_text_relevance(
    question,
    text
):
    """
    Simple lexical relevance score.

    Returns a value between 0 and 1.
    """

    question_words = tokenize(question)

    text_words = tokenize(text)

    if not question_words:
        return 0.0

    matches = question_words.intersection(
        text_words
    )

    return (
        len(matches)
        /
        len(question_words)
    )


# ============================================================
# WIKIPEDIA SEARCH
# ============================================================

# ============================================================
# WIKIPEDIA SEARCH
# ============================================================

def search_wikipedia(question):
    """
    Search Wikipedia for evidence relevant to the question.

    For current/latest questions, multiple search queries are used
    so that TruthGuard can retrieve both topic pages and pages
    describing the current office-holder/person.
    """

    url = "https://en.wikipedia.org/w/api.php"

    question = str(question).strip()

    if not question:
        return []

    question_lower = normalize_text(question)

    search_queries = []

    # --------------------------------------------------------
    # PRIME MINISTER OF INDIA
    # --------------------------------------------------------

    if (
        "prime minister" in question_lower
        and "india" in question_lower
    ):

        search_queries = [
            "Prime Minister of India",
            "current Prime Minister of India",
            "Prime Minister India current office holder"
        ]

    # --------------------------------------------------------
    # PRESIDENT OF INDIA
    # --------------------------------------------------------

    elif (
        "president" in question_lower
        and "india" in question_lower
    ):

        search_queries = [
            "President of India",
            "current President of India",
            "President India current office holder"
        ]

    # --------------------------------------------------------
    # INDIA POPULATION
    # --------------------------------------------------------

    elif (
        "population" in question_lower
        and "india" in question_lower
    ):

        search_queries = [
            "India population",
            "Population of India"
        ]

    # --------------------------------------------------------
    # GENERAL QUESTION
    # --------------------------------------------------------

    else:

        search_queries = [
            question
        ]

    sources = []

    # ========================================================
    # SEARCH ALL QUERIES
    # ========================================================

    for search_query in search_queries:

        print(
            "Wikipedia search:",
            search_query
        )

        params = {
            "action": "query",
            "format": "json",
            "list": "search",
            "srsearch": search_query,
            "srlimit": 10,
            "utf8": 1,
            "formatversion": 2
        }

        try:

            response = requests.get(
                url,
                params=params,
                headers=HEADERS,
                timeout=REQUEST_TIMEOUT
            )

            response.raise_for_status()

            data = response.json()

            results = (
                data
                .get("query", {})
                .get("search", [])
            )

            for item in results:

                title = item.get(
                    "title",
                    ""
                )

                snippet = item.get(
                    "snippet",
                    ""
                )

                if not title:
                    continue

                normalized_title = normalize_text(
                    title
                )

                # =================================================
                # PRIME MINISTER OF INDIA FILTER
                # =================================================

                if (
                    "prime minister" in question_lower
                    and "india" in question_lower
                ):

                    foreign_countries = [
                        "canada",
                        "united kingdom",
                        "bangladesh",
                        "pakistan",
                        "australia",
                        "new zealand",
                        "japan",
                        "china",
                        "united states"
                    ]

                    if any(
                        country in normalized_title
                        for country in foreign_countries
                    ):

                        print(
                            "Rejected foreign Wikipedia source:",
                            title
                        )

                        continue

                    historical_people = [
                        "atal bihari vajpayee",
                        "manmohan singh",
                        "jawaharlal nehru",
                        "indira gandhi",
                        "rajiv gandhi",
                        "narasimha rao",
                        "vishwanath pratap singh",
                        "chandra shekhar",
                        "h d deve gowda",
                        "inder kumar gujral",
                        "p v narasimha rao",
                        "lal bahadur shastri",
                        "gulzarilal nanda",
                        "charan singh"
                    ]

                    if normalized_title in historical_people:

                        print(
                            "Rejected historical Wikipedia source:",
                            title
                        )

                        continue

                    unrelated_titles = [
                        "minister of home affairs",
                        "minister of external affairs",
                        "deputy prime minister of india"
                    ]

                    if any(
                        phrase in normalized_title
                        for phrase in unrelated_titles
                    ):

                        print(
                            "Rejected unrelated Wikipedia source:",
                            title
                        )

                        continue

                    # ---------------------------------------------
                    # Accept the main Prime Minister page
                    # ---------------------------------------------

                    is_prime_minister_page = (
                        "prime minister of india"
                        in normalized_title
                    )

                    # ---------------------------------------------
                    # Current office-holder candidate
                    #
                    # We allow person pages returned by the
                    # "current Prime Minister" search, but only
                    # when the search result itself is relevant.
                    # ---------------------------------------------

                    is_person_candidate = (
                        "current prime minister"
                        in normalize_text(snippet)
                        or
                        "prime minister of india"
                        in normalize_text(snippet)
                    )

                    if not is_prime_minister_page and not is_person_candidate:

                        continue

                # =================================================
                # PRESIDENT OF INDIA FILTER
                # =================================================

                if (
                    "president" in question_lower
                    and "india" in question_lower
                ):

                    is_president_page = (
                        "president of india"
                        in normalized_title
                    )

                    is_president_candidate = (
                        "president of india"
                        in normalize_text(snippet)
                    )

                    if (
                        not is_president_page
                        and
                        not is_president_candidate
                    ):

                        continue

                # =================================================
                # INDIA POPULATION FILTER
                # =================================================

                if (
                    "population" in question_lower
                    and "india" in question_lower
                ):

                    if (
                        "india" not in normalized_title
                        and
                        "demographics of india"
                        not in normalized_title
                    ):

                        continue

                # =================================================
                # RELEVANCE
                # =================================================

                relevance = calculate_text_relevance(
                    question,
                    title + " " + snippet
                )

                # =================================================
                # TOPIC BONUSES
                # =================================================

                if (
                    "prime minister of india"
                    in normalized_title
                    and
                    "prime minister"
                    in question_lower
                ):

                    relevance = max(
                        relevance,
                        1.0
                    )

                if (
                    "president of india"
                    in normalized_title
                    and
                    "president"
                    in question_lower
                    and
                    "india"
                    in question_lower
                ):

                    relevance = max(
                        relevance,
                        1.0
                    )

                if (
                    "india population"
                    in normalized_title
                    and
                    "population"
                    in question_lower
                ):

                    relevance = max(
                        relevance,
                        1.0
                    )

                # Current-question bonus

                if any(
                    word in question_lower
                    for word in [
                        "current",
                        "latest",
                        "present",
                        "today"
                    ]
                ):

                    if (
                        "current" in normalize_text(snippet)
                        or
                        "present" in normalize_text(snippet)
                    ):

                        relevance += 0.15

                relevance = min(
                    relevance,
                    1.0
                )

                # =================================================
                # MINIMUM RELEVANCE
                # =================================================

                if relevance < 0.25:

                    print(
                        "Rejected low relevance Wikipedia source:",
                        title,
                        "| relevance:",
                        round(
                            relevance,
                            2
                        )
                    )

                    continue

                source = {

                    "source":
                        "Wikipedia",

                    "source_type":
                        "WIKIPEDIA",

                    "domain":
                        "wikipedia.org",

                    "document":
                        title,

                    "snippet":
                        BeautifulSoup(
                            snippet,
                            "html.parser"
                        ).get_text(
                            " ",
                            strip=True
                        ),

                    "relevance":
                        round(
                            relevance,
                            3
                        ),

                    "url":
                        (
                            "https://en.wikipedia.org/wiki/"
                            +
                            quote(
                                title.replace(
                                    " ",
                                    "_"
                                )
                            )
                        )
                }

                # =================================================
                # DUPLICATE CHECK
                # =================================================

                already_exists = any(
                    existing.get(
                        "document",
                        ""
                    ).lower()
                    ==
                    title.lower()
                    for existing in sources
                )

                if already_exists:
                    continue

                print(
                    "Wikipedia candidate:",
                    title,
                    "| relevance:",
                    round(
                        relevance,
                        2
                    )
                )

                sources.append(
                    source
                )

        except Exception as error:

            print(
                "Wikipedia search error:",
                error
            )

    # ========================================================
    # SORT
    # ========================================================

    sources.sort(
        key=lambda item:
            item.get(
                "relevance",
                0
            ),
        reverse=True
    )

    return sources[:8]


# ============================================================
# WIKIPEDIA PAGE CONTENT
# ============================================================

def get_wikipedia_page(title):
    """
    Retrieve readable Wikipedia page content.
    """

    url = (
        "https://en.wikipedia.org/api/rest_v1/"
        "page/summary/"
        +
        quote(
            title.replace(
                " ",
                "_"
            )
        )
    )

    try:

        response = requests.get(
            url,
            headers=HEADERS,
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        data = response.json()

        extract = data.get(
            "extract",
            ""
        )

        if extract:
            return extract

    except Exception as error:

        print(
            "Wikipedia summary API error:",
            error
        )

    # --------------------------------------------------------
    # FALLBACK TO NORMAL PAGE
    # --------------------------------------------------------

    try:

        page_url = (
            "https://en.wikipedia.org/wiki/"
            +
            quote(
                title.replace(
                    " ",
                    "_"
                )
            )
        )

        response = requests.get(
            page_url,
            headers=HEADERS,
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        paragraphs = soup.find_all(
            "p"
        )

        text_parts = []

        for paragraph in paragraphs:

            text = paragraph.get_text(
                " ",
                strip=True
            )

            if text:
                text_parts.append(
                    text
                )

        return " ".join(
            text_parts
        )[:10000]

    except Exception as error:

        print(
            "Wikipedia page error:",
            error
        )

        return ""


# ============================================================
# WIKIPEDIA RELEVANCE
# ============================================================

def evaluate_wikipedia_source(
    question,
    source
):

    title = source.get(
        "document",
        ""
    )

    text = source.get(
        "text",
        ""
    )

    combined = (
        title
        +
        " "
        +
        text
    )

    relevance = calculate_text_relevance(
        question,
        combined
    )

    question_lower = normalize_text(
        question
    )

    title_lower = normalize_text(
        title
    )

    # Strong topic-page protection

    if (
        "prime minister" in question_lower
        and
        "india" in question_lower
        and
        "prime minister of india"
        in title_lower
    ):

        relevance = max(
            relevance,
            1.0
        )

    if (
        "president" in question_lower
        and
        "india" in question_lower
        and
        "president of india"
        in title_lower
    ):

        relevance = max(
            relevance,
            1.0
        )

    if (
        "population" in question_lower
        and
        "india" in question_lower
        and
        (
            "india population"
            in title_lower
            or
            "demographics of india"
            in title_lower
        )
    ):

        relevance = max(
            relevance,
            1.0
        )

    source["relevance"] = round(
        relevance,
        3
    )

    print(
        "Wikipedia page relevance:",
        title,
        "|",
        round(
            relevance,
            2
        )
    )

    return relevance >= 0.25


# ============================================================
# WORLD BANK
# ============================================================

def search_world_bank(question):
    """
    Search World Bank population data.

    Currently focused on India population.
    """

    question_lower = normalize_text(
        question
    )

    population_terms = [
        "population",
        "populous",
        "people",
        "inhabitants"
    ]

    if not any(
        term in question_lower
        for term in population_terms
    ):

        return []

    if "india" not in question_lower:

        return []

    url = (
        "https://api.worldbank.org/v2/"
        "country/IND/indicator/SP.POP.TOTL"
    )

    params = {
        "format": "json",
        "per_page": 10
    }

    try:

        response = requests.get(
            url,
            params=params,
            headers=HEADERS,
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        data = response.json()

        if (
            not isinstance(
                data,
                list
            )
            or
            len(data) < 2
        ):

            return []

        results = data[1]

        sources = []

        for item in results:

            value = item.get(
                "value"
            )

            year = item.get(
                "date"
            )

            if value is None:
                continue

            text = (
                "India population in "
                +
                str(year)
                +
                " was "
                +
                str(value)
                +
                " according to the World Bank."
            )

            source = {

                "source":
                    "World Bank",

                "source_type":
                    "INTERNATIONAL",

                "domain":
                    "worldbank.org",

                "document":
                    "India Population",

                "year":
                    year,

                "relevance":
                    1.0,

                "text":
                    text,

                "url":
                    url
            }

            sources.append(
                source
            )

        return sources

    except Exception as error:

        print(
            "World Bank error:",
            error
        )

        return []


# ============================================================
# UNITED NATIONS
# ============================================================

def search_un(question):
    """
    Placeholder for future UN API integration.

    We intentionally return no fabricated evidence.
    """

    return []


# ============================================================
# SOURCE RELEVANCE
# ============================================================

def is_relevant_source(
    question,
    source
):

    source_text = (
        str(
            source.get(
                "document",
                ""
            )
        )
        +
        " "
        +
        str(
            source.get(
                "text",
                ""
            )
        )
    )

    relevance = calculate_text_relevance(
        question,
        source_text
    )

    # If source already has strong relevance,
    # preserve it.

    existing_relevance = float(
        source.get(
            "relevance",
            0.0
        )
    )

    relevance = max(
        relevance,
        existing_relevance
    )

    source["relevance"] = round(
        relevance,
        3
    )

    return relevance >= 0.25


# ============================================================
# SOURCE DEDUPLICATION
# ============================================================

def deduplicate_sources(
    sources
):

    unique = []

    seen = set()

    for source in sources:

        domain = source.get(
            "domain",
            ""
        )

        document = source.get(
            "document",
            ""
        )

        key = (
            domain,
            normalize_text(
                document
            )
        )

        if not domain:
            continue

        if key in seen:
            continue

        seen.add(
            key
        )

        unique.append(
            source
        )

    return unique


# ============================================================
# SOURCE RANKING
# ============================================================

def rank_sources(
    sources
):

    def source_score(
        source
    ):

        relevance = float(
            source.get(
                "relevance",
                0.0
            )
        )

        source_type = str(
            source.get(
                "source_type",
                ""
            )
        ).upper()

        authority_bonus = 0.0

        if source_type == "INTERNATIONAL":

            authority_bonus = 0.20

        elif source_type == "WIKIPEDIA":

            authority_bonus = 0.05

        return (
            relevance
            +
            authority_bonus
        )

    return sorted(
        sources,
        key=source_score,
        reverse=True
    )


# ============================================================
# MAIN COLLECTOR
# ============================================================

def collect_independent_sources(
    question,
    max_sources=5
):
    """
    Main interface used by rag_pipeline.py.

    Collects:
        1. Wikipedia evidence
        2. World Bank evidence
        3. UN evidence when available

    Then:
        - filters
        - deduplicates
        - ranks
        - limits results
    """

    print(
        "\nSearching independent sources..."
    )

    question = str(
        question
    ).strip()

    if not question:

        print(
            "Empty question."
        )

        return []

    sources = []

    # ========================================================
    # WIKIPEDIA
    # ========================================================

    wikipedia_sources = (
        search_wikipedia(
            question
        )
    )

    for source in wikipedia_sources:

        text = get_wikipedia_page(
            source.get(
                "document",
                ""
            )
        )

        source["text"] = text

        if not text:

            print(
                "Rejected Wikipedia source:",
                source.get(
                    "document",
                    "Unknown"
                ),
                "| no page content"
            )

            continue

        if evaluate_wikipedia_source(
            question,
            source
        ):

            sources.append(
                source
            )

        else:

            print(
                "Rejected irrelevant Wikipedia source:",
                source.get(
                    "document",
                    "Unknown"
                )
            )

    # ========================================================
    # WORLD BANK
    # ========================================================

    world_bank_sources = (
        search_world_bank(
            question
        )
    )

    for source in world_bank_sources:

        if is_relevant_source(
            question,
            source
        ):

            sources.append(
                source
            )

        else:

            print(
                "Rejected irrelevant World Bank source:",
                source.get(
                    "document",
                    "Unknown"
                )
            )

    # ========================================================
    # UNITED NATIONS
    # ========================================================

    un_sources = (
        search_un(
            question
        )
    )

    for source in un_sources:

        if is_relevant_source(
            question,
            source
        ):

            sources.append(
                source
            )

    # ========================================================
    # DEDUPLICATION
    # ========================================================

    sources = deduplicate_sources(
        sources
    )

    # ========================================================
    # RANKING
    # ========================================================

    sources = rank_sources(
        sources
    )

    # ========================================================
    # LIMIT
    # ========================================================

    sources = sources[
        :max_sources
    ]

    print(
        "Relevant independent sources:",
        len(sources)
    )

    return sources


# ============================================================
# COMPATIBILITY ALIASES
# ============================================================

def search_independent_sources(
    question,
    max_sources=5
):
    """
    Compatibility function.

    Some older TruthGuard modules may call this name.
    """

    return collect_independent_sources(
        question,
        max_sources=max_sources
    )


def search_external_sources(
    question,
    max_sources=5
):

    return collect_independent_sources(
        question,
        max_sources=max_sources
    )


def get_independent_evidence(
    question,
    max_sources=5
):

    return collect_independent_sources(
        question,
        max_sources=max_sources
    )


# ============================================================
# PRINT SOURCES
# ============================================================

def print_sources(
    sources
):

    print()

    print(
        "=========================================="
    )

    print(
        "TRUTHGUARD INDEPENDENT SOURCES"
    )

    print(
        "=========================================="
    )

    if not sources:

        print(
            "\nNo independent sources found."
        )

        return

    print(
        "\nFound "
        +
        str(
            len(sources)
        )
        +
        " independent sources."
    )

    for index, source in enumerate(
        sources,
        start=1
    ):

        print()

        print(
            "## Source "
            +
            str(index)
        )

        print(
            "Source      :",
            source.get(
                "source",
                ""
            )
        )

        print(
            "Type        :",
            source.get(
                "source_type",
                ""
            )
        )

        print(
            "Domain      :",
            source.get(
                "domain",
                ""
            )
        )

        print(
            "Document    :",
            source.get(
                "document",
                ""
            )
        )

        print(
            "Relevance   :",
            source.get(
                "relevance",
                0
            )
        )

        if source.get(
            "year"
        ):

            print(
                "Year        :",
                source.get(
                    "year"
                )
            )

        print(
            "Text        :",
            source.get(
                "text",
                ""
            )[:500]
        )

        print(
            "URL         :",
            source.get(
                "url",
                ""
            )
        )
# ============================================================
# FRESH / CURRENT EVIDENCE
# ============================================================

def search_fresh_evidence(question, max_sources=5):
    """
    Retrieve fresh/current evidence from authoritative sources.

    Current questions are handled separately from normal Wikipedia
    retrieval.

    The function:
        1. Detects whether the question requires current evidence.
        2. Selects an authoritative source.
        3. Retrieves the source directly.
        4. Extracts readable text.
        5. Checks whether the expected current-fact evidence
           actually appears.
        6. Returns only verified fresh official evidence.
    """

    question = str(question).strip()

    if not question:
        return []

    question_lower = normalize_text(question)

    # ========================================================
    # CURRENT QUESTION DETECTION
    # ========================================================

    current_terms = [
        "current",
        "currently",
        "latest",
        "today",
        "now",
        "present",
        "recent",
        "as of"
    ]

    is_current_question = any(
        term in question_lower
        for term in current_terms
    )

    if not is_current_question:

        print(
            "Fresh evidence search not required."
        )

        return []

    print(
        "\nSearching official fresh sources..."
    )

    # ========================================================
    # OFFICIAL SOURCE REGISTRY
    # ========================================================

    official_sources = []

    # ========================================================
    # CURRENT PRIME MINISTER OF INDIA
    # ========================================================

    if (
        "prime minister" in question_lower
        and
        "india" in question_lower
    ):

        official_sources.append({

            "source":
                "Prime Minister's Office, Government of India",

            "source_type":
                "FRESH_OFFICIAL",

            "domain":
                "pmindia.gov.in",

            "document":
                "Union Council of Ministers",

            "url":
                "https://www.pmindia.gov.in/en/news_updates/"
                "portfolios-of-the-union-council-of-ministers-2/"
        })

    # ========================================================
    # CURRENT PRESIDENT OF INDIA
    # ========================================================

    elif (
        "president" in question_lower
        and
        "india" in question_lower
    ):

        # Primary official source
        official_sources.append({

            "source":
                "President of India",

            "source_type":
                "FRESH_OFFICIAL",

            "domain":
                "presidentofindia.nic.in",

            "document":
                "President of India",

            "url":
                "https://www.presidentofindia.nic.in/"
        })

    # ========================================================
    # NO OFFICIAL SOURCE
    # ========================================================

    if not official_sources:

        print(
            "No authoritative source configured for this "
            "current question yet."
        )

        return []

    sources = []

    # ========================================================
    # FETCH OFFICIAL SOURCES
    # ========================================================

    for source_info in official_sources:

        url = source_info["url"]

        print(
            "Fetching official source:",
            url
        )

        try:

            response = requests.get(
                url,
                headers=HEADERS,
                timeout=REQUEST_TIMEOUT
            )

            response.raise_for_status()

            soup = BeautifulSoup(
                response.text,
                "html.parser"
            )

            # ------------------------------------------------
            # REMOVE NON-CONTENT ELEMENTS
            # ------------------------------------------------

            for element in soup([
                "script",
                "style",
                "noscript",
                "svg",
                "nav",
                "footer"
            ]):

                element.decompose()

            # ------------------------------------------------
            # EXTRACT TEXT
            # ------------------------------------------------

            text = soup.get_text(
                " ",
                strip=True
            )

            text = re.sub(
                r"\s+",
                " ",
                text
            ).strip()

            if not text:

                print(
                    "Official source returned no readable text."
                )

                continue

            # Keep source evidence manageable
            text = text[:15000]

            text_lower = text.lower()

            # =================================================
            # PRIME MINISTER VALIDATION
            # =================================================

            if (
                "prime minister" in question_lower
                and
                "india" in question_lower
            ):

                # The official PMO source must contain
                # evidence connecting Narendra Modi with
                # the Prime Minister role.

                pm_evidence = (
                    "narendra modi" in text_lower
                    and
                    (
                        "prime minister" in text_lower
                        or
                        "prime minister of india"
                        in text_lower
                    )
                )

                if not pm_evidence:

                    print(
                        "Official PM source retrieved, "
                        "but current Prime Minister evidence "
                        "was not detected."
                    )

                    continue

                print(
                    "Current Prime Minister evidence detected."
                )

            # =================================================
            # PRESIDENT VALIDATION
            # =================================================

            if (
                "president" in question_lower
                and
                "india" in question_lower
            ):

                president_evidence = (
                    (
                        "droupadi murmu"
                        in text_lower
                    )
                    and
                    (
                        "president"
                        in text_lower
                    )
                )

                if not president_evidence:

                    print(
                        "Official President source retrieved, "
                        "but current President evidence "
                        "was not detected."
                    )

                    continue

                print(
                    "Current President evidence detected."
                )

            # =================================================
            # RELEVANCE
            # =================================================

            relevance = calculate_text_relevance(
                question,
                text
            )

            # =================================================
            # AUTHORITATIVE SOURCE BOOST
            # =================================================

            relevance = max(
                relevance,
                1.0
            )

            # =================================================
            # CREATE SOURCE
            # =================================================

            source = {

                "source":
                    source_info["source"],

                "source_type":
                    source_info["source_type"],

                "domain":
                    source_info["domain"],

                "document":
                    source_info["document"],

                "relevance":
                    round(
                        relevance,
                        3
                    ),

                "text":
                    text,

                "url":
                    source_info["url"],

                # Important for freshness scoring
                "freshness":
                    "FRESH",

                "year":
                    None
            }

            sources.append(
                source
            )

            print(
                "Official source retrieved successfully."
            )

            print(
                "Relevance:",
                source["relevance"]
            )

        except Exception as error:

            print(
                "Official source retrieval error:",
                error
            )

            continue

        if len(sources) >= max_sources:
            break

    # ========================================================
    # FINAL RESULT
    # ========================================================

    print(
        "Fresh official sources found:",
        len(sources)
    )

    return sources