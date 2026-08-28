import re
from datetime import datetime


# ============================================================
# TRUTHGUARD EVIDENCE AGREEMENT ENGINE
# ============================================================


# ============================================================
# EXTRACT NUMBERS
# ============================================================

def extract_numbers(text):

    if not text:
        return []

    numbers = []

    matches = re.findall(
        r"\b\d[\d,]*(?:\.\d+)?\s*(?:billion|million|thousand)?\b",
        text.lower()
    )

    for value in matches:

        value = value.strip()

        try:

            clean = value.replace(",", "")

            if "billion" in clean:

                number = float(
                    clean.replace("billion", "")
                ) * 1_000_000_000

            elif "million" in clean:

                number = float(
                    clean.replace("million", "")
                ) * 1_000_000

            elif "thousand" in clean:

                number = float(
                    clean.replace("thousand", "")
                ) * 1_000

            else:

                number = float(clean)

            numbers.append(number)

        except ValueError:

            continue

    return numbers


# ============================================================
# EXTRACT YEARS
# ============================================================

def extract_years(text):

    if not text:
        return []

    years = re.findall(
        r"\b(?:19|20)\d{2}\b",
        text
    )

    return [
        int(year)
        for year in years
    ]


# ============================================================
# GET LATEST YEAR
# ============================================================

def get_latest_year(text):

    years = extract_years(text)

    if not years:
        return None

    return max(years)


# ============================================================
# COMPARE NUMBERS
# ============================================================

def compare_numbers(
    numbers_a,
    numbers_b,
    tolerance=0.05
):

    if not numbers_a or not numbers_b:
        return False

    for a in numbers_a:

        for b in numbers_b:

            difference = abs(a - b)

            average = (
                abs(a) + abs(b)
            ) / 2

            if average == 0:

                if difference == 0:
                    return True

            else:

                relative_difference = (
                    difference / average
                )

                if relative_difference <= tolerance:
                    return True

    return False


# ============================================================
# SOURCE COMPARISON
# ============================================================

def compare_sources(
    source_a,
    source_b
):

    text_a = source_a.get(
        "text",
        ""
    )

    text_b = source_b.get(
        "text",
        ""
    )

    numbers_a = extract_numbers(
        text_a
    )

    numbers_b = extract_numbers(
        text_b
    )

    years_a = extract_years(
        text_a
    )

    years_b = extract_years(
        text_b
    )

    year_a = source_a.get(
        "year"
    )

    year_b = source_b.get(
        "year"
    )

    # --------------------------------------------------------
    # Convert explicit years
    # --------------------------------------------------------

    try:

        if year_a is not None:
            year_a = int(year_a)

    except:

        year_a = None

    try:

        if year_b is not None:
            year_b = int(year_b)

    except:

        year_b = None

    # --------------------------------------------------------
    # If no explicit year, extract from text
    # --------------------------------------------------------

    if year_a is None and years_a:

        year_a = max(years_a)

    if year_b is None and years_b:

        year_b = max(years_b)

    numeric_agreement = compare_numbers(
        numbers_a,
        numbers_b
    )

    same_year = (
        year_a is not None
        and
        year_b is not None
        and
        year_a == year_b
    )

    different_year = (
        year_a is not None
        and
        year_b is not None
        and
        year_a != year_b
    )

    # --------------------------------------------------------
    # SAME YEAR
    # --------------------------------------------------------

    if same_year:

        if numeric_agreement:

            relation = "AGREE"

            explanation = (
                "The sources report "
                "consistent numerical values "
                "for the same year."
            )

        else:

            relation = "CONFLICT"

            explanation = (
                "The sources report different "
                "numerical values for the "
                "same year."
            )

    # --------------------------------------------------------
    # DIFFERENT YEAR
    # --------------------------------------------------------

    elif different_year:

        relation = "DIFFERENT_TIME_PERIOD"

        if numeric_agreement:

            explanation = (
                "The sources contain consistent "
                "evidence but refer to different "
                "years."
            )

        else:

            explanation = (
                "The sources refer to different "
                "years. Their values cannot be "
                "treated as a direct contradiction."
            )

    # --------------------------------------------------------
    # NO YEAR INFORMATION
    # --------------------------------------------------------

    else:

        if numeric_agreement:

            relation = "AGREE"

            explanation = (
                "The sources contain "
                "numerically consistent evidence."
            )

        else:

            relation = "NO_DIRECT_AGREEMENT"

            explanation = (
                "The sources do not contain "
                "clearly matching numerical evidence."
            )

    return {

        "source_a":
            source_a.get(
                "domain",
                source_a.get(
                    "source",
                    ""
                )
            ),

        "source_b":
            source_b.get(
                "domain",
                source_b.get(
                    "source",
                    ""
                )
            ),

        "relation":
            relation,

        "numeric_agreement":
            numeric_agreement,

        "year_a":
            year_a,

        "year_b":
            year_b,

        "explanation":
            explanation
    }


# ============================================================
# SOURCE FRESHNESS
# ============================================================

def calculate_freshness(source):

    text = source.get(
        "text",
        ""
    )

    year = source.get(
        "year"
    )

    if year is None:

        year = get_latest_year(
            text
        )

    current_year = datetime.now().year

    if year is None:

        return {

            "year": None,

            "freshness":
                "UNKNOWN",

            "score":
                0.50
        }

    try:

        year = int(year)

    except:

        return {

            "year": None,

            "freshness":
                "UNKNOWN",

            "score":
                0.50
        }

    age = current_year - year

    if age <= 0:

        return {

            "year": year,

            "freshness":
                "CURRENT",

            "score":
                1.00
        }

    if age == 1:

        return {

            "year": year,

            "freshness":
                "VERY FRESH",

            "score":
                0.90
        }

    if age <= 3:

        return {

            "year": year,

            "freshness":
                "FRESH",

            "score":
                0.75
        }

    if age <= 5:

        return {

            "year": year,

            "freshness":
                "AGING",

            "score":
                0.50
        }

    return {

        "year": year,

        "freshness":
            "OLD",

        "score":
            0.25
    }


# ============================================================
# SOURCE QUALITY
# ============================================================

def source_quality(source):

    source_type = source.get(
        "source_type",
        "OTHER"
    )

    if source_type == "OFFICIAL":
        return 1.00

    if source_type == "INTERNATIONAL":
        return 0.95

    if source_type == "ACADEMIC":
        return 0.90

    if source_type == "NEWS":
        return 0.80

    if source_type == "WIKIPEDIA":
        return 0.65

    return 0.50


# ============================================================
# CALCULATE AGREEMENT
# ============================================================

def calculate_agreement(sources):

    if not sources:

        return {

            "total_sources": 0,

            "agreement_count": 0,

            "different_time_period": 0,

            "conflict_count": 0,

            "comparisons": 0,

            "agreement_percentage": 0.0,

            "comparison_results": []
        }

    if len(sources) == 1:

        return {

            "total_sources": 1,

            "agreement_count": 0,

            "different_time_period": 0,

            "conflict_count": 0,

            "comparisons": 0,

            "agreement_percentage": 50.0,

            "comparison_results": []
        }

    agreements = 0

    different_periods = 0

    conflicts = 0

    comparisons = 0

    comparison_results = []

    for i in range(len(sources)):

        for j in range(
            i + 1,
            len(sources)
        ):

            result = compare_sources(
                sources[i],
                sources[j]
            )

            comparisons += 1

            comparison_results.append(
                result
            )

            relation = result[
                "relation"
            ]

            if relation == "AGREE":

                agreements += 1

            elif relation == "DIFFERENT_TIME_PERIOD":

                different_periods += 1

            elif relation == "CONFLICT":

                conflicts += 1

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Different years are NEUTRAL.
    #
    # They are not counted as disagreement.
    # --------------------------------------------------------

    if comparisons == 0:

        percentage = 0.0

    else:

        neutral_time = (
            different_periods
        )

        effective_comparisons = (
            comparisons - neutral_time
        )

        if effective_comparisons <= 0:

            # All sources are from different
            # years and none directly conflict.

            percentage = 100.0

        else:

            percentage = (
                agreements
                /
                effective_comparisons
            ) * 100

    return {

        "total_sources":
            len(sources),

        "agreement_count":
            agreements,

        "different_time_period":
            different_periods,

        "conflict_count":
            conflicts,

        "comparisons":
            comparisons,

        "agreement_percentage":
            percentage,

        "comparison_results":
            comparison_results
    }


# ============================================================
# SOURCE INDEPENDENCE BONUS
# ============================================================

def calculate_independence_score(
    sources
):

    if not sources:
        return 0.0

    domains = set()

    for source in sources:

        domain = source.get(
            "domain",
            ""
        )

        if domain:

            domains.add(
                domain.lower()
            )

    count = len(domains)

    if count >= 5:
        return 1.00

    if count == 4:
        return 0.90

    if count == 3:
        return 0.80

    if count == 2:
        return 0.70

    return 0.50


# ============================================================
# TRUTH PROBABILITY SCORE
# ============================================================

def calculate_truth_probability(
    sources
):

    if not sources:
        return 0.0

    agreement = calculate_agreement(
        sources
    )

    agreement_score = (
        agreement[
            "agreement_percentage"
        ]
        /
        100
    )

    quality_scores = []

    freshness_scores = []

    for source in sources:

        quality_scores.append(
            source_quality(
                source
            )
        )

        freshness = calculate_freshness(
            source
        )

        freshness_scores.append(
            freshness[
                "score"
            ]
        )

    average_quality = (
        sum(quality_scores)
        /
        len(quality_scores)
    )

    average_freshness = (
        sum(freshness_scores)
        /
        len(freshness_scores)
    )

    independence = (
        calculate_independence_score(
            sources
        )
    )

    # --------------------------------------------------------
    # FINAL SCORING MODEL
    #
    # Agreement      = 40%
    # Source Quality = 25%
    # Freshness      = 20%
    # Independence   = 15%
    # --------------------------------------------------------

    score = (

        agreement_score * 0.40

        +

        average_quality * 0.25

        +

        average_freshness * 0.20

        +

        independence * 0.15
    )

    # --------------------------------------------------------
    # Actual conflicts reduce confidence.
    # --------------------------------------------------------

    conflicts = agreement[
        "conflict_count"
    ]

    if conflicts > 0:

        penalty = min(
            0.30,
            conflicts * 0.10
        )

        score = max(
            0.0,
            score - penalty
        )

    return round(
        score * 100,
        2
    )


# ============================================================
# FIND STRONGEST SOURCE
# ============================================================

def find_strongest_source(
    sources
):

    if not sources:
        return None

    ranked = sorted(

        sources,

        key=lambda source: (

            source_quality(
                source
            ),

            calculate_freshness(
                source
            )[
                "score"
            ]

        ),

        reverse=True
    )

    return ranked[0]


# ============================================================
# ANALYZE EVIDENCE
# ============================================================

def analyze_evidence(
    sources
):

    agreement = calculate_agreement(
        sources
    )

    truth_score = calculate_truth_probability(
        sources
    )

    strongest = find_strongest_source(
        sources
    )

    freshness = []

    for source in sources:

        freshness.append({

            "domain":
                source.get(
                    "domain",
                    source.get(
                        "source",
                        ""
                    )
                ),

            **calculate_freshness(
                source
            )
        })

    return {

        "agreement":
            agreement,

        "truth_probability":
            truth_score,

        "strongest_source":
            strongest,

        "freshness":
            freshness
    }


# ============================================================
# PRINT ANALYSIS
# ============================================================

def print_analysis(
    analysis
):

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

    agreement = analysis[
        "agreement"
    ]

    print()

    print(
        "Source Families : "
        +
        str(
            agreement[
                "total_sources"
            ]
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
        f"{agreement['agreement_percentage']:.2f}%"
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
    # SOURCE COMPARISONS
    # --------------------------------------------------------

    comparison_results = agreement.get(
        "comparison_results",
        []
    )

    if comparison_results:

        print()

        print(
            "Source Comparisons"
        )

        for result in comparison_results:

            print()

            print(
                result[
                    "source_a"
                ]
                +
                " vs "
                +
                result[
                    "source_b"
                ]
            )

            print(
                "Relation        : "
                +
                result[
                    "relation"
                ]
            )

            print(
                "Years           : "
                +
                str(
                    result[
                        "year_a"
                    ]
                )
                +
                " vs "
                +
                str(
                    result[
                        "year_b"
                    ]
                )
            )

            print(
                "Explanation     : "
                +
                result[
                    "explanation"
                ]
            )

    # --------------------------------------------------------
    # STRONGEST SOURCE
    # --------------------------------------------------------

    strongest = analysis[
        "strongest_source"
    ]

    print()

    print(
        "Strongest Source"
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

    else:

        print(
            "None"
        )

    # --------------------------------------------------------
    # FRESHNESS
    # --------------------------------------------------------

    print()

    print(
        "Freshness"
    )

    for item in analysis[
        "freshness"
    ]:

        print(
            item[
                "domain"
            ]
            +
            " : "
            +
            str(
                item[
                    "year"
                ]
            )
            +
            " | "
            +
            item[
                "freshness"
            ]
        )

    # --------------------------------------------------------
    # TRUTH PROBABILITY
    # --------------------------------------------------------

    print()

    print(
        "Truth Probability Score : "
        +
        str(
            analysis[
                "truth_probability"
            ]
        )
        +
        "%"
    )


# ============================================================
# LIVE INDEPENDENT SOURCE INTEGRATION
# ============================================================

if __name__ == "__main__":

    print()

    print(
        "=========================================="
    )

    print(
        "TRUTHGUARD LIVE EVIDENCE AGREEMENT"
    )

    print(
        "=========================================="
    )

    question = input(
        "\nEnter your question: "
    )

    print()

    print(
        "Searching independent sources..."
    )

    # --------------------------------------------------------
    # Import our independent source collector
    # --------------------------------------------------------

    try:

        from independent_sources import (
            collect_independent_sources
        )

    except ImportError as error:

        print()

        print(
            "ERROR: Could not import "
            "independent_sources.py"
        )

        print(
            "Details: "
            +
            str(error)
        )

        raise SystemExit

    # --------------------------------------------------------
    # Collect real sources
    # --------------------------------------------------------

    try:

        sources = (
            collect_independent_sources(
                question
            )
        )

    except Exception as error:

        print()

        print(
            "ERROR while collecting "
            "independent sources:"
        )

        print(
            str(error)
        )

        raise SystemExit

    # --------------------------------------------------------
    # No sources
    # --------------------------------------------------------

    if not sources:

        print()

        print(
            "No independent sources found."
        )

        print(
            "TruthGuard cannot calculate "
            "multi-source confidence."
        )

        raise SystemExit

    # --------------------------------------------------------
    # Source count
    # --------------------------------------------------------

    print()

    print(
        "Collected "
        +
        str(
            len(sources)
        )
        +
        " independent source families."
    )

    # --------------------------------------------------------
    # Analyze real evidence
    # --------------------------------------------------------

    analysis = analyze_evidence(
        sources
    )

    # --------------------------------------------------------
    # Print final result
    # --------------------------------------------------------

    print_analysis(
        analysis
    )