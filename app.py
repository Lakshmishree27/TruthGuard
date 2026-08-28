import sys
import streamlit as st

# ------------------------------------------------------------
# PATH
# ------------------------------------------------------------

sys.path.insert(0, "src")

from rag_pipeline import truthguard_query


# ------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------

st.set_page_config(
    page_title="TruthGuard",
    page_icon="TG",
    layout="wide"
)


# ------------------------------------------------------------
# BLACK & WHITE UI
# ------------------------------------------------------------

st.markdown(
    """
    <style>

    body {
        background-color: white;
        color: black;
    }

    .main {
        background-color: white;
        color: black;
    }

    h1, h2, h3, p, label {
        color: black !important;
    }

    .title {
        text-align: center;
        font-size: 42px;
        font-weight: 700;
        color: black;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        font-size: 17px;
        color: #333333;
        margin-bottom: 35px;
    }

    .result-box {
        border: 2px solid black;
        padding: 20px;
        border-radius: 8px;
        margin-top: 15px;
        background: white;
    }

    .metric-box {
        border: 1px solid black;
        padding: 18px;
        border-radius: 8px;
        text-align: center;
        background: white;
    }

    .metric-title {
        font-size: 14px;
        font-weight: 600;
    }

    .metric-value {
        font-size: 28px;
        font-weight: 700;
        margin-top: 5px;
    }

    .claim {
        border: 1px solid black;
        padding: 12px;
        border-radius: 6px;
        margin-bottom: 10px;
    }

    .evidence {
        border-left: 4px solid black;
        padding: 12px;
        margin-bottom: 12px;
        background: #f7f7f7;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ------------------------------------------------------------
# HEADER
# ------------------------------------------------------------

st.markdown(
    '<div class="title">TRUTHGUARD</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI Truth Verification & Hallucination Detection System'
    '</div>',
    unsafe_allow_html=True
)


# ------------------------------------------------------------
# QUERY
# ------------------------------------------------------------

st.subheader("Enter your question")

question = st.text_area(
    "Question",
    placeholder="Example: What is supervised learning?",
    height=100,
    label_visibility="collapsed"
)


verify_button = st.button(
    "VERIFY ANSWER",
    use_container_width=True
)


# ------------------------------------------------------------
# RUN TRUTHGUARD
# ------------------------------------------------------------

if verify_button:

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        with st.spinner("TruthGuard is analyzing the answer..."):

            try:

                result = truthguard_query(
                    question.strip()
                )

            except Exception as e:

                st.error(
                    "Error while running TruthGuard."
                )

                st.code(
                    str(e)
                )

                st.stop()


        # ----------------------------------------------------
        # GET RESULTS
        # ----------------------------------------------------

        answer = result.get(
            "answer",
            "No answer generated."
        )

        tps = result.get(
            "final_truth_score",
            0
        )

        verdict = result.get(
            "final_verdict",
            "UNKNOWN"
        )

        evidence_type = result.get(
            "evidence_type",
            "UNKNOWN"
        )

        consistency = result.get(
            "consistency",
            {}
        )

        verification = result.get(
            "verification",
            {}
        )

        consistency_score = (
            consistency.get(
                "consistency_score",
                0
            )
        )


        # ----------------------------------------------------
        # TPS NORMALIZATION
        # ----------------------------------------------------
        #
        # Your current pipeline may return TPS as 0-1.
        #

        try:

            tps = float(tps)

        except:

            tps = 0.0

        if tps > 1:

            tps = tps / 100.0

        tps = max(
            0.0,
            min(
                1.0,
                tps
            )
        )


        # ----------------------------------------------------
        # ANSWER
        # ----------------------------------------------------

        st.markdown(
            '<div class="result-box">',
            unsafe_allow_html=True
        )

        st.subheader(
            "AI Generated Answer"
        )

        st.write(
            answer
        )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )


        # ----------------------------------------------------
        # MAIN RESULTS
        # ----------------------------------------------------

        st.subheader(
            "TruthGuard Result"
        )

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.markdown(
                f"""
                <div class="metric-box">
                    <div class="metric-title">
                        TPS SCORE
                    </div>
                    <div class="metric-value">
                        {tps:.3f}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:

            st.markdown(
                f"""
                <div class="metric-box">
                    <div class="metric-title">
                        VERDICT
                    </div>
                    <div class="metric-value">
                        {verdict}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col3:

            st.markdown(
                f"""
                <div class="metric-box">
                    <div class="metric-title">
                        CONSISTENCY
                    </div>
                    <div class="metric-value">
                        {consistency_score:.3f}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col4:

            st.markdown(
                f"""
                <div class="metric-box">
                    <div class="metric-title">
                        EVIDENCE
                    </div>
                    <div class="metric-value">
                        {evidence_type}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )


        # ----------------------------------------------------
        # CLAIM VERIFICATION
        # ----------------------------------------------------

        st.subheader(
            "Claim Verification"
        )

        claims = verification.get(
            "claims",
            []
        )

        if claims:

            for claim in claims:

                claim_text = claim.get(
                    "claim",
                    ""
                )

                relation = claim.get(
                    "relation",
                    "INSUFFICIENT"
                )

                confidence = claim.get(
                    "confidence",
                    0
                )

                st.markdown(
                    f"""
                    <div class="claim">

                    <b>Claim:</b>
                    {claim_text}

                    <br><br>

                    <b>Status:</b>
                    {relation}

                    <br>

                    <b>Confidence:</b>
                    {float(confidence):.2f}%

                    </div>
                    """,
                    unsafe_allow_html=True
                )

        else:

            st.info(
                "No claim verification details available."
            )


        # ----------------------------------------------------
        # EVIDENCE
        # ----------------------------------------------------

        st.subheader(
            "Supporting Evidence"
        )

        if claims:

            shown_sources = set()

            for claim in claims:

                evidence = claim.get(
                    "evidence"
                )

                if not evidence:
                    continue

                source = evidence.get(
                    "source",
                    "Unknown source"
                )

                text = evidence.get(
                    "text",
                    evidence.get(
                        "snippet",
                        ""
                    )
                )

                url = evidence.get(
                    "url",
                    ""
                )

                source_key = (
                    source,
                    text
                )

                if source_key in shown_sources:
                    continue

                shown_sources.add(
                    source_key
                )

                st.markdown(
                    f"""
                    <div class="evidence">

                    <b>Source:</b> {source}

                    <br><br>

                    {text}

                    </div>
                    """,
                    unsafe_allow_html=True
                )

                if url:

                    st.link_button(
                        "Open Source",
                        url
                    )

        else:

            st.info(
                "No evidence available."
            )


        # ----------------------------------------------------
        # CONSISTENCY
        # ----------------------------------------------------

        st.subheader(
            "Consistency Analysis"
        )

        st.write(
            f"Consistency Score: "
            f"{consistency_score:.3f}"
        )

        st.write(
            "Consistency Verdict: "
            +
            str(
                consistency.get(
                    "consistency_verdict",
                    "UNKNOWN"
                )
            )
        )


        answers = consistency.get(
            "answers",
            []
        )

        if answers:

            with st.expander(
                "View Generated Answers"
            ):

                for i, candidate in enumerate(
                    answers,
                    start=1
                ):

                    st.markdown(
                        f"**Candidate Answer {i}**"
                    )

                    st.write(
                        candidate
                    )


        # ----------------------------------------------------
        # EXPLANATION
        # ----------------------------------------------------

        st.subheader(
            "Why did TruthGuard give this result?"
        )

        overall = verification.get(
            "overall",
            {}
        )

        supported = overall.get(
            "supported",
            0
        )

        contradicted = overall.get(
            "contradicted",
            0
        )

        insufficient = overall.get(
            "insufficient",
            0
        )

        st.write(
            f"Supported claims: {supported}"
        )

        st.write(
            f"Contradicted claims: {contradicted}"
        )

        st.write(
            f"Insufficient claims: {insufficient}"
        )

        st.write(
            f"Final TPS: {tps:.3f}"
        )

        st.write(
            f"Final Verdict: {verdict}"
        )


# ------------------------------------------------------------
# FOOTER
# ------------------------------------------------------------

st.markdown(
    """
    <br><br>
    <hr>
    <center>
    TruthGuard — Self-Verifying RAG Engine
    </center>
    """,
    unsafe_allow_html=True
)