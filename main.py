import streamlit as st
from src.truthguard_engine import verify

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="TruthGuard AI",
    page_icon="🛡️",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main {
    background-color: #0b1020;
}

.block-container {
    padding-top: 2rem;
    max-width: 1200px;
}

.title {
    text-align: center;
    font-size: 3rem;
    font-weight: 800;
    margin-bottom: 0.2rem;
}

.subtitle {
    text-align: center;
    color: #9ca3af;
    font-size: 1.1rem;
    margin-bottom: 2rem;
}

.result-box {
    padding: 25px;
    border-radius: 15px;
    margin-top: 20px;
    border: 1px solid #333;
}

.metric-box {
    padding: 20px;
    border-radius: 12px;
    background-color: #111827;
    text-align: center;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="title">🛡️ TruthGuard AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Self-Verifying AI Truth Engine'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# ==========================================
# INPUT SECTION
# ==========================================

col1, col2 = st.columns(2)

with col1:

    st.subheader("📚 Evidence")

    evidence = st.text_area(
        "Enter the evidence used to support the answer:",
        height=220,
        placeholder="Example:\nSQL is used to query and manipulate relational databases."
    )

with col2:

    st.subheader("💬 Answer")

    answer = st.text_area(
        "Enter the answer you want to verify:",
        height=220,
        placeholder="Example:\nSQL is used only to edit images."
    )

# ==========================================
# VERIFY BUTTON
# ==========================================

st.markdown("")

verify_button = st.button(
    "🔍 VERIFY ANSWER",
    type="primary",
    use_container_width=True
)

# ==========================================
# VERIFICATION
# ==========================================

if verify_button:

    if not evidence.strip():

        st.warning("⚠️ Please enter evidence.")

    elif not answer.strip():

        st.warning("⚠️ Please enter an answer.")

    else:

        with st.spinner("Analyzing evidence and answer..."):

            result = verify(
                evidence,
                answer
            )

        relation = result["relation"]

        # ======================================
        # RESULT
        # ======================================

        st.divider()

        st.subheader("🔎 Verification Result")

        if relation == "SUPPORTED":

            st.success(
                f"✅ {relation}"
            )

        elif relation == "CONTRADICTED":

            st.error(
                f"❌ {relation}"
            )

        else:

            st.warning(
                f"⚠️ {relation}"
            )

        # ======================================
        # MAIN METRICS
        # ======================================

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Truth Probability Score",
                f"{result['tps']:.2f}%"
            )

        with col2:

            st.metric(
                "Confidence",
                f"{result['confidence']:.2f}%"
            )

        with col3:

            st.metric(
                "Relation",
                relation
            )

        # ======================================
        # NLI SCORES
        # ======================================

        st.subheader("🧠 NLI Analysis")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Entailment",
                f"{result['entailment'] * 100:.2f}%"
            )

        with col2:

            st.metric(
                "Contradiction",
                f"{result['contradiction'] * 100:.2f}%"
            )

        with col3:

            st.metric(
                "Neutral",
                f"{result['neutral'] * 100:.2f}%"
            )

        # ======================================
        # SIGNALS
        # ======================================

        st.subheader("🔬 Verification Signals")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Strong Claim",
                result["strong_claim"]
            )

        with col2:
            st.metric(
                "Negation",
                result["negation"]
            )

        with col3:
            st.metric(
                "Direct Conflict",
                result["direct_conflict"]
            )

        with col4:
            st.metric(
                "Negation Conflict",
                result["negation_conflict"]
            )

        # ======================================
        # EXPLANATION
        # ======================================

        st.subheader("💡 Explanation")

        st.info(
            result["explanation"]
        )

        # ======================================
        # INPUT SUMMARY
        # ======================================

        with st.expander("📋 View Verification Inputs"):

            st.markdown("**Evidence:**")

            st.write(evidence)

            st.markdown("**Answer:**")

            st.write(answer)