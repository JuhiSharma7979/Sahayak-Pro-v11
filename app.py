
import streamlit as st
from pipeline import SahayakProV11
from benchmark_eval import KNOWLEDGE_BASE

st.set_page_config(
    page_title="Sahayak-Pro v11",
    page_icon="🇮🇳",
    layout="wide"
)

@st.cache_resource
def load_model():
    return SahayakProV11(KNOWLEDGE_BASE)

model = load_model()

st.title("🇮🇳 Sahayak-Pro v11")
st.subheader("Government Scheme Assistance System")

st.write(
    "Ask questions about government schemes, "
    "check eligibility, and explore scheme information."
)

st.info(
    "This is a prototype using a sample knowledge base. "
    "Always verify eligibility and scheme details with official government sources."
)

with st.form("query_form"):

    query = st.text_area(
        "Enter your question",
        placeholder="Am I eligible for PM-KISAN?"
    )

    state = st.selectbox(
        "Select your state",
        ["All States", "BIHAR"]
    )

    st.markdown("### Optional eligibility details")

    age = st.number_input(
        "Age",
        min_value=0,
        max_value=120,
        value=0
    )

    annual_income = st.number_input(
        "Annual family income (INR)",
        min_value=0,
        value=0,
        step=10000
    )

    land = st.number_input(
        "Landholding (hectares)",
        min_value=0.0,
        value=0.0,
        step=0.1
    )

    govt_employee = st.checkbox(
        "Are you a regular government employee?"
    )

    submitted = st.form_submit_button(
        "Check Scheme Eligibility",
        use_container_width=True
    )

if submitted:

    if not query.strip():
        st.warning("Please enter a question.")

    else:
        profile = {}

        if age > 0:
            profile["age"] = age

        if annual_income > 0:
            profile["annual_income"] = annual_income

        if land > 0:
            profile["land_hectares"] = land

        profile["is_govt_employee"] = govt_employee

        selected_state = None if state == "All States" else state

        with st.spinner("Analyzing your question..."):

            result = model.query(
                query,
                user_profile=profile,
                state=selected_state
            )

        st.markdown("---")
        st.subheader("Your Result")

        status = result.get("status", "UNKNOWN")

        if status == "VERIFIED_ANSWER":
            st.success("Verified by the prototype's internal checks")

            st.write("**Scheme:**", result.get("scheme"))
            st.write("**Eligibility:**",
                     "Eligible" if result.get("eligible") else "Not eligible")
            st.write("**Answer:**", result.get("answer"))

            st.write(
                "**Internal confidence score:**",
                f"{result.get('confidence', 0) * 100:.2f}%"
            )

        elif status == "EMERGENCY_ESCALATION":
            st.error("Emergency alert")
            st.write(result.get("answer"))

        else:
            st.warning("Further clarification or human verification is required.")
            st.write(result.get("answer", result.get("reason", "No response")))

        with st.expander("View technical result"):
            st.json(result)

st.markdown("---")
st.caption("Sahayak-Pro v11 | Government Scheme Assistance Prototype")
