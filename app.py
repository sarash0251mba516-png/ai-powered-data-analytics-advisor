import streamlit as st
import pandas as pd
import json
import os
from io import BytesIO
from google import genai

st.set_page_config(page_title="AI-Powered Data Analytics Advisor", page_icon="📊", layout="wide")
st.title("📊 AI-Powered Data Analytics Advisor")
st.write("Upload a CSV or Excel dataset to understand its structure and receive AI-generated analytical recommendations.")

with st.sidebar:
    st.header("Gemini API setup")
    api_key = st.text_input("Google AI Studio API key", type="password",
                            help="Create an API key in Google AI Studio. It is used only for this session.")
    model_name = st.selectbox("Gemini model", ["", "gemini-3.5-flash"])
    st.caption("Do not share your API key or commit it to a public repository.")

uploaded = st.file_uploader("Upload your dataset", type=["csv", "xlsx", "xls"])
if uploaded:
    try:
        if uploaded.name.lower().endswith(".csv"):
            df = pd.read_csv(uploaded)
        else:
            df = pd.read_excel(uploaded)
    except Exception as e:
        st.error(f"I couldn't read this file. Please check its format. Details: {e}")
        st.stop()

    st.success(f"Loaded {uploaded.name} successfully.")
    st.subheader("1. Dataset preview")
    st.dataframe(df.head(10), use_container_width=True)
    st.caption(f"{len(df):,} rows × {len(df.columns):,} columns")

    st.subheader("2. Automatic data profile")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", f"{len(df.columns):,}")
    c3.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")

    profile = pd.DataFrame({
        "Column": df.columns.astype(str),
        "Data type": [str(x) for x in df.dtypes],
        "Missing values": [int(x) for x in df.isna().sum()],
        "Missing (%)": [round(float(x), 2) for x in (df.isna().mean() * 100)],
        "Unique values": [int(x) for x in df.nunique(dropna=True)]
    })
    st.dataframe(profile, use_container_width=True)

    missing = df.isna().sum()
    if missing.sum():
        st.warning("Missing values were found. Review the column-level profile before analysis.")
        st.dataframe(missing[missing > 0].rename("Missing values").to_frame())
    else:
        st.info("No missing values were detected in the uploaded columns.")

    st.subheader("3. Descriptive statistics")
    st.dataframe(df.describe(include="all").transpose(), use_container_width=True)

    st.subheader("4. Analysis objective (optional)")
    objective = st.text_area("What would you like to understand from this dataset?",
        placeholder="Example: Identify the factors associated with customer churn, forecast monthly sales, or segment customers.")
    target = st.selectbox("Target variable (if known)", ["Not sure / let AI suggest"] + [str(c) for c in df.columns])

    if st.button("Generate AI recommendations", type="primary", disabled=not api_key):
        with st.spinner("Gemini is reviewing the dataset profile and preparing recommendations..."):
            try:
                client = genai.Client(api_key=api_key)
                # Send a compact profile and small sample, not the complete dataset.
                sample = df.head(8).replace({float("nan"): None}).to_dict(orient="records")
                numeric = df.select_dtypes(include="number")
                categorical = df.select_dtypes(exclude="number")
                compact = {
                    "shape": {"rows": len(df), "columns": len(df.columns)},
                    "columns": profile.to_dict(orient="records"),
                    "duplicate_rows": int(df.duplicated().sum()),
                    "numeric_summary": numeric.describe().round(2).to_dict() if not numeric.empty else {},
                    "categorical_examples": {c: [str(x) for x in df[c].dropna().astype(str).unique()[:8]] for c in categorical.columns},
                    "sample_rows": sample,
                    "user_objective": objective or "Suggest useful analytical objectives from the dataset.",
                    "user_target_variable": target
                }
                prompt = f"""
You are a careful business data analytics advisor. Review this dataset profile and produce practical,
dataset-specific recommendations. Do not pretend that a model has been trained or that causation has
been proven. If the dataset is too small or unsuitable for a method, say so.

Return clear Markdown with these sections:
1. What this dataset appears to contain
2. Data quality issues and recommended preprocessing
3. Possible business questions and analytical objectives
4. For each objective: target variable, useful input variables, task type, ranked suitable algorithms,
   why the top algorithm fits, and when an alternative would be better
5. Relevant statistical and analytical techniques
6. Business applications and expected outcomes
7. Limitations, assumptions, privacy and fairness considerations
8. A short recommended first action plan

Do not restrict recommendations to a fixed algorithm list. Choose methods based on the data and objective.
Distinguish classification, regression, clustering, forecasting, anomaly detection and descriptive analysis
where relevant. Mention that correlation does not prove causation.

Dataset profile (JSON):
{json.dumps(compact, default=str)}
"""
                response = client.models.generate_content(model=model_name, contents=prompt)
                st.subheader("5. Gemini's dataset-specific recommendations")
                st.markdown(response.text or "Gemini returned an empty response.")
            except Exception as e:
                st.error(f"Gemini request failed: {e}")
    elif not api_key:
        st.info("Add your Google AI Studio API key in the sidebar to generate recommendations.")

    st.download_button("Download data profile (CSV)", profile.to_csv(index=False).encode("utf-8"),
                       file_name="dataset_profile.csv", mime="text/csv")
else:
    st.info("Start by uploading a CSV or Excel file. A small sample and summary profile are sent to Gemini only after you click Generate AI recommendations.")
