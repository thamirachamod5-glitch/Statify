import streamlit as st
import numpy as np
import plotly.express as px
from scipy.stats import pearsonr, spearmanr
from research_tools import plotly_theme, numeric_notice


def show_correlation(df):

    st.title("Correlation Analysis")
    st.caption("Discover relationships between variables.")

    if df is None or df.empty:
        st.info("Please load a dataset first.")
        return

    numeric = df.select_dtypes(include="number")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)

    if len(numeric.columns) < 2:
        st.warning("At least two numeric variables are required.")
        numeric_notice(df)
        return

    method = st.selectbox(
        "Correlation Method",
        ["Pearson", "Spearman"]
    )

    st.subheader("Correlation Matrix")

    matrix = numeric.corr(method=method.lower())

    fig = px.imshow(
        matrix,
        text_auto=".2f",
        color_continuous_scale="BrBG",
        zmin=-1,
        zmax=1
    )

    st.plotly_chart(plotly_theme(fig), use_container_width=True)
    numeric_notice(df)

    st.subheader("Variable Analysis")

    col1, col2 = st.columns(2)

    with col1:
        x = st.selectbox("Variable X", numeric.columns)

    with col2:
        y = st.selectbox("Variable Y", numeric.columns, index=1)

    if x == y:
        st.warning("Select two different variables.")
        return

    data = numeric[[x, y]].dropna()

    if len(data) < 3 or any(data.nunique() < 2):
        st.warning("Insufficient variation or valid observations.")
        return

    if method == "Pearson":
        r, p = pearsonr(data[x], data[y])
    else:
        r, p = spearmanr(data[x], data[y])

    m1, m2, m3 = st.columns(3)

    m1.metric("Correlation", f"{r:.4f}")
    m2.metric("p-value", f"{p:.4g}")
    m3.metric("Observations", len(data))

    fig = px.scatter(
        data,
        x=x,
        y=y,
        color_discrete_sequence=["#059669"]
    )

    st.plotly_chart(plotly_theme(fig), use_container_width=True)

    st.caption("Correlation does not imply causation.")
