import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from research_tools import plotly_theme, numeric_notice


def show_descriptive(df):

    st.title("Descriptive Statistics")
    st.caption("Understand the characteristics of your data.")

    if df is None or df.empty:
        st.info("Please load a dataset from Data Studio.")
        return

    # Infinite values are masked here, consistent with every other analysis page.
    numeric_df = df.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)

    if numeric_df.empty:
        st.warning("No numeric variables available.")
        numeric_notice(df)
        return

    summary = pd.DataFrame({
        "Count": numeric_df.count(),
        "Mean": numeric_df.mean(),
        "Median": numeric_df.median(),
        "Std. Deviation": numeric_df.std(),
        "Variance": numeric_df.var(),
        "Minimum": numeric_df.min(),
        "Maximum": numeric_df.max(),
        "Range": numeric_df.max() - numeric_df.min(),
        "Missing": numeric_df.isna().sum()
    })

    st.subheader("Statistical Summary")
    st.dataframe(summary.round(4), use_container_width=True)
    st.caption("Missing includes infinite values, which are excluded from every statistic.")
    numeric_notice(df)

    st.subheader("Data Distribution")

    variable = st.selectbox(
        "Select a variable",
        numeric_df.columns
    )

    col1, col2 = st.columns(2)

    with col1:
        fig = px.histogram(
            numeric_df,
            x=variable,
            title="Histogram",
            color_discrete_sequence=["#059669"]
        )

        st.plotly_chart(plotly_theme(fig), use_container_width=True)

    with col2:
        fig = px.box(
            numeric_df,
            y=variable,
            title="Box Plot",
            color_discrete_sequence=["#059669"]
        )

        st.plotly_chart(plotly_theme(fig), use_container_width=True)
