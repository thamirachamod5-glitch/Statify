import streamlit as st
import numpy as np
from scipy.stats import ttest_1samp


def show_hypothesis_testing(df):

    st.title("Hypothesis Testing")
    st.caption("Test whether a sample mean differs from a reference value.")

    if df is None or df.empty:
        st.info("Please load a dataset first.")
        return

    numeric = df.select_dtypes(include="number")

    if numeric.empty:
        st.warning("No numeric variables are available.")
        return

    variable = st.selectbox(
        "Select a numeric variable",
        numeric.columns
    )

    reference_mean = st.number_input(
        "Hypothesized population mean",
        value=float(numeric[variable].mean())
    )

    alpha = st.selectbox(
        "Significance level",
        [0.01, 0.05, 0.10],
        index=1
    )

    data = numeric[variable].dropna()

    if len(data) < 2:
        st.warning("At least two valid observations are required.")
        return

    if st.button("Run t-test", type="primary"):

        statistic, p_value = ttest_1samp(
            data,
            popmean=reference_mean
        )

        st.subheader("Test Results")

        col1, col2, col3 = st.columns(3)

        col1.metric("t-statistic", f"{statistic:.4f}")
        col2.metric("p-value", f"{p_value:.4f}")
        col3.metric("Observations", len(data))

        st.subheader("Hypotheses")

        st.write(
            f"**H₀:** The population mean of `{variable}` equals "
            f"{reference_mean:.2f}."
        )

        st.write(
            f"**H₁:** The population mean of `{variable}` is different "
            f"from {reference_mean:.2f}."
        )

        if p_value < alpha:
            st.error(
                f"Reject H₀ because p-value ({p_value:.4f}) "
                f"is less than α ({alpha})."
            )

            st.info(
                f"There is sufficient evidence to conclude that the mean "
                f"of {variable} differs from {reference_mean:.2f}."
            )
        else:
            st.success(
                f"Fail to reject H₀ because p-value ({p_value:.4f}) "
                f"is greater than or equal to α ({alpha})."
            )

            st.info(
                f"There is insufficient evidence to conclude that the mean "
                f"of {variable} differs from {reference_mean:.2f}."
            )