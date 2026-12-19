import streamlit as st
import numpy as np
from scipy.stats import ttest_1samp
from research_tools import format_p, numeric_notice


def show_hypothesis_testing(df):

    st.title("Hypothesis Testing")
    st.caption("Test whether a sample mean differs from a reference value.")

    if df is None or df.empty:
        st.info("Please load a dataset first.")
        return

    # Infinite values are not valid observations; mask them exactly as the other pages do.
    numeric = df.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)

    if numeric.empty:
        st.warning("No numeric variables are available.")
        numeric_notice(df)
        return

    variable = st.selectbox(
        "Select a numeric variable",
        numeric.columns
    )

    data = numeric[variable].dropna()

    # A reference mean must come from the research question, not the sample.
    st.caption("Choose a measured variable rather than an observation ID. "
               "Enter a numeric reference mean from your research question (e.g., 80).")
    reference_text = st.text_input(
        "Hypothesized population mean",
        value="",
        placeholder="e.g. 80 or 64.6",
        help="Enter a finite number using a decimal point. Press Enter to confirm.",
        key="statify_one_sample_reference"
    )
    reference_mean = None
    invalid_reference = False
    if reference_text.strip():
        try:
            value = float(reference_text.strip())
            if not np.isfinite(value):
                raise ValueError("Non-finite reference")
            reference_mean = value
        except (ValueError, OverflowError):
            invalid_reference = True

    alpha = st.selectbox(
        "Significance level",
        [0.01, 0.05, 0.10],
        index=1
    )

    numeric_notice(df)

    sufficient_data = len(data) >= 2
    if not sufficient_data:
        st.warning("At least two valid observations are required.")
    if invalid_reference:
        st.error("Enter a valid finite number, for example 80 or 64.6. "
                 "Letters such as e alone are not a valid mean.")
    elif reference_mean is None:
        st.info("Enter your hypothesized population mean and press Enter.")

    if st.button("Run t-test", type="primary",
                 disabled=not sufficient_data or reference_mean is None):

        statistic, p_value = ttest_1samp(
            data,
            popmean=float(reference_mean)
        )

        if not np.isfinite(statistic) or not np.isfinite(p_value):
            st.warning(
                "The test could not be estimated for these observations "
                "(for example, all values are identical)."
            )
            return

        st.subheader("Test Results")

        col1, col2, col3 = st.columns(3)

        col1.metric("t-statistic", f"{statistic:.4f}")
        col2.metric("p-value", format_p(p_value))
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
                f"Reject H₀ because p-value ({format_p(p_value)}) "
                f"is less than α ({alpha})."
            )

            st.info(
                f"There is sufficient evidence to conclude that the mean "
                f"of {variable} differs from {reference_mean:.2f}."
            )
        else:
            st.success(
                f"Fail to reject H₀ because p-value ({format_p(p_value)}) "
                f"is greater than or equal to α ({alpha})."
            )

            st.info(
                f"There is insufficient evidence to conclude that the mean "
                f"of {variable} differs from {reference_mean:.2f}."
            )
