"""Statify Insight: free, rule-based statistical guidance."""
import math
import pandas as pd
import numpy as np
from scipy import stats

TASKS = {
    "Compare one mean with a reference": (
        "One-sample t-test",
        "One numeric outcome and a specified reference mean.",
        "Independent observations; adequate sample size or an approximately normal outcome; no severe outliers.",
        "If assumptions are doubtful, inspect the distribution; a sign test or suitable nonparametric method may answer a different location question.",
        "Available in Hypothesis Testing.",
    ),
    "Compare means of two independent groups": (
        "Welch's independent-samples t-test",
        "One numeric outcome and a categorical grouping variable with two independent groups.",
        "Independent observations in and between groups; approximate normality of group means. Welch's test does not require equal variances.",
        "Consider Mann–Whitney U for an appropriate distributional comparison if normal-model assumptions do not hold.",
        "Method guidance only in this assistant; it does not run this test.",
    ),
    "Compare paired measurements or before/after": (
        "Paired t-test",
        "Two numeric measurements aligned by participant or matched pair.",
        "Independent pairs and an approximately normal distribution of within-pair differences; no severe outliers.",
        "Consider the Wilcoxon signed-rank test if its assumptions suit the paired differences.",
        "Method guidance only in this assistant; it does not run this test.",
    ),
    "Compare means of three or more independent groups": (
        "One-way ANOVA",
        "One numeric outcome and one categorical grouping variable with three or more groups.",
        "Independent observations, approximately normal errors and similar within-group variances; use Welch ANOVA for unequal variances.",
        "Consider Kruskal–Wallis for an appropriate rank-based comparison; significant results require justified follow-up comparisons.",
        "Method guidance only: Regression ANOVA in Statify is a different test.",
    ),
    "Measure a relationship between two numeric variables": (
        "Pearson or Spearman correlation",
        "Two numeric variables on matching observations.",
        "Pearson measures linear association; Spearman measures monotonic association. Check scatterplots, outliers and independence for inference.",
        "Choose Spearman for a monotonic rank-based relationship; neither correlation establishes causation.",
        "Available in Correlation Analysis.",
    ),
    "Predict a numeric outcome from a numeric predictor": (
        "Simple linear regression",
        "A numeric response Y and a numeric predictor X with sufficient valid pairs.",
        "Check linearity, independent errors, constant error variance and approximately normal errors for small-sample inference.",
        "Consider a different model if relationships are nonlinear, observations are dependent or the outcome is not continuous.",
        "Available in Regression Analysis.",
    ),
    "Test association between two categorical variables": (
        "Chi-square test of independence",
        "Two categorical variables and a contingency table of independent counts.",
        "Independent observations and sufficiently large expected cell counts.",
        "For sparse 2×2 tables consider Fisher's exact test; other sparse tables may need an exact or simulation-based method.",
        "Method guidance only in this assistant; it does not run this test.",
    ),
}


def number(x):
    try:
        x = float(x)
    except (ValueError, TypeError, OverflowError):
        return "Unavailable"
    return f"{x:.5g}" if math.isfinite(x) else "Unavailable"


def numeric_data(df):
    if df is None:
        return pd.DataFrame()
    # Do not silently coerce text or identifier columns into numbers.
    frame = df.select_dtypes(include="number").copy()
    frame = frame.loc[:, ~frame.columns.duplicated()]
    # Complex numbers are not suitable for these real-valued tests.
    frame = frame.select_dtypes(exclude=["complex"])
    return frame.replace([np.inf, -np.inf], np.nan)


def dataset_summary(df):
    if df is None or df.empty:
        return "No dataset loaded. Upload CSV or Excel data in Data Studio to get dataset-specific results."
    num = numeric_data(df)
    missing = int(df.isna().sum().sum())
    raw_num = df.select_dtypes(include="number").select_dtypes(exclude=["complex"])
    raw_num = raw_num.loc[:, ~raw_num.columns.duplicated()]
    inf_count = int(num.isna().sum().sum() - raw_num.isna().sum().sum())
    lines = [
        f"Dataset: {len(df):,} rows, {len(df.columns):,} columns.",
        f"Numeric variables: {num.shape[1]}. Missing cells: {missing:,}. Infinite numeric cells excluded: {max(inf_count, 0):,}.",
    ]
    if not num.shape[1]:
        lines.append("No numeric columns were detected. Check the Excel header row and ensure numeric values are stored as numbers.")
    else:
        for col in list(num.columns)[:20]:
            v = num[col].dropna()
            if len(v):
                lines.append(f"{col}: valid n={len(v):,}, mean={number(v.mean())}, median={number(v.median())}, sample SD={number(v.std(ddof=1))}, min={number(v.min())}, max={number(v.max())}.")
            else:
                lines.append(f"{col}: no finite numeric observations.")
            if v.nunique() == 1:
                lines.append(f"{col}: constant; correlation and regression inference may be undefined.")
        if num.shape[1] > 20:
            lines.append("Summary limited to the first 20 numeric variables.")
    lines.append("Check missingness, measurement units, categorical codes and sampling design before inference. A numeric ID should not be treated as a scientific predictor just because it is numeric.")
    return "\n".join(lines)


def descriptive_text(num, var):
    if var not in num:
        return "Select a numeric variable."
    v = num[var].dropna()
    if not len(v):
        return "This variable contains no finite observations."
    q1, q3 = v.quantile(.25), v.quantile(.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    flagged = int(((v < low) | (v > high)).sum())
    return (
        f"**{var} — descriptive statistics**\n\n"
        f"- Valid observations: {len(v):,}; excluded missing/non-finite: {len(num)-len(v):,}\n"
        f"- Mean: {number(v.mean())}; median: {number(v.median())}\n"
        f"- Sample standard deviation: {number(v.std(ddof=1))}\n"
        f"- Range: {number(v.min())} to {number(v.max())}; IQR: {number(iqr)}\n"
        f"- Potential outliers by the 1.5×IQR rule: {flagged}\n\n"
        "**Report interpretation:** "
        f"The observed values of {var} have a mean of {number(v.mean())} and a median of {number(v.median())}. "
        f"The middle 50% of observations lie between {number(q1)} and {number(q3)}. "
        f"The IQR rule flags {flagged} possible unusual observations; investigate rather than automatically deleting them. "
        "Distribution shape should be assessed using a histogram or boxplot; these summaries alone do not establish normality."
    )


def paired_data(num, x, y):
    if x == y or x not in num or y not in num:
        return None
    df = num[[x, y]].dropna()
    if len(df) < 3 or df[x].nunique() < 2 or df[y].nunique() < 2:
        return None
    return df


def correlation_text(num, x, y, method, alpha):
    pair = paired_data(num, x, y)
    if pair is None:
        return "Choose distinct numeric variables with at least 3 finite paired observations and nonconstant values."
    out = stats.pearsonr(pair[x], pair[y]) if method == "Pearson" else stats.spearmanr(pair[x], pair[y])
    coef, p = float(out.statistic), float(out.pvalue)
    if not np.isfinite(coef) or not np.isfinite(p):
        return "Correlation is undefined for these values."
    direction = "positive" if coef > 0 else "negative" if coef < 0 else "zero"
    kind = "linear" if method == "Pearson" else "monotonic rank-based"
    decision = "Reject H₀" if p < alpha else "Fail to reject H₀"
    evidence = "evidence of a nonzero association" if p < alpha else "insufficient evidence of a nonzero association"
    return (
        f"**{method} correlation — {x} and {y}**\n\n"
        f"- Valid pairs: {len(pair)}\n- Coefficient: {number(coef)} ({direction})\n- Two-sided p-value: {number(p)}\n"
        f"- Decision at α = {alpha:g}: {decision}\n\n"
        f"**Report interpretation:** The sample exhibits a {direction} {kind} association between {x} and {y} "
        f"(coefficient = {number(coef)}, p = {number(p)}). At the chosen level, there is {evidence} under the test assumptions. "
        "The coefficient does not demonstrate causality. Check the scatterplot, sampling independence and outliers. "
        + ("The usual Spearman p-value is an approximation; small samples or ties may require a permutation test." if method == "Spearman" else "Pearson inference uses distributional assumptions.")
    )


def regression_text(num, x, y, alpha):
    pair = paired_data(num, x, y)
    if pair is None:
        return "Choose distinct, nonconstant numeric variables with at least 3 finite paired observations."
    xv, yv = pair[x].to_numpy(dtype=float), pair[y].to_numpy(dtype=float)
    fit = stats.linregress(xv, yv)
    if not all(np.isfinite([fit.slope, fit.intercept, fit.rvalue, fit.pvalue, fit.stderr])):
        return "Regression could not be estimated reliably for these values."
    n = len(pair)
    r2 = fit.rvalue ** 2
    width = stats.t.ppf(1 - alpha/2, n-2) * fit.stderr
    slope_ci = f"[{number(fit.slope-width)}, {number(fit.slope+width)}]"
    pred = fit.intercept + fit.slope * xv
    sse = np.sum((yv-pred)**2)
    sst = np.sum((yv-yv.mean())**2)
    if not np.isfinite(sse) or not np.isfinite(sst) or sst <= 0:
        return "Regression is numerically unstable with the selected values. Check their scale and data quality."
    near_perfect = bool(sse <= np.finfo(float).eps * sst)
    change = f"increases by {number(abs(fit.slope))}" if fit.slope > 0 else f"decreases by {number(abs(fit.slope))}" if fit.slope < 0 else "does not change"
    inference = (
        "The fit is effectively perfect; ordinary residual-based significance and intervals can be unreliable. Verify the data and model."
        if near_perfect else
        f"At α = {alpha:g}, the slope is statistically significant under the model assumptions." if fit.pvalue < alpha else
        f"At α = {alpha:g}, there is insufficient evidence that the slope differs from zero."
    )
    stats_line = "- Slope significance and confidence interval: not interpreted for an effectively perfect fit.\n" if near_perfect else f"- Slope p-value: {number(fit.pvalue)}\n- {(1-alpha)*100:g}% slope confidence interval: {slope_ci}\n"
    return (
        f"**Simple linear regression — {y} on {x}**\n\n"
        f"- Valid pairs: {n}\n- Fitted equation: ŷ = {number(fit.intercept)} {'+' if fit.slope >= 0 else '−'} {number(abs(fit.slope))} × {x}\n"
        f"- R²: {number(r2)} ({r2*100:.2f}% of observed variance)\n"
        + stats_line + "\n"
        f"**Report interpretation:** For each one-unit increase in {x}, the estimated mean of {y} {change}. "
        f"The fitted model accounts for {r2*100:.2f}% of the observed variation in {y}. {inference} "
        "Check residual diagnostics before drawing conclusions; avoid extrapolation, and do not interpret association as causation."
    )


def hypothesis_text(num, var, reference, alpha):
    if var not in num or not np.isfinite(reference):
        return "Choose a numeric variable and a finite reference mean."
    v = num[var].dropna().to_numpy(dtype=float)
    if len(v) < 2 or np.std(v, ddof=1) == 0:
        return "A one-sample t-test requires at least 2 valid observations with nonzero sample variance."
    res = stats.ttest_1samp(v, reference)
    if not np.isfinite(res.statistic) or not np.isfinite(res.pvalue):
        return "The test is numerically undefined for this variable."
    mean, sd = np.mean(v), np.std(v, ddof=1)
    width = stats.t.ppf(1-alpha/2, len(v)-1) * sd / np.sqrt(len(v))
    decision = "Reject H₀" if res.pvalue < alpha else "Fail to reject H₀"
    evidence = "sufficient" if res.pvalue < alpha else "insufficient"
    return (
        f"**Two-sided one-sample t-test — {var}**\n\n"
        f"- H₀: population mean = {number(reference)}\n- H₁: population mean ≠ {number(reference)}\n"
        f"- Valid n: {len(v)}; sample mean: {number(mean)}; sample SD: {number(sd)}\n"
        f"- t = {number(res.statistic)}; df = {len(v)-1}; p = {number(res.pvalue)}\n"
        f"- {(1-alpha)*100:g}% CI for the mean: [{number(mean-width)}, {number(mean+width)}]\n"
        f"- Decision at α = {alpha:g}: {decision}\n\n"
        f"**Report interpretation:** There is {evidence} statistical evidence that the population mean of {var} differs from {number(reference)}, "
        f"at the {alpha*100:g}% significance level. Failure to reject H₀ does not prove equality. "
        "The test assumes independent observations and an approximately normal sampling distribution of the mean."
    )


def recommend_text(goal):
    test, inputs, assumptions, alternative, availability = TASKS[goal]
    return f"**Recommended starting method: {test}**\n\n- Data needed: {inputs}\n- Assumptions: {assumptions}\n- Alternative: {alternative}\n- Statify: {availability}\n\nConfirm the study design and actual variable types before deciding on a test."


def show_ai_assistant(df):
    import streamlit as st

    st.title("✦ Statify Insight")
    st.caption("Statistical assistant · explore your data and turn results into clear explanations.")
    num = numeric_data(df)
    options = list(num.columns)
    loaded = df is not None and not df.empty
    a, b, c = st.columns(3)
    a.metric("Observations", len(df) if loaded else 0)
    b.metric("Numeric variables", len(options))
    c.metric("Missing cells", int(df.isna().sum().sum()) if loaded else 0)
    if not loaded:
        st.info("Load a dataset in Data Studio for data-specific explanations. The statistical test guide also works without data.")

    st.caption("Free statistical guide · local rule-based explanations and calculations. No API key, model or paid service.")
    st.divider()

    task_list = ["Dataset insights", "Choose a statistical test", "Descriptive interpretation",
                 "Correlation interpretation", "Regression interpretation", "Hypothesis test interpretation"]
    task = st.selectbox("What would you like to understand?", task_list, key="statify_insight_task")

    result = ""
    if task == "Dataset insights":
        result = dataset_summary(df)
    elif task == "Choose a statistical test":
        goal = st.selectbox("Research objective", list(TASKS), key="statify_insight_goal")
        result = recommend_text(goal)
    elif not options:
        result = "No numeric variables available. Upload data containing numeric values in Data Studio."
    elif task == "Descriptive interpretation":
        variable = st.selectbox("Variable", options, key="statify_insight_desc")
        result = descriptive_text(num, variable)
    elif task in ("Correlation interpretation", "Regression interpretation"):
        if len(options) < 2:
            result = "At least two numeric variables are required."
        else:
            l, r = st.columns(2)
            x = l.selectbox("Predictor / X", options, key="statify_insight_x")
            others = [v for v in options if v != x]
            y = r.selectbox("Response / Y", others, key="statify_insight_y")
            alpha = st.selectbox("Significance level", [0.01, 0.05, 0.10], index=1, key="statify_insight_pair_alpha")
            if task == "Correlation interpretation":
                method = st.radio("Method", ["Pearson", "Spearman"], horizontal=True, key="statify_insight_corr_method")
                result = correlation_text(num, x, y, method, alpha)
            else:
                result = regression_text(num, x, y, alpha)
    else:
        variable = st.selectbox("Test variable", options, key="statify_insight_test_variable")
        if len(num[variable].dropna()) < 2:
            st.info("This variable has fewer than two valid values.")
        st.caption("Enter the reference mean from your research question, not a mean chosen after seeing the sample.")
        reference = st.number_input("Hypothesized population mean", value=0.0, key="statify_insight_reference")
        alpha = st.selectbox("Significance level", [0.01, 0.05, 0.10], index=1, key="statify_insight_test_alpha")
        result = hypothesis_text(num, variable, reference, alpha)

    with st.container(border=True):
        st.subheader("Statistical interpretation")
        if task == "Dataset insights":
            st.text(result)
        else:
            st.markdown(result)
        st.download_button("Download interpretation", result, file_name="Statify_Insight.txt", mime="text/plain", key="statify_insight_export")
