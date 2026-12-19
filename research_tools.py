"""Statify Crystal v1.0.1 — free cleaning, advanced tests, charts and research reports."""
from io import BytesIO
from pathlib import Path
import re
from xml.sax.saxutils import escape
import numpy as np
import pandas as pd
from scipy import stats

def quality(df):
    rows = []
    for col in df.columns:
        s = df[col]
        numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_complex_dtype(s) and not pd.api.types.is_bool_dtype(s)
        inf = 0
        out = None
        if numeric:
            v = s.replace([np.inf,-np.inf],np.nan)
            inf = int(v.isna().sum()-s.isna().sum())
            v = v.dropna()
            if len(v):
                q1,q3 = v.quantile([.25,.75])
                iqr = q3-q1
                out = int(((v < q1-1.5*iqr)|(v > q3+1.5*iqr)).sum())
        rows.append([str(col), str(s.dtype), int(s.isna().sum()), inf, int(s.nunique()), out])
    return pd.DataFrame(rows,columns=["Variable","Type","Missing","Infinite","Unique values","IQR flags"])

NUMBER_FORMATS={
    "Decimal point (.) • no grouping": (".",False),
    "Decimal comma (,) • no grouping": (",",False),
    "Decimal point (.) • comma thousands (1,200 = 1200)": (".",True),
    "Decimal comma (,) • dot thousands (1.234,56 = 1234.56)": (",",True),
}

def numeric_pattern(decimal_mark, grouping=False):
    if decimal_mark not in (".",","):
        raise ValueError("Choose a valid decimal mark.")
    decimal=re.escape(decimal_mark)
    thousands=re.escape("," if decimal_mark=="." else ".")
    ordinary=rf"(?:[0-9]+(?:{decimal}[0-9]*)?|{decimal}[0-9]+)"
    grouped=rf"[0-9]{{1,3}}(?:{thousands}[0-9]{{3}})+(?:{decimal}[0-9]*)?"
    mantissa=rf"(?:{ordinary}|{grouped})" if grouping else ordinary
    return rf"[+-]?{mantissa}(?:[eE][+-]?[0-9]+)?"

def parse_numeric_column(old, decimal_mark=".", grouping=False):
    """Only remove group marks after the complete numeric token matches the chosen format."""
    if pd.api.types.is_numeric_dtype(old) and not pd.api.types.is_bool_dtype(old):
        return old.copy()
    s=old.astype("string").str.strip()
    valid=s.str.fullmatch(numeric_pattern(decimal_mark,grouping),na=False)
    # Numeric-looking punctuation in another locale must never become missing or be blindly stripped.
    looks_numeric=s.str.fullmatch(r"[+-]?(?=[0-9.,]*[0-9])[0-9.,]+(?:[eE][+-]?[0-9]+)?",na=False)
    punctuated=s.str.contains(r"[.,]",regex=True,na=False)
    mismatch=looks_numeric & punctuated & ~valid
    if mismatch.any():
        examples=", ".join(repr(x) for x in s[mismatch].drop_duplicates().head(3).tolist())
        raise ValueError(f"{old.name}: {int(mismatch.sum())} numeric-looking value(s) do not match the selected format ({examples}). Choose the correct decimal/grouping format or resolve mixed formats in the source. No changes applied.")
    special=s.str.lower().isin(["inf","+inf","-inf","infinity","+infinity","-infinity"])
    # Preserve legitimate infinities for the existing infinity-handling option; other text is missing.
    normalized=s.where(valid | special)
    if grouping:
        normalized=normalized.str.replace("," if decimal_mark=="." else ".","",regex=False)
    if decimal_mark==",":
        normalized=normalized.str.replace(",",".",regex=False)
    return pd.to_numeric(normalized,errors="coerce")

def clean_preview(df, numeric_cols, strip_commas, blank_to_missing, inf_to_missing, missing_cols, missing_action, drop_duplicates, *, decimal_mark="."):
    out=df.copy(deep=True)
    events=[]
    if drop_duplicates:
        n=len(out)
        out=out.drop_duplicates()
        events.append(f"Removed {n-len(out)} identical row(s) before conversion/imputation.")
    if blank_to_missing:
        for col in out.select_dtypes(include=["object","string"]).columns:
            s=out[col]
            mask=s.map(lambda v:isinstance(v,str) and not v.strip())
            count=int(mask.sum())
            if count:
                out.loc[mask,col]=np.nan
                events.append(f"{col}: {count} blank cell(s) marked missing.")
    for col in numeric_cols:
        old=out[col]
        converted=parse_numeric_column(old,decimal_mark,grouping=strip_commas)
        if inf_to_missing:converted=converted.replace([np.inf,-np.inf],np.nan)
        invalid=int((old.notna() & converted.isna()).sum())
        out[col]=converted
        group_note=("; thousands mark "+("," if decimal_mark=="." else ".")) if strip_commas else "; no grouping"
        events.append(f"{col}: converted to numeric (decimal mark {decimal_mark}{group_note}); {invalid} nonmissing cell(s) became missing.")
    if inf_to_missing:
        for col in out.select_dtypes(include="number").columns:
            old=out[col]
            new=old.replace([np.inf,-np.inf],np.nan)
            count=int(new.isna().sum()-old.isna().sum())
            if count: events.append(f"{col}: {count} infinite cell(s) marked missing.")
            out[col]=new
    if missing_cols and missing_action=="Drop rows":
        n=len(out)
        out=out.dropna(subset=missing_cols)
        events.append(f"Dropped {n-len(out)} row(s) missing selected variables.")
    elif missing_action in ["Median (numeric)","Mean (numeric)","Most frequent"]:
        for col in missing_cols:
            s=out[col]
            count=int(s.isna().sum())
            if not count: continue
            if missing_action!="Most frequent":
                if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
                    events.append(f"{col}: not numeric; left unchanged.")
                    continue
                fill=s.median() if missing_action=="Median (numeric)" else s.mean()
            else:
                mode=s.mode(dropna=True)
                fill=mode.iloc[0] if len(mode) else np.nan
            if pd.isna(fill) or (isinstance(fill,(int,float,np.number)) and not np.isfinite(fill)):
                events.append(f"{col}: no valid replacement available.")
            else:
                try: out[col]=s.fillna(fill)
                except (TypeError,ValueError): out[col]=s.astype("float64").fillna(float(fill))
                events.append(f"{col}: imputed {count} missing value(s) using {missing_action.lower()}.")
    return out.reset_index(drop=True),events

def replace_dataset(df, *, new_source=False, events=None):
    import streamlit as st
    if new_source:
        st.session_state["statify_source_dataset"]=df.copy(deep=True)
        st.session_state["statify_cleaning_log"]=[]
    elif "statify_source_dataset" not in st.session_state and st.session_state.get("dataset") is not None:
        st.session_state["statify_source_dataset"]=st.session_state.dataset.copy(deep=True)
    st.session_state.dataset=df.copy(deep=True)
    st.session_state["statify_data_revision"]=st.session_state.get("statify_data_revision",0)+1
    st.session_state.pop("crystal_report_downloads",None)
    st.session_state.pop("statify_saved_analyses",None)
    st.session_state.pop("report_saved_advanced",None)
    st.session_state.pop("statify_research_pdf",None)
    if events: st.session_state.setdefault("statify_cleaning_log",[]).extend(events)

def show_cleaning(df):
    import streamlit as st
    st.title("Data Cleaning Studio")
    st.caption("Inspect data quality, preview changes, and apply them only when you are ready.")
    if df is None:
        st.info("Upload a dataset in Data Studio first.");return
    q=quality(df)
    a,b,c,d=st.columns(4)
    a.metric("Rows",len(df));b.metric("Missing cells",int(q.Missing.sum()));c.metric("Duplicate rows",int(df.duplicated().sum()));d.metric("Infinite cells",int(q.Infinite.sum()))
    st.dataframe(q,use_container_width=True,hide_index=True)
    st.caption("IQR flags identify possible outliers. They do not prove an observation is wrong; no outliers are automatically deleted.")
    outlier_cols=q.loc[q["IQR flags"].fillna(0)>0,"Variable"].tolist()
    if outlier_cols:
        with st.expander("Inspect flagged outliers"):
            for col in outlier_cols[:15]:
                s=df[col].replace([np.inf,-np.inf],np.nan)
                q1,q3=s.quantile([.25,.75]);iqr=q3-q1
                mask=(s<q1-1.5*iqr)|(s>q3+1.5*iqr)
                st.write(f"**{col}** — {int(mask.sum())} flagged rows")
                st.dataframe(df.loc[mask].head(50),use_container_width=True)
    st.subheader("Cleaning operations")
    rev=st.session_state.get("statify_data_revision",0)
    with st.form(f"cleaning_{rev}"):
        convert=st.multiselect("Convert selected columns to numeric",list(df.columns))
        format_choice=st.selectbox("Number format for converted columns",list(NUMBER_FORMATS),help="Select the source format explicitly. For mixed formats, convert compatible columns separately. 1,200 can mean 1200 or 1.2.")
        decimal_mark,comma=NUMBER_FORMATS[format_choice]
        confirm_grouping=st.checkbox("I confirm the selected thousands-grouping format",help="Required when using a thousands separator. Check the examples and source data first.")
        blank=st.checkbox("Treat whitespace-only text as missing")
        inf=st.checkbox("Treat infinite numeric values as missing",value=True)
        cols=st.multiselect("Columns for missing-value handling",list(df.columns))
        action=st.selectbox("Missing values",["Keep unchanged","Drop rows","Median (numeric)","Mean (numeric)","Most frequent"])
        dup=st.checkbox("Remove identical duplicate rows",help="Applied before type conversion/imputation. Enable only if duplicates are unintended; repeated observations can be valid.")
        preview=st.form_submit_button("Preview changes",type="primary")
    if preview:
        try:
            st.session_state.pop("statify_clean_preview",None)
            if convert and comma and not confirm_grouping:
                raise ValueError("Confirm the thousands-grouping format before converting selected columns.")
            clean,log=clean_preview(df,convert,comma,blank,inf,cols,action,dup,decimal_mark=decimal_mark)
            st.session_state["statify_clean_preview"]=(rev,clean,log)
        except Exception as e:
            st.error(f"Unable to preview: {e}")
    current=st.session_state.get("statify_clean_preview")
    if current and current[0]==rev:
        _,clean,log=current
        st.subheader("Preview")
        x,y,z=st.columns(3)
        x.metric("Rows after",len(clean),len(clean)-len(df));y.metric("Missing after",int(clean.isna().sum().sum()),int(clean.isna().sum().sum()-df.isna().sum().sum()));z.metric("Columns",len(clean.columns))
        for item in log: st.write("• "+item)
        if not log:st.caption("No operations changed the data.")
        st.dataframe(clean.head(100),use_container_width=True)
        st.download_button("Download preview CSV",clean.to_csv(index=False).encode("utf-8-sig"),"Statify_Cleaned_Data.csv","text/csv")
        if st.button("Apply cleaned dataset",type="primary",disabled=clean.empty):
            replace_dataset(clean,events=log)
            st.session_state.pop("statify_clean_preview",None)
            st.rerun()
    source=st.session_state.get("statify_source_dataset")
    if source is not None:
        if st.button("Restore original uploaded dataset"):
            replace_dataset(source,new_source=True)
            st.session_state.pop("statify_clean_preview",None)
            st.rerun()
    if st.session_state.get("statify_cleaning_log"):
        with st.expander("Cleaning history"):
            for line in st.session_state.statify_cleaning_log:st.write("• "+line)

def fmt(value):
    try:return f"{float(value):.5g}" if np.isfinite(float(value)) else "Unavailable"
    except (ValueError,TypeError,OverflowError):return str(value)

def numeric(df):
    return df.select_dtypes(include="number",exclude=["complex"]).replace([np.inf,-np.inf],np.nan)

# Bound cardinality BEFORE building a dense contingency table.
CHI_MAX_LEVELS = 20
CHI_MAX_CELLS = 400


def _chi_category_values(series):
    if pd.api.types.is_numeric_dtype(series):
        series = series.replace([np.inf, -np.inf], np.nan)
    # Remove unused Categorical levels to avoid allocating them in crosstab.
    return series.astype(object)


def chi_square_candidates(df):
    """Offer low-cardinality, repeated labels/codes, not unique identifiers."""
    options = []
    for c in df.columns:
        if str(c).strip().lower() in {"id", "index", "observation", "row", "row #"}:
            continue
        values = _chi_category_values(df[c]).dropna()
        levels = values.nunique()
        if 2 <= levels <= CHI_MAX_LEVELS and levels < len(values):
            options.append(c)
    return options


def bounded_contingency_table(df, x, y):
    if x == y or x not in df.columns or y not in df.columns:
        raise ValueError("Choose two different categorical variables.")
    # Counting unique values is linear in rows, unlike allocating an A × B matrix.
    a = _chi_category_values(df[x])
    b = _chi_category_values(df[y])
    paired = pd.DataFrame({"A": a.to_numpy(), "B": b.to_numpy()}).dropna()
    nx, ny = paired["A"].nunique(), paired["B"].nunique()
    if nx < 2 or ny < 2:
        raise ValueError("Chi-square needs at least two observed categories in each variable among complete pairs.")
    if nx > CHI_MAX_LEVELS or ny > CHI_MAX_LEVELS or nx * ny > CHI_MAX_CELLS:
        raise ValueError(f"Chi-square blocked: {nx} × {ny} categories would create {nx * ny:,} cells. Choose genuine categorical variables (2–{CHI_MAX_LEVELS} levels per variable; maximum {CHI_MAX_CELLS} cells).")
    if nx == len(paired) or ny == len(paired):
        raise ValueError("A selected variable has a unique value for every complete observation. Choose category labels rather than IDs.")
    tab = pd.crosstab(paired["A"], paired["B"])
    tab.index.name = x
    tab.columns.name = y
    return tab


def fmt_p(value):
    # A returned zero may be a floating-point underflow, not a literal zero probability.
    try:
        if float(value) == 0.0:
            return "Below numerical precision"
    except (TypeError, ValueError, OverflowError):
        pass
    return fmt(value)


def shapiro_result(x):
    x=np.asarray(x,dtype=float)
    if len(x)<3 or len(x)>5000 or np.ptp(x)==0:
        return np.nan,"Not evaluated (requires 3–5,000 nonconstant values)."
    stat,p=stats.shapiro(x)
    return float(p),f"W = {fmt(stat)}; p = {fmt_p(p)}. A nonsignificant result does not establish normality."

def multiple_ols(df,response,predictors,alpha=.05):
    if not predictors or response in predictors or len(set(predictors))!=len(predictors):
        raise ValueError("Choose a response and one or more distinct predictors.")
    data=numeric(df)[[response]+list(predictors)].dropna()
    n=len(data);k=len(predictors)
    if n<=k+1: raise ValueError("Not enough complete observations for residual degrees of freedom.")
    y=data[response].to_numpy(dtype=float); x=data[predictors].to_numpy(dtype=float)
    scale=x.std(axis=0)
    if np.any(scale==0) or np.ptp(y)==0: raise ValueError("Constant response or predictor makes this model unsuitable.")
    means=x.mean(axis=0)
    z=(x-means)/scale
    a=np.column_stack((np.ones(n),z))
    b,_,rank,_=np.linalg.lstsq(a,y,rcond=None)
    if rank!=k+1:raise ValueError("Predictors are perfectly collinear; remove redundant variables.")
    fitted=a@b;res=y-fitted;dof=n-k-1
    sse=float(res@res);sst=float((y-y.mean())@(y-y.mean()))
    if not np.isfinite(sst) or sst<=0:raise ValueError("Response has invalid or zero variation.")
    if sse<=np.finfo(float).eps*sst:raise ValueError("Effectively perfect fit; residual-based inference is unreliable. Check for data leakage or redundant variables.")
    mse=sse/dof;r2=1-sse/sst;ssr=max(0.,sst-sse)
    f=(ssr/k)/mse
    transform=np.eye(k+1);transform[0,1:]=-means/scale;transform[1:,1:]=np.diag(1/scale)
    coef=transform@b
    covariance=transform@(mse*np.linalg.pinv(a.T@a))@transform.T
    se=np.sqrt(np.maximum(np.diag(covariance),0));tval=coef/se
    pvals=2*stats.t.sf(np.abs(tval),dof);critical=stats.t.ppf(1-alpha/2,dof)
    cor=(z.T@z)/n
    vifs=np.diag(np.linalg.pinv(cor))
    coefficients=pd.DataFrame({"Term":["Intercept"]+list(predictors),"Estimate":coef,"Std error":se,"t":tval,"p-value":pvals,"CI lower":coef-critical*se,"CI upper":coef+critical*se,"VIF":[np.nan]+list(vifs)})
    anova=pd.DataFrame({"Source":["Regression","Error","Total"],"DF":[k,dof,n-1],"SS":[ssr,sse,sst],"MS":[ssr/k,mse,np.nan],"F":[f,np.nan,np.nan],"p-value":[stats.f.sf(f,k,dof),np.nan,np.nan]})
    normp,normtext=shapiro_result(res)
    squared=res**2
    aux=a@np.linalg.lstsq(a,squared,rcond=None)[0]
    aux_total=np.sum((squared-squared.mean())**2)
    variance_p=stats.chi2.sf(n*min(1.,max(0.,1-np.sum((squared-aux)**2)/aux_total)),k) if aux_total>0 else np.nan
    metrics={"Complete observations":n,"R²":r2,"Adjusted R²":1-(1-r2)*(n-1)/dof,"Residual SD":np.sqrt(mse),"Overall F":f,"Overall p-value":stats.f.sf(f,k,dof)}
    return {"metrics":metrics,"coefficients":coefficients,"anova":anova,"fitted":fitted,"residuals":res,"observed":y,"normality":normtext,"variance_p":variance_p,"condition":np.linalg.cond(a),"n":n}

def result_table(stat_name,value,p,n,alpha,more=None):
    info={"Statistic":stat_name,"Value":value,"p-value":fmt_p(p),"Valid observations":n,"Alpha":alpha,"Decision":("Not estimable" if not np.isfinite(p) else ("Reject H₀" if p<alpha else "Fail to reject H₀"))}
    if more:info.update(more)
    return pd.DataFrame({"Measure":list(info),"Result":[fmt(v) if isinstance(v,(float,np.floating)) else v for v in info.values()]})

def test_result(kind,df,alpha,x,y=None,group=None,groups=None,reference=0.):
    num=None if kind=="Chi-square independence" else numeric(df);diagnostics=[];details=[];extra={}
    if kind=="One-sample t-test":
        v=num[x].dropna().to_numpy(dtype=float)
        if len(v)<2 or np.ptp(v)==0:raise ValueError("Need at least two nonconstant valid values.")
        z=stats.ttest_1samp(v,reference);n=len(v);name="t";h0=f"The population mean of {x} equals {fmt(reference)}."
        delta=float(v.mean()-reference);se=v.std(ddof=1)/np.sqrt(n);w=stats.t.ppf(1-alpha/2,n-1)*se
        details=[["Sample mean",v.mean()],["Mean difference",delta],["CI lower (difference)",delta-w],["CI upper (difference)",delta+w],["Degrees of freedom",n-1],["Standardized mean difference (Cohen d)",delta/v.std(ddof=1)]]
        diagnostics.append(("Normality of outcome",shapiro_result(v)[1]))
        conclusion="The population mean differs from the reference mean" if z.pvalue<alpha else "There is insufficient evidence that the population mean differs from the reference mean"
    elif kind=="Paired t-test":
        v=num[[x,y]].dropna();diff=(v[x]-v[y]).to_numpy()
        if len(diff)<2 or np.ptp(diff)==0:raise ValueError("Need at least two complete pairs with nonconstant differences.")
        z=stats.ttest_rel(v[x],v[y]);n=len(v);name="t";h0=f"The population mean paired difference ({x} − {y}) is zero."
        delta=diff.mean();w=stats.t.ppf(1-alpha/2,n-1)*diff.std(ddof=1)/np.sqrt(n)
        details=[["Mean paired difference",delta],["CI lower (difference)",delta-w],["CI upper (difference)",delta+w],["Degrees of freedom",n-1],["Paired Cohen dz",delta/diff.std(ddof=1)]]
        diagnostics.append(("Normality of paired differences",shapiro_result(diff)[1]))
        conclusion="The population mean paired difference is nonzero" if z.pvalue<alpha else "There is insufficient evidence of a nonzero mean paired difference"
    elif kind in ("Welch independent t-test","One-way ANOVA"):
        d=pd.DataFrame({"value":num[x],"group":df[group]}).dropna()
        arrays=[d.loc[d.group==g,"value"].to_numpy(dtype=float) for g in groups]
        if len(arrays)<(3 if kind=="One-way ANOVA" else 2) or any(len(a)<2 for a in arrays):raise ValueError("Select enough groups, each with at least two valid measurements.")
        if any(np.ptp(a)==0 for a in arrays): raise ValueError("Each selected group needs nonzero sample variance for this workflow.")
        n=sum(map(len,arrays))
        for g,a in zip(groups,arrays):
            diagnostics.append((f"Normality — {g}",shapiro_result(a)[1]))
            details.append([f"{g}: n / mean / SD",f"{len(a)} / {fmt(a.mean())} / {fmt(a.std(ddof=1))}"])
        if kind=="Welch independent t-test":
            if len(arrays)!=2:raise ValueError("Select exactly two independent groups.")
            u,v=arrays;z=stats.ttest_ind(u,v,equal_var=False);name="t";h0=f"The population means of {x} are equal in the two groups."
            s1=u.var(ddof=1)/len(u);s2=v.var(ddof=1)/len(v)
            dof=(s1+s2)**2/(s1*s1/(len(u)-1)+s2*s2/(len(v)-1));delta=u.mean()-v.mean();w=stats.t.ppf(1-alpha/2,dof)*np.sqrt(s1+s2)
            pooled=np.sqrt(((len(u)-1)*u.var(ddof=1)+(len(v)-1)*v.var(ddof=1))/(len(u)+len(v)-2))
            correction=1-3/(4*(len(u)+len(v)-2)-1)
            details += [["Mean difference (first − second)",delta],["Welch degrees of freedom",dof],["CI lower (difference)",delta-w],["CI upper (difference)",delta+w],["Hedges g (pooled SD, approximate)",correction*delta/pooled]]
            diagnostics.append(("Standardized effect","Hedges g uses a pooled SD as the descriptive standardizer; interpret cautiously if group variances differ."))
            conclusion="The two population means differ" if z.pvalue<alpha else "There is insufficient evidence that the two population means differ"
        else:
            z=stats.f_oneway(*arrays);name="F";h0=f"All selected population group means of {x} are equal."
            lev=stats.levene(*arrays,center="median");diagnostics.append(("Equal variance check (Brown–Forsythe)",f"p = {fmt_p(lev.pvalue)}; small p suggests unequal variances. Classical ANOVA inference needs similar variances."))
            overall=np.concatenate(arrays).mean();between=sum(len(a)*(a.mean()-overall)**2 for a in arrays);total=sum(np.sum((a-overall)**2) for a in arrays)
            details += [["Between-group df",len(arrays)-1],["Within-group df",n-len(arrays)],["Eta squared",between/total if total else np.nan]]
            within=max(0.,total-between); dfb=len(arrays)-1;dfw=n-len(arrays)
            extra["anova"]=pd.DataFrame({"Source":["Between groups","Within groups","Total"],"DF":[dfb,dfw,n-1],"SS":[between,within,total],"MS":[between/dfb,within/dfw,np.nan],"F":[z.statistic,np.nan,np.nan],"p-value":[z.pvalue,np.nan,np.nan]})
            conclusion="At least one population group mean differs; justified post-hoc comparisons are needed" if z.pvalue<alpha else "There is insufficient evidence that the population group means differ"
    elif kind=="Chi-square independence":
        tab=bounded_contingency_table(df,x,y)
        v,p,dof,expected=stats.chi2_contingency(tab,correction=False)
        name="χ²";n=int(tab.to_numpy().sum());h0=f"{x} and {y} are independent."
        z=type("Result",(),{"statistic":v,"pvalue":p})()
        low=int((expected<5).sum());min_exp=float(expected.min())
        diagnostics.append(("Expected frequencies",f"{low}/{expected.size} below 5; minimum {fmt(min_exp)}. Small counts can make the asymptotic test unreliable."))
        details=[["Degrees of freedom",dof],["Cramér's V",np.sqrt(v/(n*(min(tab.shape)-1)))]]
        extra["observed_counts"]=tab.reset_index()
        extra["expected_counts"]=pd.DataFrame(expected,index=tab.index,columns=tab.columns).reset_index()
        conclusion="There is evidence of association between the categorical variables" if p<alpha else "There is insufficient evidence of an association"
    elif kind=="Shapiro–Wilk normality":
        v=num[x].dropna().to_numpy(dtype=float)
        if len(v)<3 or len(v)>5000 or np.ptp(v)==0:raise ValueError("Choose 3–5,000 nonconstant numeric observations.")
        z=stats.shapiro(v);n=len(v);name="W";h0=f"{x} follows a normal distribution."
        conclusion="There is evidence against normality" if z.pvalue<alpha else "There is insufficient evidence against normality; normality is not proven"
        diagnostics.append(("Visual assessment","Inspect a Q–Q plot and histogram; test power depends on sample size."))
    elif kind=="Pearson correlation":
        d=num[[x,y]].dropna()
        if len(d)<3 or d[x].nunique()<2 or d[y].nunique()<2:raise ValueError("Need three or more finite pairs with both variables nonconstant.")
        z=stats.pearsonr(d[x],d[y]);n=len(d);name="r";h0=f"The population Pearson correlation between {x} and {y} is zero."
        r=float(z.statistic)
        if n>3 and abs(r)<1-1e-12:
            w=stats.norm.ppf(1-alpha/2)/np.sqrt(n-3)
            lo,hi=np.tanh(np.arctanh(r)+np.array([-w,w]))
            details += [[f"{(1-alpha)*100:g}% correlation CI lower (Fisher z)",lo],[f"{(1-alpha)*100:g}% correlation CI upper (Fisher z)",hi]]
        else:diagnostics.append(("Correlation CI","Fisher z interval unavailable for n ≤ 3 or an effectively perfect correlation."))
        diagnostics.append(("Relationship shape","Inspect scatterplot and outliers; Pearson inference assumes an appropriate sampling model."))
        conclusion="There is evidence of a nonzero linear association" if z.pvalue<alpha else "There is insufficient evidence of a nonzero linear association"
    else:raise ValueError("Unknown statistical test.")
    if not np.isfinite(z.statistic) or not np.isfinite(z.pvalue):raise ValueError("Test could not be estimated reliably.")
    diagnostics.append(("Study design","Verify independent observations (or independent pairs for paired tests); this cannot be inferred from the spreadsheet."))
    text=f"{conclusion} at the {alpha*100:g}% significance level ({name} = {fmt(z.statistic)}, p = {fmt_p(z.pvalue)}), conditional on the study design and test assumptions. Statistical significance is not practical importance or causality."
    if kind=="Chi-square independence" and low>0:text+=" The expected-frequency diagnostic needs review before relying on the asymptotic p-value."
    if kind=="One-way ANOVA" and lev.pvalue<alpha:text+=" Equal-variance diagnostic raises concern; consider Welch ANOVA before relying on this result."
    return {"title":kind,"h0":h0,"table":result_table(name,z.statistic,z.pvalue,n,alpha),"details":pd.DataFrame(details,columns=["Measure","Result"]),"diagnostics":pd.DataFrame(diagnostics,columns=["Check","Finding"]),"conclusion":text,"p":float(z.pvalue),**extra}

METHODS=["One-sample t-test","Paired t-test","Welch independent t-test","One-way ANOVA","Chi-square independence","Shapiro–Wilk normality","Pearson correlation","Multiple linear regression"]
GUIDANCE={
"One-sample t-test":"Compare a numerical mean with a hypothesized population mean.",
"Paired t-test":"Compare two matched measurements stored on the same row (e.g. before/after).",
"Welch independent t-test":"Compare two independent group means without assuming equal variances.",
"One-way ANOVA":"Compare three or more independent group means; check similar variances.",
"Chi-square independence":"Test association of two categorical variables using observed counts.",
"Shapiro–Wilk normality":"Assess evidence against normality of a numeric variable; use a visual diagnostic too.",
"Pearson correlation":"Measure a linear relationship between two numeric variables.",
"Multiple linear regression":"Estimate the conditional association of several predictors with a numeric response."}

def render_table(frame):
    import streamlit as st
    if not frame.empty:
        view=frame.copy()
        for c in view:
            if view[c].dtype=="object":view[c]=view[c].map(lambda v:fmt(v) if isinstance(v,(float,np.floating)) else str(v))
        st.dataframe(view,use_container_width=True,hide_index=True)

def make_figure(df,kind,x,y=None,colour="#087F63",bins=20):
    from matplotlib.figure import Figure
    fig=Figure(figsize=(8,4.5),layout="constrained",facecolor="white")
    ax=fig.subplots()
    n=numeric(df)
    if kind=="Histogram":ax.hist(n[x].dropna(),bins=bins,color=colour,edgecolor="white");ax.set(xlabel=x,ylabel="Frequency")
    elif kind=="Box plot":ax.boxplot(n[x].dropna(),patch_artist=True,boxprops={"facecolor":colour,"alpha":.4},medianprops={"color":"#173D36"});ax.set_xticks([1],[x]);ax.set_ylabel(x)
    elif kind in ("Scatter plot","Line plot"):
        data=n[[x,y]].dropna()
        if kind=="Scatter plot":ax.scatter(data[x],data[y],alpha=.75,color=colour,s=25)
        else: data=data.sort_values(x);ax.plot(data[x],data[y],marker="o",color=colour,linewidth=1.5,markersize=3)
        ax.set(xlabel=x,ylabel=y)
    elif kind=="Category counts":
        counts=df[x].value_counts().head(20)
        ax.barh([str(k) for k in counts.index[::-1]],counts.to_numpy()[::-1],color=colour);ax.set(xlabel="Count",ylabel=x)
    elif kind=="Q–Q plot":
        osm,osr=stats.probplot(n[x].dropna(),dist="norm",fit=False)
        ax.scatter(osm,osr,color=colour,s=25)
        fit=stats.linregress(osm,osr);ax.plot(osm,fit.intercept+fit.slope*np.asarray(osm),color="#C68B36",lw=1.5)
        ax.set(xlabel="Theoretical normal quantiles",ylabel="Observed quantiles")
    ax.set_title(kind+" · "+str(x)+(f" vs {y}" if y is not None else ""),loc="left",color="#173D36",fontweight="bold")
    ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",alpha=.15);ax.set_axisbelow(True)
    return fig

def figure_bytes(fig):
    buff=BytesIO();fig.savefig(buff,format="png",dpi=180,bbox_inches="tight");return buff.getvalue()

def heatmap(df,variables,method="Pearson"):
    from matplotlib.figure import Figure
    from matplotlib.colors import LinearSegmentedColormap
    matrix=numeric(df)[variables].corr(method=method.lower(),min_periods=3)
    count=len(variables);fig=Figure(figsize=(max(5.5,min(12,count*.65+2)),max(4.5,min(12,count*.6+1.5))),layout="constrained",facecolor="white")
    ax=fig.subplots();cmap=LinearSegmentedColormap.from_list("statify",["#C46B48","#F5FAF8","#087F63"]);cmap.set_bad("#D7DEDD")
    im=ax.imshow(matrix.to_numpy(float),vmin=-1,vmax=1,cmap=cmap)
    ax.set_xticks(range(count),[str(v) for v in variables],rotation=45,ha="right");ax.set_yticks(range(count),[str(v) for v in variables]);ax.set_title(method+" correlation",loc="left",fontweight="bold");fig.colorbar(im,ax=ax,shrink=.8,label="Correlation coefficient")
    for i in range(count):
        for j in range(count):
            v=matrix.iloc[i,j]
            ax.text(j,i,f"{v:.2f}" if np.isfinite(v) else "—",ha="center",va="center",fontsize=9 if count<10 else 7,color="white" if np.isfinite(v) and abs(v)>.73 else "#193A35")
    return fig,matrix

def show_visualization(df):
    import streamlit as st
    st.title("Visualization Studio")
    st.caption("Customize and export charts for presentations and reports.")
    if df is None or df.empty:st.info("Load a dataset first.");return
    numeric_notice(df)
    columns=list(numeric(df).columns)
    types=["Category counts"]+ (["Histogram","Box plot","Q–Q plot"] if columns else []) + (["Scatter plot","Line plot","Correlation heatmap"] if len(columns)>1 else [])
    kind=st.selectbox("Chart type",types,index=1 if len(types)>1 else 0,key="visual_type")
    if kind=="Correlation heatmap":
        selected=st.multiselect("Numeric variables (maximum 15)",columns,default=columns[:min(8,len(columns))],max_selections=15,key="heat_variables")
        method=st.radio("Correlation type",["Pearson","Spearman"],horizontal=True,key="heat_method")
        if len(selected)<2:st.info("Select at least two numeric variables.");return
        fig,matrix=heatmap(df,selected,method)
        st.pyplot(fig,use_container_width=True)
        st.caption("Pairwise valid observations, at least 3 pairs; gray cells are undefined. Correlation does not establish causation.")
        st.dataframe(matrix,use_container_width=True)
        st.download_button("Download heatmap PNG",figure_bytes(fig),"Statify_Correlation_Heatmap.png","image/png")
        return
    a,b=st.columns(2)
    x=a.selectbox("Variable / X",list(df.columns) if kind=="Category counts" else columns,key="visual_x")
    y=b.selectbox("Y", [c for c in columns if c!=x],key="visual_y") if kind in ("Scatter plot","Line plot") else None
    colour=b.color_picker("Chart color","#087F63",key="visual_colour")
    bins=st.slider("Histogram bins",5,60,20,key="visual_bins") if kind=="Histogram" else 20
    if kind=="Category counts" and df[x].nunique()>20:st.caption("Showing the 20 most frequent categories.")
    if kind=="Line plot":st.caption("Points are sorted by X; connecting points does not establish a continuous process.")
    if kind!="Category counts":
        n=numeric(df)[[x]+([y] if y else [])].dropna()
        if n.empty or (kind=="Q–Q plot" and (len(n)<3 or n[x].nunique()<2)):
            st.warning("Not enough valid numeric data for this chart.");return
    try:
        fig=make_figure(df,kind,x,y,colour,bins)
        st.pyplot(fig,use_container_width=True)
        st.download_button("Download PNG",figure_bytes(fig),"Statify_Chart.png","image/png")
    except Exception as e:st.error(f"Cannot create chart: {e}")

def select_inputs(df,method,prefix):
    import streamlit as st
    cols=list(df.columns);params={}
    nums=[] if method=="Chi-square independence" else list(numeric(df).columns)
    if method=="Chi-square independence":
        choices=chi_square_candidates(df)
        st.caption(f"Choose genuine category labels or categorical codes (2–{CHI_MAX_LEVELS} observed levels per variable). High-cardinality and unique-ID columns are excluded; the table is limited to {CHI_MAX_CELLS} cells.")
        if len(choices)<2:
            st.warning("Need two suitable categorical variables. Use Data Studio to load categorical data, or create scientifically justified categories before analysis.")
            return None
        x=st.selectbox("Categorical variable A",choices,key=prefix+"chi_x")
        y=st.selectbox("Categorical variable B",[c for c in choices if c!=x],key=prefix+"chi_y")
        params.update(x=x,y=y)
    elif not nums:st.warning("No numeric variables are available.");return None
    elif method=="Multiple linear regression":
        if len(nums)<2:st.warning("Need at least two numeric variables.");return None
        response=st.selectbox("Response (Y)",nums,key=prefix+"response")
        predictors=st.multiselect("Predictors (X)",[x for x in nums if x!=response],key=prefix+"predictors")
        if not predictors:st.info("Choose one or more predictors.");return None
        params.update(response=response,predictors=predictors)
    else:
        x=st.selectbox("Numeric variable"+(" / X" if method=="Pearson correlation" else ""),nums,key=prefix+"x")
        params["x"]=x
        if method in ("Paired t-test","Pearson correlation"):
            if len(nums)<2:st.warning("At least two numeric variables are needed.");return None
            params["y"]=st.selectbox("Second numeric variable",[c for c in nums if c!=x],key=prefix+"y")
        if method=="One-sample t-test":params["reference"]=st.number_input("Hypothesized population mean",value=0.0,key=prefix+"reference")
        if method in ("Welch independent t-test","One-way ANOVA"):
            choices=[c for c in cols if c!=x and 2<=df[c].nunique(dropna=True)<=50]
            if not choices:st.warning("Needs a grouping variable with 2–50 distinct categories.");return None
            g=st.selectbox("Group variable",choices,key=prefix+"group");options=list(df[g].dropna().unique())
            if method=="Welch independent t-test":
                g1=st.selectbox("Group 1",options,key=prefix+"g1")
                g2=st.selectbox("Group 2",[o for o in options if o!=g1],key=prefix+"g2")
                groups=[g1,g2]
            else:
                groups=st.multiselect("Groups (at least 3)",options,default=options[:min(8,len(options))],key=prefix+"groups")
                if len(groups)<3:st.warning("Choose at least three groups.");return None
            params.update(group=g,groups=groups)
    return params

def regression_result(df,params,alpha):
    m=multiple_ols(df,params["response"],params["predictors"],alpha)
    metric=m["metrics"];p=metric["Overall p-value"]
    words=[]
    for _,row in m["coefficients"].iloc[1:].iterrows():
        direction="increases" if row.Estimate>0 else "decreases" if row.Estimate<0 else "does not change"
        words.append(f"For a one-unit increase in {row.Term}, holding the other predictors fixed, the estimated mean response {direction}"+(f" by {fmt(abs(row.Estimate))}." if row.Estimate!=0 else "."))
    conclusion=f"The model accounts for {metric['R²']*100:.2f}% of observed response variation. "
    conclusion+=("At least one slope differs from zero" if p<alpha else "There is insufficient evidence that any slope differs from zero")+f" at alpha = {alpha:g}, conditional on model assumptions. "+" ".join(words)+" Association is not causation."
    diagnostics=pd.DataFrame([["Residual normality",m["normality"]],["Residual variance (Koenker LM)",f"Approximate p = {fmt_p(m['variance_p'])}; small p suggests unequal variance. Review plots; nonsignificance does not prove constant variance."],["Predictor collinearity",f"VIF values are in the coefficient table; larger values indicate inflated coefficient variance. Standardized design condition number = {fmt(m['condition'])}."],["Residual plots","Review linearity, constant variance and influential observations; study design determines independence."]],columns=["Check","Finding"])
    return {"title":"Multiple linear regression","h0":"All population slopes are zero.","table":pd.DataFrame({"Measure":["Response","Predictors","Significance level","Confidence level"]+list(metric),"Result":[str(params["response"]),", ".join(map(str,params["predictors"])),fmt(alpha),f"{(1-alpha)*100:g}%"]+[fmt_p(v) if "p-value" in k.lower() else fmt(v) for k,v in metric.items()]}),"details":m["coefficients"],"anova":m["anova"],"diagnostics":diagnostics,"conclusion":conclusion,"model":m}

def show_result(result):
    import streamlit as st
    st.write("**Null hypothesis:** "+result["h0"])
    st.subheader("Results")
    render_table(result["table"])
    if not result["details"].empty:
        st.subheader("Detailed results")
        render_table(result["details"])
    if "anova" in result:
        st.subheader("ANOVA table")
        render_table(result["anova"])
    for key,heading in [("observed_counts","Observed counts"),("expected_counts","Expected counts")]:
        if key in result:
            st.subheader(heading);render_table(result[key])
    st.subheader("Assumption diagnostics")
    render_table(result["diagnostics"])
    if "model" in result:
        from matplotlib.figure import Figure
        m=result["model"];fig=Figure(figsize=(8,3.5),layout="constrained")
        a,b=fig.subplots(1,2)
        a.scatter(m["fitted"],m["residuals"],c="#087F63",s=18);a.axhline(0,color="#D68C45",lw=1);a.set(xlabel="Fitted values",ylabel="Residuals",title="Residuals vs fitted")
        osm,osr=stats.probplot(m["residuals"],dist="norm",fit=False)
        b.scatter(osm,osr,c="#087F63",s=18);fit=stats.linregress(osm,osr);b.plot(osm,fit.intercept+fit.slope*np.asarray(osm),c="#D68C45");b.set(xlabel="Theoretical quantiles",ylabel="Residual quantiles",title="Residual Q–Q plot")
        st.pyplot(fig,use_container_width=True)
        st.download_button("Download residual plots",figure_bytes(fig),"Statify_Residuals.png","image/png")
    st.subheader("Academic interpretation")
    st.write(result["conclusion"])

def research_pdf(title,objective,df,result,log,assumption_note):
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle
    from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
    from reportlab.lib.colors import HexColor,white
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import ImageReader
    from reportlab.lib.enums import TA_LEFT
    b=BytesIO();doc=SimpleDocTemplate(b,pagesize=A4,leftMargin=38,rightMargin=38,topMargin=78,bottomMargin=42,title=title,author="Statify Research Companion")
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Compact",fontName="Helvetica",fontSize=9,leading=12,spaceAfter=5,textColor=HexColor("#15352F")))
    styles.add(ParagraphStyle(name="CrystalTitle",fontName="Helvetica-Bold",fontSize=21,leading=25,spaceAfter=12,textColor=HexColor("#15352F")))
    styles.add(ParagraphStyle(name="CrystalHeading",fontName="Helvetica-Bold",fontSize=12,leading=15,spaceBefore=12,spaceAfter=6,textColor=HexColor("#087F63")))
    def safe(value):
        return escape(str(value).replace("−","-").replace("χ","Chi").replace("²","^2").replace("₀","0").replace("–","-").replace("α","alpha").replace("×","x"))
    def p(text,style="Compact"):return Paragraph(safe(text),styles[style])
    def t(df):
        if df.empty:return []
        # Split wide statistical tables into blocks so headings stay legible.
        blocks=[]
        if df.shape[1]>6:
            blocks=[df.iloc[:,[0]+list(range(start,min(start+5,df.shape[1])))] for start in range(1,df.shape[1],5)]
        else:blocks=[df]
        parts=[]
        for frame in blocks:
            header=[p(c) for c in frame.columns]
            rows=[header]+[[p(fmt(v) if isinstance(v,(float,np.floating)) else v) for v in row] for row in frame.itertuples(index=False,name=None)]
            tab=Table(rows,colWidths=[doc.width/len(header)]*len(header),repeatRows=1)
            tab.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),HexColor("#D6EFE6")),("ROWBACKGROUNDS",(0,1),(-1,-1),[white,HexColor("#EFF7F4")]),("VALIGN",(0,0),(-1,-1),"TOP"),("BOTTOMPADDING",(0,0),(-1,-1),5),("TOPPADDING",(0,0),(-1,-1),5),("LINEBELOW",(0,0),(-1,0),.6,HexColor("#087F63"))]))
            parts.extend([tab,Spacer(1,6)])
        return parts
    q=quality(df)
    flow=[p(title,"CrystalTitle"),p("Research objective","CrystalHeading"),p(objective or GUIDANCE[result["title"]]),p("Dataset quality","CrystalHeading"),p(f"{len(df)} loaded observations; {len(df.columns)} variables; {int(q.Missing.sum())} missing and {int(q.Infinite.sum())} infinite cells; {int(df.duplicated().sum())} duplicate rows."),*t(q)]
    if log:flow.extend([p("Cleaning history","CrystalHeading")]+[p(item) for item in log])
    flow.extend([p("Statistical method: "+result["title"],"CrystalHeading"),p("Null hypothesis: "+result["h0"]),*t(result.get("settings",pd.DataFrame())),*t(result["table"]),p("Detailed estimates","CrystalHeading"),*t(result["details"])])
    if "anova" in result:flow.extend([p("ANOVA table","CrystalHeading"),*t(result["anova"])])
    for key,heading in [("observed_counts","Observed counts"),("expected_counts","Expected counts")]:
        if key in result:flow.extend([p(heading,"CrystalHeading"),*t(result[key])])
    flow.extend([p("Assumption diagnostics","CrystalHeading"),*t(result["diagnostics"]),p("Researcher notes: "+assumption_note),p("Academic interpretation","CrystalHeading"),p(result["conclusion"]),p("This is a rule-based statistical report. Verify study design, model assumptions and interpretations before submission. Original row-level data are not included in this report.")])
    logo=Path(__file__).parent/"assets"/"logo.png"
    def page(c,d):
        w,h=A4;c.setFillColor(HexColor("#EAF6F1"));c.rect(0,h-58,w,58,fill=1,stroke=0)
        if logo.is_file():
            try:c.drawImage(ImageReader(str(logo)),38,h-48,width=110,height=42,mask="auto",preserveAspectRatio=True,anchor="w")
            except Exception:c.setFont("Helvetica-Bold",15);c.drawString(38,h-35,"Statify")
        else:c.setFont("Helvetica-Bold",15);c.drawString(38,h-35,"Statify")
        c.setFont("Helvetica",8);c.setFillColor(HexColor("#55736B"));c.drawRightString(w-38,h-35,"RESEARCH COMPANION")
        c.setStrokeColor(HexColor("#A6C9BB"));c.line(38,32,w-38,32);c.drawRightString(w-38,20,f"Page {d.page}")
    doc.build(flow,onFirstPage=page,onLaterPages=page)
    return b.getvalue()

def show_advanced(df,companion=False):
    import streamlit as st
    prefix="companion_" if companion else "advanced_"
    st.title("Research Companion" if companion else "Advanced Statistics")
    st.caption("Choose a research objective, calculate results and review assumptions." if companion else "Multiple regression, additional hypothesis tests and assumption diagnostics.")
    if df is None or df.empty:st.info("Load a dataset in Data Studio first.");return
    numeric_notice(df)
    if companion:
        a,b,c=st.columns(3);a.metric("Observations",len(df));b.metric("Missing cells",int(df.isna().sum().sum()));c.metric("Duplicates",int(df.duplicated().sum()))
        st.subheader("Research question")
        objective=st.text_input("Research objective (optional)",max_chars=250,key=prefix+"objective")
        title=st.text_input("Report title","Statify Research Report",max_chars=120,key=prefix+"title")
    if companion:
        choices={
            "Compare one mean to a reference":"One-sample t-test",
            "Compare paired / before-after measurements":"Paired t-test",
            "Compare two independent group means":"Welch independent t-test",
            "Compare three or more independent group means":"One-way ANOVA",
            "Assess association between categorical variables":"Chi-square independence",
            "Check a numeric variable for evidence against normality":"Shapiro–Wilk normality",
            "Measure linear association of two numeric variables":"Pearson correlation",
            "Model a numeric response using predictor variables":"Multiple linear regression",
        }
        goal=st.selectbox("Research goal",list(choices),key=prefix+"goal")
        method=choices[goal]
        st.success("Suggested starting method: "+method)
        st.caption("The recommendation assumes that your actual study design matches the selected goal.")
    else:
        method=st.selectbox("Research method",METHODS,key=prefix+"method")
    st.info(GUIDANCE[method])
    params=select_inputs(df,method,prefix+method+"_")
    if params is None:return
    alpha=st.selectbox("Significance level", [.01,.05,.10],index=1,key=prefix+"alpha")
    if companion:
        note=st.text_area("Study design / assumptions checked (optional)",placeholder="e.g. independent random samples; measurements paired by participant ID",max_chars=600,key=prefix+"note")
    try:
        result=regression_result(df,params,alpha) if method=="Multiple linear regression" else test_result(method,df,alpha,**params)
    except (ValueError,TypeError,KeyError,OverflowError,np.linalg.LinAlgError) as e:
        st.warning(str(e));return
    result["settings"]=pd.DataFrame({"Setting":list(params)+["alpha"],"Value":[", ".join(map(str,v)) if isinstance(v,list) else str(v) for v in params.values()]+[str(alpha)]})
    show_result(result)
    if st.button("Add this analysis to combined report",key=prefix+"save_analysis"):
        saved=st.session_state.setdefault("statify_saved_analyses",[])
        # Store only report tables, not residual arrays or source rows.
        snapshot={k:(v.copy(deep=True) if isinstance(v,pd.DataFrame) else v) for k,v in result.items() if k!="model"}
        label=method+" — "+", ".join(f"{k}: {v}" for k,v in params.items())+f"; alpha={alpha:g}"
        snapshot["label"]=label
        identity=(method,str(params),alpha)
        new=[item for item in saved if item["identity"]!=identity]
        if len(new)>=12:st.warning("Maximum 12 saved analyses. Remove analyses from Reports before adding another.")
        else:
            snapshot["identity"]=identity
            new.append(snapshot);st.session_state["statify_saved_analyses"]=new
            st.session_state.pop("report_saved_advanced",None)
            st.success("Added to Reports. Generate a combined PDF/Excel report there.")
    if companion:
        # Generate only on explicit request; signature invalidates stale downloads.
        signature=(st.session_state.get("statify_data_revision",0),method,str(params),alpha,title,objective,note)
        if st.button("Generate Research PDF",type="primary",key=prefix+"generate"):
            try:
                data=research_pdf(title.strip() or "Statify Research Report",objective,df,result,st.session_state.get("statify_cleaning_log",[]),note or "Not specified; verify study design before interpretation.")
                st.session_state["statify_research_pdf"]=(signature,data)
            except Exception as e:st.error(f"Unable to generate PDF: {e}")
        saved=st.session_state.get("statify_research_pdf")
        if saved and saved[0]==signature:
            st.download_button("Download Research PDF",saved[1],"Statify_Research_Report.pdf","application/pdf")
        st.caption("For a full traditional dataset and analysis export, use Reports. Research Companion exports the selected method, quality summary, diagnostics and interpretation.")


# ---- Shared helpers added in v1.0.2 (presentation and input-quality only) ----

def format_p(value):
    """Display a p-value: '< 0.0001' for very small values, four decimals otherwise."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "Unavailable"
    if not np.isfinite(v):
        return "Unavailable"
    if v < 0.0001:
        return "< 0.0001"
    return f"{v:.4f}"


def plotly_theme(fig):
    """In dark appearance only, make chart text and gridlines match the app's dark palette.

    Light appearance is left exactly as originally designed.
    """
    import streamlit as st
    if not st.session_state.get("statify_dark", False):
        return fig
    text = "#edf9f6"
    grid = "rgba(237,249,246,0.16)"
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=text),
        legend=dict(font=dict(color=text)),
        title=dict(font=dict(color=text)),
    )
    for axis in (fig.update_xaxes, fig.update_yaxes):
        axis(color=text, gridcolor=grid, zerolinecolor=grid, linecolor=grid,
             tickfont=dict(color=text), title_font=dict(color=text))
    return fig


TEXT_NUMERIC_MIN_SHARE = 0.9


def text_numeric_columns(df, sample=5000):
    """Non-numeric columns whose values mostly parse as numbers (e.g. '1,200' stored as text)."""
    found = []
    if df is None or df.empty:
        return found
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        values = s.dropna().astype(str).head(sample)
        if values.empty:
            continue
        values=values.str.strip()
        matches=pd.Series(False,index=values.index)
        for decimal_mark,grouping in NUMBER_FORMATS.values():
            matches=matches | values.str.fullmatch(numeric_pattern(decimal_mark,grouping),na=False)
        if matches.sum() > 0 and matches.mean() >= TEXT_NUMERIC_MIN_SHARE:
            found.append(str(col))
    return found


def numeric_notice(df):
    """Explain which text-stored numeric columns the analyses leave out."""
    import streamlit as st
    cols = text_numeric_columns(df)
    if cols:
        shown = ", ".join(cols[:10]) + (" …" if len(cols) > 10 else "")
        st.info(
            "Stored as text, so these columns are excluded from numeric analyses: "
            f"{shown}. If they contain numbers, choose the correct decimal and thousands format in Data Cleaning; do not guess ambiguous separators."
        )
