"""Statify Learn — actual numerical workings with local calculations."""
import numpy as np
import pandas as pd
from scipy import stats
from research_tools import (numeric, fmt, test_result, regression_result,
                            render_table, select_inputs, METHODS, GUIDANCE)

TOPICS=["Descriptive statistics","Pearson correlation","Simple linear regression / ANOVA","One-sample t-test","Paired t-test","Welch independent t-test","One-way ANOVA","Chi-square independence","Shapiro–Wilk normality","Multiple linear regression"]

def practice():
    return pd.DataFrame({"Fertilizer":[10,15,20,25,30,35,40,45,50,55,60,65],
       "Yield":[46,54,51,60,61,64,70,69,79,83,85,91],
       "Before":[52,55,48,49,53,51,56,50,52,57,55,60],
       "After":[54,59,51,55,57,56,61,55,60,64,63,67],
       "Group":["A"]*4+["B"]*4+["C"]*4,
       "Category":["Pass","Fail","Pass","Fail","Pass","Pass","Fail","Pass","Fail","Pass","Pass","Pass"]})

def values(d,col):
    return numeric(d)[col].dropna().to_numpy(dtype=float)

def step(heading,formula,work):
    return (heading,formula,work)

def build_lesson(df,topic,params,alpha=.05):
    num=numeric(df);steps=[];result=None;working=None
    x=params.get("x");y=params.get("y")
    if topic=="Descriptive statistics":
        v=values(df,x);n=len(v)
        if n<2:raise ValueError("Choose a variable with at least two valid observations.")
        total=v.sum();mean=v.mean();sq=((v-mean)**2).sum();var=sq/(n-1);sd=np.sqrt(var);q1,med,q3=np.quantile(v,[.25,.5,.75])
        steps=[
          step("Mean",r"\bar{x}=\frac{\sum_{i=1}^{n} x_i}{n}",f"Σx = {fmt(total)}; n = {n}; mean = {fmt(total)} / {n} = {fmt(mean)}."),
          step("Sample variance",r"s^2=\frac{\sum_{i=1}^{n}(x_i-\bar{x})^2}{n-1}",f"Σ(x − mean)² = {fmt(sq)}; variance = {fmt(sq)} / {n-1} = {fmt(var)}."),
          step("Sample standard deviation",r"s=\sqrt{s^2}",f"s = √{fmt(var)} = {fmt(sd)}."),
          step("Median and interquartile range",r"IQR=Q_3-Q_1",f"Sorted-data median = {fmt(med)}; Q1 = {fmt(q1)}, Q3 = {fmt(q3)}; IQR = {fmt(q3-q1)}. Quartiles use linear interpolation."),
          step("Range",r"R=x_{\max}-x_{\min}",f"Range = {fmt(v.max())} − {fmt(v.min())} = {fmt(v.max()-v.min())}.")]
        working=pd.DataFrame({"x":v,"x − mean":v-mean,"(x − mean)²":(v-mean)**2})
        text=f"The sample of {n} valid {x} observations has a mean of {fmt(mean)} and a sample standard deviation of {fmt(sd)}. The middle 50% lies between {fmt(q1)} and {fmt(q3)}."
        return {"steps":steps,"working":working,"result":None,"interpretation":text,"assumptions":"Descriptive measures describe these observations. Check outliers, missingness, units and selection bias; no hypothesis is tested."}
    if topic in ("Pearson correlation","Simple linear regression / ANOVA"):
        d=num[[x,y]].dropna()
        if len(d)<3 or d[x].nunique()<2 or d[y].nunique()<2:raise ValueError("Choose distinct nonconstant numeric variables with at least three valid pairs.")
        xv,yv=d[x].to_numpy(float),d[y].to_numpy(float);n=len(d);xb,yb=xv.mean(),yv.mean()
        dx=xv-xb;dy=yv-yb;sxx=dx@dx;syy=dy@dy;sxy=dx@dy;r=sxy/np.sqrt(sxx*syy)
        steps=[step("Calculate means",r"\bar{x}=\frac{\sum x}{n},\quad \bar{y}=\frac{\sum y}{n}",f"n = {n}; x̄ = {fmt(xb)}, ȳ = {fmt(yb)}."),
          step("Calculate centered sums",r"S_{xx}=\sum(x_i-\bar{x})^2,\quad S_{yy}=\sum(y_i-\bar{y})^2",f"Sxx = {fmt(sxx)}; Syy = {fmt(syy)}."),
          step("Cross-products",r"S_{xy}=\sum(x_i-\bar{x})(y_i-\bar{y})",f"Sxy = {fmt(sxy)}.")]
        working=pd.DataFrame({"x":xv,"y":yv,"x − x̄":dx,"y − ȳ":dy,"Product":dx*dy})
        if topic=="Pearson correlation":
            result=test_result("Pearson correlation",df,alpha,x=x,y=y)
            steps.append(step("Pearson correlation",r"r=\frac{S_{xy}}{\sqrt{S_{xx}S_{yy}}}",f"r = {fmt(sxy)} / √({fmt(sxx)} × {fmt(syy)}) = {fmt(r)}."))
            if abs(r)<1-1e-12:
                t=r*np.sqrt((n-2)/(1-r*r))
                steps.append(step("Test statistic",r"t=r\sqrt{\frac{n-2}{1-r^2}}",f"t = {fmt(t)}; df = {n-2}. Two-sided p = {fmt(2*stats.t.sf(abs(t),n-2))}."))
            else:steps.append(step("Perfect association",r"|r|=1","The usual t statistic has a zero denominator; verify that the linear relationship is not a constructed identity."))
        else:
            result=regression_result(df,{"response":y,"predictors":[x]},alpha)
            m=result["model"];slope=sxy/sxx;intercept=yb-slope*xb
            yh=intercept+slope*xv;res=yv-yh;sse=res@res;ssr=max(0.,syy-sse);f=(ssr)/(sse/(n-2))
            steps += [
                step("Estimate the slope and intercept",r"\hat\beta_1=\frac{S_{xy}}{S_{xx}},\quad\hat\beta_0=\bar y-\hat\beta_1\bar x",f"Slope = {fmt(sxy)} / {fmt(sxx)} = {fmt(slope)}; intercept = {fmt(intercept)}."),
                step("Fitted regression equation",r"\hat y_i=\hat\beta_0+\hat\beta_1x_i",f"ŷ = {fmt(intercept)} {'+' if slope>=0 else '−'} {fmt(abs(slope))} × X."),
                step("Partition variation (ANOVA)",r"SST=SSR+SSE,\quad SSE=\sum(y_i-\hat y_i)^2",f"SST = {fmt(syy)}; SSE = {fmt(sse)}; SSR = SST − SSE = {fmt(ssr)}."),
                step("ANOVA F statistic",r"F=\frac{SSR/1}{SSE/(n-2)}",f"MSR = {fmt(ssr)}; MSE = {fmt(sse/(n-2))}; F = {fmt(f)}; df = (1, {n-2}); p = {fmt(stats.f.sf(f,1,n-2))}."),
                step("Coefficient of determination",r"R^2=\frac{SSR}{SST}",f"R² = {fmt(ssr/syy)}; the model explains {100*ssr/syy:.2f}% of observed variation."),
                step("Slope inference",r"SE(\hat\beta_1)=\sqrt{\frac{MSE}{S_{xx}}},\quad t=\frac{\hat\beta_1}{SE(\hat\beta_1)}",f"SE = {fmt(np.sqrt((sse/(n-2))/sxx))}; t = {fmt(slope/np.sqrt((sse/(n-2))/sxx))}. The coefficient table includes the selected confidence interval.")]
            working["Predicted Y"]=yh;working["Residual"]=res;working["Residual²"]=res**2
    elif topic in ("One-sample t-test","Paired t-test"):
        result=test_result(topic,df,alpha,**params)
        if topic=="Paired t-test":
            d=num[[x,y]].dropna();v=(d[x]-d[y]).to_numpy(float);ref=0.
            steps.append(step("Compute paired differences",r"d_i=x_i-y_i",f"Use complete matched rows only; {len(v)} differences."))
        else:v=values(df,x);ref=float(params["reference"])
        n=len(v);mean=v.mean();sd=v.std(ddof=1);se=sd/np.sqrt(n);tt=(mean-ref)/se;crit=stats.t.ppf(1-alpha/2,n-1)
        steps += [
            step("Sample mean and standard deviation",r"\bar{x}=\frac{\sum x_i}{n},\quad s=\sqrt{\frac{\sum(x_i-\bar{x})^2}{n-1}}",f"n = {n}; sample mean = {fmt(mean)}; s = {fmt(sd)}. For paired tests, x denotes a difference."),
            step("Standard error",r"SE=\frac{s}{\sqrt n}",f"SE = {fmt(sd)} / √{n} = {fmt(se)}."),
            step("Test statistic",r"t=\frac{\bar{x}-\mu_0}{s/\sqrt n}",f"t = ({fmt(mean)} − {fmt(ref)}) / {fmt(se)} = {fmt(tt)}; df = {n-1}."),
            step("Two-sided confidence interval",r"(\bar{x}-\mu_0)\pm t_{1-\alpha/2,n-1}SE",f"Critical t = {fmt(crit)}; mean difference interval = [{fmt(mean-ref-crit*se)}, {fmt(mean-ref+crit*se)}].")]
        working=pd.DataFrame({"Value / difference":v,"Deviation":v-mean,"Squared deviation":(v-mean)**2})
    elif topic in ("Welch independent t-test","One-way ANOVA"):
        result=test_result(topic,df,alpha,**params)
        d=pd.DataFrame({"v":num[x],"g":df[params["group"]]}).dropna()
        arrays=[d.loc[d.g==g,"v"].to_numpy(float) for g in params["groups"]]
        working=pd.DataFrame({"Group":params["groups"],"n":[len(v) for v in arrays],"Mean":[v.mean() for v in arrays],"SD":[v.std(ddof=1) for v in arrays]})
        if topic=="Welch independent t-test":
            u,v=arrays;a=u.var(ddof=1)/len(u);b=v.var(ddof=1)/len(v);t=(u.mean()-v.mean())/np.sqrt(a+b);dfw=(a+b)**2/(a*a/(len(u)-1)+b*b/(len(v)-1))
            steps=[
                step("Compute group means and variances",r"v_1=\frac{s_1^2}{n_1},\quad v_2=\frac{s_2^2}{n_2}",f"v₁ = {fmt(a)}; v₂ = {fmt(b)}."),
                step("Welch test statistic",r"t=\frac{\bar{x}_1-\bar{x}_2}{\sqrt{v_1+v_2}}",f"t = ({fmt(u.mean())} − {fmt(v.mean())}) / √({fmt(a)} + {fmt(b)}) = {fmt(t)}."),
                step("Welch–Satterthwaite degrees of freedom",r"\nu=\frac{(v_1+v_2)^2}{v_1^2/(n_1-1)+v_2^2/(n_2-1)}",f"df ≈ {fmt(dfw)}; two-sided p = {fmt(result['p'])}.")]
        else:
            n=sum(map(len,arrays));k=len(arrays);grand=np.concatenate(arrays).mean()
            ssb=sum(len(v)*(v.mean()-grand)**2 for v in arrays);ssw=sum(((v-v.mean())**2).sum() for v in arrays)
            f=(ssb/(k-1))/(ssw/(n-k))
            steps=[
                step("Grand mean",r"\bar{x}=\frac{\sum_j n_j\bar{x}_j}{N}",f"N = {n}; k = {k}; grand mean = {fmt(grand)}."),
                step("Between-group and within-group sums of squares",r"SS_B=\sum_j n_j(\bar{x}_j-\bar{x})^2,\quad SS_W=\sum_j\sum_i(x_{ij}-\bar{x}_j)^2",f"SSB = {fmt(ssb)}; SSW = {fmt(ssw)}; SST = {fmt(ssb+ssw)}."),
                step("ANOVA F statistic",r"F=\frac{SS_B/(k-1)}{SS_W/(N-k)}",f"F = {fmt(f)}; numerator df = {k-1}, denominator df = {n-k}; p = {fmt(result['p'])}.")]
    elif topic=="Chi-square independence":
        result=test_result(topic,df,alpha,**params)
        tab=pd.crosstab(df[x],df[y]);n=tab.to_numpy().sum();expected=np.outer(tab.sum(axis=1),tab.sum(axis=0))/n;contrib=(tab.to_numpy()-expected)**2/expected
        working=pd.DataFrame(contrib,index=tab.index,columns=tab.columns).rename_axis("Row category").reset_index()
        steps=[
            step("Expected counts",r"E_{ij}=\frac{(\text{row total}_i)(\text{column total}_j)}{N}",f"For the first cell: {tab.sum(axis=1).iloc[0]} × {tab.sum(axis=0).iloc[0]} / {n} = {fmt(expected[0,0])}. Repeat for all cells."),
            step("Chi-square statistic",r"\chi^2=\sum_i\sum_j\frac{(O_{ij}-E_{ij})^2}{E_{ij}}",f"Sum of cell contributions = {fmt(contrib.sum())}."),
            step("Degrees of freedom",r"df=(R-1)(C-1)",f"df = ({tab.shape[0]} − 1) × ({tab.shape[1]} − 1) = {(tab.shape[0]-1)*(tab.shape[1]-1)}.")]
    elif topic=="Shapiro–Wilk normality":
        result=test_result(topic,df,alpha,**params)
        v=values(df,x)
        steps=[step("Sort the observations",r"x_{(1)}\le\cdots\le x_{(n)}",f"n = {len(v)}; sample mean = {fmt(v.mean())}."),
               step("Shapiro–Wilk W statistic",r"W=\frac{(\sum_i a_ix_{(i)})^2}{\sum_i(x_i-\bar{x})^2}","The weights aᵢ depend on normal order statistics and sample size; SciPy computes W and its p-value numerically, not by a simplified hand formula.")]
        working=pd.DataFrame({"Sorted observations":np.sort(v)})
    elif topic=="Multiple linear regression":
        result=regression_result(df,params,alpha);m=result["model"];n=m["n"];k=len(params["predictors"])
        steps=[
            step("Specify the design matrix",r"\mathbf y=\mathbf X\boldsymbol\beta+\boldsymbol\varepsilon",f"Complete rows = {n}; predictors = {k}; the design matrix includes an intercept."),
            step("Ordinary least squares",r"\hat{\boldsymbol\beta}=(\mathbf X^T\mathbf X)^{-1}\mathbf X^T\mathbf y","For full-rank X, this gives the least squares estimates. Statify uses a numerically stable least-squares solver; estimates are in the coefficient table."),
            step("Regression ANOVA",r"F=\frac{SSR/k}{SSE/(n-k-1)}",f"F = {fmt(m['metrics']['Overall F'])}; numerator df = {k}, denominator df = {n-k-1}; p = {fmt(m['metrics']['Overall p-value'])}."),
            step("Adjusted R-squared",r"R^2_{adj}=1-(1-R^2)\frac{n-1}{n-k-1}",f"R² = {fmt(m['metrics']['R²'])}; adjusted R² = {fmt(m['metrics']['Adjusted R²'])}.")]
        working=pd.DataFrame({"Observed":m["observed"],"Fitted":m["fitted"],"Residual":m["residuals"],"Residual²":m["residuals"]**2})
    else:raise ValueError("Unknown learning topic.")
    p=result.get("p",result.get("model",{}).get("metrics",{}).get("Overall p-value"))
    if p is not None:
        steps.append(step("Decision rule",r"p<\alpha\Rightarrow\text{reject }H_0;\quad p\ge\alpha\Rightarrow\text{fail to reject }H_0",f"p = {fmt(p)}; α = {fmt(alpha)}. {'Reject' if p<alpha else 'Fail to reject'} H₀. This never proves H₀ true."))
    return {"steps":steps,"working":working,"result":result,"interpretation":result["conclusion"],"assumptions":"Check data quality, study design and diagnostics below. Statistical significance does not establish practical significance or causation."}

def show_learning(df):
    import streamlit as st
    st.title("Statify Learn")
    st.caption("Work through real statistical calculations, formula by formula.")
    source=st.radio("Data source",["Current dataset","Practice dataset"],index=0 if df is not None and not df.empty else 1,horizontal=True,key="learn_source")
    data=practice() if source=="Practice dataset" else df
    if data is None or data.empty:st.info("Load a dataset or select Practice dataset.");return
    if source=="Practice dataset":st.caption("Synthetic practice data — for learning only, not research evidence.")
    topic=st.selectbox("Learning topic",TOPICS,key="learn_topic")
    if topic=="Simple linear regression / ANOVA":
        opts=list(numeric(data).columns)
        if len(opts)<2:st.warning("At least two numeric variables are required.");return
        x=st.selectbox("Predictor X",opts,key="learn_slr_x");y=st.selectbox("Response Y",[c for c in opts if c!=x],key="learn_slr_y");params={"x":x,"y":y}
    elif topic=="Descriptive statistics":
        opts=list(numeric(data).columns)
        if not opts:st.warning("No numeric variables.");return
        params={"x":st.selectbox("Variable",opts,key="learn_desc_var")}
    else:
        st.info(GUIDANCE[topic])
        params=select_inputs(data,topic,"learn_"+topic+"_")
        if params is None:return
    alpha=st.selectbox("Significance level",[.01,.05,.10],index=1,key="learn_alpha") if topic!="Descriptive statistics" else .05
    try:lesson=build_lesson(data,topic,params,alpha)
    except (ValueError,TypeError,KeyError,OverflowError,np.linalg.LinAlgError) as e:st.warning(str(e));return
    if lesson["result"]:
        st.subheader("Hypotheses")
        st.write("H₀: "+lesson["result"]["h0"])
        alternatives={"One-sample t-test":"The population mean differs from the specified reference.","Paired t-test":"The population mean paired difference is nonzero.","Welch independent t-test":"The two population means differ.","One-way ANOVA":"Not all population group means are equal.","Chi-square independence":"The two variables are associated.","Shapiro–Wilk normality":"The distribution departs from normality.","Pearson correlation":"The population Pearson correlation is nonzero.","Simple linear regression / ANOVA":"The population slope is nonzero.","Multiple linear regression":"At least one population slope is nonzero."}
        st.write("H₁: "+alternatives[topic])
    st.subheader("Worked solution")
    for i,(heading,formula,work) in enumerate(lesson["steps"],1):
        with st.container(border=True):
            st.markdown(f"**Step {i} — {heading}**");st.latex(formula);st.write(work)
    if lesson["working"] is not None:
        with st.expander("Show calculation table"):
            render_table(lesson["working"].head(100))
            st.caption("First 100 rows shown; all valid observations enter the formulas.")
    res=lesson["result"]
    if res:
        st.subheader("Results")
        render_table(res["table"]);render_table(res["details"])
        if "anova" in res:render_table(res["anova"])
        for name in ("observed_counts","expected_counts"):
            if name in res:st.write(name.replace("_"," ").title());render_table(res[name])
        st.subheader("Diagnostics");render_table(res["diagnostics"])
    st.subheader("Exam / research interpretation")
    st.write(lesson["interpretation"]);st.caption(lesson["assumptions"])
    txt="Statify Learn — "+topic+"\nData source: "+source+"\n"+ ("H0: "+res["h0"]+"\n" if res else "")+"\n".join(f"Step {i}: {h}\nFormula (LaTeX): {f}\n{w}\n" for i,(h,f,w) in enumerate(lesson["steps"],1))+"\nInterpretation: "+lesson["interpretation"]+"\n"+lesson["assumptions"]
    st.download_button("Download worked notes",txt,"Statify_Learning_Notes.txt","text/plain")
