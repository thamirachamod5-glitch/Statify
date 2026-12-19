"""Statify Crystal: downloadable PDF, Excel and CSV statistical reports."""
from datetime import datetime, timezone, timedelta
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
from scipy.stats import linregress, pearsonr, spearmanr, t, ttest_1samp

SECTIONS = ["Descriptive Statistics", "Correlation Analysis", "Regression Analysis",
            "Hypothesis Testing", "Original Dataset"]
LOGO_PATH = Path(__file__).resolve().parent / "assets" / "logo.png"


def build_statistics(df):
    numeric = df.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
    overview = pd.DataFrame({"Metric": ["Observations", "Variables", "Numeric variables", "Missing cells", "Infinite numeric values"],
        "Value": [len(df), len(df.columns), numeric.shape[1], int(df.isna().sum().sum()),
        int(numeric.isna().sum().sum() - df.select_dtypes(include="number").isna().sum().sum())]})
    columns = pd.DataFrame({"Variable": [str(c) for c in df.columns], "Data type": [str(x) for x in df.dtypes],
                            "Present": df.notna().sum().to_numpy(), "Missing": df.isna().sum().to_numpy()})
    desc = pd.DataFrame({"Count": numeric.count(), "Mean": numeric.mean(), "Median": numeric.median(),
                         "Std. deviation": numeric.std(), "Variance": numeric.var(),
                         "Minimum": numeric.min(), "Q1": numeric.quantile(.25), "Q3": numeric.quantile(.75),
                         "Maximum": numeric.max(), "Range": numeric.max()-numeric.min(),
                         "IQR": numeric.quantile(.75)-numeric.quantile(.25),
                         "Missing / invalid": numeric.isna().sum()}).rename_axis("Variable").reset_index()
    return overview, columns, desc, numeric


def build_correlations(numeric, methods, x, y):
    matrices = {method: numeric.corr(method=method.lower()) for method in methods}
    if x == y or x not in numeric or y not in numeric:
        return matrices, pd.DataFrame(), None
    paired = numeric[[x, y]].dropna()
    rows = []
    if len(paired) >= 3 and paired[x].nunique() > 1 and paired[y].nunique() > 1:
        for method in methods:
            stat, p = (pearsonr if method == "Pearson" else spearmanr)(paired[x], paired[y])
            direction = "Positive" if stat > 0 else "Negative" if stat < 0 else "Zero"
            rows.append([method, len(paired), stat, p, direction])
    return matrices, pd.DataFrame(rows, columns=["Method", "Valid pairs", "Coefficient", "p-value", "Direction"]), paired


def build_regression(numeric, x, y):
    if x == y or x not in numeric or y not in numeric:
        return None
    data = numeric[[x, y]].dropna()
    n = len(data)
    if n < 3 or data[x].nunique() < 2 or data[y].nunique() < 2:
        return None
    xv, yv = data[x].to_numpy(dtype=float), data[y].to_numpy(dtype=float)
    fit = linregress(xv, yv)
    dof = n - 2
    r2 = float(fit.rvalue**2)
    adjusted = 1 - (1-r2)*(n-1)/dof
    pred = fit.intercept + fit.slope*xv
    sse = float(np.sum((yv-pred)**2)); sst = float(np.sum((yv-yv.mean())**2)); ssr = max(0., sst-sse)
    mse = sse/dof; f_stat = ssr/mse if mse > 0 else np.inf
    critical = t.ppf(.975, dof)
    estimates = [fit.intercept, fit.slope]; ses = [fit.intercept_stderr, fit.stderr]
    def coef_t(b, se):
        return b/se if se > 0 else (np.copysign(np.inf, b) if b != 0 else np.nan)
    ts = [coef_t(b, se) for b, se in zip(estimates, ses)]
    coef = pd.DataFrame({"Term": ["Intercept", str(x)], "Estimate": estimates, "Std. error": ses,
                         "t": ts, "p-value": [2*t.sf(abs(v), dof) for v in ts],
                         "95% CI lower": [b-critical*se for b,se in zip(estimates,ses)],
                         "95% CI upper": [b+critical*se for b,se in zip(estimates,ses)]})
    anova = pd.DataFrame({"Source": ["Regression", "Error", "Total"], "DF": [1,dof,n-1],
                         "SS": [ssr,sse,sst], "MS": [ssr,mse,np.nan],
                         "F": [f_stat,np.nan,np.nan], "p-value": [fit.pvalue,np.nan,np.nan]})
    summary = pd.DataFrame({"Metric": ["Predictor (X)", "Response (Y)", "Observations", "Intercept", "Slope", "R-squared", "Adjusted R-squared", "Residual standard error", "Overall F-test p-value"],
                            "Value": [str(x),str(y),n,fit.intercept,fit.slope,r2,adjusted,np.sqrt(mse),fit.pvalue]})
    direction = "increases" if fit.slope > 0 else "decreases" if fit.slope < 0 else "does not change"
    change = f" by {abs(fit.slope):.4g} units" if fit.slope else ""
    significance = "The slope is statistically significant" if fit.pvalue < .05 else "There is insufficient evidence that the slope differs from zero"
    wording = (f"For each one-unit increase in {x}, the estimated mean {y} {direction}{change}. "
               f"The model explains {r2*100:.2f}% of the observed variation in {y}. "
               f"{significance} at the 5% significance level (p = {fit.pvalue:.4g}). "
               "Inference requires valid regression assumptions; an association does not establish causation.")
    if mse == 0:
        wording += " The fitted residual variance is zero, so usual inference and standard errors need particular caution."
    return dict(summary=summary, coefficients=coef, anova=anova, interpretation=wording,
                x=x, y=y, data=data, intercept=float(fit.intercept), slope=float(fit.slope),
                r2=r2, p=float(fit.pvalue), n=n)


def build_hypothesis(numeric, variable, reference, alpha):
    if variable not in numeric or not np.isfinite(reference):
        return None
    values = numeric[variable].dropna().to_numpy(dtype=float)
    n = len(values)
    if n < 2 or np.std(values, ddof=1) == 0:
        return None
    result = ttest_1samp(values, popmean=reference)
    if not np.isfinite(result.statistic) or not np.isfinite(result.pvalue):
        return None
    mean = float(values.mean()); sd = float(values.std(ddof=1)); se = sd/np.sqrt(n)
    critical = t.ppf(1-alpha/2, n-1)
    reject = result.pvalue < alpha
    decision = "Reject H0" if reject else "Fail to reject H0"
    ci = (mean-critical*se, mean+critical*se)
    conclusion = (f"There is {'sufficient' if reject else 'insufficient'} evidence that the population mean of "
                  f"{variable} differs from {reference:.6g} at the {alpha*100:g}% significance level. "
                  "The test assumes independent observations and an approximately normal sampling distribution of the mean.")
    summary = pd.DataFrame({"Metric": ["Variable", "Test", "H0", "H1", "Reference mean", "Significance level", "Valid observations", "Sample mean", "Sample standard deviation", "Standard error", "t-statistic", "Degrees of freedom", "p-value", f"{(1-alpha)*100:g}% CI lower", f"{(1-alpha)*100:g}% CI upper", "Decision"],
                            "Value": [str(variable), "Two-sided one-sample t-test", f"Population mean = {reference:.6g}", f"Population mean differs from {reference:.6g}", reference, alpha,n,mean,sd,se,float(result.statistic),n-1,float(result.pvalue),ci[0],ci[1],decision]})
    return dict(summary=summary, conclusion=conclusion, t=float(result.statistic), p=float(result.pvalue),
                df=n-1, alpha=alpha, critical=critical, decision=decision)


def build_report(df, sections, title, plot_variables, methods, corr_x, corr_y,
                 reg_x, reg_y, hypo_var, reference, alpha):
    overview, columns, desc, numeric = build_statistics(df)
    matrices, pairs, pair_data = ({},pd.DataFrame(),None)
    if "Correlation Analysis" in sections and numeric.shape[1] >= 2:
        matrices, pairs, pair_data = build_correlations(numeric, methods, corr_x, corr_y)
    regression = build_regression(numeric, reg_x, reg_y) if "Regression Analysis" in sections else None
    hypothesis = build_hypothesis(numeric, hypo_var, reference, alpha) if "Hypothesis Testing" in sections else None
    return dict(title=title, timestamp=datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M") + " (UTC+05:30)", sections=sections,
                overview=overview, columns=columns, desc=desc, numeric=numeric, raw=df,
                plot_variables=plot_variables, correlations=matrices, pairs=pairs, pair_data=pair_data,
                corr_x=corr_x, corr_y=corr_y, regression=regression, hypothesis=hypothesis)


def _raw_frame(df):
    frame = df.copy()
    label = "Row #"
    while label in frame.columns:
        label = "_" + label
    frame.insert(0,label,range(1,len(frame)+1))
    return frame


def make_excel(report):
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
    out = BytesIO()
    tables = [("Overview",report["overview"]),("Variables",report["columns"])]
    sections = report["sections"]
    if "Descriptive Statistics" in sections:
        tables.append(("Descriptive Statistics",report["desc"]))
    for method,matrix in report["correlations"].items():
        row_label = "Variable"
        while row_label in matrix.columns:
            row_label = "_" + row_label
        tables.append((method+" Correlation",matrix.rename_axis(row_label).reset_index()))
    notes = []
    if not report["pairs"].empty:
        tables.append(("Correlation Selected Pair",report["pairs"]))
    reg = report["regression"]
    if reg:
        tables.extend([("Regression",reg["summary"]),("Coefficients",reg["coefficients"]),("ANOVA",reg["anova"])])
        notes.append(["Regression",reg["interpretation"]])
    elif "Regression Analysis" in sections:
        notes.append(["Regression","Unavailable: insufficient valid paired observations or variation."])
    hyp = report["hypothesis"]
    if hyp:
        tables.append(("Hypothesis Testing",hyp["summary"]))
        notes.append(["Hypothesis testing",hyp["conclusion"]])
    elif "Hypothesis Testing" in sections:
        notes.append(["Hypothesis testing","Unavailable: insufficient valid observations or zero variance."])
    for i,item in enumerate(report.get("saved_analyses",[]),1):
        for key,label in [("settings","Settings"),("table","Results"),("details","Details"),("anova","ANOVA"),("diagnostics","Diagnostics"),("observed_counts","Observed"),("expected_counts","Expected")]:
            frame=item.get(key)
            if isinstance(frame,pd.DataFrame) and not frame.empty:
                tables.append((f"Adv {i} {label}",frame))
        notes.append([f"Advanced {i}: {item.get('label',item['title'])}",item["conclusion"]])
    if notes:
        tables.append(("Interpretations",pd.DataFrame(notes,columns=["Analysis","Interpretation"])))
    if "Original Dataset" in sections:
        tables.append(("Original Dataset",_raw_frame(report["raw"])))
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        for name,frame in tables:
            frame.to_excel(writer,sheet_name=name,index=False,na_rep="",inf_rep="Infinity")
            ws=writer.sheets[name]; ws.freeze_panes="A2"
            if ws.max_row>1: ws.auto_filter.ref=ws.dimensions
            for row in ws.iter_rows():
                for cell in row:
                    if cell.data_type in ("f","e"):
                        cell.data_type="s"  # keep uploaded strings literal
                    if cell.row==1:
                        cell.fill=PatternFill("solid",fgColor="15352F")
                        cell.font=Font(bold=True,color="FFFFFF")
                        cell.alignment=Alignment(wrap_text=True,vertical="center")
                    elif isinstance(cell.value,float) and name!="Original Dataset":
                        cell.number_format="0.0000E+00" if 0<abs(cell.value)<.0001 else "0.0000"
            ws.row_dimensions[1].height=30
            for i,col in enumerate(ws.columns,1):
                ws.column_dimensions[get_column_letter(i)].width=min(43,max(15,max(len(str(c.value or "")) for c in col)+3))
            if name=="Interpretations":
                ws.column_dimensions["B"].width=94
                for row in range(2,ws.max_row+1):
                    ws.cell(row,2).alignment=Alignment(wrap_text=True,vertical="top")
                    ws.row_dimensions[row].height=90
    return out.getvalue()


def make_pdf(report, logo_path=LOGO_PATH):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether
    from reportlab.graphics.shapes import Drawing, Rect, Line, Circle, String, PolyLine

    dark=colors.HexColor("#15352F"); emerald=colors.HexColor("#047857"); mint=colors.HexColor("#DBF4E9"); pale=colors.HexColor("#F2F9F7")
    ink=colors.HexColor("#193A35"); muted=colors.HexColor("#54716A"); border=colors.HexColor("#D9E7E2"); gold=colors.HexColor("#AD7F37")
    out=BytesIO(); W,H=A4
    doc=SimpleDocTemplate(out,pagesize=A4,leftMargin=37,rightMargin=37,topMargin=83,bottomMargin=42,
                          title=report["title"],author="Statify",subject="Statistical analysis report")
    width=doc.width-12
    base=ParagraphStyle("body",fontName="Helvetica",fontSize=10,leading=15,textColor=ink,spaceAfter=5)
    title_style=ParagraphStyle("title",parent=base,fontName="Helvetica-Bold",fontSize=25,leading=30,textColor=dark,spaceAfter=8)
    h2=ParagraphStyle("section",parent=base,fontName="Helvetica-Bold",fontSize=18,leading=22,textColor=dark,spaceAfter=8,keepWithNext=True)
    h3=ParagraphStyle("table title",parent=base,fontName="Helvetica-Bold",fontSize=11,leading=14,textColor=emerald,spaceBefore=6,spaceAfter=4,keepWithNext=True)
    small=ParagraphStyle("caption",parent=base,fontSize=8.5,leading=12,textColor=muted,spaceAfter=6)
    cp=ParagraphStyle("table cell",parent=base,fontSize=8.4,leading=10.3,spaceAfter=0,wordWrap="CJK")
    hp=ParagraphStyle("table head",parent=cp,fontName="Helvetica-Bold",textColor=colors.white)
    metric_big=ParagraphStyle("metric number",parent=base,fontName="Helvetica-Bold",fontSize=20,leading=24,textColor=emerald,spaceAfter=0)
    metric_label=ParagraphStyle("metric label",parent=small,spaceAfter=0)
    story=[]
    def para(value,style=base):
        return Paragraph(escape(str(value).replace("χ","Chi").replace("₀","0").replace("₁","1").replace("²","^2").replace("−","-").replace("–","-").replace("α","alpha").replace("ν","df").replace("μ","mu").replace("η","eta")).replace("\n","<br/>"),style)
    def fmt(v,raw=False):
        try:
            if pd.isna(v): return "[missing]" if raw else "-"
        except (TypeError,ValueError): pass
        if isinstance(v,(float,np.floating)):
            if np.isinf(v): return "Infinity" if v>0 else "-Infinity"
            return str(v) if raw else f"{v:.6g}"
        return str(v)
    def section(title,subtitle=None):
        story.append(PageBreak()); story.append(para(title,h2))
        if subtitle: story.append(para(subtitle,small))
    def callout(value):
        table=Table([[para(value,base)]],colWidths=[width],hAlign="LEFT")
        table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),mint),("BOX",(0,0),(-1,-1),.6,border),
                                   ("LINEBEFORE",(0,0),(0,0),3,emerald),("LEFTPADDING",(0,0),(-1,-1),13),
                                   ("RIGHTPADDING",(0,0),(-1,-1),10),("TOPPADDING",(0,0),(-1,-1),10),
                                   ("BOTTOMPADDING",(0,0),(-1,-1),9)]))
        story.extend([table,Spacer(1,7)])
    def metric_cards(items):
        gap=8; n=len(items); card_width=(width-gap*(n-1))/n
        row=[]
        for i,(label,value) in enumerate(items):
            card=Table([[para(label,metric_label)],[para(value,metric_big)]],colWidths=[card_width])
            card.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),pale),("BOX",(0,0),(-1,-1),.6,border),
                ("TOPPADDING",(0,0),(-1,0),9),("BOTTOMPADDING",(0,-1),(-1,-1),9),("LEFTPADDING",(0,0),(-1,-1),10)]))
            if i: row.append("")
            row.append(card)
        widths=[card_width if i%2==0 else gap for i in range(n*2-1)]
        outer=Table([row],colWidths=widths,hAlign="LEFT");outer.setStyle(TableStyle([("LEFTPADDING",(0,0),(-1,-1),0),("RIGHTPADDING",(0,0),(-1,-1),0),("TOPPADDING",(0,0),(-1,-1),0),("BOTTOMPADDING",(0,0),(-1,-1),0)]))
        story.extend([outer,Spacer(1,12)])
    def add_table(label,frame,raw=False,heat=False,max_cols=7):
        if frame.empty:
            story.extend([para(label,h3),para("No applicable results.",small)]);return
        cols=len(frame.columns)
        groups=[list(range(cols))] if cols<=max_cols else [[0]+list(range(i,min(i+max_cols-1,cols))) for i in range(1,cols,max_cols-1)]
        for gi,indices in enumerate(groups):
            sub=frame.iloc[:,indices]; count=len(indices)
            suffix=f" (columns {indices[1]+1 if count>1 else 1}-{indices[-1]+1})" if len(groups)>1 else ""
            story.append(para(label+suffix,h3))
            records=[[para(c,hp) for c in sub.columns]]+[[para(fmt(v,raw),cp) for v in row] for row in sub.itertuples(index=False,name=None)]
            if count==1: cw=[width]
            elif count==2: cw=[width*.36,width*.64]
            else:
                first=width*(.25 if not raw else .13)
                cw=[first]+[(width-first)/(count-1)]*(count-1)
            table=Table(records,colWidths=cw,repeatRows=1,hAlign="LEFT",splitByRow=1,splitInRow=1)
            style=[("BACKGROUND",(0,0),(-1,0),dark),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,pale]),
                   ("VALIGN",(0,0),(-1,-1),"TOP"),("BOTTOMPADDING",(0,0),(-1,-1),3.2),
                   ("TOPPADDING",(0,0),(-1,-1),3.2),("LEFTPADDING",(0,0),(-1,-1),5),("RIGHTPADDING",(0,0),(-1,-1),5),
                   ("LINEBELOW",(0,-1),(-1,-1),.5,border)]
            if heat:
                for ri,row in enumerate(sub.itertuples(index=False,name=None),1):
                    for ci,v in enumerate(row):
                        if ci and isinstance(v,(float,int,np.floating,np.integer)) and np.isfinite(v):
                            v=float(np.clip(v,-1,1)); target=(.71,.89,.81) if v>=0 else (.98,.82,.72)
                            f=abs(v); rgb=tuple(1-(1-c)*f for c in target)
                            style.append(("BACKGROUND",(ci,ri),(ci,ri),colors.Color(*rgb)))
            table.setStyle(TableStyle(style));story.extend([table,Spacer(1,6)])
    def chart_base(w,h):
        d=Drawing(w,h);d.add(Rect(0,0,w,h,rx=8,ry=8,fillColor=colors.white,strokeColor=border,strokeWidth=.7))
        return d
    def ticks(lo,hi):
        if not np.isfinite(lo+hi): lo,hi=0,1
        if lo==hi: pad=max(abs(lo)*.05,.5);lo-=pad;hi+=pad
        return np.linspace(lo,hi,5),lo,hi
    def scatter(data,x,y,fit=None):
        w=width;h=165;d=chart_base(w,h); left=65;bottom=34;right=w-20;top=h-18
        xv=data[x].to_numpy(float);yv=data[y].to_numpy(float)
        xt,xlo,xhi=ticks(float(xv.min()),float(xv.max()));yt,ylo,yhi=ticks(float(yv.min()),float(yv.max()))
        X=lambda v:left+(v-xlo)/(xhi-xlo)*(right-left); Y=lambda v:bottom+(v-ylo)/(yhi-ylo)*(top-bottom)
        for z in yt:
            yy=Y(z);d.add(Line(left,yy,right,yy,strokeColor=border,strokeWidth=.6));d.add(String(left-7,yy-3,f"{z:.3g}",fontSize=7.5,fillColor=muted,textAnchor="end"))
        for z in xt:
            xx=X(z);d.add(String(xx,bottom-13,f"{z:.3g}",fontSize=7.5,fillColor=muted,textAnchor="middle"))
        d.add(Line(left,bottom,right,bottom,strokeColor=muted));d.add(Line(left,bottom,left,top,strokeColor=muted))
        for a,b in zip(xv,yv):d.add(Circle(X(a),Y(b),2.6,fillColor=emerald,strokeColor=None))
        if fit:
            # Anchor at observed x extrema and clip the line to the displayed y rectangle.
            a,b=xlo,xhi; m=fit["slope"]; k=fit["intercept"]
            if m!=0:
                l,r=sorted([(ylo-k)/m,(yhi-k)/m]);a=max(a,l);b=min(b,r)
            if b>=a and (m!=0 or ylo<=k<=yhi): d.add(Line(X(a),Y(k+m*a),X(b),Y(k+m*b),strokeColor=gold,strokeWidth=1.8))
        d.add(String((left+right)/2,7,"Predictor (X)",fontSize=8,fillColor=muted,textAnchor="middle"))
        d.add(String(8,top+1,"Y",fontSize=8,fillColor=muted))
        return d
    def distribution(values):
        w=(width-10)/2;h=143;hist=chart_base(w,h);box=chart_base(w,h)
        l=33;r=w-14;b=29;top=h-21
        lo=float(np.min(values));hi=float(np.max(values));xt,lo,hi=ticks(lo,hi)
        count,edges=np.histogram(values,bins=min(12,max(3,int(np.sqrt(len(values))))),range=(lo,hi)); ymax=max(1,int(count.max()))
        X=lambda v:l+(v-lo)/(hi-lo)*(r-l); Y=lambda v:b+v/ymax*(top-b)
        for z in np.unique(np.round(np.linspace(0,ymax,4)).astype(int)):
            yy=Y(z);hist.add(Line(l,yy,r,yy,strokeColor=border,strokeWidth=.5));hist.add(String(l-5,yy-2,str(z),fontSize=7,fillColor=muted,textAnchor="end"))
        for i,n in enumerate(count):
            hist.add(Rect(X(edges[i])+.6,b,max(.5,X(edges[i+1])-X(edges[i])-1.2),Y(n)-b,fillColor=emerald,strokeColor=None))
        hist.add(Line(l,b,r,b,strokeColor=muted));hist.add(String(10,h-12,"Histogram | Count",fontName="Helvetica-Bold",fontSize=9,fillColor=dark))
        for z in xt:hist.add(String(X(z),b-12,f"{z:.3g}",fontSize=7,fillColor=muted,textAnchor="middle"))
        q1,med,q3=np.quantile(values,[.25,.5,.75]);iqr=q3-q1;inside=values[(values>=q1-1.5*iqr)&(values<=q3+1.5*iqr)]
        low,high=(np.min(inside),np.max(inside)) if len(inside) else (q1,q3)
        yy=72;box.add(String(10,h-12,"Box plot | 1.5 x IQR",fontName="Helvetica-Bold",fontSize=9,fillColor=dark))
        box.add(Line(X(low),yy,X(high),yy,strokeColor=emerald,strokeWidth=1.2))
        for z in (low,high):box.add(Line(X(z),yy-9,X(z),yy+9,strokeColor=emerald,strokeWidth=1.2))
        box.add(Rect(X(q1),yy-16,max(.7,X(q3)-X(q1)),32,fillColor=mint,strokeColor=emerald))
        box.add(Line(X(med),yy-16,X(med),yy+16,strokeColor=emerald,strokeWidth=1.6))
        for z in values[(values<low)|(values>high)]:box.add(Circle(X(z),yy,2.2,fillColor=gold,strokeColor=None))
        for z in xt:box.add(String(X(z),b-12,f"{z:.3g}",fontSize=7,fillColor=muted,textAnchor="middle"))
        box.add(Line(l,b,r,b,strokeColor=border));box.add(String(w/2,40,"Median and quartiles",fontSize=8,fillColor=muted,textAnchor="middle"))
        pair=Table([[hist,"",box]],colWidths=[w,10,w],hAlign="LEFT");pair.setStyle(TableStyle([("LEFTPADDING",(0,0),(-1,-1),0),("RIGHTPADDING",(0,0),(-1,-1),0),("TOPPADDING",(0,0),(-1,-1),0),("BOTTOMPADDING",(0,0),(-1,-1),0)]));return pair
    def test_curve(hyp):
        w=width;h=153;d=chart_base(w,h);l=39;r=w-20;b=30;top=h-15
        bound=max(4.25,min(10,float(hyp["critical"])*1.25));x=np.linspace(-bound,bound,300);density=t.pdf(x,hyp["df"])
        X=lambda z:l+(z+bound)/(2*bound)*(r-l);Y=lambda z:b+z/max(density)*(top-b)
        for a,z in ((-bound,-hyp["critical"]),(hyp["critical"],bound)):
            if z>a and a>=-bound and z<=bound:d.add(Rect(X(a),b,X(z)-X(a),top-b,fillColor=colors.HexColor("#FAE8DC"),strokeColor=None))
        pts=[v for a,z in zip(x,density) for v in (X(a),Y(z))];d.add(PolyLine(pts,strokeColor=emerald,strokeWidth=1.5))
        d.add(Line(l,b,r,b,strokeColor=muted));
        for z in [-bound,-hyp["critical"],0,hyp["critical"],bound]:
            if -bound<=z<=bound:d.add(String(X(z),b-13,f"{z:.2g}",fontSize=7.5,fillColor=muted,textAnchor="middle"))
        tv=hyp["t"];pos=np.clip(tv,-bound,bound);d.add(Line(X(pos),b,X(pos),top,strokeColor=gold,strokeWidth=1.8))
        d.add(String(w/2,7,f"t statistic = {tv:.4g}"+(" (off scale)" if abs(tv)>bound else ""),fontSize=9,fillColor=dark,textAnchor="middle"));return d

    # Page frame: same original app logo on every page.
    logo=None
    try:
        if Path(logo_path).is_file(): logo=ImageReader(str(logo_path))
    except Exception: logo=None
    def page_frame(canvas,doc_):
        canvas.saveState();canvas.setFillColor(pale);canvas.rect(0,H-72,W,72,fill=1,stroke=0)
        if logo:
            iw,ih=logo.getSize(); scale=min(132/iw,45/ih);canvas.drawImage(logo,37,H-12-ih*scale-6,width=iw*scale,height=ih*scale,mask="auto")
        else:
            canvas.setFillColor(dark);canvas.setFont("Helvetica-Bold",20);canvas.drawString(37,H-39,"Statify")
        canvas.setFont("Helvetica",8.5);canvas.setFillColor(muted);canvas.drawRightString(W-37,H-40,"CRYSTAL  |  STATISTICAL REPORT")
        canvas.setStrokeColor(emerald);canvas.setLineWidth(1.4);canvas.line(37,H-72,W-37,H-72)
        canvas.setStrokeColor(border);canvas.setLineWidth(.6);canvas.line(37,33,W-37,33)
        canvas.setFillColor(muted);canvas.setFont("Helvetica",8);canvas.drawString(37,20,"Statify  |  Generated "+report["timestamp"]);canvas.drawRightString(W-37,20,f"Page {doc_.page}")
        canvas.restoreState()

    story.extend([para(report["title"],title_style),para("Dataset overview and selected statistical analyses",base),Spacer(1,4)])
    ov=report["overview"].set_index("Metric")["Value"]
    metric_cards([(k,f"{int(ov[k]):,}") for k in ("Observations","Variables","Missing cells")])
    add_table("Dataset profile",report["overview"])
    add_table("Variable inventory",report["columns"])
    callout("Report sections: "+(", ".join(report["sections"]) or "Dataset overview only")+". Numeric analysis uses finite, valid observations; missing values are excluded for the relevant calculation.")
    if "Descriptive Statistics" in report["sections"]:
        section("Descriptive statistics","Location, spread, distribution and valid observations for every numeric variable.")
        add_table("Measures of location and dispersion",report["desc"][["Variable","Count","Mean","Median","Std. deviation","Variance","Missing / invalid"]].rename(columns={"Std. deviation":"Std. dev."}))
        add_table("Range and quartiles",report["desc"][["Variable","Minimum","Q1","Q3","Maximum","Range","IQR"]])
        for var in report["plot_variables"]:
            if var not in report["numeric"]:continue
            values=report["numeric"][var].dropna().to_numpy(float)
            if len(values):story.extend([para(var,h3),distribution(values),Spacer(1,9)])
    if "Correlation Analysis" in report["sections"]:
        section("Correlation analysis","Pairwise complete observations. Matrix shading indicates direction and magnitude (green positive, amber negative).")
        if not report["correlations"]:story.append(para("Select a correlation method and provide at least two numeric variables.",base))
        for method,matrix in report["correlations"].items():
            label="Variable"
            while label in matrix.columns:label="_"+label
            add_table(method+" correlation matrix",matrix.rename_axis(label).reset_index(),heat=True)
        if not report["pairs"].empty:
            story.append(para(f"Selected pair: {report['corr_x']} (X) and {report['corr_y']} (Y)",h3))
            add_table("Correlation test results",report["pairs"])
            story.extend([scatter(report["pair_data"],report["corr_x"],report["corr_y"]),Spacer(1,8)])
            callout("Correlation measures association, not causation. The reported p-values are two-sided and unadjusted for multiple comparisons.")
        else:story.append(para("The selected pair has insufficient valid observations or variation.",small))
    if "Regression Analysis" in report["sections"]:
        section("Linear regression","Ordinary least squares model with an intercept, fitted to the selected predictor and response.")
        reg=report["regression"]
        if reg:
            metric_cards([("R-squared",f"{reg['r2']:.4f}"),("Slope",f"{reg['slope']:.4g}"),("p-value",f"{reg['p']:.3g}")])
            story.append(para(f"Response: {reg['y']}   |   Predictor: {reg['x']}",base))
            story.append(para(f"Regression equation: predicted Y = {reg['intercept']:.6g} {reg['slope']:+.6g} X",base))
            metrics=reg["summary"].set_index("Metric")["Value"]
            story.append(para(f"Observations: {reg['n']}   |   Adjusted R-squared: {metrics['Adjusted R-squared']:.6g}   |   Residual standard error: {metrics['Residual standard error']:.6g}",small))
            add_table("Coefficient estimates and 95% confidence intervals",reg["coefficients"])
            add_table("Analysis of variance (ANOVA)",reg["anova"])
            story.append(para("Observed values and fitted line (gold)",h3));story.extend([scatter(reg["data"],reg["x"],reg["y"],reg),Spacer(1,8)])
            callout(reg["interpretation"])
        else:story.append(para("Regression requires two different numeric variables with at least three valid paired observations and variation in both variables.",base))
    if "Hypothesis Testing" in report["sections"]:
        section("Hypothesis testing","Two-sided one-sample t-test using the selected variable and reference mean.")
        hyp=report["hypothesis"]
        if hyp:
            metric_cards([("t-statistic",f"{hyp['t']:.4g}"),("p-value",f"{hyp['p']:.3g}"),("Degrees of freedom",str(hyp['df']))])
            test_table=hyp["summary"]
            first=test_table.iloc[:8].reset_index(drop=True)
            second=test_table.iloc[8:].reset_index(drop=True)
            second.columns=["Measure","Result"]
            add_table("Test results",pd.concat([first,second],axis=1))
            story.append(para("t distribution | shaded rejection regions; gold observed statistic",h3));story.extend([test_curve(hyp),Spacer(1,8)])
            callout(hyp["decision"]+". "+hyp["conclusion"])
        else:story.append(para("The selected test needs at least two finite observations with nonzero sample variance.",base))
    for i,item in enumerate(report.get("saved_analyses",[]),1):
        section(f"Advanced analysis {i}: {item['title']}","Saved from Advanced Statistics or Research Companion for the current dataset.")
        story.append(para("Null hypothesis: "+item["h0"],base))
        for key,label in [("settings","Analysis settings"),("table","Test / model results"),("details","Detailed estimates"),("anova","ANOVA table"),("diagnostics","Assumption diagnostics"),("observed_counts","Observed counts"),("expected_counts","Expected counts")]:
            frame=item.get(key)
            if isinstance(frame,pd.DataFrame) and not frame.empty:add_table(label,frame)
        callout(item["conclusion"])
    if "Original Dataset" in report["sections"]:
        section("Original dataset","All loaded observations. Row numbers identify the same records when a wide dataset is split into column groups. [missing] indicates an empty value.")
        add_table("Data appendix",_raw_frame(report["raw"]),raw=True,max_cols=7)
    doc.build(story,onFirstPage=page_frame,onLaterPages=page_frame)
    return out.getvalue()


def _suggest_pair(columns):
    if not columns:return None,None
    candidates=[c for c in columns if str(c).strip().lower() not in ("id","observation","row","row #","index")]
    if len(candidates)<2:candidates=columns
    return candidates[0],candidates[1] if len(candidates)>1 else None


def show_reports(df):
    import streamlit as st

    st.title("Reports")
    st.caption("Build a branded statistical report and choose the analyses and data to include.")
    if df is None or df.empty:
        st.info("Load a dataset in Data Studio first.");return
    overview,cols,desc,numeric=build_statistics(df)
    a,b,c=st.columns(3);a.metric("Observations",len(df));b.metric("Variables",len(df.columns));c.metric("Numeric variables",numeric.shape[1])
    title=st.text_input("Report title",value="Statistical Analysis Report",max_chars=160).strip() or "Statistical Analysis Report"
    sections=st.multiselect("Include in report",SECTIONS,default=[s for s in SECTIONS if s!="Original Dataset"])
    st.caption("Select Original Dataset if you want all raw rows in the report. It is off by default for privacy.")
    saved_advanced=st.session_state.get("statify_saved_analyses",[])
    selected=[]
    if saved_advanced:
        labels=[item["label"] for item in saved_advanced]
        chosen=st.multiselect("Saved advanced analyses to include",list(range(len(labels))),default=list(range(len(labels))),format_func=lambda i:labels[i],key="report_saved_advanced")
        selected=[saved_advanced[i] for i in chosen if 0<=i<len(saved_advanced)]
        if st.button("Clear saved advanced analyses"):
            st.session_state.pop("statify_saved_analyses",None)
            st.session_state.pop("crystal_report_downloads",None)
            st.rerun()
    else:
        st.caption("Use Add this analysis to combined report in Advanced Statistics or Research Companion to include more tests.")
    options=list(numeric.columns);sx,sy=_suggest_pair(options)
    plot_vars=[];methods=[];corr_x=corr_y=reg_x=reg_y=hypo_var=None;reference=0.;alpha=.05
    if "Descriptive Statistics" in sections and options:
        plot_vars=st.multiselect("Variables for histogram and box plot",options,default=[sy if sy is not None else sx])
    if "Correlation Analysis" in sections and len(options)>=2:
        st.subheader("Correlation settings")
        methods=st.multiselect("Correlation methods",["Pearson","Spearman"],default=["Pearson","Spearman"])
        l,r=st.columns(2);corr_x=l.selectbox("Correlation X",options,index=options.index(sx));other=[v for v in options if v!=corr_x]
        corr_y=r.selectbox("Correlation Y",other,index=other.index(sy) if sy in other else 0)
    if "Regression Analysis" in sections and len(options)>=2:
        st.subheader("Regression settings")
        l,r=st.columns(2);reg_x=l.selectbox("Predictor (X)",options,index=options.index(sx),key="complete_report_reg_x");other=[v for v in options if v!=reg_x]
        reg_y=r.selectbox("Response (Y)",other,index=other.index(sy) if sy in other else 0,key="complete_report_reg_y")
    if "Hypothesis Testing" in sections and options:
        st.subheader("Hypothesis test settings")
        hypo_var=st.selectbox("Test variable",options,index=options.index(sy if sy is not None else sx));valid=numeric[hypo_var].dropna()
        reference=st.number_input("Hypothesized population mean",value=0.,key="complete_report_reference",help="Choose the reference mean from the research question before inspecting the result.")
        alpha=st.selectbox("Significance level",[.01,.05,.10],index=1,key="complete_report_alpha")
    if "Original Dataset" in sections:
        st.caption("The exported PDF and Excel workbook will contain all original rows. Deselect this section if the data is sensitive or the PDF would be too large.")
    if not LOGO_PATH.is_file():st.warning("Logo not found at assets/logo.png. The PDF will use the Statify wordmark.")
    st.caption("Standard report calculations use these settings. Saved advanced results use the settings recorded when you added each analysis.")
    signature=(st.session_state.get("statify_data_revision",0),id(df),title,tuple(sections),tuple(plot_vars),tuple(methods),corr_x,corr_y,reg_x,reg_y,hypo_var,reference,alpha,tuple(a["identity"] for a in selected))
    if st.button("Generate report",type="primary",use_container_width=True):
        try:
            with st.spinner("Creating your report..."):
                report=build_report(df,sections,title,plot_vars,methods,corr_x,corr_y,reg_x,reg_y,hypo_var,reference,alpha)
                report["saved_analyses"]=selected
                excel=make_excel(report)
                pdf=make_pdf(report)
                csv_frame=desc.copy() if "Descriptive Statistics" in sections and not desc.empty else cols.copy()
                for name in csv_frame.select_dtypes(exclude="number").columns:
                    csv_frame[name]=csv_frame[name].map(lambda v:"'"+v if isinstance(v,str) and v.lstrip().startswith(("=","+","-","@")) else v)
                csv=csv_frame.to_csv(index=False).encode("utf-8-sig")
                st.session_state["crystal_report_downloads"]=(signature,pdf,excel,csv)
            st.success("Your report is ready.")
        except ImportError as err:
            st.error(f"Required library missing: {err}. Install reportlab and openpyxl in your Python environment.")
        except Exception as err:
            st.error(f"Unable to create the report: {err}")
    saved=st.session_state.get("crystal_report_downloads")
    if saved is not None and saved[0]==signature:
        _,pdf,excel,csv=saved
        a,b,c=st.columns(3)
        a.download_button("Download PDF",pdf,file_name="Statify_Report.pdf",mime="application/pdf",use_container_width=True)
        b.download_button("Download Excel",excel,file_name="Statify_Report.xlsx",mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",use_container_width=True)
        c.download_button("Download Statistics CSV",csv,file_name="Statify_Statistics.csv",mime="text/csv",use_container_width=True)
    elif saved is not None:
        st.info("Report settings changed. Generate a new report to download updated results.")
