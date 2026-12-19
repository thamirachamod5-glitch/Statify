import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path
import csv, io, time, hashlib
import streamlit.components.v1 as components
from styles import apply_styles
from descriptive import show_descriptive
from correlation import show_correlation
from regression import show_regression
from hypothesis import show_hypothesis_testing
from reports import show_reports
from ai_assistant import show_ai_assistant
from learning import show_learning
from research_tools import (quality, numeric, replace_dataset, show_cleaning,
                            show_advanced, show_visualization)

def statify_favicon():
    """Use the existing logo symbol as the tab icon without altering the asset."""
    try:
        from PIL import Image, ImageOps
        logo_path=Path(__file__).parent/"assets"/"logo.png"
        with Image.open(logo_path) as original:
            icon=original.convert("RGBA")
        w,h=icon.size
        # The supplied horizontal Statify logo has its crystal mark on the left.
        if w/h>2:
            icon=icon.crop((int(w*.045),int(h*.07),int(w*.331),int(h*.93)))
        icon=ImageOps.contain(icon,(120,120),method=Image.Resampling.LANCZOS)
        square=Image.new("RGBA",(128,128),(0,0,0,0))
        square.alpha_composite(icon,((128-icon.width)//2,(128-icon.height)//2))
        return square
    except (OSError,ImportError,ValueError):
        return "📊"

st.set_page_config(page_title="Statify",page_icon=statify_favicon(),layout="wide")
apply_styles()
if "dataset" not in st.session_state:st.session_state.dataset=None
if "page" not in st.session_state:st.session_state.page="Overview"
if "statify_dark" not in st.session_state:st.session_state.statify_dark=True

# Preserve the existing Crystal styles, then add responsive navigation / optional dark palette.
st.markdown("""
<style>
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.36rem!important}
[data-testid="stSidebar"] .stButton button {min-height:40px!important;padding:.38rem .6rem!important;margin:0!important;border-radius:14px!important;font-size:.9rem!important}
[data-testid="stSidebar"] hr {margin:.65rem 0!important}
@media(max-width:640px) {
  [data-testid="stMainBlockContainer"], .block-container {padding:3.4rem 1rem 2rem!important;max-width:100%!important}
  h1 {font-size:1.9rem!important;overflow-wrap:anywhere}
  [data-testid="stMetricValue"] {font-size:1.45rem!important}
  [data-testid="stMetric"] {padding:.65rem!important;min-height:0!important}
  [data-testid="stHorizontalBlock"] {flex-wrap:wrap!important}
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {flex:1 1 100%!important;min-width:0!important;width:100%!important}
}
</style>
""",unsafe_allow_html=True)
if st.session_state.statify_dark:
    st.markdown("""
<style>
/* Shared dark theme. Apply surfaces and text as pairs, not text alone. */
html body .stApp,html body [data-testid="stAppViewContainer"],html body [data-testid="stMain"] {
  background:linear-gradient(135deg,#0d2227,#112f35 55%,#172a38)!important;color:#edf9f6!important;
}
html body [data-testid="stHeader"],html body [data-testid="stSidebar"] {
  background:#122b31!important;color:#e7faf4!important;
}
html body [data-testid="stSidebar"] [data-testid="stImage"] img {
  background:#eaf6f1!important;border:1px solid #cde5d9;border-radius:14px!important;padding:7px 12px!important;box-sizing:border-box!important;
}
html body [data-testid="stMarkdownContainer"] :is(p,h1,h2,h3,h4,h5,h6,li,strong,em,span),
html body [data-testid="stWidgetLabel"],html body [data-testid="stWidgetLabel"] *,
html body [data-testid="stMetricLabel"] *,html body [data-testid="stMetricValue"] *,
html body [data-testid="stRadio"] label,html body [data-testid="stCheckbox"] label,html body [data-testid="stToggle"] label {
  color:#edf9f6!important;
}
html body [data-testid="stCaptionContainer"],html body [data-testid="stCaptionContainer"] *,
html body .stCaption,html body .stCaption * {
  color:#c5e1dc!important;opacity:1!important;
}
html body [data-testid="stMetric"],html body [data-testid="stVerticalBlockBorderWrapper"],html body .crystal-card {
  background:rgba(31,70,75,.79)!important;border-color:#537c7d!important;color:#f0fff9!important;
}
/* Streamlit info, success, warning and error callouts on every page. */
html body [data-testid="stAlert"],html body [data-testid="stAlert"] > div,
html body [data-testid="stAlert"] [data-baseweb="notification"],
html body [data-testid="stAlert"] [role="alert"],
html body [data-testid="stAlertContent"] {
  background:#244750!important;color:#f0fcfa!important;border-color:#85b4bd!important;border-radius:10px!important;
}
html body [data-testid="stAlert"] > div {
  box-shadow:inset 3px 0 0 #85b4bd!important;
}
html body [data-testid="stAlert"] *,html body [data-testid="stAlertContent"] * {
  color:#f0fcfa!important;opacity:1!important;
}
/* Download buttons, regular actions, submit buttons and file picker. */
html body [data-testid="stDownloadButton"] button,html body .stDownloadButton button,
html body button[data-testid^="stBaseButton-download"],
html body button[kind="primary"],html body button[data-testid="stBaseButton-primary"] {
  background:#08785e!important;border:1px solid #73ae9e!important;color:#fff!important;border-radius:13px!important;
}
html body button[kind="secondary"],html body button[data-testid="stBaseButton-secondary"],
html body [data-testid="stFormSubmitButton"] button,html body [data-testid="stFileUploaderDropzone"] button,
html body [data-testid="stPopover"] button {
  background:#27484d!important;border-color:#618989!important;color:#effcf8!important;
}
html body [data-testid="stDownloadButton"] button *,html body .stDownloadButton button *,
html body button[data-testid^="stBaseButton-download"] *,
html body button[kind="primary"] *,html body button[kind="secondary"] *,
html body button[data-testid="stBaseButton-primary"] *,html body button[data-testid="stBaseButton-secondary"] *,
html body [data-testid="stFormSubmitButton"] button *,html body [data-testid="stFileUploaderDropzone"] button * {
  color:inherit!important;opacity:1!important;
}
html body [data-testid="stDownloadButton"] button:hover,html body .stDownloadButton button:hover,
html body button[kind="primary"]:hover {background:#06634f!important;border-color:#a2dfc9!important}
html body [data-testid="stDownloadButton"] button:disabled,html body button[kind="secondary"]:disabled,html body button[kind="primary"]:disabled {background:#354e52!important;color:#c2ded8!important}
html body button:focus-visible,html body input:focus-visible,html body textarea:focus-visible {outline:2px solid #b3f5df!important;outline-offset:2px!important}
 /* Dark widget surfaces, including dropdown menus and direct input fields. */
html body [data-baseweb="select"],html body [data-baseweb="select"] > div,
html body [data-baseweb="input"],html body [data-baseweb="input"] > div,
html body [data-baseweb="textarea"],html body [data-baseweb="textarea"] > div,
html body [data-baseweb="popover"],html body [role="listbox"],html body [role="option"],
html body [data-testid="stFileUploaderDropzone"],html body [data-testid="stFileUploaderDropzoneInstructions"] {
  background:#203f45!important;border-color:#65898b!important;color:#eefbf5!important;
}
html body [data-baseweb="select"] :is(div,span,input,svg),
html body [data-baseweb="input"] :is(input,span,svg),
html body [data-baseweb="textarea"] textarea,html body [role="option"] *,
html body [data-testid="stFileUploaderDropzoneInstructions"] * {
  color:#eefbf5!important;opacity:1!important;
}
html body [data-baseweb="input"] input,html body [data-baseweb="textarea"] textarea {background:#203f45!important;}
html body input::placeholder,html body textarea::placeholder {color:#bdd4d0!important;opacity:1!important;}
html body [role="option"]:hover,html body [role="option"][aria-selected="true"] {background:#31575d!important}
html body [data-baseweb="tag"] {background:#27685c!important;color:#f1fff9!important;}
html body [data-testid="stExpander"] details,html body [data-testid="stExpander"] summary {
  background:#203f45!important;border-color:#65898b!important;color:#eefbf5!important;
}
html body [data-testid="stExpander"] summary *,html body .katex {color:#eefbf5!important;}
/* Explicitly pair native text field surfaces and foreground colors.
   Keep the mint input appearance, including placeholders, in dark mode. */
html body .stApp :is([data-testid="stTextArea"], .stTextArea, [data-testid="stTextInput"], .stTextInput, [data-testid="stNumberInput"], .stNumberInput) :is([data-baseweb="textarea"], [data-baseweb="input"], [data-baseweb="base-input"], textarea, input) {
  background:#e0f1eb!important;color:#14352f!important;
  -webkit-text-fill-color:#14352f!important;caret-color:#14352f!important;
}
html body .stApp :is([data-testid="stTextArea"], .stTextArea, [data-testid="stTextInput"], .stTextInput, [data-testid="stNumberInput"], .stNumberInput) :is(textarea,input)::placeholder {
  color:#496560!important;-webkit-text-fill-color:#496560!important;opacity:1!important;
}
html body .stApp :is([data-testid="stTextArea"], .stTextArea, [data-testid="stTextInput"], .stTextInput, [data-testid="stNumberInput"], .stNumberInput) :is(textarea,input):disabled {
  opacity:.75!important;
}
/* st.text uses preformatted plain text, not Markdown. */
html body .stApp :is([data-testid="stText"], .stText),
html body .stApp :is([data-testid="stText"], .stText) :is(div,pre,code,span,p) {
  color:#edf9f6!important;-webkit-text-fill-color:#edf9f6!important;
  background:transparent!important;opacity:1!important;
}
html body .stApp :is([data-testid="stText"], .stText) :is(pre,code) {
  white-space:pre-wrap!important;overflow-wrap:anywhere!important;
}
/* Keep native chart and dataframe canvases untouched; their own themes remain readable. */
</style>
""",unsafe_allow_html=True)

SEPARATORS={"Auto-detect":None,"Comma (,)":",","Semicolon (;)":";","Tab":"\t"}

def sniff_separator(text):
    """Guess the delimiter from the first lines; fall back to a comma."""
    sample="\n".join(text.splitlines()[:25])
    try:
        return csv.Sniffer().sniff(sample,delimiters=",;\t").delimiter
    except csv.Error:
        return ","

def read_csv_upload(uploaded,header="infer",nrows=None,separator=None,decimal_mark="."):
    """Read an uploaded CSV with encoding fallback (UTF-8, then Windows cp1252, then Latin-1)."""
    if decimal_mark not in (".",","):raise ValueError("Choose a valid decimal separator.")
    uploaded.seek(0)
    raw=uploaded.read()
    text,encoding=None,None
    for candidate in ("utf-8-sig","cp1252","latin-1"):
        try:
            text=raw.decode(candidate);encoding=candidate;break
        except UnicodeDecodeError:
            continue
    sep=separator or sniff_separator(text)
    frame=pd.read_csv(io.StringIO(text),header=header,sep=sep,decimal=decimal_mark,nrows=nrows)
    return frame,encoding,sep

# Reset file-specific controls only when the selected file changes.
UPLOAD_CONTROL_KEYS=("statify_header_row","statify_csv_separator","statify_csv_decimal","statify_excel_sheet")

def sync_upload_controls(state, uploaded):
    identity=None if uploaded is None else (uploaded.name,uploaded.size,hashlib.sha256(uploaded.getbuffer()).hexdigest())
    if state.get("statify_upload_identity")!=identity:
        for key in UPLOAD_CONTROL_KEYS:state.pop(key,None)
        state["statify_upload_identity"]=identity
    return identity

# Collapses the sidebar after a page is chosen on narrow screens so results are not covered.
COLLAPSE_SIDEBAR_JS="""<script>
(function(){
  try{
    var d=window.parent.document;
    if(window.parent.innerWidth>640) return;
    var sb=d.querySelector('[data-testid="stSidebar"]');
    var btn=d.querySelector('[data-testid="stSidebarCollapseButton"] button');
    if(sb && btn && sb.getBoundingClientRect().width>100) btn.click();
  }catch(e){}
})();
</script><!-- %s -->"""

def navigate(destination):
    st.session_state.page=destination
    st.session_state["_collapse_sidebar"]=True

def set_data(df):
    df=df.copy()
    # Use unique readable string headers, including spreadsheets with number-valued header cells.
    names=[];used=set()
    for raw in df.columns:
        name=str(raw).strip() or "Column";candidate=name;i=2
        while candidate in used:candidate=f"{name}_{i}";i+=1
        names.append(candidate);used.add(candidate)
    df.columns=names
    replace_dataset(df,new_source=True)

def sample(name):
    rng=np.random.default_rng(2026)
    if name=="Paddy yield study":
        fertilizer=np.arange(10,85,5);rain=rng.integers(100,240,len(fertilizer));yield_=45+.65*fertilizer+.09*rain+rng.normal(0,3,len(fertilizer))
        return pd.DataFrame({"Fertilizer (kg/ha)":fertilizer,"Rainfall (mm)":rain,"Paddy Yield (kg/plot)":yield_.round(2),"Soil pH":rng.uniform(5.3,7.2,len(fertilizer)).round(2)})
    if name=="Study groups":
        group=np.repeat(["A","B","C"],12)
        before=rng.normal(54,7,36);after=before+np.repeat([1,5,9],12)+rng.normal(0,3,36)
        return pd.DataFrame({"Group":group,"Before":before.round(2),"After":after.round(2),"Study hours":rng.uniform(1,10,36).round(2),"Outcome":np.where(after>=60,"Pass","Fail")})
    return pd.DataFrame({"Observation":[1,2,3,3,4,5,6,7],"Rainfall":["100","120","130","130","", "1,200","invalid","155"],"Yield":[42,50,55,55,np.nan,62,95,56],"Group":["A","A","B","B","B",None,"C","C"]})

samples=["Paddy yield study","Study groups","Data cleaning practice"]
with st.sidebar:
    logo=Path(__file__).parent/"assets"/"logo.png"
    if logo.is_file():st.image(str(logo),width=215)
    else:st.markdown("## Statify")
    st.toggle("Dark appearance",key="statify_dark")
    st.divider()
    navigation={
        "Overview":"◈  Overview",
        "Data Studio":"▤  Data Studio",
        "Data Cleaning":"◇  Data Cleaning",
        "Descriptive Statistics":"▥  Descriptive Statistics",
        "Correlation Analysis":"⌁  Correlation Analysis",
        "Regression Analysis":"↗  Regression Analysis",
        "Hypothesis Testing":"⚖  Hypothesis Testing",
        "Advanced Statistics":"∑  Advanced Statistics",
        "Visualization":"▧  Visualization Studio",
        "Reports":"▤  Reports",
        "AI Assistant":"✦  Statify Insight",
        "Research Companion":"◉  Research Companion",
        "Learning Mode":"✎  Learning Mode",
    }
    for destination,label in navigation.items():
        st.button(label,key=f"nav_{destination}",use_container_width=True,type="primary" if st.session_state.page==destination else "secondary",on_click=navigate,args=(destination,))
    st.divider();st.caption("Statify Crystal · v1.0")

page=st.session_state.page
df=st.session_state.dataset
if st.session_state.pop("_collapse_sidebar",False):
    components.html(COLLAPSE_SIDEBAR_JS%time.time(),height=0)
if page=="Overview":
    st.title("Your Workspace")
    st.caption("Explore. Analyze. Understand.")
    with st.expander("How to use Statify"):
        st.markdown("1. Upload a dataset in Data Studio, or choose a synthetic sample.\n2. Inspect types, missing data and duplicates in Data Cleaning.\n3. Choose an analysis method or use Research Companion for starting guidance.\n4. Review assumptions and results; Learning Mode explains the formulas.\n5. Add advanced analyses to the combined report, then export PDF or Excel in Reports.")
        st.caption("No external AI service is needed. Use de-identified data and verify results against your study design.")
    a,b=st.columns([1,1])
    a.button("Upload Dataset",on_click=navigate,args=("Data Studio",),type="primary")
    example=b.selectbox("Sample dataset",samples,key="overview_sample")
    if b.button("Try Sample Dataset"):
        set_data(sample(example));st.rerun()
    m1,m2,m3,m4=st.columns(4)
    m1.metric("Total Rows",len(df) if df is not None else 0)
    m2.metric("Variables",len(df.columns) if df is not None else 0)
    m3.metric("Missing Values",int(df.isna().sum().sum()) if df is not None else 0)
    m4.metric("Numeric Variables",len(numeric(df).columns) if df is not None else 0)
    if df is not None:
        st.subheader("Data quality")
        q=quality(df);a,b,c=st.columns(3)
        a.metric("Duplicate rows",int(df.duplicated().sum()))
        b.metric("Infinite cells",int(q.Infinite.sum()))
        c.metric("Columns with missing cells",int((q.Missing>0).sum()))
        st.button("Open Data Cleaning",on_click=navigate,args=("Data Cleaning",))
    st.divider()
    left,right=st.columns([2,1])
    with left:
        st.subheader("Data Visualization")
        if df is not None:
            nums=numeric(df)
            if len(nums.columns)>=2:
                fig=px.scatter(nums,x=nums.columns[0],y=nums.columns[1],color_discrete_sequence=["#11a883"])
            elif len(nums.columns)==1:fig=px.histogram(nums,x=nums.columns[0],color_discrete_sequence=["#11a883"])
            else:fig=None
            if fig:
                fig.update_layout(template="plotly_dark" if st.session_state.statify_dark else "plotly_white",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig,use_container_width=True)
            else:st.info("No numeric variables available.")
        else:st.info("Load a dataset to visualize your data.")
    with right:
        st.subheader("Dataset Summary")
        if df is None:st.info("No dataset loaded.")
        else:
            st.dataframe(quality(df)[["Variable","Type","Missing"]],hide_index=True,use_container_width=True)
    if df is not None:
        st.subheader("Data Preview");st.dataframe(df.head(20),use_container_width=True)
elif page=="Data Studio":
    st.title("Data Studio")
    st.caption("Upload and explore your dataset.")
    st.info("Use de-identified research data. When hosted online, uploaded data is processed on the app server during your session; avoid confidential or personal records.")
    if df is not None and st.button("Clear current dataset"):
        for key in ("dataset","statify_source_dataset","statify_clean_preview","statify_cleaning_log","statify_saved_analyses","report_saved_advanced","crystal_report_downloads","statify_research_pdf"):
            st.session_state.pop(key,None)
        st.session_state.dataset=None
        st.session_state["statify_data_revision"]=st.session_state.get("statify_data_revision",0)+1
        st.session_state["statify_uploader_revision"]=st.session_state.get("statify_uploader_revision",0)+1
        st.rerun()
    uploaded=st.file_uploader("Upload your dataset",type=["csv","xlsx"],key=f"data_upload_{st.session_state.get('statify_uploader_revision',0)}")
    sync_upload_controls(st.session_state,uploaded)
    if uploaded is not None:
        header=st.number_input("Column header row",min_value=1,max_value=100,value=1,step=1,key="statify_header_row",help="Choose 2 if the first row is a dataset title. Resets to 1 for a different file.")
        if header>1:st.caption(f"Rows 1–{int(header)-1} will be skipped. Verify the header in the preview before loading.")
        try:
            excel=uploaded.name.lower().endswith(".xlsx")
            sheet=None
            if excel:
                uploaded.seek(0)
                with pd.ExcelFile(uploaded) as book: sheets=book.sheet_names
                sheet=st.selectbox("Excel worksheet",sheets,key="statify_excel_sheet")
            if not excel:
                sep_choice=st.selectbox("Field separator",list(SEPARATORS),key="statify_csv_separator",help="Auto-detect works for most files. Choose Semicolon for files exported from European-locale spreadsheets.")
                decimal_choice=st.selectbox("Decimal separator",["Point (.) — 64.6","Comma (,) — 64,6"],key="statify_csv_decimal",help="Choose the decimal mark used in the source file. Thousands separators are never stripped during CSV import.")
                decimal_mark="," if decimal_choice.startswith("Comma") else "."
                st.caption("Confirm the source decimal format. Grouped numbers such as 1,200 or 1.234,56 may need an explicit conversion in Data Cleaning.")
            else:decimal_mark="."
            separator=SEPARATORS[sep_choice] if not excel else None
            with st.expander("Inspect first 6 rows before choosing header"):
                try:
                    uploaded.seek(0)
                    raw=pd.read_excel(uploaded,sheet_name=sheet,header=None,nrows=6) if excel else read_csv_upload(uploaded,header=None,nrows=6,separator=separator,decimal_mark=decimal_mark)[0]
                    st.dataframe(raw.astype(str),use_container_width=True)
                except Exception:
                    st.caption("Raw preview could not be parsed. Choose the header row and try loading the file directly.")
            if st.button("Load Dataset",type="primary"):
                uploaded.seek(0)
                if excel:
                    new=pd.read_excel(uploaded,sheet_name=sheet,header=int(header)-1)
                else:
                    new,encoding_used,separator_used=read_csv_upload(uploaded,header=int(header)-1,separator=separator,decimal_mark=decimal_mark)
                if new.empty:st.warning("No data rows found. Check the sheet and header row.")
                else:set_data(new);st.success("Dataset loaded successfully.");df=st.session_state.dataset
                if not excel:st.caption(f"Read as {encoding_used} text; decimal mark: {decimal_mark}.")
        except Exception as e:st.error(f"Unable to load dataset: {e}")
    example=st.selectbox("Sample dataset",samples,key="studio_sample")
    if st.button("Try Sample Dataset"):
        set_data(sample(example));df=st.session_state.dataset
        st.caption("Synthetic sample data for demonstration, not an actual research dataset.")
    if df is not None:
        st.divider();st.subheader("Dataset Overview")
        a,b,c=st.columns(3);a.metric("Rows",len(df));b.metric("Columns",len(df.columns));c.metric("Missing Values",int(df.isna().sum().sum()))
        st.button("Clean Dataset",on_click=navigate,args=("Data Cleaning",))
        st.subheader("Data Preview");st.dataframe(df.head(100),use_container_width=True)
elif page=="Data Cleaning":show_cleaning(df)
elif page=="Descriptive Statistics":show_descriptive(df)
elif page=="Correlation Analysis":show_correlation(df)
elif page=="Regression Analysis":show_regression(df)
elif page=="Hypothesis Testing":show_hypothesis_testing(df)
elif page=="Advanced Statistics":show_advanced(df)
elif page=="Visualization":show_visualization(df)
elif page=="Reports":show_reports(df)
elif page=="AI Assistant":show_ai_assistant(df)
elif page=="Research Companion":show_advanced(df,companion=True)

elif page=="Learning Mode":show_learning(df)
