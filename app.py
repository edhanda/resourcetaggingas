
import os, re, csv
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Week 10 – Task 1 (EDA)", page_icon="🔎", layout="wide")

CANDIDATE_PATHS = [
    "cloudmart_multi_account.csv",           # same folder as app.py
    "./data/cloudmart_multi_account.csv",    
    "/mnt/data/cloudmart_multi_account.csv"  # uploaded path
]

def first_existing(paths):
    for p in paths:
        if os.path.exists(p):
            return p
    return None

csv_path = first_existing(CANDIDATE_PATHS)

st.title("Week 10 – Task 1: Data Exploration (CloudMart)")
if not csv_path:
    st.error("Couldn’t find **cloudmart_multi_account.csv**. Place it next to `app.py` or at `/mnt/data/cloudmart_multi_account.csv`.")
    st.stop()

st.caption(f"Using file: `{csv_path}`")

# ---------- helpers ----------
def strip_quotes(s):
    if isinstance(s, str):
        return s.strip().strip('"').strip("'")
    return s

def clean_colname(c: str) -> str:
    if not isinstance(c, str):
        c = str(c)
    c = c.replace("\ufeff", "")  # BOM
    c = re.sub(r"[\u200B-\u200D\uFEFF]", "", c)  # zero-width chars
    c = strip_quotes(c)
    c = c.strip()
    c = re.sub(r"\s+", " ", c)
    return c

def normalize_tag_series(series: pd.Series) -> pd.Series:
    if series is None:
        return series
    s = series.astype(str).str.strip().str.lower()
    yes_vals = {"yes", "y", "true", "1"}
    no_vals  = {"no", "n", "false", "0"}
    mapped = []
    for v in s:
        if v in yes_vals:
            mapped.append("Yes")
        elif v in no_vals:
            mapped.append("No")
        else:
            mapped.append(np.nan if v in {"", "nan", "none"} else strip_quotes(v))
    return pd.Series(mapped, index=series.index, dtype="object")

@st.cache_data(show_spinner=False)
def load_cloudmart(path: str) -> pd.DataFrame:
    """
    Robust CSV loader:
      1) try normal read (utf-8-sig)
      2) if it comes back as a single column, re-read with quoting=QUOTE_NONE
         to ignore the row-level quotes, then strip quotes from headers/cells
    """
    # Attempt 1: normal
    df = pd.read_csv(path, encoding="utf-8-sig")
    if df.shape[1] == 1:
        # Entire row likely quoted -> fall back
        df = pd.read_csv(path, encoding="utf-8-sig", sep=",", engine="python",
                         quoting=csv.QUOTE_NONE, on_bad_lines="skip")
        # Strip quotes from headers & cells
        df.columns = [strip_quotes(c) for c in df.columns]
        df = df.applymap(strip_quotes)
    # Clean header artifacts
    df.columns = [clean_colname(c) for c in df.columns]
    return df

df = load_cloudmart(csv_path)

with st.expander("Columns detected (after cleaning)"):
    st.write(list(df.columns))

# Canonical mapping for expected names (in case of odd casing/spaces)
expected = {
    "accountid": "AccountID",
    "resourceid": "ResourceID",
    "service": "Service",
    "region": "Region",
    "department": "Department",
    "project": "Project",
    "environment": "Environment",
    "owner": "Owner",
    "costcenter": "CostCenter",
    "createdby": "CreatedBy",
    "monthlycostusd": "MonthlyCostUSD",
    "tagged": "Tagged",
}
keyed = {re.sub(r"\s+", "", c).lower(): c for c in df.columns}
rename_map = {}
for k, target in expected.items():
    if k in keyed:
        rename_map[keyed[k]] = target
df.rename(columns=rename_map, inplace=True)

# Normalize 'Tagged' values if present
if "Tagged" in df.columns:
    df["Tagged"] = normalize_tag_series(df["Tagged"])

# -------------------------------
# 1.1 First 5 rows
# -------------------------------
st.subheader("1.1 First 5 rows of the dataset")
st.dataframe(df.head(), use_container_width=True)

# -------------------------------
# 1.2 Missing values per column
# -------------------------------
st.subheader("1.2 Missing values per column")
missing_counts = df.isna().sum()
miss_df = missing_counts.reset_index()
miss_df.columns = ["Column", "MissingCount"]
st.dataframe(miss_df, use_container_width=True)

# -------------------------------
# 1.3 Columns sorted by most missing
# -------------------------------
st.subheader("1.3 Columns sorted by most missing")
miss_sorted = miss_df.sort_values("MissingCount", ascending=False).reset_index(drop=True)
st.dataframe(miss_sorted, use_container_width=True)

# -------------------------------
# 1.4 Tagged vs Untagged counts
# -------------------------------
st.subheader("1.4 Tagged vs Untagged resources")
if "Tagged" in df.columns:
    tag_counts = df["Tagged"].value_counts(dropna=False)
    total_resources = len(df)

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Resources", f"{total_resources:,}")
    c2.metric("Tagged (Yes)", f"{int(tag_counts.get('Yes', 0)):,}")
    c3.metric("Untagged (No)", f"{int(tag_counts.get('No', 0)):,}")

    st.write("Counts table:")
    st.dataframe(
        tag_counts.rename_axis("Tagged").reset_index(name="Count"),
        use_container_width=True
    )
else:
    st.error("Column **`Tagged`** not found after cleaning. Check the expander above.")

# -------------------------------
# 1.5 Percentage untagged
# -------------------------------
st.subheader("1.5 Percentage of untagged resources")
if "Tagged" in df.columns:
    untagged = int(df["Tagged"].value_counts().get("No", 0))
    total = len(df)
    pct = (untagged / total * 100) if total > 0 else 0.0
    st.metric("Untagged %", f"{pct:.2f}%")
    st.caption("Computed as (untagged / total) × 100")
else:
    st.info("Add/rename the `Tagged` column so it appears in the cleaned list above.")

# =========================
# Prep: ensure MonthlyCostUSD is numeric
# =========================
if "MonthlyCostUSD" in df.columns:
    # strip any stray symbols/commas and coerce to float
    df["MonthlyCostUSD"] = (
        df["MonthlyCostUSD"]
        .astype(str)
        .str.replace(r"[^0-9.\-]", "", regex=True)
        .replace("", np.nan)
        .astype(float)
    )
else:
    st.error("Column `MonthlyCostUSD` not found. Task 2 requires this column.")
    st.stop()

st.divider()
st.header("Task Set 2 – Cost Visibility")

# =========================
# 2.1 Total cost of tagged vs untagged
# =========================
st.subheader("2.1 Total cost: Tagged vs Untagged")
if "Tagged" in df.columns:
    cost_by_tag = (
        df.groupby("Tagged", dropna=False)["MonthlyCostUSD"]
        .sum()
        .reset_index()
        .sort_values("MonthlyCostUSD", ascending=False)
    )
    st.dataframe(cost_by_tag, use_container_width=True)

    total_cost = float(df["MonthlyCostUSD"].sum())
    tagged_cost = float(cost_by_tag.loc[cost_by_tag["Tagged"] == "Yes", "MonthlyCostUSD"].sum())
    untagged_cost = float(cost_by_tag.loc[cost_by_tag["Tagged"] == "No", "MonthlyCostUSD"].sum())

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Cost (USD)", f"${total_cost:,.2f}")
    c2.metric("Tagged Cost (USD)", f"${tagged_cost:,.2f}")
    c3.metric("Untagged Cost (USD)", f"${untagged_cost:,.2f}")
else:
    st.error("`Tagged` column missing — cannot compute 2.1–2.3.")

# =========================
# 2.2 % of total cost that is untagged
# =========================
st.subheader("2.2 % of total cost that is untagged")
if "Tagged" in df.columns:
    pct_untag_cost = (untagged_cost / total_cost * 100) if total_cost > 0 else 0.0
    st.metric("Untagged Cost %", f"{pct_untag_cost:.2f}%")
    st.caption("Computed as (untagged_cost / total_cost) × 100")

# =========================
# 2.3 Department with the most untagged cost
# =========================
st.subheader("2.3 Department with highest **untagged** cost")
if "Tagged" in df.columns and "Department" in df.columns:
    dept_untag = (
        df[df["Tagged"] == "No"]
        .groupby("Department", dropna=False)["MonthlyCostUSD"]
        .sum()
        .reset_index()
        .sort_values("MonthlyCostUSD", ascending=False)
    )
    st.dataframe(dept_untag, use_container_width=True)

    if not dept_untag.empty and dept_untag["MonthlyCostUSD"].max() > 0:
        top_dept = dept_untag.iloc[0]["Department"]
        top_dept_cost = dept_untag.iloc[0]["MonthlyCostUSD"]
        st.success(f"Highest untagged cost: **{top_dept or 'Unknown'}** — **${top_dept_cost:,.2f}**")
    else:
        st.info("No untagged cost by department (or all are $0).")

# =========================
# 2.4 Project with the most cost overall
# =========================
st.subheader("2.4 Project consuming the most cost (overall)")
if "Project" in df.columns:
    cost_by_project = (
        df.groupby("Project", dropna=False)["MonthlyCostUSD"]
        .sum()
        .reset_index()
        .sort_values("MonthlyCostUSD", ascending=False)
    )
    st.dataframe(cost_by_project, use_container_width=True)

    if not cost_by_project.empty:
        top_proj = cost_by_project.iloc[0]["Project"]
        top_proj_cost = cost_by_project.iloc[0]["MonthlyCostUSD"]
        st.success(f"Top project by cost: **{top_proj or 'Unknown'}** — **${top_proj_cost:,.2f}**")

# =========================
# 2.5 Prod vs Dev: cost & tagging quality
# =========================
st.subheader("2.5 Prod vs Dev — Cost & Tagging Quality")
if "Environment" in df.columns and "Tagged" in df.columns:
    # Cost by Environment
    cost_by_env = (
        df.groupby("Environment", dropna=False)["MonthlyCostUSD"]
        .sum()
        .reset_index()
        .sort_values("MonthlyCostUSD", ascending=False)
    )
    st.markdown("**Total cost by Environment**")
    st.dataframe(cost_by_env, use_container_width=True)

    # Tagging quality by Environment (counts)
    st.markdown("**Tagging quality by Environment (counts)**")
    tag_quality_counts = (
        df.groupby(["Environment", "Tagged"], dropna=False)["ResourceID"]
        .count()
        .reset_index()
        .rename(columns={"ResourceID": "Count"})
        .sort_values(["Environment", "Tagged"], ascending=[True, False])
    )
    st.dataframe(tag_quality_counts, use_container_width=True)

    # Cost by Environment & Tagged (pivot view)
    st.markdown("**Cost by Environment & Tagging**")
    env_tag_cost = (
        df.groupby(["Environment", "Tagged"], dropna=False)["MonthlyCostUSD"]
        .sum()
        .reset_index()
    )
    st.dataframe(
        env_tag_cost.pivot_table(index="Environment", columns="Tagged", values="MonthlyCostUSD", fill_value=0.0),
        use_container_width=True
    )

    # Quick highlight: Prod vs Dev specifically
    def env_total(name):
        return float(cost_by_env.loc[cost_by_env["Environment"] == name, "MonthlyCostUSD"].sum())

    prod_total = env_total("Prod")
    dev_total = env_total("Dev")

    c1, c2 = st.columns(2)
    c1.metric("Prod Total Cost", f"${prod_total:,.2f}")
    c2.metric("Dev Total Cost", f"${dev_total:,.2f}")

else:
    st.warning("Need `Environment` and `Tagged` columns to compare Prod vs Dev.")
# ==========================================
# Task Set 3 – Tagging Compliance
# ==========================================
st.divider()
st.header("Task Set 3 – Tagging Compliance")

# -------------------------------
# Choose which columns count as "tags"
# (defaults based on lab focus; you can add/remove freely)
# -------------------------------
default_tag_fields = [
    "Department", "Project", "Environment",
    "Owner", "CostCenter", "CreatedBy"
]
available_cols = [c for c in default_tag_fields if c in df.columns]
if not available_cols:
    st.error("None of the default tag fields are present in your dataset. Add columns like Department, Project, Environment, Owner, CostCenter, CreatedBy.")
    st.stop()

tag_fields = st.multiselect(
    "Which columns should count toward Tag Completeness?",
    options=[c for c in df.columns if c not in ["ResourceID", "MonthlyCostUSD"]],
    default=available_cols,
    help="Completeness Score = number of non-empty values across these fields."
)

# Helper to test non-empty (not NaN, not empty/whitespace)
def is_nonempty(x):
    if pd.isna(x): 
        return False
    if isinstance(x, str):
        return x.strip() != ""
    return True

# -------------------------------
# 3.1 Tag Completeness Score per resource
# -------------------------------
st.subheader("3.1 Tag Completeness Score (per resource)")
if tag_fields:
    score_col = "TagCompletenessScore"
    max_score = len(tag_fields)

    df[score_col] = df[tag_fields].apply(lambda row: sum(is_nonempty(v) for v in row), axis=1)
    st.caption(f"Score range: 0 to {max_score} (higher = more complete).")
    st.dataframe(
        df[["ResourceID"] + tag_fields + [score_col]].head(15),
        use_container_width=True
    )
else:
    st.warning("Pick at least one tag field to compute completeness.")

# -------------------------------
# 3.2 Top 5 resources with lowest completeness scores
# -------------------------------
st.subheader("3.2 Lowest Completeness – Top 5")
if "TagCompletenessScore" in df.columns:
    worst5 = (
        df.sort_values(["TagCompletenessScore", "MonthlyCostUSD"], ascending=[True, False])
          .head(5)
          .copy()
    )
    st.dataframe(
        worst5[["ResourceID", "Service", "Region", "MonthlyCostUSD"] + tag_fields + ["TagCompletenessScore"]],
        use_container_width=True
    )
else:
    st.info("Compute the completeness score above first.")

# -------------------------------
# 3.3 Most frequently missing tag fields
# -------------------------------
st.subheader("3.3 Most Frequently Missing Tag Fields")
if tag_fields:
    miss_stats = []
    for col in tag_fields:
        total = len(df)
        missing = (~df[col].apply(is_nonempty)).sum()
        miss_stats.append({
            "Field": col,
            "MissingCount": int(missing),
            "Missing%": round((missing / total * 100) if total > 0 else 0.0, 2)
        })
    miss_df = pd.DataFrame(miss_stats).sort_values(["MissingCount", "Field"], ascending=[False, True])
    st.dataframe(miss_df, use_container_width=True)
else:
    st.info("Pick tag fields to see missing stats.")

# -------------------------------
# 3.4 List all untagged resources and their costs
# -------------------------------
st.subheader("3.4 Untagged Resources & Costs")
if "Tagged" in df.columns:
    untagged_df = df[df["Tagged"] == "No"].copy()
    if not untagged_df.empty:
        total_untagged_cost = float(untagged_df["MonthlyCostUSD"].sum()) if "MonthlyCostUSD" in untagged_df.columns else 0.0
        c1, c2 = st.columns(2)
        c1.metric("Untagged Resource Count", f"{len(untagged_df):,}")
        c2.metric("Total Untagged Cost (USD)", f"${total_untagged_cost:,.2f}")

        display_cols = [c for c in ["ResourceID", "Service", "Region", "Department", "Project",
                                    "Environment", "Owner", "CostCenter", "CreatedBy",
                                    "MonthlyCostUSD", "Tagged", "TagCompletenessScore"]
                        if c in untagged_df.columns]
        st.dataframe(
            untagged_df.sort_values("MonthlyCostUSD", ascending=False)[display_cols],
            use_container_width=True
        )
    else:
        st.success("Nice! There are no untagged resources.")
else:
    st.error("`Tagged` column not found; cannot list untagged resources.")

# -------------------------------
# 3.5 Export untagged resources to CSV
# -------------------------------
st.subheader("3.5 Export Untagged Resources to CSV")
if "Tagged" in df.columns:
    csv_bytes = untagged_df.to_csv(index=False).encode("utf-8-sig") if not untagged_df.empty else b""
    st.download_button(
        label="⬇️ Download untagged.csv",
        data=csv_bytes,
        file_name="untagged.csv",
        mime="text/csv",
        disabled=untagged_df.empty
    )
    if untagged_df.empty:
        st.caption("Nothing to download — there are no untagged rows.")
else:
    st.info("Add a `Tagged` column to enable export.")
# ==========================================
# Task Set 4 – Visualization Dashboard
# ==========================================
st.divider()
st.header("Task Set 4 – Visualization Dashboard")

# Plotly (for pretty charts)
import plotly.express as px

# Ensure MonthlyCostUSD is numeric (in case user jumped here directly)
if "MonthlyCostUSD" in df.columns and not pd.api.types.is_numeric_dtype(df["MonthlyCostUSD"]):
    df["MonthlyCostUSD"] = (
        df["MonthlyCostUSD"]
        .astype(str)
        .str.replace(r"[^0-9.\-]", "", regex=True)
        .replace("", np.nan)
        .astype(float)
    )

# -------------------------------
# 4.5 Interactive Filters (expanded)
# -------------------------------
st.subheader("Filters")

def uniq_opts(df, col):
    if col not in df.columns: 
        return []
    return sorted(df[col].dropna().astype(str).unique())

# Build option lists
svc_opts    = uniq_opts(df, "Service")
reg_opts    = uniq_opts(df, "Region")
dept_opts   = uniq_opts(df, "Department")
env_opts    = uniq_opts(df, "Environment")
tag_opts    = uniq_opts(df, "Tagged")
proj_opts   = uniq_opts(df, "Project")
owner_opts  = uniq_opts(df, "Owner")
cc_opts     = uniq_opts(df, "CostCenter")
cb_opts     = uniq_opts(df, "CreatedBy")
acct_opts   = uniq_opts(df, "AccountID")

# Layout: 3x3 grid + Tagged
c1, c2, c3 = st.columns(3)
sel_services    = c1.multiselect("Service", svc_opts, default=svc_opts)
sel_regions     = c2.multiselect("Region", reg_opts, default=reg_opts)
sel_departments = c3.multiselect("Department", dept_opts, default=dept_opts)

c4, c5, c6 = st.columns(3)
sel_envs        = c4.multiselect("Environment", env_opts, default=env_opts)
sel_projects    = c5.multiselect("Project", proj_opts, default=proj_opts)
sel_owners      = c6.multiselect("Owner", owner_opts, default=owner_opts)

c7, c8, c9 = st.columns(3)
sel_costcenters = c7.multiselect("CostCenter", cc_opts, default=cc_opts)
sel_createdby   = c8.multiselect("CreatedBy", cb_opts, default=cb_opts)
sel_accounts    = c9.multiselect("AccountID", acct_opts, default=acct_opts)

# Solo row for Tagged (Yes/No/Unknown)
sel_tagged = st.multiselect("Tagged", tag_opts, default=tag_opts)

# Apply filters
dfv = df.copy()

def apply_in_filter(df_in, col, selected):
    """Keep rows where col ∈ selected. If column missing or no selections passed, return df_in unchanged."""
    if col not in df_in.columns or selected is None or len(selected) == 0:
        return df_in
    # Compare as strings to be robust
    s = df_in[col].astype(str)
    return df_in[s.isin([str(x) for x in selected])]

filters = [
    ("Service", sel_services),
    ("Region", sel_regions),
    ("Department", sel_departments),
    ("Environment", sel_envs),
    ("Project", sel_projects),
    ("Owner", sel_owners),
    ("CostCenter", sel_costcenters),
    ("CreatedBy", sel_createdby),
    ("AccountID", sel_accounts),
    ("Tagged", sel_tagged),
]

for col, selected in filters:
    dfv = apply_in_filter(dfv, col, selected)

st.caption(f"Showing **{len(dfv):,}** resources after filters.")

# Helper for safe label filling
def safe_fill(series, name="Unknown"):
    return series.fillna(name) if series is not None else name

# ==========================================
# 4.1 Pie chart: Tagged vs Untagged
# ==========================================
st.subheader("4.1 Tagged vs Untagged")
if "Tagged" in dfv.columns:
    pie_mode = st.radio(
        "Slice by:",
        ["Resource Count", "Total Cost (USD)"],
        horizontal=True,
        key="pie_tagged_mode"
    )
    tagged_series = safe_fill(dfv["Tagged"], "Unknown")

    if pie_mode == "Resource Count":
        counts = tagged_series.value_counts(dropna=False).reset_index()
        counts.columns = ["Tagged", "Count"]
        fig = px.pie(
            counts,
            names="Tagged",
            values="Count",
            title="Tagged vs Untagged — Resource Count",
            hole=0.35
        )
    else:
        tmp = dfv.copy()
        tmp["Tagged"] = tagged_series
        cost = tmp.groupby("Tagged", dropna=False)["MonthlyCostUSD"].sum().reset_index()
        fig = px.pie(
            cost,
            names="Tagged",
            values="MonthlyCostUSD",
            title="Tagged vs Untagged — Cost Share",
            hole=0.35
        )

    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("`Tagged` column not found; cannot plot 4.1.")

# ==========================================
# 4.2 Bar: Cost per Department by Tagging
# ==========================================
st.subheader("4.2 Cost per Department by Tagging")
if all(c in dfv.columns for c in ["Department", "Tagged", "MonthlyCostUSD"]):
    tmp = dfv.copy()
    tmp["Department"] = safe_fill(tmp["Department"])
    tmp["Tagged"] = safe_fill(tmp["Tagged"])
    dept_cost = (
        tmp.groupby(["Department", "Tagged"], dropna=False)["MonthlyCostUSD"]
        .sum()
        .reset_index()
    )
    # Sort departments by total cost for nicer ordering
    order = (
        dept_cost.groupby("Department")["MonthlyCostUSD"].sum()
        .sort_values(ascending=False).index.tolist()
    )
    fig = px.bar(
        dept_cost,
        x="Department",
        y="MonthlyCostUSD",
        color="Tagged",
        category_orders={"Department": order},
        barmode="group",
        title="Cost by Department (Grouped by Tagging)"
    )
    fig.update_layout(xaxis_title="", yaxis_title="USD")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Need `Department`, `Tagged`, `MonthlyCostUSD` to plot 4.2.")

# ==========================================
# 4.3 Horizontal bar: Total cost per Service
# ==========================================
st.subheader("4.3 Total Cost per Service")
if all(c in dfv.columns for c in ["Service", "MonthlyCostUSD"]):
    tmp = dfv.copy()
    tmp["Service"] = safe_fill(tmp["Service"])
    svc_cost = (
        tmp.groupby("Service", dropna=False)["MonthlyCostUSD"]
        .sum()
        .reset_index()
        .sort_values("MonthlyCostUSD", ascending=True)  # ascending for clean horizontal bars
    )
    fig = px.bar(
        svc_cost,
        x="MonthlyCostUSD",
        y="Service",
        orientation="h",
        title="Total Cost by Service"
    )
    fig.update_layout(xaxis_title="USD", yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Need `Service` and `MonthlyCostUSD` to plot 4.3.")

# ==========================================
# 4.4 Environment view: Cost & Tagging
# ==========================================
st.subheader("4.4 Cost by Environment")
if "Environment" in dfv.columns and "MonthlyCostUSD" in dfv.columns:
    env_view = st.radio("View as:", ["Pie (Cost Share)", "Bar (Stacked/Grouped)"], horizontal=True, key="env_view")
    tmp = dfv.copy()
    tmp["Environment"] = safe_fill(tmp["Environment"])

    if env_view == "Pie (Cost Share)":
        env_cost = tmp.groupby("Environment", dropna=False)["MonthlyCostUSD"].sum().reset_index()
        fig = px.pie(
            env_cost,
            names="Environment",
            values="MonthlyCostUSD",
            title="Environment Cost Share",
            hole=0.35
        )
        st.plotly_chart(fig, use_container_width=True)

    else:
        if "Tagged" in tmp.columns:
            tmp["Tagged"] = safe_fill(tmp["Tagged"])
            env_tag_cost = (
                tmp.groupby(["Environment", "Tagged"], dropna=False)["MonthlyCostUSD"]
                .sum()
                .reset_index()
            )
            # Choose stacked vs grouped
            stack_mode = st.radio(
                "Bar mode:",
                ["Stacked", "Grouped"],
                horizontal=True,
                key="env_bar_mode"
            )
            bmode = "relative" if stack_mode == "Stacked" else "group"
            fig = px.bar(
                env_tag_cost,
                x="Environment",
                y="MonthlyCostUSD",
                color="Tagged",
                barmode=bmode,
                title=f"Cost by Environment & Tagging ({stack_mode})"
            )
            fig.update_layout(xaxis_title="", yaxis_title="USD")
            st.plotly_chart(fig, use_container_width=True)
        else:
            # Fallback: simple bar by environment
            env_cost = tmp.groupby("Environment", dropna=False)["MonthlyCostUSD"].sum().reset_index()
            fig = px.bar(
                env_cost,
                x="Environment",
                y="MonthlyCostUSD",
                title="Cost by Environment"
            )
            fig.update_layout(xaxis_title="", yaxis_title="USD")
            st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Need `Environment` and `MonthlyCostUSD` for 4.4.")
# ==========================================
# Task Set 5 – Tag Remediation Workflow
# ==========================================
st.divider()
st.header("Task Set 5 – Tag Remediation Workflow")

# --- Controls ---
st.subheader("5.1 Choose tag fields to remediate")
default_tag_fields = ["Department", "Project", "Environment", "Owner", "CostCenter", "CreatedBy"]
present_tag_fields = [c for c in default_tag_fields if c in df.columns]

if not present_tag_fields:
    st.error("No standard tag fields found. Please include at least one of: "
             "`Department, Project, Environment, Owner, CostCenter, CreatedBy`.")
    st.stop()

edit_fields = st.multiselect(
    "Fields to edit (remediate):",
    options=present_tag_fields,
    default=present_tag_fields,
    help="These columns will be editable in the remediation table."
)

# Reuse the completeness helper from Task 3 (inline for safety)
def is_nonempty(x):
    if pd.isna(x):
        return False
    if isinstance(x, str):
        return x.strip() != ""
    return True

# Compute a completeness score on current df for baseline
score_cols = edit_fields  # define completeness over the chosen edit fields
df["TagCompletenessScore"] = df[score_cols].apply(lambda row: sum(is_nonempty(v) for v in row), axis=1)

# --- Select rows to remediate ---
st.subheader("5.2 Edit missing/untagged rows")
only_missing_toggle = st.toggle("Show only rows with any missing selected tag fields", value=True)
only_untagged_toggle = st.toggle("Show only rows where Tagged == 'No'", value=True)

work_df = df.copy()
if only_missing_toggle:
    missing_mask = ~work_df[score_cols].applymap(is_nonempty).all(axis=1)
    work_df = work_df[missing_mask]
if only_untagged_toggle and "Tagged" in work_df.columns:
    work_df = work_df[work_df["Tagged"] == "No"]

# Small safety: pick display columns
display_cols = [c for c in [
    "ResourceID", "AccountID", "Service", "Region",
    "Department", "Project", "Environment", "Owner", "CostCenter", "CreatedBy",
    "MonthlyCostUSD", "Tagged", "TagCompletenessScore"
] if c in work_df.columns]

st.caption(f"Editing **{len(work_df):,}** rows. Tip: you can multi-edit by copy/paste down a column.")

# Column config: lock non-tag columns, allow editing in tag fields (+ optionally Tagged if you want)
disabled_cols = [c for c in display_cols if c not in (set(edit_fields) | {"Tagged"}) and c != "TagCompletenessScore"]
col_cfg = {c: st.column_config.TextColumn(disabled=True) for c in disabled_cols}
col_cfg.update({c: st.column_config.TextColumn(help="Enter a non-empty value") for c in edit_fields})
if "Tagged" in display_cols:
    col_cfg["Tagged"] = st.column_config.SelectboxColumn(options=["Yes", "No"], help="Optional: you can flip to 'Yes' after fixing tags")

edited_df = st.data_editor(
    work_df[display_cols],
    key="remediation_table",
    use_container_width=True,
    num_rows="fixed",
    hide_index=True,
    column_config=col_cfg
)

# --- Apply edits back to the full df ---
st.subheader("5.3 Apply remediation & compare before/after")
auto_tag = st.checkbox(
    "Auto-mark row as Tagged=Yes when ALL selected fields are filled",
    value=True,
    help="If enabled, any row where every chosen tag field is non-empty will be set to Tagged='Yes' automatically."
)

# Use ResourceID as the merge key if present, else fall back to index
merge_key = "ResourceID" if "ResourceID" in df.columns else None
if merge_key is None:
    st.warning("`ResourceID` not found; edits will be applied by row order only (be careful if you re-filter).")

df_before = df.copy()

def apply_edits(df_full, df_edits, key, editable_cols, auto_tag_on):
    df_after = df_full.copy()
    if key and key in df_edits.columns and key in df_after.columns:
        # Align on ResourceID
        patch = df_edits[[key] + [c for c in editable_cols if c in df_edits.columns]].copy()
        df_after = df_after.merge(patch, on=key, how="left", suffixes=("", "__edit"))
        # For each editable column, prefer edited value if present
        for c in editable_cols:
            ec = f"{c}__edit"
            if ec in df_after.columns:
                df_after[c] = np.where(df_after[ec].notna() & (df_after[ec].astype(str) != ""), df_after[ec], df_after[c])
                df_after.drop(columns=[ec], inplace=True, errors="ignore")
    else:
        # Fallback: index-aligned update (works only if order didn’t change)
        try:
            df_after.loc[edited_df.index, editable_cols] = edited_df[editable_cols].values
        except Exception:
            st.error("Could not apply edits by index. Ensure ResourceID exists for reliable merging.")
    # Auto-tagging rule
    if auto_tag_on and "Tagged" in df_after.columns:
        all_filled = df_after[editable_cols].applymap(is_nonempty).all(axis=1)
        df_after.loc[all_filled, "Tagged"] = "Yes"
    # Recompute completeness
    df_after["TagCompletenessScore"] = df_after[score_cols].apply(lambda row: sum(is_nonempty(v) for v in row), axis=1)
    return df_after

editable_cols_total = list(set(edit_fields + (["Tagged"] if "Tagged" in edited_df.columns else [])))
df_after = apply_edits(df_before, edited_df, merge_key, editable_cols_total, auto_tag)

# --- Metrics: before vs after ---
def safe_num(s):
    try:
        return float(s)
    except Exception:
        return 0.0

if "MonthlyCostUSD" in df_after.columns and not pd.api.types.is_numeric_dtype(df_after["MonthlyCostUSD"]):
    df_after["MonthlyCostUSD"] = (
        df_after["MonthlyCostUSD"].astype(str)
        .str.replace(r"[^0-9.\-]", "", regex=True)
        .replace("", np.nan)
        .astype(float)
    )

def tag_cost_stats(frame):
    total_cost = float(frame["MonthlyCostUSD"].sum()) if "MonthlyCostUSD" in frame.columns else 0.0
    if "Tagged" in frame.columns:
        untag_cost = float(frame.loc[frame["Tagged"] == "No", "MonthlyCostUSD"].sum())
        untag_cnt  = int((frame["Tagged"] == "No").sum())
    else:
        untag_cost, untag_cnt = 0.0, 0
    untag_pct = (untag_cnt / len(frame) * 100) if len(frame) else 0.0
    untag_cost_pct = (untag_cost / total_cost * 100) if total_cost else 0.0
    avg_completeness = float(frame["TagCompletenessScore"].mean()) if "TagCompletenessScore" in frame.columns else 0.0
    return total_cost, untag_cost, untag_cost_pct, untag_cnt, untag_pct, avg_completeness

b_total_cost, b_untag_cost, b_untag_cost_pct, b_untag_cnt, b_untag_pct, b_avg_comp = tag_cost_stats(df_before)
a_total_cost, a_untag_cost, a_untag_cost_pct, a_untag_cnt, a_untag_pct, a_avg_comp = tag_cost_stats(df_after)

c1, c2, c3 = st.columns(3)
c1.metric("Untagged % (resources)", f"{a_untag_pct:.2f}%", f"{a_untag_pct - b_untag_pct:+.2f} pp")
c2.metric("Untagged Cost %", f"{a_untag_cost_pct:.2f}%", f"{a_untag_cost_pct - b_untag_cost_pct:+.2f} pp")
c3.metric("Avg Completeness (fields)", f"{a_avg_comp:.2f}", f"{a_avg_comp - b_avg_comp:+.2f}")

c4, c5 = st.columns(2)
c4.metric("Untagged Cost (USD)", f"${a_untag_cost:,.2f}", f"${a_untag_cost - b_untag_cost:,.2f}")
c5.metric("Untagged Resource Count", f"{a_untag_cnt:,}", f"{a_untag_cnt - b_untag_cnt:+,}")

st.caption("Metrics compare **after** edits vs **before** edits (delta shown).")

# --- Preview: rows that changed (for auditability) ---
st.subheader("5.4 Rows changed (audit preview)")
if merge_key:
    # Find rows whose chosen fields changed
    merged_chk = df_before[[merge_key] + edit_fields].merge(
        df_after[[merge_key] + edit_fields],
        on=merge_key, suffixes=("_before", "_after")
    )
    changed_mask = False
    for col in edit_fields:
        changed_mask = changed_mask | (merged_chk[f"{col}_before"].astype(str).fillna("") != merged_chk[f"{col}_after"].astype(str).fillna(""))
    changed_ids = merged_chk.loc[changed_mask, merge_key].tolist()
    changed_rows = df_after[df_after[merge_key].isin(changed_ids)]
else:
    # Fallback: show the edited table
    changed_rows = edited_df

if not changed_rows.empty:
    st.dataframe(
        changed_rows[[c for c in display_cols if c in changed_rows.columns]],
        use_container_width=True
    )
else:
    st.info("No changes detected yet. Edit values above to see them here.")

# --- Downloads ---
st.subheader("5.5 Download datasets")
col_dl1, col_dl2, col_dl3 = st.columns(3)

orig_csv = df_before.to_csv(index=False).encode("utf-8-sig")
col_dl1.download_button("⬇️ Download original.csv", data=orig_csv, file_name="original.csv", mime="text/csv")

rem_csv = df_after.to_csv(index=False).encode("utf-8-sig")
col_dl2.download_button("⬇️ Download remediated.csv", data=rem_csv, file_name="remediated.csv", mime="text/csv")

if "Tagged" in df_after.columns:
    untag_after = df_after[df_after["Tagged"] == "No"]
    untag_csv = untag_after.to_csv(index=False).encode("utf-8-sig")
    col_dl3.download_button(
        "⬇️ Download untagged_after.csv",
        data=untag_csv,
        file_name="untagged_after.csv",
        mime="text/csv",
        disabled=untag_after.empty
    )
    if untag_after.empty:
        st.caption("No untagged rows remain — great job!")
else:
    st.caption("`Tagged` column not present — skipping untagged_after export.")
