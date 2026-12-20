# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "altair==6.4.0",
#     "marimo>=0.26.1",
#     "matplotlib==3.11.2",
#     "numpy==2.5.5",
#     "pandas==3.1.2",
#     "pingouin==0.7.0",
#     "scipy==1.18.1",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", layout_file="layouts/open_analysis.grid.json")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import numpy as np
    import altair as alt
    import matplotlib.pyplot as plt

    return alt, mo, np, pd


@app.cell
def _(pd):
    sheet_id = "1BGa1HIniFjG_mCuowU5Y5XW9VsoZc60y"
    gid = "287743762"

    url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid}"

    df = pd.read_csv(url)
    return (df,)


@app.cell
def _(df):
    reason_map = {
        0: "Unspecified / No reason",
        1: "Certain infectious and parasitic diseases",
        2: "Neoplasms",
        3: "Diseases of the blood and blood-forming organs and certain disorders involving the immune mechanism",
        4: "Endocrine, nutritional and metabolic diseases",
        5: "Mental and behavioural disorders",
        6: "Diseases of the nervous system",
        7: "Diseases of the eye and adnexa",
        8: "Diseases of the ear and mastoid process",
        9: "Diseases of the circulatory system",
        10: "Diseases of the respiratory system",
        11: "Diseases of the digestive system",
        12: "Diseases of the skin and subcutaneous tissue",
        13: "Diseases of the musculoskeletal system and connective tissue",
        14: "Diseases of the genitourinary system",
        15: "Pregnancy, childbirth and the puerperium",
        16: "Certain conditions originating in the perinatal period",
        17: "Congenital malformations, deformations and chromosomal abnormalities",
        18: "Symptoms, signs and abnormal clinical and laboratory findings, not elsewhere classified",
        19: "Injury, poisoning and certain other consequences of external causes",
        20: "External causes of morbidity and mortality",
        21: "Factors influencing health status and contact with health services",
        22: "Patient follow-up",
        23: "Medical consultation",
        24: "Blood donation",
        25: "Laboratory examination",
        26: "Unjustified absence",
        27: "Physiotherapy",
        28: "Dental consultation",
    }

    reason_group_map = {
        1: "Acute_Injury_Infection",
        10: "Acute_Injury_Infection",
        11: "Acute_Injury_Infection",
        18: "Acute_Injury_Infection",
        19: "Acute_Injury_Infection",
        15: "Pregnancy_Care",
        21: "Admin_Medical_Visit",
        22: "Admin_Medical_Visit",
        23: "Admin_Medical_Visit",
        24: "Admin_Medical_Visit",
        25: "Admin_Medical_Visit",
        27: "Admin_Medical_Visit",
        26: "Unjustified_Absence",
        0: "Missing_Or_Zero",
        28: "Admin_Medical_Visit",
    }

    df["Reason for absence name"] = df["Reason for absence"].map(reason_map)

    df["reason_group"] = (
        df["Reason for absence"]
        .map(reason_group_map)
        .fillna("Chronic_Systemic")
    )


@app.cell
def _(df, pd):
    import pingouin as pg
    # 1. 依 ID 彙總成每位員工一列
    df_emp = (
        df.assign(
            **{
                "Transportation expense": pd.to_numeric(
                    df["Transportation expense"], errors="coerce"
                )
            }
        )
        .groupby("ID", as_index=False)
        .agg(
            absence_count=("Absenteeism time in hours", "count"),
            transport_expense=("Transportation expense", "first"),
        )
        .dropna(subset=["transport_expense", "absence_count"])
    )

    # 2. 檢查同一個 ID 是否真的只有一種交通費
    nunique_check = df.groupby("ID")["Transportation expense"].nunique().max()

    # 3. 方法 A：Spearman 相關（保留連續資訊，推薦主線）
    res_spearman = pg.corr(
        df_emp["transport_expense"],
        df_emp["absence_count"],
        method="spearman",
    )

    r_val = float(res_spearman["r"].iloc[0])
    p_val = float(res_spearman["p_val"].iloc[0])
    ci_low, ci_high = res_spearman["CI95"].iloc[0]
    n_val = int(res_spearman["n"].iloc[0])
    power_val = float(res_spearman["power"].iloc[0])
    return ci_high, ci_low, n_val, p_val, power_val, r_val, res_spearman


@app.cell
def _(alt, df):
    hours_counts = (
        df["Absenteeism time in hours"]
        .value_counts()
        .sort_index()
        .rename_axis("hours")
        .reset_index(name="count")
    )

    hours_bar = (
        alt.Chart(hours_counts)
        .mark_bar()
        .encode(
            x=alt.X("hours:O", title="Absenteeism time in hours"),
            y=alt.Y("count:Q", title="Count"),
            tooltip=["hours:O", "count:Q"],
        )
        .properties(
            title="Distribution of Absenteeism Time in Hours",
            width=560,
            height=300,
        )
    )
    return (hours_bar,)


@app.cell
def _(alt, df):
    id_hours = (
        df.groupby("ID")["Absenteeism time in hours"]
        .sum()
        .sort_values(ascending=False)
    )
    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X(
                "ID:O",
                sort="-y",  # 依 y 值由高到低排序；若想照 ID 編號排可改為 "ascending"
                title="ID",
            ),
            y=alt.Y(
                "sum(Absenteeism time in hours):Q",  # 若想改看平均可改為 "mean(...):Q"
                title="Total Absenteeism Time in Hours",
            ),
            tooltip=["ID:O", "sum(Absenteeism time in hours):Q"],
        )
        .properties(
            width=700,
            height=350,
            title="Total Absenteeism Time by ID",
        )
    )
    return (chart,)


@app.cell
def _(alt, df):

    # 1. 選取數值欄位並計算相關係數矩陣（可依需求改用 method="spearman"）
    corr_matrix = df.select_dtypes(include="number").corr(method="pearson")

    # 2. 轉為 Altair 需要的長格式（Variable 1, Variable 2, correlation）
    corr_df = (
        corr_matrix.reset_index()
        .melt(id_vars="index", var_name="Variable_2", value_name="correlation")
        .rename(columns={"index": "Variable_1"})
    )

    # 3. 畫 Correlation Heatmap
    base = alt.Chart(corr_df).encode(
        x=alt.X("Variable_1:O", title=None),
        y=alt.Y("Variable_2:O", title=None),
    )

    heatmap = base.mark_rect().encode(
        color=alt.Color(
            "correlation:Q",
            scale=alt.Scale(domain=[-1, 0, 1], scheme="redblue", reverse=True),
            title="Correlation",
        ),
        tooltip=[
            alt.Tooltip("Variable_1:O", title="Var 1"),
            alt.Tooltip("Variable_2:O", title="Var 2"),
            alt.Tooltip("correlation:Q", format=".2f", title="Corr"),
        ],
    )

    # 若欄位數量不多（例如 15 欄以內），可加上數值文字標註；欄位太多時建議拿掉這層避免重疊
    labels = base.mark_text(size=10).encode(
        text=alt.Text("correlation:Q", format=".2f"),
        color=alt.condition(
            "abs(datum.correlation) > 0.5",
            alt.value("white"),
            alt.value("black"),
        ),
    )

    chart3 = (heatmap + labels).properties(
        width=600,
        height=600,
        title="Correlation Heatmap",
    )
    return (chart3,)


@app.cell
def _(df, np):
    corr_matrix2 = df.select_dtypes(include="number").corr(method="spearman")
    upper2 = corr_matrix2.where(np.triu(np.ones(corr_matrix2.shape), k=1).astype(bool))

    corr_over_06 = (
        upper2.stack()
        .reset_index()
        .rename(columns={"level_0": "Var_1", "level_1": "Var_2", 0: "corr"})
    )
    corr_over_06 = (
        corr_over_06[corr_over_06["corr"].abs() > 0.6]
        .assign(abs_corr=lambda d: d["corr"].abs())
        .sort_values("abs_corr", ascending=False)
        .drop(columns="abs_corr")
        .reset_index(drop=True)
    )
    return (corr_over_06,)


@app.cell
def _(df, pd):

    from scipy.stats import mannwhitneyu

    df_clean = df.copy()
    df_clean.columns = [c.strip() for c in df_clean.columns]
    df_clean["Absenteeism time in hours"] = pd.to_numeric(
        df_clean["Absenteeism time in hours"], errors="coerce"
    )

    # 檢查每位員工的 Social drinker 是否一致
    max_drink_types = (
        df_clean.groupby("ID")["Social drinker"].nunique(dropna=False).max()
    )

    emp_stats_drinker = (
        df_clean.dropna(subset=["Social drinker", "Absenteeism time in hours"])
        .groupby("ID", as_index=False)
        .agg(
            social_drinker=("Social drinker", "first"),
            absence_count=("Absenteeism time in hours", "count"),
            positive_count=(
                "Absenteeism time in hours",
                lambda s: (s > 0).sum(),
            ),
            total_hours=("Absenteeism time in hours", "sum"),
            mean_hours=("Absenteeism time in hours", "mean"),
        )
    )

    drinkers_df = emp_stats_drinker[emp_stats_drinker["social_drinker"] == 1]
    non_drinkers_df = emp_stats_drinker[emp_stats_drinker["social_drinker"] == 0]

    drinker_results = []
    for metric_name in ["absence_count", "positive_count", "total_hours", "mean_hours"]:
        u_stat_d, p_val_d = mannwhitneyu(
            drinkers_df[metric_name],
            non_drinkers_df[metric_name],
            alternative="two-sided",
        )
        drinker_results.append(
            {
                "metric": metric_name,
                "n_drinker": len(drinkers_df),
                "n_non_drinker": len(non_drinkers_df),
                "drinker_median": drinkers_df[metric_name].median(),
                "non_drinker_median": non_drinkers_df[metric_name].median(),
                "u_stat": u_stat_d,
                "p_value": p_val_d,
            }
        )

    drinker_summary = pd.DataFrame(drinker_results)

    return drinker_summary, mannwhitneyu


@app.cell
def _(df, kruskal, pd):
    df_abs_edu = df[df["Absenteeism time in hours"] > 0]

    emp_stats_edu = (
        df_abs_edu.groupby(["ID", "Education"])
        .agg(
            absence_count=("Absenteeism time in hours", "count"),
            total_hours=("Absenteeism time in hours", "sum"),
            mean_hours=("Absenteeism time in hours", "mean"),
        )
        .reset_index()
    )

    edu_levels = sorted(emp_stats_edu["Education"].dropna().unique())
    edu_counts = emp_stats_edu.groupby("Education")["ID"].nunique().to_dict()

    education_results = []
    for metric_edu in ["absence_count", "total_hours", "mean_hours"]:
        groups_edu = [
            emp_stats_edu.loc[emp_stats_edu["Education"] == lvl, metric_edu]
            for lvl in edu_levels
        ]
        h_stat_e, p_val_e = kruskal(*groups_edu)

        row_edu = {
            "metric": metric_edu,
            "n_groups": len(edu_levels),
            "h_stat": h_stat_e,
            "p_value": p_val_e,
        }
        for lvl in edu_levels:
            med_val = emp_stats_edu.loc[emp_stats_edu["Education"] == lvl, metric_edu].median()
            row_edu[f"edu_{lvl}_median"] = med_val

        education_results.append(row_edu)

    education_summary = pd.DataFrame(education_results)


@app.cell
def _(df, pd):

    from scipy.stats import kruskal, pearsonr, spearmanr

    wl_col = "Work load Average/day " if "Work load Average/day " in df.columns else "Work load Average/day"
    hours_col = "Absenteeism time in hours"

    df_wl = df[df[hours_col] > 0].copy()
    df_wl[wl_col] = pd.to_numeric(
        df_wl[wl_col].astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )
    df_wl[hours_col] = pd.to_numeric(df_wl[hours_col], errors="coerce")
    df_wl = df_wl.dropna(subset=[wl_col, hours_col])

    # 1. Correlation (row level)
    rho_wl, p_spear_wl = spearmanr(df_wl[wl_col], df_wl[hours_col])
    r_wl, p_pear_wl = pearsonr(df_wl[wl_col], df_wl[hours_col])

    # 2. Correlation (employee ID level)
    emp_wl = df_wl.groupby("ID", as_index=False).agg(
        avg_workload=(wl_col, "mean"),
        absence_count=(hours_col, "count"),
        total_hours=(hours_col, "sum"),
        mean_hours=(hours_col, "mean"),
    )

    wl_corr_rows = [
        {
            "level": "row_level (hours)",
            "n": len(df_wl),
            "spearman_r": rho_wl,
            "spearman_p": p_spear_wl,
            "pearson_r": r_wl,
            "pearson_p": p_pear_wl,
        }
    ]
    for m_wl in ["absence_count", "total_hours", "mean_hours"]:
        sr, sp = spearmanr(emp_wl["avg_workload"], emp_wl[m_wl])
        pr, pp = pearsonr(emp_wl["avg_workload"], emp_wl[m_wl])
        wl_corr_rows.append(
            {
                "level": f"id_level ({m_wl})",
                "n": len(emp_wl),
                "spearman_r": sr,
                "spearman_p": sp,
                "pearson_r": pr,
                "pearson_p": pp,
            }
        )

    wl_corr_summary = pd.DataFrame(wl_corr_rows)

    return kruskal, wl_corr_summary


@app.cell
def _(
    chart,
    chart3,
    ci_high,
    ci_low,
    corr_over_06,
    df,
    drinker_summary,
    hours_bar,
    mo,
    n_val,
    p_val,
    power_val,
    r_val,
    res_spearman,
    wl_corr_summary,
):
    page_1 = mo.vstack(
        [
            mo.md("### Overview"),
            mo.hstack(
                [
                    mo.vstack([mo.md("**Reason Group**"), df["reason_group"].value_counts()]),
                    mo.vstack(
                        [
                            mo.md("**Top Reasons**"),
                            df["Reason for absence name"].value_counts().head(),
                        ]
                    ),
                ],
                justify="space-between",
            ),
            mo.hstack([hours_bar, chart], justify="space-between"),
        ]
    )

    page_2 = mo.vstack(
        [
            mo.md("### Correlations"),
            chart3,
            corr_over_06,
        ]
    )

    transport_hyp = mo.accordion(
        {
            "Q: Are employees absent because of transportation expenses?": mo.vstack(
                [
                    mo.md("**Spearman correlation (employee level)**"),
                    res_spearman,
                    mo.md(
                        f"""
                        **Hypothesis Testing (Spearman Correlation: Employee Level)**
                        * **$H_0$ (Null Hypothesis):** There is no monotonic correlation between `Transportation expense` and `absence_count` at the employee level ($\\rho = 0$).
                        * **$H_1$ (Alternative Hypothesis):** There is a statistically significant monotonic correlation between `Transportation expense` and `absence_count` at the employee level ($\\rho \\neq 0$).

                        **Interpretation:** Fail to reject the null hypothesis ($n = {n_val}$, $r = {r_val:.3f}$, 95% CI $[{ci_low:.2f}, {ci_high:.2f}]$, $p = {p_val:.3f}$, $\\text{{power}} = {power_val:.3f}$).
                        """
                    ),
                ]
            )
        }
    )

    drink_hyp = mo.accordion(
        {
            "Q: Is drinking associated with absenteeism?": mo.vstack(
                [
                    drinker_summary,
                    mo.md(
                        """
                        **Hypothesis Testing (Mann-Whitney U Test: Drinker vs. Non-drinker)**
                        * **$H_0$ (Null Hypothesis):** There is no difference in the distributions of absenteeism metrics (`absence_count`, `positive_count`, `total_hours`, `mean_hours`) between drinkers and non-drinkers.
                        * **$H_1$ (Alternative Hypothesis):** There is a difference in the distributions of at least one absenteeism metric (`absence_count`, `positive_count`, `total_hours`, `mean_hours`) between drinkers and non-drinkers.

                        **Interpretation:** Across all four metrics ($n = 18$ per group), all $p$-values are above $0.05$ (`0.751`, `0.692`, `0.367`, `0.154`), so there is insufficient evidence to reject $H_0$ despite higher raw medians among drinkers.
                        """
                    ),
                ]
            )
        }
    )

    workload_hyp = mo.accordion(
        {
            "Q: Is workload associated with absenteeism?": mo.vstack(
                [
                    wl_corr_summary,
                    mo.md(
                        """
                        **Hypothesis Testing (Pearson & Spearman Correlation)**
                        * **$H_0$ (Null Hypothesis):** There is no linear (Pearson $r = 0$) or monotonic (Spearman $\\rho = 0$) correlation between workload and absenteeism.
                        * **$H_1$ (Alternative Hypothesis):** There is a statistically significant linear (Pearson $r \\neq 0$) or monotonic (Spearman $\\rho \\neq 0$) correlation between workload and absenteeism.

                        **Interpretation:** Across both the row-level records and employee-level aggregations (`absence_count`, `total_hours`, `mean_hours`), correlation coefficients are close to zero with non-significant $p$-values, so there is insufficient evidence to reject $H_0$.
                        """
                    ),
                ]
            )
        }
    )

    page_3 = mo.vstack(
        [
            mo.md("### Hypothesis Tests"),
            transport_hyp,
            drink_hyp,
            workload_hyp,
        ]
    )
    return page_1, page_2, page_3


@app.cell
def _(df):
    df1 = df.copy()
    return (df1,)


@app.cell
def _(df1):
    # Check missing values and completely duplicated records
    print("Missing values:\n", df1.isnull().sum())
    print("\nDuplicate records:", df1.duplicated().sum())


@app.cell
def _(df1):
    # Remove unwanted spaces from the beginning and end of column names
    df1.columns = df1.columns.str.strip()


@app.cell
def _(df1):
    # Inspect workload values and check the categories used in our analysis
    print("Workload values:", df1['Work load Average/day'].unique())
    print("\nWorking days:", sorted(df1['Day of the week'].unique()))
    print("Months:", sorted(df1['Month of absence'].unique()))
    print("Seasons:", sorted(df1['Seasons'].unique()))

    # Check the distribution and range of absence duration
    print("\nAbsence duration:\n", df1['Absenteeism time in hours'].describe())


@app.cell
def _(df1):
    # Summarise how many duplicate records exist for each employee
    df1[df1.duplicated(keep=False)].groupby('ID').size()


@app.cell
def _(df1, pd):
    # Convert workload values to numeric and round to 2 decimal places
    df1['Work load Average/day'] = pd.to_numeric(
        df1['Work load Average/day'].astype(str).str.replace(',', '.', regex=False),
        errors='coerce'
    ).round(2)


@app.cell
def _(df1):
    # Count zero, negative and unusually high absence durations
    print("Zero-hour records:", (df1['Absenteeism time in hours'] == 0).sum())
    print("Negative-hour records:", (df1['Absenteeism time in hours'] < 0).sum())
    print("Records above 40 hours:", (df1['Absenteeism time in hours'] > 40).sum())

    # Display the largest absence durations
    print("\nHighest absence durations:")
    print(df1['Absenteeism time in hours'].nlargest(10).to_list())


@app.cell
def _(df1):
    # Identify the frequency of absence reasons among zero-hour records
    df1.loc[df1['Absenteeism time in hours'] == 0,
            'Reason for absence'].value_counts()


@app.cell
def _(df1):
    # Check the unique categories and number of records in each group
    for col in ['Day of the week', 'Month of absence', 'Seasons']:
        print(df1[col].value_counts().sort_index())


@app.cell
def _(mo):
    # Create a dropdown to select the time category
    frequency_dropdown = mo.ui.dropdown(
        options=["Working Days", "Months", "Seasons"],
        value="Working Days",
        label="Select category"
    )

    frequency_dropdown
    return (frequency_dropdown,)


@app.cell(hide_code=True)
def _(alt, df1, frequency_dropdown):
    # Select the corresponding time variable
    category = {
        "Working Days": "Day of the week",
        "Months": "Month of absence",
        "Seasons": "Seasons"
    }[frequency_dropdown.value]

    # Define readable labels for each time category
    time_labels = {
        "Day of the week": {
            2: "Monday", 3: "Tuesday", 4: "Wednesday",
            5: "Thursday", 6: "Friday"
        },
        "Month of absence": {
            1: "January", 2: "February", 3: "March",
            4: "April", 5: "May", 6: "June",
            7: "July", 8: "August", 9: "September",
            10: "October", 11: "November", 12: "December"
        },
        "Seasons": {
            1: "Summer", 2: "Autumn", 3: "Winter", 4: "Spring"
        }
    }

    # Exclude month code 0 only from the monthly frequency chart
    chart_df = df1.copy()
    if category == "Month of absence":
        chart_df = chart_df[chart_df[category] != 0]

    # Count absence records for each time category
    chart_data = chart_df.groupby(category).size().reset_index(name="Absence Count")

    # Replace numerical codes with readable time labels
    chart_data["Time Category"] = chart_data[category].map(time_labels[category])

    # Create the Altair bar chart
    alt.Chart(chart_data).mark_bar().encode(
        x=alt.X("Time Category:N", title=frequency_dropdown.value, sort=None),
        y=alt.Y("Absence Count:Q", title="Number of Absence Records"),
        tooltip=["Time Category", "Absence Count"]
    ).properties(
        title=f"Absence Frequency by {frequency_dropdown.value}",
        width=600,
        height=350
    )
    return (time_labels,)


@app.cell(hide_code=True)
def _(alt, df1, frequency_dropdown, time_labels):
    # Select the time category using the existing dropdown
    duration_category = {
        "Working Days": "Day of the week",
        "Months": "Month of absence",
        "Seasons": "Seasons"
    }[frequency_dropdown.value]

    # Define the chronological order of categories
    time_order = {
        "Working Days": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"],
        "Months": [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December"
        ],
        "Seasons": ["Summer", "Autumn", "Winter", "Spring"]
    }

    # Exclude unspecified month records
    duration_df = df1.copy()
    if duration_category == "Month of absence":
        duration_df = duration_df[duration_df[duration_category] != 0]

    # Convert numerical codes into readable labels
    duration_df["Time Category"] = duration_df[duration_category].map(
        time_labels[duration_category]
    )

    # Create the box plot in chronological order
    alt.Chart(duration_df).mark_boxplot().encode(
        x=alt.X(
            "Time Category:N",
            title=frequency_dropdown.value,
            sort=time_order[frequency_dropdown.value]
        ),
        y=alt.Y(
            "Absenteeism time in hours:Q",
            title="Absenteeism Duration (Hours)"
        ),
        tooltip=["Time Category", "Absenteeism time in hours"]
    ).properties(
        title=f"Absenteeism Duration by {frequency_dropdown.value}",
        width=650,
        height=350
    )


@app.cell
def _(df1, frequency_dropdown, time_labels):
    # Select the time category
    summary_category = {
        "Working Days": "Day of the week",
        "Months": "Month of absence",
        "Seasons": "Seasons"
    }[frequency_dropdown.value]

    # Exclude unspecified month records from the monthly analysis
    summary_df = df1.copy()
    if summary_category == "Month of absence":
        summary_df = summary_df[summary_df[summary_category] != 0]

    # Calculate frequency and duration statistics
    duration_summary = (
        summary_df.groupby(summary_category)["Absenteeism time in hours"]
        .agg(
            Absence_Count="count",
            Total_Hours="sum",
            Mean_Hours="mean",
            Median_Hours="median"
        )
        .reset_index()
    )

    # Convert numerical codes into readable time labels
    duration_summary["Time Category"] = duration_summary[summary_category].map(
        time_labels[summary_category]
    )

    # Display the summary in chronological order
    duration_summary = duration_summary[
        ["Time Category", "Absence_Count", "Total_Hours", "Mean_Hours", "Median_Hours"]
    ]

    duration_summary.round(2)


@app.cell
def _(alt, df1):
    # Create a histogram to examine the distribution of absence hours
    alt.Chart(df1).mark_bar().encode(
        x=alt.X(
            "Absenteeism time in hours:Q",
            bin=alt.Bin(maxbins=30),
            title="Absenteeism Duration (Hours)"
        ),
        y=alt.Y(
            "count():Q",
            title="Number of Absence Records"
        ),
        tooltip=["count():Q"]
    ).properties(
        title="Distribution of Employee Absenteeism Duration",
        width=650,
        height=350
    )


@app.cell
def _(df1):
    # Calculate descriptive statistics and skewness of absenteeism duration
    duration_stats = df1["Absenteeism time in hours"].agg(
        ["count", "mean", "median", "std", "min", "max", "skew"]
    )

    duration_stats.round(2)


@app.cell
def _(df1, kruskal):
    # Compare absenteeism duration across working days, months and seasons
    for test_category in ["Day of the week", "Month of absence", "Seasons"]:

        # Exclude unspecified month records
        test_data = df1.copy()
        if test_category == "Month of absence":
            test_data = test_data[test_data[test_category] != 0]

        # Prepare duration groups
        test_groups = [
            group["Absenteeism time in hours"].values
            for _, group in test_data.groupby(test_category)
        ]

        # Perform the Kruskal-Wallis test
        test_statistic, test_p_value = kruskal(*test_groups)

        print(f"\n{test_category}:")
        print(f"Test statistic: {test_statistic:.3f}")
        print(f"P-value: {test_p_value:.4f}")


@app.cell
def _(df1, mannwhitneyu, pd):
    # Compare absenteeism duration between every pair of working days
    from itertools import combinations

    day_results = []

    for (day1, group1), (day2, group2) in combinations(
        df1.groupby("Day of the week")["Absenteeism time in hours"], 2
    ):
        # Perform a pairwise Mann–Whitney U test
        u_stat, p_value = mannwhitneyu(group1, group2)

        # Apply Bonferroni correction for 10 comparisons
        day_results.append([day1, day2, min(p_value * 10, 1)])

    # Display the adjusted p-values
    pd.DataFrame(day_results, columns=["Day 1", "Day 2", "Adjusted P-value"]).round(4)
    return (combinations,)


@app.cell
def _(df1):
    # Compare median absenteeism duration on Monday and Thursday
    df1[df1["Day of the week"].isin([2, 5])].groupby(
        "Day of the week"
    )["Absenteeism time in hours"].median()


@app.cell
def _(combinations, df1, mannwhitneyu, pd):
    # Compare absenteeism duration between every pair of months
    month_results = []

    month_groups = df1[df1["Month of absence"] != 0].groupby(
        "Month of absence"
    )["Absenteeism time in hours"]

    for (month_a, values_a), (month_b, values_b) in combinations(month_groups, 2):

        # Perform pairwise Mann–Whitney U tests
        month_u, month_p = mannwhitneyu(values_a, values_b)

        # Apply Bonferroni correction for 66 comparisons
        month_results.append([
            month_a, month_b, min(month_p * 66, 1)
        ])

    # Display adjusted p-values
    pd.DataFrame(
        month_results,
        columns=["Month 1", "Month 2", "Adjusted P-value"]
    ).round(4)


@app.cell
def _(df1):
    # Compare median absenteeism duration for the significant months
    df1[df1["Month of absence"].isin([1, 2, 7])].groupby(
        "Month of absence"
    )["Absenteeism time in hours"].median()


@app.cell
def _(mo):
    # Create the category selector
    research_dropdown = mo.ui.dropdown(
        options=["Working Days", "Months", "Seasons"],
        value="Working Days",
        label="Select time category"
    )
    return (research_dropdown,)


@app.cell
def _(alt, df1, mo, research_dropdown):
    # Build the dashboard for the selected category
    def build_absenteeism_dashboard(selected_category):

        settings = {
            "Working Days": (
                "Day of the week",
                ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"],
                {2: "Monday", 3: "Tuesday", 4: "Wednesday", 5: "Thursday", 6: "Friday"}
            ),
            "Months": (
                "Month of absence",
                ["January", "February", "March", "April", "May", "June",
                 "July", "August", "September", "October", "November", "December"],
                {1: "January", 2: "February", 3: "March", 4: "April",
                 5: "May", 6: "June", 7: "July", 8: "August",
                 9: "September", 10: "October", 11: "November", 12: "December"}
            ),
            "Seasons": (
                "Seasons",
                ["Summer", "Autumn", "Winter", "Spring"],
                {1: "Summer", 2: "Autumn", 3: "Winter", 4: "Spring"}
            )
        }

        column, order, labels = settings[selected_category]

        # Prepare the data for the selected category
        data = df1.copy()

        if selected_category == "Months":
            data = data[data[column] != 0]

        data["Category"] = data[column].map(labels)

        # Count absenteeism records
        counts = (
            data.groupby("Category")
            .size()
            .reindex(order)
            .reset_index(name="Records")
        )

        # Assign a different colour to each category
        colour_scale = alt.Scale(scheme="tableau20")

        # Frequency bar chart
        bar = alt.Chart(counts).mark_bar().encode(
            x=alt.X("Category:N", sort=order, title=selected_category),
            y=alt.Y("Records:Q", title="Number of Absence Records"),
            color=alt.Color("Category:N", scale=colour_scale, legend=None),
            tooltip=["Category", "Records"]
        ).properties(
            title="Absenteeism Frequency",
            width=400,
            height=320
        )

        # Duration box plot
        box = alt.Chart(data).mark_boxplot().encode(
            x=alt.X("Category:N", sort=order, title=selected_category),
            y=alt.Y(
                "Absenteeism time in hours:Q",
                title="Absence Duration (Hours)"
            ),
            color=alt.Color("Category:N", scale=colour_scale, legend=None),
            tooltip=["Category"]
        ).properties(
            title="Distribution of Absence Duration",
            width=400,
            height=320
        )

        # Overall absence duration histogram
        histogram = alt.Chart(df1).mark_bar(
            color="#4C78A8"
        ).encode(
            x=alt.X(
                "Absenteeism time in hours:Q",
                bin=alt.Bin(maxbins=30),
                title="Absence Duration (Hours)"
            ),
            y=alt.Y("count():Q", title="Number of Records"),
            tooltip=["count()"]
        ).properties(
            title="Overall Distribution of Absence Duration",
            width=850,
            height=300
        )

        return mo.vstack([

            mo.md("""
            ### <u>Research Question:</u> How do the frequency and duration of employee absenteeism vary across working days, months, and seasons?

            **Main Finding:** Absenteeism frequency is highest on **Monday**, in **March**, and during **Spring**. Absence duration differs significantly across **working days** and **months**, but not across seasons at the 5% significance level.
            """),

            research_dropdown,

            mo.md(f"## Absenteeism Frequency and Duration by {selected_category}"),

            mo.hstack(
                [bar, box],
                justify="space-between",
                gap=3
            ),

            mo.md("## Overall Distribution of Absence Duration"),

            histogram,

            mo.hstack(
                [
                    mo.vstack([
                        mo.md("""
                        ## Descriptive Statistics

                        | Measure | Result |
                        |---|---:|
                        | Records | 740 |
                        | Mean duration | 6.92 hours |
                        | Median duration | 3 hours |
                        | Standard deviation | 13.33 hours |
                        | Minimum | 0 hours |
                        | Maximum | 120 hours |
                        | Skewness | 5.72 |
                        """)
                    ]),

                    mo.vstack([
                        mo.md("""
                        ## Statistical Test Results

                        | Category | p-value | Result |
                        |---|---:|---|
                        | Working Days | 0.0271 | Significant |
                        | Months | 0.0022 | Significant |
                        | Seasons | 0.0503 | Not significant |

                        **Interpretation:**

                        - **Working Days:** Absence duration differs significantly across weekdays.
                        - **Months:** Absence duration differs significantly across months.
                        - **Seasons:** No statistically significant difference in duration across seasons at the 5% level.
                        """)
                    ])
                ],
                widths="equal",
                gap=3
            ),

            mo.md("## Pairwise Comparison Results"),

            mo.hstack(
                [
                    mo.vstack([
                        mo.md("""
                        **Significant Pairwise Comparisons**

                        | Comparison | p-value |
                        |---|---:|
                        | Monday vs Thursday | 0.0271 |
                        | January vs July | 0.0278 |
                        | February vs July | 0.0297 |
                        """)
                    ]),

                    mo.vstack([
                        mo.md("""
                        **Interpretation:**

                        - **Monday vs Thursday:** Median absence duration is higher on Monday (4 hours) than Thursday (3 hours).
                        - **January vs July:** Median absence duration is higher in July (8 hours) than January (2 hours).
                        - **February vs July:** Median absence duration is higher in July (8 hours) than February (3 hours).

                        **Overall:** These comparisons show higher median absence durations on Monday and in July.
                        """)
                    ])
                ],
                widths="equal",
                gap=3
            ),

            mo.accordion({

                "Additional Findings": mo.md("""
                - 44 records (5.9%) show zero absence hours.
                - Three records have an unspecified month (code 0); these are excluded from monthly comparisons.
                - The longest recorded absence duration is 120 hours.
                """),

                "Methodology and Limitations": mo.md("""
                - The dataset contains 740 records from 36 employees, with repeated observations for some employees.
                - Kruskal-Wallis tests compare duration across groups. Pairwise Mann-Whitney U tests with Bonferroni correction identify specific group differences.
                - Repeated observations may affect the independence assumption, so the statistical results should be treated as preliminary.
                """)

            })

        ])


    # Display the completed dashboard
    absenteeism_research_summary = build_absenteeism_dashboard(
        research_dropdown.value
    )
    return (absenteeism_research_summary,)


@app.cell
def _(alt, df1, mo):
    group_map = {
        1: "Acute_Injury_Infection", 10: "Acute_Injury_Infection",
        11: "Acute_Injury_Infection", 18: "Acute_Injury_Infection",
        19: "Acute_Injury_Infection", 15: "Pregnancy_Care",
        21: "Admin_Medical_Visit", 22: "Admin_Medical_Visit",
        23: "Admin_Medical_Visit", 24: "Admin_Medical_Visit",
        25: "Admin_Medical_Visit", 27: "Admin_Medical_Visit",
        28: "Admin_Medical_Visit", 26: "Unjustified_Absence",
    }

    # Exclude reason code 0 (unspecified, coincides with zero-hour records)
    reason_df = df1[df1["Reason for absence"] != 0].copy()
    reason_df["Reason group"] = (
        reason_df["Reason for absence"].map(group_map).fillna("Chronic_Systemic")
    )

    reason_summary = (
        reason_df.groupby("Reason group")["Absenteeism time in hours"]
        .agg(Records="count", Total_Hours="sum",
             Mean_Hours="mean", Median_Hours="median")
        .reset_index()
        .sort_values("Total_Hours", ascending=False)
        .round(2)
    )

    order = reason_summary["Reason group"].tolist()

    count_chart = alt.Chart(reason_summary).mark_bar().encode(
        x=alt.X("Reason group:N", sort=order, title=None),
        y=alt.Y("Records:Q", title="Number of Absence Records"),
        color=alt.Color("Reason group:N", legend=None),
        tooltip=["Reason group", "Records"],
    ).properties(title="Frequency", width=300, height=300)

    hours_chart = alt.Chart(reason_summary).mark_bar().encode(
        x=alt.X("Reason group:N", sort=order, title=None),
        y=alt.Y("Total_Hours:Q", title="Total Hours Lost"),
        color=alt.Color("Reason group:N", legend=None),
        tooltip=["Reason group", "Total_Hours"],
    ).properties(title="Total hours lost", width=300, height=300)

    box_chart = alt.Chart(reason_df).mark_boxplot().encode(
        x=alt.X("Reason group:N", sort=order, title=None),
        y=alt.Y("Absenteeism time in hours:Q", title="Absence Duration (Hours)"),
        color=alt.Color("Reason group:N", legend=None),
    ).properties(title="Duration by reason group", width=650, height=320)

    reason_charts = mo.vstack([
        mo.hstack([count_chart, hours_chart], justify="space-between"),
        box_chart,
        reason_summary,
    ])
    return reason_df, reason_summary


@app.cell
def _(combinations, kruskal, mannwhitneyu, pd, reason_df):
    groups = {g: v["Absenteeism time in hours"].values
              for g, v in reason_df.groupby("Reason group")}

    h_stat, kw_p = kruskal(*groups.values())

    n_comp = len(list(combinations(groups, 2)))
    rows = []
    for a, b in combinations(groups, 2):
        _, p = mannwhitneyu(groups[a], groups[b])
        rows.append([a, b, min(p * n_comp, 1)])  # Bonferroni

    reason_pairs = pd.DataFrame(
        rows, columns=["Group 1", "Group 2", "Adjusted P-value"]
    ).round(4).sort_values("Adjusted P-value")
    return h_stat, kw_p, reason_pairs


@app.cell
def _(alt, h_stat, kw_p, mo, reason_pairs, reason_summary):
    # Plain-English names for the dashboard
    _friendly = {
        "Chronic_Systemic": "Long-term & other illnesses",
        "Acute_Injury_Infection": "Injuries & infections",
        "Admin_Medical_Visit": "Medical appointments & check-ups",
        "Unjustified_Absence": "Unexplained absence",
        "Pregnancy_Care": "Pregnancy care",
    }

    _d = reason_summary.copy()
    _d["Reason"] = _d["Reason group"].map(_friendly)
    _d["Share of absences"] = _d["Records"] / _d["Records"].sum() * 100
    _d["Share of time lost"] = _d["Total_Hours"] / _d["Total_Hours"].sum() * 100
    _order = _d.sort_values("Total_Hours", ascending=False)["Reason"].tolist()

    # ---- Chart 1: how often vs how much time ----
    _long = _d.melt(
        id_vars="Reason",
        value_vars=["Share of absences", "Share of time lost"],
        var_name="Measure",
        value_name="Percent",
    )
    _long["Label"] = _long["Percent"].round(0).astype(int).astype(str) + "%"

    _bars = alt.Chart(_long).mark_bar().encode(
        y=alt.Y("Reason:N", sort=_order, title=None),
        yOffset="Measure:N",
        x=alt.X("Percent:Q", title="Percent of total"),
        color=alt.Color(
            "Measure:N",
            title=None,
            scale=alt.Scale(
                domain=["Share of absences", "Share of time lost"],
                range=["#9ecae1", "#e6550d"],
            ),
        ),
        tooltip=["Reason", "Measure", "Label"],
    )
    _bar_text = _bars.mark_text(align="left", dx=4).encode(
        text="Label:N", color=alt.value("black")
    )
    _chart_share = (_bars + _bar_text).properties(
        title="How often it happens vs. how much working time it costs",
        width=600, height=300,
    )

    # ---- Chart 2: how long is a typical absence ----
    _avg = alt.Chart(_d).mark_bar(color="#6baed6").encode(
        y=alt.Y("Reason:N", sort=_order, title=None),
        x=alt.X("Mean_Hours:Q", title="Average hours per absence"),
        tooltip=["Reason", alt.Tooltip("Mean_Hours:Q", format=".1f")],
    )
    _avg_text = _avg.mark_text(align="left", dx=4).encode(
        text=alt.Text("Mean_Hours:Q", format=".1f"), color=alt.value("black")
    )
    _chart_avg = (_avg + _avg_text).properties(
        title="How long does one absence last? (8 hours ≈ 1 working day)",
        width=600, height=250,
    )

    # ---- Headline numbers, calculated from the data ----
    _most_common = _d.sort_values("Records", ascending=False).iloc[0]
    _costliest = _d.sort_values("Total_Hours", ascending=False).iloc[0]
    _quick = _d[_d["Reason group"] == "Admin_Medical_Visit"].iloc[0]

    _stat_row = mo.hstack(
        [
            mo.stat(
                value=_most_common["Reason"],
                label="Most common reason",
                caption=f'{_most_common["Share of absences"]:.0f}% of all absences',
            ),
            mo.stat(
                value=_costliest["Reason"],
                label="Costs the most time",
                caption=f'{_costliest["Share of time lost"]:.0f}% of hours lost',
            ),
            mo.stat(
                value=f'{_quick["Mean_Hours"]:.1f} hrs',
                label="Average medical appointment",
                caption="vs. 13-14 hrs for illness or injury",
            ),
        ],
        justify="space-between",
    )

    # ---- Optional details for people who want the statistics ----
    _pairs_view = reason_pairs.copy()
    _pairs_view["Group 1"] = _pairs_view["Group 1"].map(_friendly)
    _pairs_view["Group 2"] = _pairs_view["Group 2"].map(_friendly)
    _pairs_view["Real difference?"] = _pairs_view["Adjusted P-value"].apply(
        lambda v: "Yes" if v < 0.05 else "No"
    )
    _pairs_view["Adjusted P-value"] = _pairs_view["Adjusted P-value"].apply(
        lambda v: "< 0.001" if v < 0.001 else f"{v:.3f}"
    )

    _p_text = "$p < 0.001$" if kw_p < 0.001 else f"$p = {kw_p:.3f}$"

    _stats_details = mo.accordion(
        {
            "For statisticians: how we checked this": mo.vstack(
                [
                    mo.md(
                        f"""
                        **Question:** Is the length of an absence different depending on the reason?

                        **Test used:** Kruskal-Wallis test, followed by pairwise Mann-Whitney U tests with Bonferroni correction.

                        **Result:** Yes, the lengths differ ($H = {h_stat:.2f}$, {_p_text}). Medical appointments are significantly shorter than injuries and infections, long-term illnesses, and unexplained absences. The other groups do not differ significantly from each other.

                        **Caution:** The same employees appear in many records, so these results are preliminary.
                        """
                    ),
                    _pairs_view,
                ]
            )
        }
    )

    reason_tab = mo.vstack(
        [
            mo.md("## Why are employees absent?"),
            mo.md("*Which reasons happen most often, and which ones cost the company the most working time?*"),
            _stat_row,
            _chart_share,
            mo.callout(
                mo.md(
                    f"**Frequent is not the same as costly.** Medical appointments are "
                    f"{_quick['Share of absences']:.0f}% of all absences but only "
                    f"{_quick['Share of time lost']:.0f}% of the time lost, because each "
                    f"one is short. Illnesses and injuries happen less often, but each "
                    f"one takes much longer."
                ),
                kind="info",
            ),
            _chart_avg,
            mo.callout(
                mo.md(
                    "**What this means:** reducing long illness and injury absences "
                    "would save the most time. Medical appointments are the most "
                    "common, but could be eased with flexible scheduling rather than "
                    "prevention."
                ),
                kind="success",
            ),
            _stats_details,
            mo.md(
                "<small>Based on 697 absence records from 36 employees. Records with "
                "no stated reason are left out. Pregnancy care has only 2 cases, so "
                "treat it with caution.</small>"
            ),
        ],
        gap=1.5,
    )
    return (reason_tab,)


@app.cell
def _(absenteeism_research_summary, mo, page_1, page_2, page_3, reason_tab):
    full_dashboard = mo.tabs(
        {
            "Overview": page_1,
            "Correlations": page_2,
            "Transport, Drinking & Workload": page_3,
            "Weekdays, Months & Seasons": absenteeism_research_summary,
            "Why Are People Absent?": reason_tab,
        }
    )

    full_dashboard


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
