"""
app_streamlit.py: Streamlit data story for the CMSE 830 final project.

Run from the project folder with:
    python -m streamlit run app_streamlit.py

Data preparation lives in cis_prep.py, and the final-project analyses
(measurement check of the CAAS items, adjusted comparison) live in
cis_models.py, so the app and the analysis notebooks show the same numbers.
The app displays aggregates only.
"""

import matplotlib.pyplot as plt
import streamlit as st

import cis_models as cm
import cis_prep as cp

APP_TITLE = "Work Experience and Career Adaptability"
APP_DESCRIPTION = (
    "For career services staff and institutional researchers. Explore which "
    "forms of work experience students hold at HBCUs, HSIs, and four-year public "
    "institutions, and how students' career adaptability compares across those forms."
)

DIMENSION_NOTES = {
    "Concern": "looking ahead and preparing for one's future career",
    "Control": "taking ownership of career decisions",
    "Curiosity": "exploring options and possible future selves",
    "Confidence": "believing one can solve problems and overcome obstacles",
}

VIEWS = ["Access to work experience", "Career adaptability by work form",
         "Adjusted comparison"]

# Response anchors of q40 (how well the job builds skills for the desired career)
ALIGN_ANCHORS = {3: "somewhat well", 4: "very well", 5: "extremely well"}

# Key findings for the default view (all institution types, default cutoff).
# The wording is the author's interpretation from the
# analysis notebook. The numbers are filled in from the data, so they always
# match the plots. If the default cutoff in cis_prep.py changes, re-read the
# wording, because the comparisons it describes may no longer hold.
KEY_FINDING_ACCESS = (
    "The mix of work experience differs by institution type. HBCU students report "
    "the highest internship share ({hbcu_int:.1f}%) but also the highest share with no "
    "work experience ({hbcu_none:.1f}%). HSI students are the least likely to hold an "
    "internship ({hsi_int:.1f}%) and the most likely to hold a job unrelated to their "
    "career goals ({hsi_una:.1f}%). The association is modest (Cramér's V = {v:.2f}), so "
    "institution type shifts the mix rather than determining it."
)
KEY_FINDING_CAAS = (
    "Career adaptability differs modestly across forms of work experience. Students "
    "with an internship, other WBL, or a career-aligned job score higher on average "
    "({low:.2f}-{high:.2f} on a 1-5 scale) than students with an unaligned job ({una:.2f}) "
    "or no work experience ({none:.2f}). The differences are small (Cohen's d of about 0.2 "
    "relative to no work experience), and students in unaligned jobs score about the "
    "same as students with no work experience."
)

st.set_page_config(page_title=APP_TITLE, layout="wide")
cp.set_plot_style()


# ---------------------------------------------------------------------------
# Data and cached computations
# ---------------------------------------------------------------------------
@st.cache_data
def get_data(align_threshold):
    """Load and prepare the data once per cutoff; Streamlit reuses the result."""
    return cp.build_analytic(cp.load_raw(), align_threshold=align_threshold)


def select_data(align_threshold, inst_choice):
    """The analytic data for the current sidebar settings."""
    data = get_data(align_threshold)
    if inst_choice != "All":
        data = data.loc[data["inst_type"] == inst_choice]
    return data


@st.cache_data(show_spinner="Running the permutation test...")
def get_permutation_p(align_threshold, inst_choice, by, groups):
    data = select_data(align_threshold, inst_choice)
    return cm.chi_square_permutation(data, by, groups=list(groups))


@st.cache_data(show_spinner="Fitting the regression models...")
def get_adjusted(align_threshold, inst_choice, outcome, covariates, reference):
    data = select_data(align_threshold, inst_choice)
    return cm.adjusted_gaps(data, outcome, list(covariates), reference)


@st.cache_data(show_spinner="Running PCA and factor analysis...")
def get_structure(align_threshold):
    """Measurement check of the 24 CAAS items (all wave-one students)."""
    data = get_data(align_threshold)
    eigen, eigen_info = cm.pca_eigenvalues(data)
    loadings, items, factor_info = cm.factor_loadings(data)
    return eigen, eigen_info, loadings, factor_info, cm.dimension_summary(data), \
        cm.cronbach_alpha(data)


def key_finding_access(df):
    shares, counts = cp.form_shares(df, "inst_type")
    test = cp.chi_square_test(counts.loc[:, counts.sum() > 0])
    return KEY_FINDING_ACCESS.format(
        hbcu_int=shares.loc["HBCU", "Internship"],
        hbcu_none=shares.loc["HBCU", "No work experience"],
        hsi_int=shares.loc["HSI", "Internship"],
        hsi_una=shares.loc["HSI", "Unaligned job"],
        v=test["cramers_v"])


def key_finding_caas(df):
    means = cp.caas_summary(df, "mean_alladaptability").set_index("work_form")["mean"]
    connected = means.loc[["Internship", "Other WBL", "Career-aligned job"]]
    return KEY_FINDING_CAAS.format(low=connected.min(), high=connected.max(),
                                   una=means["Unaligned job"],
                                   none=means["No work experience"])


def format_p(p):
    """p-value text for sentences, for example '< .001' or '= 0.034'."""
    return "< .001" if p < .001 else "= " + format(p, ".3f")


def p_cell(p):
    """p-value text for tables."""
    return "< .001" if p < .001 else format(p, ".3f")


def show_figure(fig):
    """Draw a figure in the left 60% of the page so it stays a readable size.

    st.pyplot stretches a figure to the full container width, which makes plots
    oversized on a wide layout. Returns the right-hand column for text."""
    plot_col, text_col = st.columns([3, 2], gap="large")
    with plot_col:
        st.pyplot(fig)
    plt.close(fig)
    return text_col


# ---------------------------------------------------------------------------
# Header and data context
# ---------------------------------------------------------------------------
st.title(APP_TITLE)
st.write(APP_DESCRIPTION)

with st.expander("About the data and definitions"):
    st.markdown(
        """
**Source.** College Internship Study (CIS), Center for Research on College-Workforce
Transitions (CCWT), UW-Madison. Wave-one survey responses collected 2018-2020.
The data are restricted and de-identified, and this app shows aggregates only.

**Sample.** 2,995 students at 11 four-year campuses (HBCU 1,468, HSI 562, four-year
public 965). One row is one student. Two technical colleges are excluded.

**Forms of work experience.** Each student is assigned to one form, in priority order.
1. *Internship.* Took part in an internship in the past 12 months.
2. *Other WBL.* A co-op, apprenticeship, or practicum, without an internship.
3. *Career-aligned job.* A paid non-internship job the student rated at or above the
   cutoff on how well it builds skills for their desired career (1-5 scale).
4. *Unaligned job.* A paid non-internship job rated below the cutoff.
5. *No work experience.* None of the above.

**Career adaptability.** Measured with the Career Adapt-Abilities Scale (CAAS), 24 items
rated from 1 (not strong) to 5 (strongest), averaged into four dimensions.

**Measurement check.** A principal component analysis and a four-factor analysis of the
24 CAAS items test whether the items form the four intended dimensions.

**Adjusted comparison.** Differences between work forms after accounting for selected
student characteristics in a linear regression.
"""
    )
    for name, note in DIMENSION_NOTES.items():
        st.markdown(f"- **{name}:** {note}")

# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Controls")
    view = st.radio("View", VIEWS)
    align_threshold = st.select_slider(
        "Career-aligned job cutoff", options=[3, 4, 5], value=cp.ALIGN_THRESHOLD,
        help="Minimum rating (1-5) for a job to count as career-aligned. "
             f"The default is {cp.ALIGN_THRESHOLD} ('{ALIGN_ANCHORS[cp.ALIGN_THRESHOLD]}'). "
             "Change it to see how sensitive "
             "the results are to this definition.")

try:
    df = get_data(align_threshold)
except FileNotFoundError:
    st.error(f"Data file not found at `{cp.DATA_PATH}`. "
             "See the README for how authorized users can obtain the data.")
    st.stop()

with st.sidebar:
    inst_choice = st.selectbox("Institution type",
                               ["All"] + list(df["inst_type"].cat.categories))

data = select_data(align_threshold, inst_choice)
n_unclassified = int(data["work_form"].isna().sum())
scope = "all institution types" if inst_choice == "All" else f"{inst_choice} campuses"
is_default = inst_choice == "All" and align_threshold == cp.ALIGN_THRESHOLD

# ---------------------------------------------------------------------------
# View 1: who holds which form of work experience
# ---------------------------------------------------------------------------
if view == VIEWS[0]:
    options = ["inst_type", "first_gen", "field", "gender", "race"]
    if inst_choice != "All":
        options.remove("inst_type")  # only one level left after filtering
    by = st.sidebar.selectbox("Compare across", options,
                              format_func=lambda c: cp.GROUP_LABELS[c])

    st.subheader(f"Work-experience form by {cp.GROUP_LABELS[by].lower()} ({scope})")
    if is_default and by == "inst_type":
        st.info(f"**Key finding.** {key_finding_access(data)}")

    shares, counts = cp.form_shares(data, by)
    shown = counts.sum(axis=1) >= cp.MIN_CELL
    shares, counts = shares.loc[shown], counts.loc[shown]
    counts_used = counts.loc[:, counts.sum() > 0]

    text_col = show_figure(cp.plot_form_shares(data, by=by))

    # Evidence-based summary that updates with the current selection. Cells are
    # ranked by adjusted standardized residuals, which account for group size,
    # so a small group's extreme share does not dominate the summary.
    if len(shares) >= 2:
        lines = []
        for cell in cm.largest_departures(shares, counts_used, k=2):
            direction = "more" if cell["resid"] > 0 else "less"
            lines.append(f"**{cell['form']}** is {direction} common among "
                         f"**{cell['group']}** students ({cell['share']:.1f}% vs. "
                         f"{cell['overall']:.1f}% overall).")
        test = cp.chi_square_test(counts_used)
        if test["min_expected"] < 5:
            p_sim = get_permutation_p(align_threshold, inst_choice, by,
                                      tuple(counts_used.index))
            p_text = (f"permutation p {format_p(p_sim)}, used because some expected "
                      "counts are below 5")
        else:
            p_text = f"chi-square p {format_p(test['p_value'])}"
        lines.append(f"Association strength: Cramér's V = {test['cramers_v']:.2f} ({p_text}).")
        text_col.markdown("**In this view.** The cells that depart most from the overall "
                          "mix are below.\n\n" + "\n".join(f"- {line}" for line in lines))

    table = shares.round(1)
    table.insert(0, "n", counts.sum(axis=1))
    st.dataframe(table)
    st.caption("How to read. Each bar sums to 100% and shows how students in one group "
               f"are distributed across the five forms. Groups with fewer than {cp.MIN_CELL} "
               f"students are hidden. {n_unclassified} student(s) without a classifiable "
               "work form are excluded.")

    if len(shares) >= 2:
        with st.expander("Which cells depart from the overall mix? (adjusted residuals)"):
            fig = cm.plot_residuals(cm.adjusted_residuals(counts_used))
            st.pyplot(fig)
            plt.close(fig)
            st.caption("Each value compares a cell's count with the count expected if work "
                       "form were unrelated to the grouping, scaled by its standard error. "
                       "Values beyond ±2 mark cells that depart from the overall mix by more "
                       "than sampling variation usually produces. With many cells, a few "
                       "values beyond ±2 can occur by chance.")

# ---------------------------------------------------------------------------
# View 2: career adaptability by form of work experience
# ---------------------------------------------------------------------------
elif view == VIEWS[1]:
    outcome = st.sidebar.selectbox("CAAS score", list(cp.CAAS_LABELS),
                                   format_func=cp.CAAS_LABELS.get)
    split_options = [None, "inst_type", "first_gen", "gender"]
    if inst_choice != "All":
        split_options.remove("inst_type")
    split = st.sidebar.selectbox(
        "Split by", split_options,
        format_func=lambda c: "No split" if c is None else cp.GROUP_LABELS[c])
    forms = st.sidebar.multiselect("Work forms to show", cp.FORM_ORDER,
                                   default=cp.FORM_ORDER)
    full_scale = st.sidebar.checkbox("Show full 1-5 scale", value=False)

    with st.sidebar.expander("What the CAAS dimensions mean"):
        for name, note in DIMENSION_NOTES.items():
            st.markdown(f"**{name}.** {note.capitalize()}.")
        st.markdown("**Overall adaptability.** The average across all items.")

    if not forms:
        st.info("Select at least one work form.")
        st.stop()

    st.subheader(f"{cp.CAAS_LABELS[outcome]} by work-experience form ({scope})")
    if is_default and outcome == "mean_alladaptability" and split is None:
        st.info(f"**Key finding.** {key_finding_caas(data)}")

    text_col = show_figure(cp.plot_caas_by_form(data, outcome, group=split, forms=forms,
                                                xlim=(1, 5) if full_scale else None))

    summary = cp.caas_summary(data, outcome, group=split)
    summary = summary.loc[summary["work_form"].isin(forms)
                          & (summary["n"] >= cp.MIN_CELL)]

    # Evidence-based summary that updates with the current selection. With a
    # split, the highest and lowest means are reported within each group, so the
    # text describes the same means as the plot.
    if split is None:
        if len(summary) >= 2:
            hi = summary.loc[summary["mean"].idxmax()]
            lo = summary.loc[summary["mean"].idxmin()]
            text_col.markdown(
                f"**In this view.** The highest mean is **{hi['work_form']}** "
                f"({hi['mean']:.2f}) and the lowest is **{lo['work_form']}** ({lo['mean']:.2f}), "
                f"a gap of {hi['mean'] - lo['mean']:.2f} points on the 1-5 scale.")
    else:
        lines = []
        for level, part in summary.groupby(split, observed=True):
            if len(part) >= 2:
                hi = part.loc[part["mean"].idxmax()]
                lo = part.loc[part["mean"].idxmin()]
                lines.append(f"- **{level}.** Highest **{hi['work_form']}** ({hi['mean']:.2f}), "
                             f"lowest **{lo['work_form']}** ({lo['mean']:.2f}), a gap of "
                             f"{hi['mean'] - lo['mean']:.2f} points.")
        if lines:
            text_col.markdown("**In this view.** The highest and lowest means within each "
                              "group are below.\n\n" + "\n".join(lines))

    st.dataframe(summary.drop(columns="se").round(2), hide_index=True)
    st.caption("How to read. Dots are group means and bars are 95% confidence intervals. "
               "Intervals that do not overlap suggest differences larger than chance. "
               + ("" if full_scale else "The x-axis is zoomed, so use the full-scale "
                  "option to judge the size of the gaps. ")
               + f"Cells with fewer than {cp.MIN_CELL} students are hidden.")

    with st.expander("Do the 24 items form four dimensions? (PCA and factor analysis)"):
        eigen, eigen_info, loadings, factor_info, dims, alphas = get_structure(align_threshold)
        col_a, col_b = st.columns(2, gap="large")
        with col_a:
            fig = cm.plot_scree(eigen, eigen_info)
            st.pyplot(fig)
            plt.close(fig)
            st.markdown(
                f"**In this view.** The first component explains "
                f"{eigen_info['pc1_share_pct']:.1f}% of the item variance, and its score "
                f"correlates {eigen_info['r_pc1_overall']:.3f} with overall adaptability. "
                f"{eigen_info['n_parallel']} components have eigenvalues above the "
                "random-data threshold. "
                f"{factor_info['n_match']} of {factor_info['n_items']} items load most "
                "strongly on their intended dimension.")
            dims_shown = dims.round(3)
            dims_shown.columns = ["Dimension", "Items on intended factor", "Items",
                                  "Lowest intended loading", "Highest intended loading",
                                  "Cronbach's alpha"]
            st.dataframe(dims_shown, hide_index=True)
        with col_b:
            fig = cm.plot_loadings(loadings)
            st.pyplot(fig)
            plt.close(fig)
        st.caption(
            f"All {eigen_info['n']:,} wave-one students who answered the 24 items. PCA uses "
            "standardized items. Parallel analysis compares each eigenvalue with the 95th "
            f"percentile from {cm.N_PARALLEL_SIMS:,} random data sets of the same size. "
            "The factor analysis extracts four factors with varimax rotation, and each "
            "factor is named for the dimension whose items load on it most strongly. "
            "Outlined cells mark each item's intended dimension. The institution and "
            "cutoff settings do not change this check.")

    with st.expander("Which pairs of work forms differ? (Tukey HSD)"):
        pairs = cm.tukey_pairs(data, outcome, forms=forms)
        if pairs.empty:
            st.write(f"At least two work forms with {cp.MIN_CELL} or more students are needed.")
        else:
            pairs_shown = pairs.round(3).assign(p_adj=pairs["p_adj"].map(p_cell))
            pairs_shown.columns = ["Form A", "Form B", "Difference (A minus B)",
                                   "95% CI low", "95% CI high", "Adjusted p"]
            st.dataframe(pairs_shown, hide_index=True)
            st.caption("Tukey's honestly significant difference (HSD) test compares every "
                       "pair of work forms and adjusts the intervals and p-values for the "
                       "number of pairs. Students are pooled across any split, within the "
                       "current institution filter.")

# ---------------------------------------------------------------------------
# View 3: adjusted comparison and cross-validated model check
# ---------------------------------------------------------------------------
else:
    outcome = st.sidebar.selectbox("CAAS score", list(cp.CAAS_LABELS),
                                   format_func=cp.CAAS_LABELS.get)
    cov_options = [c for c in cm.COVARIATE_LABELS
                   if not (c == "inst_type" and inst_choice != "All")]
    covariates = st.sidebar.multiselect(
        "Adjust for", cov_options,
        default=[c for c in cm.DEFAULT_COVARIATES if c in cov_options],
        format_func=cm.COVARIATE_LABELS.get)
    reference = st.sidebar.selectbox("Compare each form with", cp.FORM_ORDER,
                                     index=cp.FORM_ORDER.index(cm.REFERENCE_FORM))

    st.subheader(f"{cp.CAAS_LABELS[outcome]}: raw and adjusted differences by "
                 f"work form ({scope})")

    if not covariates:
        st.info("Select at least one characteristic to adjust for.")
    else:
        try:
            table, info = get_adjusted(align_threshold, inst_choice, outcome,
                                       tuple(covariates), reference)
        except ValueError as err:
            st.warning(str(err))
        else:
            text_col = show_figure(cm.plot_adjusted_gaps(table, info))
            used = cm.join_words(cm.lower_first(cm.COVARIATE_LABELS[c])
                                 for c in info["covariates"])
            lines = [f"- **{r.work_form}.** Raw {r.raw_diff:+.3f}, adjusted {r.adj_diff:+.3f}"
                     for r in table.itertuples()]
            text_col.markdown(
                f"**In this view.** Differences from **{cm.lower_first(reference)}** before "
                f"and after adjusting for {used}, in points on the 1-5 scale.\n\n"
                + "\n".join(lines)
                + f"\n\nModel sample: {info['n']:,} students. {info['n_missing_covariates']} "
                  "student(s) missing a selected characteristic are excluded.")
            for note in info["notes"]:
                text_col.caption(note)

            shown_gaps = table[["work_form", "n", "raw_diff", "raw_ci_low", "raw_ci_high",
                                "adj_diff", "adj_ci_low", "adj_ci_high"]].round(3)
            shown_gaps["adj_p"] = table["adj_p"].map(p_cell)
            shown_gaps.columns = ["Work form", "n", "Raw difference", "Raw 95% CI low",
                                  "Raw 95% CI high", "Adjusted difference",
                                  "Adjusted 95% CI low", "Adjusted 95% CI high",
                                  "Adjusted p"]
            st.dataframe(shown_gaps, hide_index=True)
            st.caption(
                "How to read. Each row compares one work form with the reference group "
                "(the vertical line at 0). Hollow markers are raw differences in means. "
                "Filled markers are differences after adjusting for the selected "
                "characteristics in a linear regression. Bars are 95% confidence intervals "
                "from HC3 (heteroskedasticity-robust) standard errors. Both estimates use "
                "the same students. Adjusted differences compare students with the same "
                "values of the selected characteristics. They remain descriptive "
                "associations, not effects of work experience.")
            with st.expander("All coefficients in the adjusted model"):
                coefs = info["coefficients"].round(3)
                coefs["p_value"] = info["coefficients"]["p_value"].map(p_cell)
                st.dataframe(coefs)
                st.caption("Indicator coefficients compare each level with the most common "
                           "level of that characteristic. Age is entered as a linear term "
                           "(points per year).")

# ---------------------------------------------------------------------------
# Limitations and next steps (visible in every view)
# ---------------------------------------------------------------------------
st.divider()
st.subheader("Limitations and next steps")
st.warning(
    "- **Descriptive, not causal.** These are cross-sectional comparisons. Students "
    "who are already more adaptable may be more likely to seek internships or "
    "career-aligned jobs.\n"
    "- **Survey timing overlaps institution type.** All 884 students surveyed in "
    "spring 2020, when the pandemic disrupted internships, attend HBCUs, which is "
    "60% of the HBCU sample.\n"
    "- **Job groups depend on a definition.** The aligned and unaligned job groups "
    "change with the cutoff. A cutoff of 5 sharpens the contrast.\n"
    "- **Self-reported measures.** Work experience and adaptability are both survey "
    "responses.\n"
    "- **Next step.** Link wave one to later waves to examine whether these "
    "differences persist over time."
)