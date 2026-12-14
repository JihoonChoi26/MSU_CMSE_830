"""
cis_models.py

Final-project analyses for the CMSE 830 project. This module builds on
cis_prep.py (it imports it and changes nothing in it) and adds:

  1. A measurement check of the 24 CAAS items: principal component analysis
     (PCA) with parallel analysis, a four-factor analysis, and Cronbach's alpha.
  2. Adjusted comparisons: work-form differences in a CAAS score before and
     after adjusting for student characteristics (OLS with HC3 standard errors).
  3. Supporting checks used in the app and notebook: Tukey HSD pairwise
     comparisons, adjusted standardized residuals for work-form tables, a
     permutation p-value for tables with small expected counts, and a check of
     the alignment cutoff.

Every function returns aggregates only (loadings, coefficients, means, counts).
"""

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.lines import Line2D
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.preprocessing import StandardScaler

import cis_prep as cp

# ---------------------------------------------------------------------------
# Settings. Each of these is an analytic decision; change them here only.
# ---------------------------------------------------------------------------

# Characteristics that can be adjusted for, with readable names
COVARIATE_LABELS = {
    "field": "Disciplinary field",
    "first_gen": "First-generation status",
    "age": "Age",
    "inst_type": "Institution type",
    "campus": "Campus",
    "gender": "Gender",
}
NUMERIC_COVARIATES = ("age",)    # entered as a linear term; all others as indicators
DEFAULT_COVARIATES = ["field", "first_gen", "age", "inst_type"]
REFERENCE_FORM = "No work experience"   # same reference as the midterm Cohen's d

SEED = 830                 # seed for parallel analysis and the factor analysis
N_PARALLEL_SIMS = 1000     # random data sets in the parallel analysis


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def lower_first(text):
    """Lowercase only the first letter, so 'Other WBL' becomes 'other WBL'."""
    return text[:1].lower() + text[1:]


def join_words(items):
    """'a', 'a and b', or 'a, b, and c'."""
    items = list(items)
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


# ---------------------------------------------------------------------------
# Measurement check of the 24 CAAS items
# ---------------------------------------------------------------------------

# Intended dimension of each item, and a short readable item label
ITEM_DIMENSION = {item: cp.CAAS_LABELS[dim] for dim, items in cp.CAAS_ITEMS.items()
                  for item in items}
DIMENSION_ORDER = [cp.CAAS_LABELS[dim] for dim in cp.CAAS_ITEMS]


def item_label(item):
    """'q7_ca07_upbeat' becomes 'ca07 upbeat'."""
    parts = item.split("_")
    return " ".join([parts[1]] + parts[2:])


def caas_item_data(df):
    """The 24 CAAS items for students who answered all of them."""
    return df[cp.ALL_ITEMS].dropna()


def pca_eigenvalues(df, n_sims=N_PARALLEL_SIMS, seed=SEED):
    """PCA of the 24 standardized items, with parallel analysis.

    Each eigenvalue equals the variance of one component of the item
    correlation matrix; the 24 eigenvalues sum to 24. Parallel analysis
    simulates n_sims data sets of uncorrelated normal variables with the same
    size and keeps the components whose eigenvalue exceeds the 95th
    percentile of the simulated eigenvalues in the same position.

    Returns (table, info). info includes the correlation between the first
    component score and the stored overall adaptability score.
    """
    items = caas_item_data(df)
    z = StandardScaler().fit_transform(items)
    pca = PCA().fit(z)
    eigen = pca.explained_variance_ratio_ * items.shape[1]

    rng = np.random.default_rng(seed)
    sims = np.array([
        np.linalg.eigvalsh(np.corrcoef(rng.standard_normal(z.shape), rowvar=False))[::-1]
        for _ in range(n_sims)])
    threshold = np.percentile(sims, 95, axis=0)

    table = pd.DataFrame({"component": np.arange(1, len(eigen) + 1),
                          "eigenvalue": eigen,
                          "share_pct": eigen / items.shape[1] * 100,
                          "cumulative_pct": np.cumsum(eigen) / items.shape[1] * 100,
                          "parallel_95": threshold})

    pc1 = pca.transform(z)[:, 0]
    r = np.corrcoef(pc1, df.loc[items.index, "mean_alladaptability"])[0, 1]
    above = eigen > threshold
    n_parallel = int(np.argmin(above)) if not above.all() else len(eigen)  # leading run only
    info = {"n": int(len(items)), "n_items": int(items.shape[1]),
            "n_parallel": n_parallel, "n_kaiser": int((eigen > 1).sum()),
            "pc1_share_pct": float(eigen[0] / items.shape[1] * 100),
            "r_pc1_overall": float(abs(r))}   # the sign of a component is arbitrary
    return table, info


def factor_loadings(df, seed=SEED):
    """Four-factor analysis of the 24 standardized items (varimax rotation).

    Each factor is matched to the CAAS dimension whose six items load on it
    most strongly (one dimension per factor), and its sign is set so that those
    items load positively. The CAAS dimensions correlate, so varimax, which
    keeps factors uncorrelated, is a simplification. An oblique rotation such
    as promax is the usual alternative.

    Returns (loadings, items, info). loadings has one row per item and one
    column per dimension. items reports each item's loading on its intended
    factor and the factor with its largest loading.
    """
    items = caas_item_data(df)
    z = StandardScaler().fit_transform(items)
    fa = FactorAnalysis(n_components=4, rotation="varimax", random_state=seed).fit(z)
    raw_loadings = pd.DataFrame(fa.components_.T, index=cp.ALL_ITEMS)

    # Match factors to dimensions (Hungarian algorithm on mean absolute loading)
    strength = np.array([[raw_loadings.loc[its, f].abs().mean() for f in raw_loadings.columns]
                         for its in cp.CAAS_ITEMS.values()])
    dim_idx, factor_idx = linear_sum_assignment(-strength)
    loadings = pd.DataFrame(index=cp.ALL_ITEMS)
    for d, f in zip(dim_idx, factor_idx):
        dim_items = list(cp.CAAS_ITEMS.values())[d]
        col = raw_loadings[f]
        loadings[DIMENSION_ORDER[d]] = col * np.sign(col.loc[dim_items].mean())
    loadings = loadings[DIMENSION_ORDER]

    intended = pd.Series(ITEM_DIMENSION)
    largest = loadings.idxmax(axis=1)
    item_table = pd.DataFrame({
        "item": [item_label(i) for i in cp.ALL_ITEMS],
        "intended": intended.to_numpy(),
        "loading_intended": [loadings.loc[i, intended[i]] for i in cp.ALL_ITEMS],
        "largest_on": largest.to_numpy(),
        "largest_loading": loadings.max(axis=1).to_numpy(),
    }, index=cp.ALL_ITEMS)
    item_table["match"] = item_table["intended"] == item_table["largest_on"]
    info = {"n": int(len(items)), "n_match": int(item_table["match"].sum()),
            "n_items": int(len(item_table))}
    return loadings, item_table, info


def cronbach_alpha(df):
    """Cronbach's alpha for each CAAS dimension and for all 24 items."""
    items = caas_item_data(df)

    def alpha(block):
        k = block.shape[1]
        return k / (k - 1) * (1 - block.var(ddof=1).sum() / block.sum(axis=1).var(ddof=1))

    out = {cp.CAAS_LABELS[dim]: alpha(items[its]) for dim, its in cp.CAAS_ITEMS.items()}
    out["All 24 items"] = alpha(items)
    return pd.Series(out, name="alpha")


def dimension_summary(df):
    """One row per dimension: items whose largest loading is on the intended
    factor, the range of intended loadings, and Cronbach's alpha."""
    _, items, _ = factor_loadings(df)
    alphas = cronbach_alpha(df)
    rows = []
    for dim in DIMENSION_ORDER:
        part = items.loc[items["intended"] == dim]
        rows.append({"dimension": dim, "items_matched": int(part["match"].sum()),
                     "n_items": int(len(part)),
                     "loading_min": part["loading_intended"].min(),
                     "loading_max": part["loading_intended"].max(),
                     "alpha": alphas[dim]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Model sample and design matrices
# ---------------------------------------------------------------------------

def _merge_small_levels(s, min_n):
    """Merge levels with fewer than min_n students into a larger level.

    The target is a level whose name starts with "Other" when one has at least
    min_n students (for example "Others" in field); otherwise it is the smallest
    level with at least min_n students. Merging keeps every indicator column
    estimable, because a level with a single student would make the HC3
    standard errors undefined. Returns (series, number of merged levels, target).
    """
    counts = s.value_counts()
    small = counts.index[counts < min_n]
    large = counts.loc[counts >= min_n]
    if len(small) == 0 or large.empty:
        return s, 0, None
    other = [lvl for lvl in large.index if str(lvl).lower().startswith("other")]
    target = other[0] if other else large.index[-1]   # value_counts sorts largest first
    return s.where(~s.isin(small), target), len(small), target


def model_frame(df, outcome="mean_alladaptability", covariates=DEFAULT_COVARIATES,
                min_cell=cp.MIN_CELL):
    """Complete-case model sample and the covariates that can be used.

    Steps, in order:
      1. Each campus belongs to one institution type, so campus indicators
         include institution type. Institution type is dropped when campus
         is selected.
      2. Students missing the outcome, work form, or any selected covariate
         are dropped (complete-case analysis).
      3. Work forms with fewer than min_cell students are dropped.
      4. A covariate with one level in the sample is dropped, and categorical
         levels with fewer than min_cell students are merged (see
         _merge_small_levels).
    Returns (frame, covariates_used, info).
    """
    unknown = [c for c in covariates if c not in COVARIATE_LABELS]
    if unknown:
        raise ValueError(f"Unknown covariate(s): {unknown}")
    covs = list(dict.fromkeys(covariates))
    notes = []
    if "campus" in covs and "inst_type" in covs:
        covs.remove("inst_type")
        notes.append("Campus indicators include institution type, so institution "
                     "type is not added separately.")

    base = df.dropna(subset=["work_form", outcome])
    d = base.dropna(subset=covs).copy()
    n_missing = len(base) - len(d)

    d["work_form"] = d["work_form"].astype(str)
    form_n = d["work_form"].value_counts()
    small_forms = [f for f in cp.FORM_ORDER if 0 < form_n.get(f, 0) < min_cell]
    if small_forms:
        d = d.loc[~d["work_form"].isin(small_forms)].copy()
        notes.append(f"Work forms with fewer than {min_cell} students are left out: "
                     f"{', '.join(small_forms)}.")

    used = []
    for c in covs:
        label = COVARIATE_LABELS[c]
        if c in NUMERIC_COVARIATES:
            d[c] = d[c].astype(float)
        else:
            d[c] = d[c].astype(str)
            d[c], n_merged, target = _merge_small_levels(d[c], min_cell)
            if n_merged:
                notes.append(f"{label}: {n_merged} level(s) with fewer than {min_cell} "
                             f"students merged into '{target}'.")
        if d[c].nunique() < 2:
            notes.append(f"{label} has one value in this selection and is not used.")
            continue
        used.append(c)

    info = {"n": int(len(d)), "n_missing_covariates": int(n_missing), "notes": notes}
    return d, used, info


def _form_dummies(frame, reference):
    """Indicator columns for each work form except the reference."""
    forms = [f for f in cp.FORM_ORDER if f in set(frame["work_form"]) and f != reference]
    return pd.DataFrame({f"form: {f}": (frame["work_form"] == f).astype(float)
                         for f in forms}, index=frame.index)


def _covariate_columns(frame, covs):
    """Numeric covariates as they are; categorical ones as indicator columns,
    with the most common level as the reference."""
    cols = {}
    for c in covs:
        if c in NUMERIC_COVARIATES:
            cols[c] = frame[c].astype(float)
        else:
            levels = frame[c].value_counts().index.tolist()
            for lvl in sorted(levels[1:], key=str):
                cols[f"{c}: {lvl}"] = (frame[c] == lvl).astype(float)
    return pd.DataFrame(cols, index=frame.index)


# ---------------------------------------------------------------------------
# Adjusted comparison (OLS with HC3 standard errors)
# ---------------------------------------------------------------------------

def adjusted_gaps(df, outcome="mean_alladaptability", covariates=DEFAULT_COVARIATES,
                  reference=REFERENCE_FORM, min_cell=cp.MIN_CELL):
    """Raw and adjusted differences between each work form and a reference form.

    Two OLS models are fit to the same complete-case sample:
      raw:      outcome ~ work form
      adjusted: outcome ~ work form + covariates
    In the raw model, each work-form coefficient equals the difference in means
    from the reference form. In the adjusted model, it is the difference among
    students with the same covariate values. Standard errors are HC3
    (heteroskedasticity-consistent), and intervals are 95% t-intervals.

    Returns (table, info). The table has one row per non-reference work form.
    """
    frame, covs, info = model_frame(df, outcome, covariates, min_cell)
    if reference not in set(frame["work_form"]):
        raise ValueError(f"The reference group '{reference}' has fewer than {min_cell} "
                         "students in this selection.")

    y = frame[outcome].astype(float)
    forms_x = _form_dummies(frame, reference)
    x_raw = sm.add_constant(forms_x, has_constant="add")
    x_adj = sm.add_constant(pd.concat([forms_x, _covariate_columns(frame, covs)], axis=1),
                            has_constant="add")
    fit_raw = sm.OLS(y, x_raw).fit(cov_type="HC3", use_t=True)
    fit_adj = sm.OLS(y, x_adj).fit(cov_type="HC3", use_t=True)
    ci_raw, ci_adj = fit_raw.conf_int(), fit_adj.conf_int()

    rows = []
    for col in forms_x.columns:
        form = col.removeprefix("form: ")
        rows.append({
            "work_form": form,
            "n": int((frame["work_form"] == form).sum()),
            "raw_diff": fit_raw.params[col],
            "raw_ci_low": ci_raw.loc[col, 0], "raw_ci_high": ci_raw.loc[col, 1],
            "adj_diff": fit_adj.params[col],
            "adj_ci_low": ci_adj.loc[col, 0], "adj_ci_high": ci_adj.loc[col, 1],
            "adj_p": fit_adj.pvalues[col],
        })
    table = pd.DataFrame(rows)
    table["change"] = table["adj_diff"] - table["raw_diff"]

    coefficients = pd.DataFrame({"estimate": fit_adj.params, "se_hc3": fit_adj.bse,
                                 "ci_low": ci_adj[0], "ci_high": ci_adj[1],
                                 "p_value": fit_adj.pvalues})
    info.update({
        "outcome": outcome,
        "reference": reference,
        "n_reference": int((frame["work_form"] == reference).sum()),
        "reference_mean": float(y[frame["work_form"] == reference].mean()),
        "covariates": covs,
        "r2_raw": float(fit_raw.rsquared),
        "r2_adjusted": float(fit_adj.rsquared),
        "coefficients": coefficients,
    })
    return table, info


def adjusted_gaps_by_outcome(df, covariates=DEFAULT_COVARIATES, reference=REFERENCE_FORM,
                             outcomes=None):
    """Raw and adjusted differences for several CAAS scores, side by side."""
    outcomes = list(cp.CAAS_LABELS) if outcomes is None else outcomes
    parts = {}
    for outcome in outcomes:
        table, _ = adjusted_gaps(df, outcome, covariates, reference)
        parts[cp.CAAS_LABELS[outcome]] = table.set_index("work_form")[
            ["raw_diff", "adj_diff", "adj_ci_low", "adj_ci_high"]]
    return pd.concat(parts, axis=1)


def cutoff_sensitivity(raw, outcome="mean_alladaptability", covariates=DEFAULT_COVARIATES,
                       thresholds=(3, 4, 5)):
    """Career-aligned minus unaligned job difference at each alignment cutoff,
    raw and adjusted, each in its own complete-case model sample."""
    rows = []
    for threshold in thresholds:
        d = cp.build_analytic(raw, align_threshold=threshold)
        table, info = adjusted_gaps(d, outcome, covariates, reference="Unaligned job")
        r = table.set_index("work_form").loc["Career-aligned job"]
        rows.append({"cutoff": threshold, "n_aligned": int(r["n"]),
                     "n_unaligned": info["n_reference"],
                     "raw_diff": r["raw_diff"], "raw_ci_low": r["raw_ci_low"],
                     "raw_ci_high": r["raw_ci_high"],
                     "adj_diff": r["adj_diff"], "adj_ci_low": r["adj_ci_low"],
                     "adj_ci_high": r["adj_ci_high"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Supporting checks
# ---------------------------------------------------------------------------

def tukey_pairs(df, outcome="mean_alladaptability", forms=None, min_cell=cp.MIN_CELL):
    """Tukey HSD comparisons of mean CAAS score for every pair of work forms.

    Intervals and p-values are adjusted for the number of pairs. Forms with
    fewer than min_cell students are left out.
    """
    columns = ["form_a", "form_b", "difference", "ci_low", "ci_high", "p_adj"]
    d = df.dropna(subset=["work_form", outcome])
    wanted = cp.FORM_ORDER if forms is None else [f for f in cp.FORM_ORDER if f in set(forms)]
    present = [f for f in wanted if (d["work_form"] == f).sum() >= min_cell]
    if len(present) < 2:
        return pd.DataFrame(columns=columns)

    groups = [d.loc[d["work_form"] == f, outcome].to_numpy(float) for f in present]
    result = stats.tukey_hsd(*groups)
    ci = result.confidence_interval(confidence_level=0.95)
    rows = [{"form_a": present[i], "form_b": present[j],
             "difference": result.statistic[i, j],        # mean of a minus mean of b
             "ci_low": ci.low[i, j], "ci_high": ci.high[i, j],
             "p_adj": result.pvalue[i, j]}
            for i, j in combinations(range(len(present)), 2)]
    return pd.DataFrame(rows, columns=columns)


def adjusted_residuals(counts):
    """Adjusted standardized residuals for a groups-by-work-form counts table.

    r = (observed - expected) / sqrt(expected * (1 - row share) * (1 - column share)).
    Under independence each r is approximately standard normal, so values
    beyond +/-2 mark cells that depart from the overall mix.
    """
    obs = counts.to_numpy(float)
    n = obs.sum()
    row = obs.sum(axis=1, keepdims=True)
    col = obs.sum(axis=0, keepdims=True)
    expected = row @ col / n
    with np.errstate(divide="ignore", invalid="ignore"):
        resid = (obs - expected) / np.sqrt(expected * (1 - row / n) * (1 - col / n))
    return pd.DataFrame(resid, index=counts.index, columns=counts.columns)


def largest_departures(shares, counts, k=2):
    """The k cells with the largest absolute adjusted residual, with the group's
    share and the overall share of that work form."""
    resid = adjusted_residuals(counts)
    overall = counts.sum(axis=0) / counts.to_numpy().sum() * 100
    cells = resid.stack().dropna()
    top = cells.reindex(cells.abs().sort_values(ascending=False).index[:k])
    return [{"group": group, "form": form, "resid": float(r),
             "share": float(shares.loc[group, form]), "overall": float(overall[form])}
            for (group, form), r in top.items()]


def chi_square_permutation(df, by, groups=None, n_perm=2000, seed=SEED):
    """Permutation p-value for the chi-square test of work form by `by`.

    Work-form labels are shuffled across students, which keeps both margins
    fixed, and the chi-square statistic is recomputed each time. The p-value
    is the share of shuffles with a statistic at least as large as observed.
    Use it when some expected counts are below 5, where the chi-square
    approximation is unreliable.
    """
    d = df.dropna(subset=[by, "work_form"])
    if groups is not None:
        d = d.loc[d[by].astype(str).isin([str(g) for g in groups])]
    g = pd.Categorical(d[by].astype(str)).codes
    f = pd.Categorical(d["work_form"].astype(str)).codes
    n_g, n_f = g.max() + 1, f.max() + 1

    def statistic(form_codes):
        table = np.bincount(g * n_f + form_codes, minlength=n_g * n_f).reshape(n_g, n_f)
        return ((table - expected) ** 2 / expected).sum()

    observed = np.bincount(g * n_f + f, minlength=n_g * n_f).reshape(n_g, n_f)
    expected = observed.sum(axis=1, keepdims=True) * observed.sum(axis=0, keepdims=True) / len(f)
    stat = statistic(f)
    rng = np.random.default_rng(seed)
    exceed = sum(statistic(rng.permutation(f)) >= stat - 1e-9 for _ in range(n_perm))
    return (exceed + 1) / (n_perm + 1)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_adjusted_gaps(table, info, title=None):
    """Raw (hollow) and adjusted (filled) differences from the reference form,
    with 95% intervals."""
    forms = [f for f in cp.FORM_ORDER if f in set(table["work_form"])]
    t = table.set_index("work_form").loc[forms]

    fig, ax = plt.subplots(figsize=(9, 0.8 * len(forms) + 2.2))
    for i, form in enumerate(forms):
        r, color = t.loc[form], cp.FORM_COLORS[form]
        ax.errorbar(r["raw_diff"], i - 0.17,
                    xerr=[[r["raw_diff"] - r["raw_ci_low"]], [r["raw_ci_high"] - r["raw_diff"]]],
                    fmt="o", color=color, mfc="white", mec=color, mew=2,
                    elinewidth=1.6, capsize=3, markersize=8)
        ax.errorbar(r["adj_diff"], i + 0.17,
                    xerr=[[r["adj_diff"] - r["adj_ci_low"]], [r["adj_ci_high"] - r["adj_diff"]]],
                    fmt="o", color=color, elinewidth=2.8, capsize=4, markersize=8)

    ax.axvline(0, color="#333333", linewidth=1.2)
    ax.text(0, -0.62, f"{info['reference']} (n={info['n_reference']:,})",
            ha="center", va="bottom", fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    ax.set_yticks(range(len(forms)), [f"{f}  (n={int(t.loc[f, 'n']):,})" for f in forms])
    ax.set_ylim(len(forms) - 0.5, -0.75)
    ax.set_xlabel(f"Difference in {cp.CAAS_LABELS[info['outcome']].lower()} "
                  f"vs. {lower_first(info['reference'])} (points on the 1-5 scale)")
    handles = [Line2D([], [], marker="o", linestyle="none", color="#333333", mfc="white",
                      mew=2, markersize=8, label="Raw difference"),
               Line2D([], [], marker="o", linestyle="none", color="#333333", markersize=8,
                      label="Adjusted difference")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)
    ax.grid(axis="y", visible=False)
    if title:
        ax.set_title(title, pad=34)
    fig.tight_layout()
    return fig


def plot_scree(table, info, n_show=12, title=None):
    """Eigenvalues of the first n_show components, with the parallel-analysis
    threshold (95th percentile of eigenvalues from random data)."""
    t = table.head(n_show)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(t["component"], t["eigenvalue"], marker="o", color="#18453B", linewidth=2.2,
            markersize=7, label="CAAS items")
    ax.plot(t["component"], t["parallel_95"], linestyle="--", color="#D55E00", linewidth=2,
            label="Random data (95th percentile)")
    for _, r in t.head(4).iterrows():
        ax.annotate(f"{r['eigenvalue']:.2f}", (r["component"], r["eigenvalue"]),
                    xytext=(8, 4), textcoords="offset points", fontsize=9.5)
    ax.set_xticks(t["component"])
    ax.set_xlabel("Component")
    ax.set_ylabel("Eigenvalue")
    ax.legend(loc="upper right")
    ax.set_title(title or f"{info['n_parallel']} components exceed the random-data threshold")
    fig.tight_layout()
    return fig


def plot_loadings(loadings, title=None):
    """Heatmap of factor loadings, items grouped by their intended dimension.
    Outlined cells mark each item's intended dimension."""
    values = loadings.to_numpy(float)
    fig, ax = plt.subplots(figsize=(7.5, 9))
    image = ax.imshow(values, cmap="Blues", vmin=0, vmax=0.9, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                fontweight="bold", color="white" if v >= 0.5 else "black")
    for i, item in enumerate(loadings.index):
        j = DIMENSION_ORDER.index(ITEM_DIMENSION[item])
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                   edgecolor="#D55E00", linewidth=2))
    ax.set_xticks(range(values.shape[1]), loadings.columns)
    ax.xaxis.tick_top()
    ax.set_yticks(range(values.shape[0]), [item_label(i) for i in loadings.index])
    ax.grid(False)
    fig.colorbar(image, ax=ax, label="Loading", shrink=0.6)
    if title:
        ax.set_title(title, pad=28)
    fig.tight_layout()
    return fig


def plot_residuals(resid, title=None):
    """Heatmap of adjusted standardized residuals (groups by work form)."""
    values = resid.to_numpy(float)
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(resid) + 1.6))
    image = ax.imshow(values, cmap="RdBu_r", vmin=-4, vmax=4, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        if np.isfinite(v):
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=9.5,
                    fontweight="bold", color="white" if abs(v) >= 2.5 else "black")
    ax.set_xticks(range(resid.shape[1]), resid.columns, rotation=20, ha="right")
    ax.set_yticks(range(resid.shape[0]), resid.index)
    ax.grid(False)
    fig.colorbar(image, ax=ax, label="Adjusted residual", shrink=0.8)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig