"""Run everything: python -m explainable_screening.pipeline"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from fairlearn.metrics import MetricFrame
from jinja2 import Template
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .calibration import calibration_table, expected_calibration_error, plot_calibration
from .cleaning import CATEGORICAL, DPQ_ITEMS, FEATURES, NUMERIC, clean, load_raw
from .download import download

RESULTS = Path("results")
SEED = 2027
# XGBoost has to beat logistic regression by this much cross-validated AUC to be preferred.
MIN_GAIN = 0.01


def preprocessor() -> ColumnTransformer:
    """Imputation lives inside the pipeline so it only ever learns from training rows."""
    numeric = Pipeline(
        [
            ("fill", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("fill", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])


def fit_models(X: pd.DataFrame, y: pd.Series) -> tuple[dict[str, Pipeline], dict]:
    """Tune both models on the same folds. Returns fitted models and cross-validated AUCs."""
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    logistic = GridSearchCV(
        Pipeline([("prep", preprocessor()), ("model", LogisticRegression(max_iter=2000))]),
        {"model__alpha": [0.3, 1, 3, 10, 30, 100, 300]},
        scoring="roc_auc",
        cv=folds,
    ).fit(X, y)
    boosted = RandomizedSearchCV(
        Pipeline(
            [
                ("prep", preprocessor()),
                ("model", XGBClassifier(random_state=SEED, n_jobs=4, eval_metric="logloss")),
            ]
        ),
        {
            "model__n_estimators": [100, 200, 400],
            "model__max_depth": [2, 3, 4],
            "model__learning_rate": [0.02, 0.05, 0.1],
            "model__subsample": [0.7, 0.9],
            "model__colsample_bytree": [0.6, 0.9],
            "model__min_child_weight": [1, 5, 15],
        },
        n_iter=25,
        scoring="roc_auc",
        cv=folds,
        random_state=SEED,
    ).fit(X, y)
    # Fresh folds, so neither model is scored on the split that picked its settings.
    check = StratifiedKFold(5, shuffle=True, random_state=SEED + 1)
    models = {"Logistic regression": logistic.best_estimator_, "XGBoost": boosted.best_estimator_}
    cv = {}
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=check, scoring="roc_auc")
        cv[name] = {"auc_mean": scores.mean(), "auc_sd": scores.std(ddof=1)}
    return models, cv


def auc_interval(y: np.ndarray, p: np.ndarray, draws: int = 1000) -> list[float]:
    """95% bootstrap interval for ROC AUC, resampling people."""
    rng, stats = np.random.default_rng(SEED), []
    for _ in range(draws):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            stats.append(roc_auc_score(y[idx], p[idx]))
    return [float(v) for v in np.percentile(stats, [2.5, 97.5])]


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "roc_auc": roc_auc_score(y, p),
        "roc_auc_ci": auc_interval(y, p),
        "pr_auc": average_precision_score(y, p),
        "pr_auc_baseline": float(np.mean(y)),
        "brier": brier_score_loss(y, p),
        "brier_baseline": float(np.mean(y) * (1 - np.mean(y))),
        "calibration_error": expected_calibration_error(calibration_table(y, p)),
    }


def group_table(test: pd.DataFrame, p: np.ndarray, threshold: float) -> pd.DataFrame:
    """The same measurements for each sex, age band and income band."""
    groups = {
        "sex": test["sex"],
        "age": pd.cut(
            test["age"], [17, 34, 49, 64, 120], labels=["18-34", "35-49", "50-64", "65+"]
        ),
        "income": pd.cut(
            test["income_ratio"],
            [-0.01, 1.3, 3.5, 5.0],
            labels=["low (<=1.3x poverty line)", "middle (1.3-3.5x)", "high (>3.5x)"],
        )
        .cat.add_categories("not reported")
        .fillna("not reported"),
    }
    y, rows = test["high_score"].to_numpy(), []
    flagged = (p >= threshold).astype(int)
    for kind, values in groups.items():
        frame = MetricFrame(
            metrics={
                "found": lambda t, f: float(f[t == 1].mean()),
                "false_alarm": lambda t, f: float(f[t == 0].mean()),
            },
            y_true=y,
            y_pred=flagged,
            sensitive_features=values.astype(str).to_numpy(),
        ).by_group
        for level in values.cat.categories if hasattr(values, "cat") else sorted(values.unique()):
            m = (values == level).to_numpy()
            low, high = auc_interval(y[m], p[m])
            rows.append(
                {
                    "group": kind,
                    "level": str(level),
                    "n": int(m.sum()),
                    "scored_10_plus": int(y[m].sum()),
                    "observed_rate": y[m].mean(),
                    "predicted_rate": p[m].mean(),
                    "auc": roc_auc_score(y[m], p[m]),
                    "auc_low": low,
                    "auc_high": high,
                    **frame.loc[str(level)].to_dict(),
                }
            )
    return pd.DataFrame(rows)


def original_names(prep: ColumnTransformer) -> list[str]:
    """Map each engineered column back to the question it came from."""
    names = []
    for name in prep.get_feature_names_out():
        bare = name.split("__", 1)[1].removeprefix("missingindicator_")
        names.append(next(f for f in sorted(FEATURES, key=len, reverse=True) if bare.startswith(f)))
    return names


def explain(model: Pipeline, train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.Series, list]:
    """SHAP values summed back to the original questions, plus three individual cases."""
    prep, final = model.named_steps["prep"], model.named_steps["model"]
    background = prep.transform(train[FEATURES])
    rows = prep.transform(test[FEATURES])
    explainer = (
        shap.LinearExplainer(final, background)
        if isinstance(final, LogisticRegression)
        else shap.TreeExplainer(final)
    )
    values = pd.DataFrame(explainer.shap_values(rows), columns=original_names(prep))
    values = values.T.groupby(level=0).sum().T
    importance = values.abs().mean().sort_values(ascending=False)

    p = model.predict_proba(test[FEATURES])[:, 1]
    order = np.argsort(p)
    picks = {
        "lowest prediction": order[0],
        "middle prediction": order[len(order) // 2],
        "highest prediction": order[-1],
    }
    cases = []
    for label, i in picks.items():
        top = values.iloc[i].sort_values(key=np.abs, ascending=False).head(5)
        cases.append(
            {
                "case": label,
                "predicted": float(p[i]),
                "scored_10_plus": bool(test["high_score"].iloc[i]),
                "drivers": [
                    {
                        "feature": f,
                        "value": "missing" if pd.isna(v := test[f].iloc[i]) else str(v),
                        "push": float(s),
                    }
                    for f, s in top.items()
                ],
            }
        )
    return importance, cases


def bar_chart(series: pd.Series, title: str, xlabel: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 0.34 * len(series) + 1.2))
    s = series[::-1]
    ax.barh(s.index, s.values, color="#2a78d6", height=0.65)
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def group_chart(groups: pd.DataFrame, path: Path) -> None:
    g = groups[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    labels = g["group"] + ": " + g["level"]
    ax.errorbar(
        g["auc"],
        labels,
        xerr=[g["auc"] - g["auc_low"], g["auc_high"] - g["auc"]],
        fmt="o",
        color="#2a78d6",
        ecolor="#9db9dd",
        lw=2,
    )
    ax.axvline(0.5, color="#8a8a85", ls="--", lw=1)
    ax.set_xlabel("ROC AUC with 95% interval (0.5 = coin flip)")
    ax.set_title("How well the model ranks people, by group", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    download()
    frames = load_raw()
    data = clean(frames)

    explore = {
        "questionnaire_records": len(frames["DPQ_L"]),
        "complete_adults": len(data),
        "scored_10_plus": int(data["high_score"].sum()),
        "share_10_plus": data["high_score"].mean(),
        "items_with_code_7_or_9": int(frames["DPQ_L"][DPQ_ITEMS].isin([7, 9]).sum().sum()),
        "missing_share": data[FEATURES].isna().mean().sort_values(ascending=False).to_dict(),
        "missing_income_by_age": data.groupby(
            pd.cut(data["age"], [17, 34, 49, 64, 120]), observed=True
        )["income_ratio"]
        .apply(lambda s: s.isna().mean())
        .rename(index=str)
        .to_dict(),
    }

    train, test = train_test_split(
        data, test_size=0.25, stratify=data["high_score"], random_state=SEED
    )
    models, cv = fit_models(train[FEATURES], train["high_score"])
    gain = cv["XGBoost"]["auc_mean"] - cv["Logistic regression"]["auc_mean"]
    chosen = "XGBoost" if gain >= MIN_GAIN else "Logistic regression"

    y = test["high_score"].to_numpy()
    predictions = {n: m.predict_proba(test[FEATURES])[:, 1] for n, m in models.items()}
    metrics = {n: scores(y, p) for n, p in predictions.items()}
    # Flag the same share of people as really scored 10+ in training, chosen without the test set.
    threshold = float(
        np.quantile(
            models[chosen].predict_proba(train[FEATURES])[:, 1], 1 - train["high_score"].mean()
        )
    )
    groups = group_table(test, predictions[chosen], threshold)
    importance, cases = explain(models[chosen], train, test)

    groups.to_csv(RESULTS / "groups.csv", index=False)
    importance.rename("mean_abs_shap").to_csv(RESULTS / "importance.csv")
    plot_calibration(
        {n: calibration_table(y, p) for n, p in predictions.items()}, RESULTS / "calibration.png"
    )
    bar_chart(
        importance,
        "What moves the prediction most",
        "Average SHAP size (log-odds)",
        RESULTS / "importance.png",
    )
    group_chart(groups, RESULTS / "groups.png")
    summary = {
        "explore": explore,
        "train_rows": len(train),
        "test_rows": len(test),
        "cross_validation": cv,
        "chosen": chosen,
        "threshold": threshold,
        "test": metrics,
        "cases": cases,
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2, default=float), "utf-8")
    template = Template(Path("report_template.html").read_text("utf-8"), autoescape=True)
    html = template.render(s=summary, groups=groups.to_dict("records"))
    (RESULTS / "report.html").write_text(html, "utf-8")
    print(json.dumps({"cv": cv, "chosen": chosen, "test": metrics}, indent=2, default=float))
    print(groups.round(3).to_string())


if __name__ == "__main__":
    main()
