"""
shap_utils.py
-------------
Helpers to explain a scikit-learn Pipeline(pre -> LightGBM) with SHAP.

SHAP gives, for every prediction, how much each feature pushed the risk up or down
(in log-odds) from the average prediction. Summing a row's SHAP values plus the base
value gives exactly the model's raw output for that row.

One-hot columns (e.g. phase_structure, phase_mep) are summed back into their original
feature (phase) so managers see one number per business concept.
"""
import numpy as np
import pandas as pd


def transformed(pipe, X):
    """Apply the pipeline's preprocessing; return a dense matrix and column names."""
    Xt = pipe.named_steps["pre"].transform(X)
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    names = list(pipe.named_steps["pre"].get_feature_names_out())
    return np.asarray(Xt, dtype=float), names


def original_name(name, categorical):
    kind, rest = name.split("__", 1)
    if kind == "cat":
        for c in categorical:
            if rest.startswith(c + "_"):
                return c
    return rest


def shap_by_feature(pipe, X, categorical):
    """Return (DataFrame of SHAP values per original feature, base value in log-odds)."""
    import shap
    Xt, names = transformed(pipe, X)
    explainer = shap.TreeExplainer(pipe.named_steps["m"])
    sv = explainer.shap_values(Xt)
    if isinstance(sv, list):              # older shap: one array per class
        sv = sv[-1]
    sv = np.asarray(sv)
    if sv.ndim == 3:                      # (rows, features, classes)
        sv = sv[:, :, -1]
    base = float(np.ravel(explainer.expected_value)[-1])
    df = pd.DataFrame(sv, columns=names, index=X.index)
    groups = [original_name(n, categorical) for n in names]
    grouped = df.T.groupby(groups, sort=False).sum().T
    return grouped, base
