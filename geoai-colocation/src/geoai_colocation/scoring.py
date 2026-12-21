"""Stage 4 - calibrated containment classifier + thresholding."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd

from .config import DETOUR_MAX, FEATURE_NAMES, Config

CONFIRMED, REVIEW, OUTSIDE = "CONFIRMED_INSIDE", "NEEDS_QA_REVIEW", "OUTSIDE_SEPARATE"


def classify(p: float, cfg: Config) -> str:
    if p >= cfg.confirmed_threshold:
        return CONFIRMED
    if p >= cfg.review_threshold:
        return REVIEW
    return OUTSIDE


def heuristic_probability(row: pd.Series) -> float:
    """Bootstrap scorer used until labelled pairs exist. Geometry + names only.

    With building footprints: containment in the premises polygon dominates.
    Without them (premises = point buffer), the score is a smooth function of the
    school-to-anganwadi distance r, allowing the 5-25 m GPS drift from the blueprint:
    r<=17 m -> CONFIRMED (<=25 m if names match), up to ~30 m (~40 m with a name match) -> REVIEW,
    beyond -> OUTSIDE. Names are weak evidence: every anganwadi in a village shares its name.
    """
    name = row["name_token_similarity"] / 100.0
    db = row["dist_to_building_m"]
    if db is None or (isinstance(db, float) and math.isnan(db)):
        radius = math.sqrt(max(row["premises_area_sqm"], 0.0) / math.pi)
        r = 0.0 if row["is_strictly_inside"] else row["dist_to_premises_m"] + radius
        z = 3.0 - 0.10 * r + 1.0 * name
    else:
        # The premises boundary is an inferred 10 m buffer around a building cluster, not a
        # surveyed wall, so distance to it must stay continuous: an earlier version used a
        # +4.0 step on is_strictly_inside, which made CONFIRMED exactly equivalent to
        # "inside" and pushed anganwadis 0.1 m outside straight to OUTSIDE, emptying the QA
        # queue (54 -> 6 review cases). Being inside is still the strongest single signal,
        # but just-outside now lands in review: with no name match the review band runs to
        # ~12 m, and to ~33 m when the names agree. Names stay weak (0.9) because every
        # anganwadi in a village repeats the village name.
        d = row["dist_to_premises_m"]
        z = (0.35 + 1.22 * row["is_strictly_inside"] - 0.045 * d
             - 0.003 * min(db, 100.0) + 0.9 * name)
    return 1.0 / (1.0 + math.exp(-z))


def relational_probability(row, cfg: Config | None = None) -> float:
    """Co-location probability from boundary-free evidence. No polygon, no SAM, no SkyCLIP.

    Calibrated against 53 pairs adjudicated from open imagery (eval/ground_truth_pooled.csv:
    23 yes, 21 no, 9 genuinely undecidable). On the 44 decisive pairs the separation alone
    ranks at AUC 0.983, and the three-tier boundary below falls straight out of the data:

        <= 25 m   18/18 correct, precision 100% (95% CI 81-100)  -> confirm
        25-36 m   5 yes / 5 no / 5 undecidable, a coin flip      -> review, always
        >  36 m   no true co-location was ever observed          -> outside

    Two features override a short distance, because both were seen to do so in the imagery:
    a motorable road cut by the line between the pair, and other buildings standing on that
    line. Name similarity is deliberately absent - it produced the only false promotion in
    the evaluation (identical village names across a road), and every anganwadi in a village
    repeats the village name.
    """
    sep = float(row["separation_m"])
    major = float(row.get("major_crossings", 0) or 0)
    on_path = float(row.get("buildings_on_path", 0) or 0)
    if on_path and _can_walk_round(row):
        on_path = 0.0
    z = 6.0 - 0.20 * sep - 2.5 * major - 0.9 * max(0.0, on_path - 1.0)
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def _can_walk_round(row) -> bool:
    """True when the buildings on the line can be walked around without crossing a road.

    A road between two facilities cannot be undone by walking further - it is a boundary
    wherever you meet it. A building can: a classroom block standing in the middle of its
    own schoolyard sits on the straight line while both points stay inside the same wall.
    So when `walkaround.walk_around` finds a road-free route whose length is at most
    DETOUR_MAX times the straight-line distance, the buildings were furniture and their
    penalty is dropped. No route, or only a long way round, and they stand as evidence.

    The ratio cap matters: without it, any pair with an open field somewhere in the 60 m
    window would be forgiven, which is most of rural Maharashtra. A route 1.6x the
    straight line is a walk round a block; a route 3x it has left the compound.
    """
    if not row.get("walk_ok"):
        return False
    ratio = row.get("detour_ratio")
    if ratio is None or (isinstance(ratio, float) and math.isnan(ratio)):
        return False
    return float(ratio) <= DETOUR_MAX


def _make_base(seed: int):
    try:
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
                             colsample_bytree=0.9, eval_metric="logloss", random_state=seed)
    except ImportError:  # sklearn's histogram GBM also handles NaN natively
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300,
                                              random_state=seed)


def train(features: pd.DataFrame, labels: pd.Series, seed: int = 0, folds: int = 5):
    """5-fold stratified CV (out-of-fold probabilities) + sigmoid calibration. Returns (model, report)."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    X, y = features[FEATURE_NAMES].astype(float), labels.astype(int)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    model = CalibratedClassifierCV(_make_base(seed), method="sigmoid", cv=cv)
    oof = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    model.fit(X, y)
    report = {
        "n": int(len(y)), "positives": int(y.sum()),
        "roc_auc": float(roc_auc_score(y, oof)),
        "avg_precision": float(average_precision_score(y, oof)),
        "threshold_for_95_precision": precision_threshold(y.values, oof, 0.95),
    }
    return model, report


def precision_threshold(y_true: np.ndarray, p: np.ndarray, target: float = 0.95) -> float | None:
    """Lowest probability threshold whose precision >= target (None if unreachable)."""
    from sklearn.metrics import precision_recall_curve
    prec, _rec, thr = precision_recall_curve(y_true, p)
    ok = np.where(prec[:-1] >= target)[0]
    return float(thr[ok[0]]) if len(ok) else None


def predict(model, features: pd.DataFrame) -> np.ndarray:
    if model is None:
        return features.apply(heuristic_probability, axis=1).to_numpy()
    return model.predict_proba(features[FEATURE_NAMES].astype(float))[:, 1]
