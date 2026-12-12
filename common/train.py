"""학습 절차 (전 모델 공통)

실험 이름 = {모델}_{tag} (base · tuned)
1. tune: Optuna, 5-fold CV TUNE_METRIC (BASE = trial 0)
2. finish: 5-fold OOF 예측 → OOF 임계값 → train 전체 학습 → test 채점
3. save: 1_scores/{name}.json · _preds/{name}_oof·test.parquet · _models/{name}.pkl
전처리는 make_model 파이프라인 안에서 fold별로 fit
"""
import json
import time
from datetime import datetime
import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, log_loss
from sklearn.model_selection import cross_val_predict
from common import config as C
from common.data import feature_version, load_data
from common.evaluate import fmt, scores, threshold_at_recall, threshold_max_f1


TUNE = {"pr_auc": (average_precision_score, "maximize"), "log_loss": (log_loss, "minimize")}


def tune(make_model, base, space, X, y, n_trials):
    if C.TUNE_SAMPLE_N and C.TUNE_SAMPLE_N < len(y):
        X = X.groupby(y, group_keys=False).sample(frac=C.TUNE_SAMPLE_N / len(y), random_state=C.RANDOM_STATE).sort_index()
        y = y.loc[X.index]

    metric, direction = TUNE[C.TUNE_METRIC]

    def objective(trial):
        model, aps = make_model(space(trial)), []
        for k, (tr, va) in enumerate(C.CV.split(X, y)):
            m = clone(model).fit(X.iloc[tr], y.iloc[tr])
            aps.append(metric(y.iloc[va], m.predict_proba(X.iloc[va])[:, 1]))
            trial.report(np.mean(aps), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(aps))

    optuna.logging.set_verbosity(optuna.logging.INFO)
    study = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=C.RANDOM_STATE),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
    study.enqueue_trial(base)
    study.optimize(objective, n_trials=n_trials)
    base_ap = study.trials[0].value
    print(f"tune: {len(y):,}명 | {C.TUNE_METRIC} base {base_ap:.4f} → best {study.best_value:.4f}")
    return {**base, **study.best_params}, {"tune_metric": C.TUNE_METRIC, "base_cv": base_ap, "tune_cv": study.best_value,
                                           "n_trials": n_trials, "tune_n": len(y)}


def finish(name, model, X_tr, y_tr, X_te, y_te, params, dry=False, **extra):
    t = time.time()
    oof = cross_val_predict(clone(model), X_tr, y_tr, cv=C.CV, method="predict_proba")[:, 1]
    model = clone(model).fit(X_tr, y_tr)
    p_te = model.predict_proba(X_te)[:, 1]
    return save(name, y_tr, oof, y_te, p_te, params, model, dry, fit_sec=round(time.time() - t, 1),
                columns=list(X_tr.columns), **extra)


def save(name, y_tr, oof, y_te, p_te, params, model=None, dry=False, **extra):
    name += "_dry" if dry else ""
    thr = threshold_at_recall(y_tr, oof)
    fold_ap = [average_precision_score(y_tr.iloc[va], np.asarray(oof)[va]) for _, va in C.CV.split(y_tr, y_tr)]
    out = {"model": name, "features": feature_version(), "params": params,
           "threshold": thr, "f1_max_threshold": threshold_max_f1(y_tr, oof),
           "oof": scores(y_tr, oof, thr), "oof_pr_auc_fold_std": float(np.std(fold_ap)),
           "test": scores(y_te, p_te, thr), **extra, "created": datetime.now().isoformat(timespec="seconds")}
    (C.SCORE_DIR / f"{name}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    pd.DataFrame({"p": oof}, index=y_tr.index).to_parquet(C.PRED_DIR / f"{name}_oof.parquet")
    pd.DataFrame({"p": p_te}, index=y_te.index).to_parquet(C.PRED_DIR / f"{name}_test.parquet")
    if model is not None:
        joblib.dump(model, C.MODEL_DIR / f"{name}.pkl")
    print(f"[{name}] OOF  {fmt(out['oof'])}\n[{name}] TEST {fmt(out['test'])}")
    return out


def load_preds(name, kind="oof"):
    return pd.read_parquet(C.PRED_DIR / f"{name}_{kind}.parquet")["p"]


def run(family, make_model, base, space=None, dry=False, n_trials=None, do_tune=True, tag=None, note="", drop=()):
    do_tune = bool(space) and do_tune
    tag = tag or ("tuned" if do_tune else "base")
    X_tr, X_te, y_tr, y_te = load_data(dry)
    if drop:
        X_tr, X_te = X_tr.drop(columns=list(drop)), X_te.drop(columns=list(drop))
        print(f"[drop] {list(drop)} → 변수 {X_tr.shape[1]}개")
    params, extra = base, {}
    if do_tune:
        params, extra = tune(make_model, base, space, X_tr, y_tr, n_trials or (3 if dry else C.N_TRIALS))
    return finish(f"{family}_{tag}", make_model(params), X_tr, y_tr, X_te, y_te, params, dry,
                  family=family, tag=tag, note=note, dropped=list(drop), **extra)


def cli(name, make_model, base, space=None, drop=()):
    ap = C.parser()
    ap.add_argument("--n-trials", type=int)
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--tag")
    ap.add_argument("--note", default="")
    a = C.parse(ap)
    run(name, make_model, base, space, a.dry, a.n_trials, not a.no_tune, a.tag, a.note, drop)
