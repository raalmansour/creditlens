"""CreditLens: research prototype for one-year corporate bankruptcy classification."""
from pathlib import Path
from collections import OrderedDict
import json
import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, average_precision_score, roc_auc_score,
    precision_score, recall_score, f1_score, fbeta_score, confusion_matrix,
    precision_recall_curve, roc_curve, balanced_accuracy_score)
from xgboost import XGBClassifier, DMatrix
import joblib

SEED = 42
TARGET = "bankrupt"
# Descriptive aliases for the UCI source's 64 documented financial variables.
FEATURE_NAMES = [
    "net_profit_to_assets","liabilities_to_assets","working_capital_to_assets","current_ratio",
    "net_liquid_resources_days","retained_earnings_to_assets","ebit_to_assets","equity_to_liabilities",
    "sales_to_assets","equity_to_assets","gross_profit_adjusted_to_assets","gross_profit_to_short_term_liabilities",
    "profit_and_depreciation_to_sales","gross_profit_plus_interest_to_assets","liability_coverage_days",
    "gross_profit_and_depreciation_to_liabilities","assets_to_liabilities","gross_profit_to_assets",
    "gross_profit_to_sales","inventory_days","sales_growth_ratio","operating_profit_to_assets",
    "net_profit_to_sales","three_year_gross_profit_to_assets","equity_less_share_capital_to_assets",
    "net_profit_and_depreciation_to_liabilities","operating_profit_to_finance_costs",
    "working_capital_to_fixed_assets","log_total_assets","net_liabilities_to_sales",
    "gross_profit_plus_interest_to_sales","current_liability_days_cost","operating_expenses_to_short_term_liabilities",
    "operating_expenses_to_liabilities","profit_on_sales_to_assets","total_sales_to_assets",
    "quick_assets_to_long_term_liabilities","constant_capital_to_assets","profit_on_sales_margin",
    "cash_like_assets_to_short_term_liabilities","liability_to_operating_cash_proxy",
    "operating_profit_to_sales","receivable_and_inventory_days","receivable_days","net_profit_to_inventory",
    "quick_ratio","inventory_days_cost","ebitda_to_assets","ebitda_to_sales",
    "current_assets_to_liabilities","short_term_liabilities_to_assets","short_term_liability_days_cost",
    "equity_to_fixed_assets","constant_capital_to_fixed_assets","working_capital_amount","gross_sales_margin",
    "net_quick_assets_to_adjusted_sales","costs_to_sales","long_term_liabilities_to_equity",
    "sales_to_inventory","sales_to_receivables","short_term_liability_days_sales","sales_to_short_term_liabilities",
    "sales_to_fixed_assets",
]
RAW_MAP = {f"Attr{i+1}": n for i,n in enumerate(FEATURE_NAMES)}
EXCLUDED = {"Attr24": "Three-year gross profit: timing relative to the prediction date is not explicit."}
DERIVED = {
    "negative_working_capital": "1 if working capital / total assets is negative; missing ratio stays missing.",
    "negative_equity": "1 if equity / total assets is negative; missing ratio stays missing.",
    "operating_loss": "1 if operating profit / total assets is negative; missing ratio stays missing.",
    "missing_ratio_count": "Number of missing original ratios among the included predictors.",
}
MODEL_NAMES = ["Majority baseline","Logistic regression","XGBoost"]

def load_raw(path):
    data, _ = arff.loadarff(str(path))
    df = pd.DataFrame(data)
    assert list(df.columns) == list(RAW_MAP) + ["class"], "Unexpected source columns"
    df["class"] = df["class"].str.decode("ascii").astype(int)
    if df["class"].isna().any() or not set(df["class"].unique()) <= {0,1}:
        raise ValueError("Target must be binary 0/1")
    df.insert(0, "record_id", np.arange(1,len(df)+1))
    return df.rename(columns={"class": TARGET})

def clean_raw(raw):
    original = list(RAW_MAP)
    clean = raw.copy()
    clean[original] = clean[original].replace([np.inf,-np.inf],np.nan)
    clean = clean.drop_duplicates(subset=original+[TARGET]).copy()
    if clean.duplicated(subset=original).any():
        raise ValueError("Identical predictors with conflicting labels: group or resolve before splitting")
    return clean.reset_index(drop=True)

def build_features(clean):
    x = clean[[c for c in RAW_MAP if c not in EXCLUDED]].rename(columns=RAW_MAP).copy()
    x["missing_ratio_count"] = x.isna().sum(axis=1)
    for output,source in [
        ("negative_working_capital","working_capital_to_assets"),
        ("negative_equity","equity_to_assets"),
        ("operating_loss","operating_profit_to_assets"),
    ]:
        x[output] = (x[source] < 0).astype(float).where(x[source].notna())
    return x

def split_data(y, seed=SEED):
    all_i=np.arange(len(y))
    train, temp = train_test_split(all_i,test_size=.4,stratify=y,random_state=seed)
    val, test = train_test_split(temp,test_size=.5,stratify=y.iloc[temp],random_state=seed)
    return {"train": train,"validation": val,"test": test}

class QuantileClipper(BaseEstimator, TransformerMixin):
    """Fit limits on the training set only. Handles NaN after median imputation."""
    def __init__(self, lower=.01, upper=.99):
        self.lower=lower; self.upper=upper
    def fit(self, X, y=None):
        x=np.asarray(X,dtype=float)
        self.lo_=np.nanquantile(x,self.lower,axis=0)
        self.hi_=np.nanquantile(x,self.upper,axis=0)
        return self
    def transform(self,X):
        return np.clip(np.asarray(X,dtype=float),self.lo_,self.hi_)

def make_models(y_train):
    ratio=float((y_train==0).sum()/(y_train==1).sum())
    return OrderedDict([
        ("Majority baseline",Pipeline([
            ("median",SimpleImputer(strategy="median")),("classifier",DummyClassifier(strategy="prior"))])),
        ("Logistic regression",Pipeline([
            ("median",SimpleImputer(strategy="median")),
            ("clip",QuantileClipper()),
            ("scale",StandardScaler()),
            ("classifier",LogisticRegression(C=1.0,class_weight="balanced",max_iter=2500,random_state=SEED))])),
        ("XGBoost",XGBClassifier(n_estimators=350,max_depth=3,learning_rate=.04,
            min_child_weight=2,subsample=.85,colsample_bytree=.85,reg_lambda=4,
            scale_pos_weight=ratio,eval_metric="logloss",tree_method="hist",
            n_jobs=4,random_state=SEED)),
    ])

def score_positive(model, x):
    return model.predict_proba(x)[:,1]

def choose_threshold(y_true, scores, beta=2):
    """Choose threshold maximizing F-beta on VALIDATION ONLY; prefer larger in ties."""
    p,r,t=precision_recall_curve(y_true,scores)
    f=np.divide((1+beta**2)*p[:-1]*r[:-1], beta**2*p[:-1]+r[:-1],
                out=np.zeros_like(t,dtype=float),where=(beta**2*p[:-1]+r[:-1])!=0)
    best=np.flatnonzero(np.isclose(f,f.max()))
    return float(t[best[-1]])

def evaluate(y, scores, threshold):
    pred=(scores>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {
        "threshold":float(threshold),"accuracy":accuracy_score(y,pred),
        "balanced_accuracy":balanced_accuracy_score(y,pred),
        "precision":precision_score(y,pred,zero_division=0),
        "recall":recall_score(y,pred,zero_division=0),
        "f1":f1_score(y,pred,zero_division=0),
        "f2":fbeta_score(y,pred,beta=2,zero_division=0),
        "average_precision":average_precision_score(y,scores),
        "roc_auc":roc_auc_score(y,scores),
        "tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),
        "n":int(len(y)),"positive":int(sum(y)),
    }

def feature_dictionary():
    rows=[{"source_column":c,"feature":n,"included":c not in EXCLUDED,
           "notes":EXCLUDED.get(c,"Financial ratio from UCI data dictionary; original units/scale retained.")}
          for c,n in RAW_MAP.items()]
    rows.extend({"source_column":"derived","feature":k,"included":True,"notes":v} for k,v in DERIVED.items())
    return pd.DataFrame(rows)

def run(root):
    root=Path(root)
    reports=root/"reports"; reports.mkdir(exist_ok=True)
    models_path=root/"models";models_path.mkdir(exist_ok=True)
    raw=load_raw(root/"data/raw/5year.arff")
    clean=clean_raw(raw)
    x=build_features(clean); y=clean[TARGET]
    parts=split_data(y); a,b,c=[parts[k] for k in ("train","validation","test")]
    split_labels=np.empty(len(clean),dtype=object)
    for label,inds in parts.items(): split_labels[inds]=label
    clean[["record_id",TARGET]].assign(split=split_labels).to_csv(reports/"split_assignment.csv",index=False)
    cls=[]
    for label,frame in [("raw",raw),("deduplicated",clean)]:
        for target,n in frame[TARGET].value_counts().sort_index().items():
            cls.append({"stage":label,"actual_label":int(target),"records":int(n),
                        "share":float(n/len(frame))})
    pd.DataFrame(cls).to_csv(reports/"class_distribution.csv",index=False)
    missing=pd.DataFrame({"source_column":list(RAW_MAP),"feature":list(RAW_MAP.values()),
         "missing_count":raw[list(RAW_MAP)].isna().sum().values,
         "missing_pct":100*raw[list(RAW_MAP)].isna().mean().values})
    missing.sort_values("missing_count",ascending=False).to_csv(reports/"missingness.csv",index=False)
    feature_dictionary().to_csv(reports/"feature_dictionary.csv",index=False)
    # Diagnostics of the training partition only, so holdout labels don't shape models.
    summary=[]
    for feature in x.columns:
        z=x.iloc[a][feature]
        for target in (0,1):
            vals=z[y.iloc[a].eq(target).values]
            summary.append({"feature":feature,"actual_label":target,"observed":int(vals.notna().sum()),
                            "median":vals.median(),"q25":vals.quantile(.25),"q75":vals.quantile(.75)})
    pd.DataFrame(summary).to_csv(reports/"training_feature_summary.csv",index=False)
    models=make_models(y.iloc[a])
    all_metrics=[]; prediction_rows=[]; curves=[]; roc=[]; thresholds={}; validation_ap={}
    for name,model in models.items():
        model.fit(x.iloc[a],y.iloc[a])
        vs=score_positive(model,x.iloc[b]); ts=score_positive(model,x.iloc[c])
        threshold=.5 if name=="Majority baseline" else choose_threshold(y.iloc[b],vs)
        thresholds[name]=threshold
        mv=evaluate(y.iloc[b],vs,threshold); mt=evaluate(y.iloc[c],ts,threshold)
        validation_ap[name]=mv["average_precision"]
        all_metrics.extend([{"model":name,"split":"validation",**mv},{"model":name,"split":"test",**mt}])
        predicted=(ts>=threshold).astype(int)
        for record,actual,score,pred in zip(clean.iloc[c]["record_id"],y.iloc[c],ts,predicted):
            prediction_rows.append({"record_id":int(record),"model":name,"actual_label":int(actual),
                "model_score":float(score),"threshold":threshold,"predicted_label":int(pred),
                "outcome":("TP" if actual==1 and pred==1 else "FP" if actual==0 and pred==1 else "FN" if actual==1 else "TN")})
        pr,rc,_=precision_recall_curve(y.iloc[c],ts)
        curves.extend({"model":name,"recall":float(r),"precision":float(p),"point":i}
                      for i,(p,r) in enumerate(zip(pr,rc)))
        fpr,tpr,_=roc_curve(y.iloc[c],ts)
        roc.extend({"model":name,"fpr":float(f),"tpr":float(t),"point":i}
                   for i,(f,t) in enumerate(zip(fpr,tpr)))
    metrics=pd.DataFrame(all_metrics)
    metrics.to_csv(reports/"model_metrics.csv",index=False)
    pd.DataFrame(prediction_rows).to_csv(reports/"test_predictions.csv",index=False)
    pd.DataFrame(curves).to_csv(reports/"pr_curve.csv",index=False)
    pd.DataFrame(roc).to_csv(reports/"roc_curve.csv",index=False)
    confusion=[]
    for row in metrics.loc[metrics.split.eq("test")].to_dict("records"):
        for truth,pred,key in [(0,0,"tn"),(0,1,"fp"),(1,0,"fn"),(1,1,"tp")]:
            confusion.append({"model":row["model"],"actual_label":truth,"predicted_label":pred,
                       "outcome":key.upper(),"count":row[key]})
    pd.DataFrame(confusion).to_csv(reports/"confusion_matrix.csv",index=False)
    # SHAP values are the XGBoost booster TreeSHAP contributions in log-odds space.
    booster=models["XGBoost"].get_booster()
    dtest=DMatrix(x.iloc[c],feature_names=list(x.columns))
    contrib=booster.predict(dtest,pred_contribs=True)
    margin=booster.predict(dtest,output_margin=True)
    np.testing.assert_allclose(contrib.sum(axis=1),margin,atol=3e-4,rtol=1e-5)
    global_imp=pd.DataFrame({"feature":x.columns,"mean_abs_shap":np.abs(contrib[:,:-1]).mean(axis=0),
                            "mean_shap":contrib[:,:-1].mean(axis=0)}).sort_values("mean_abs_shap",ascending=False)
    global_imp["rank"]=np.arange(1,len(global_imp)+1)
    global_imp.to_csv(reports/"shap_global.csv",index=False)
    local_rows=[]
    xgb_scores=score_positive(models["XGBoost"],x.iloc[c])
    for row_index,(idx,score) in enumerate(zip(c,xgb_scores)):
        vals=x.iloc[idx].to_numpy(dtype=float)
        for col,feature in enumerate(x.columns):
            local_rows.append({"record_id":int(clean.iloc[idx]["record_id"]),"feature":feature,
                 "feature_value":float(vals[col]),"shap_log_odds":float(contrib[row_index,col]),
                 "abs_shap":abs(float(contrib[row_index,col])),"base_log_odds":float(contrib[row_index,-1]),
                 "model_score":float(score)})
    pd.DataFrame(local_rows).to_csv(reports/"shap_local.csv",index=False)
    test_features=clean.iloc[c][["record_id",TARGET]].reset_index(drop=True).join(x.iloc[c].reset_index(drop=True))
    test_features.to_csv(reports/"test_features.csv",index=False)
    lr=models["Logistic regression"].named_steps["classifier"]
    pd.DataFrame({"feature":x.columns,"standardized_coefficient":lr.coef_[0]}).sort_values(
        "standardized_coefficient",key=abs,ascending=False).to_csv(reports/"logistic_coefficients.csv",index=False)
    # Save local artifacts for repeatable inference, not for deployment.
    joblib.dump(models["Logistic regression"],models_path/"logistic_pipeline.joblib")
    models["XGBoost"].save_model(models_path/"xgboost.json")
    selection=max(["Logistic regression","XGBoost"],key=lambda m:validation_ap[m])
    # Illustrative record is first correctly flagged positive ordered by row ID; never used to tune.
    positives=np.where((y.iloc[c].to_numpy()==1)&(xgb_scores>=thresholds["XGBoost"]))[0]
    illustrative=int(clean.iloc[c[positives[np.argmin(clean.iloc[c[positives]]["record_id"].values)]]]["record_id"]) if len(positives) else None
    summary={
      "dataset":"UCI Polish Companies Bankruptcy, 5year.arff (one-year forecast)",
      "raw_records":len(raw),"clean_records":len(clean),"duplicates_removed":len(raw)-len(clean),
      "raw_missing_cells":int(raw[list(RAW_MAP)].isna().sum().sum()),
      "raw_rows_with_missing":int(raw[list(RAW_MAP)].isna().any(axis=1).sum()),
      "clean_positives":int(y.sum()),"feature_count":x.shape[1],"excluded_source_features":EXCLUDED,
      "split":{k:{"n":len(v),"positives":int(y.iloc[v].sum())} for k,v in parts.items()},
      "random_seed":SEED,"threshold_method":"maximize F2 on validation; majority baseline threshold fixed at 0.5",
      "model_selection":"highest validation average precision among the two trained classifiers",
      "selected_model":selection,"thresholds":thresholds,
      "illustrative_true_positive_record":illustrative,
      "warning":"Historical anonymized Polish records; weighted classification scores are not calibrated default probabilities. No firm IDs/dates for temporal or group validation. Research only.",
      "model_test_metrics":metrics[metrics.split.eq("test")].to_dict("records"),
    }
    (reports/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    return summary
