from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import os, time, warnings

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error, r2_score, roc_auc_score

# optional libraries
try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except Exception:
    HAS_SMOTE = False

warnings.filterwarnings("ignore")
app = Flask(__name__)

# --- load data ---
DATA_PATH = os.path.normpath(os.path.join(app.root_path, "..", "data", "CollegePlacement.csv"))
df = pd.read_csv(DATA_PATH)

# global containers
models_trained = {}
_meta = {}
X_test_global = None
y_test_global = None
target_col = None
label_encoders = {}

# Add explicit target column name (set to None to use auto-detection)
TARGET_COLUMN = "YourTargetColumn"

# --- helpers ---
def detect_target(df):
    for name in ["Status", "Placement", "placed", "placement", "placed_status", "target"]:
        if name in df.columns:
            return name
    return None

def encode_df(df, target):
    encoders = {}
    d = df.copy()
    for c in d.select_dtypes(include="object").columns:
        if c == target: continue
        le = LabelEncoder()
        d[c] = le.fit_transform(d[c].astype(str))
        encoders[c] = le
    # target encoder
    le_t = LabelEncoder()
    d[target] = le_t.fit_transform(d[target].astype(str))
    return d, encoders, le_t

def eval_classif(clf, X, y):
    ypred = clf.predict(X)
    return {
        "model": clf,
        "accuracy": float(accuracy_score(y, ypred)),
        "precision": float(precision_score(y, ypred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y, ypred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y, ypred, average="weighted", zero_division=0))
    }

def eval_regress(clf, X, y):
    ypred = clf.predict(X)
    return {
        "model": clf,
        "mse": float(mean_squared_error(y, ypred)),
        "r2": float(r2_score(y, ypred))
    }

def get_model_description(name):
    desc = {
        "Random Forest": "Ensemble of decision trees, robust for classification.",
        "Logistic Regression": "Linear model for binary classification.",
        "XGBoost": "Optimized gradient boosting classifier (if available).",
        "KNN Regressor": "K-Nearest Neighbors regression baseline.",
        "Linear Regression": "Simple linear regression baseline."
    }
    return desc.get(name, "ML model")

def build_model_list():
    """Return list of model info dicts suitable for templates / API."""
    models = []
    meta = models_trained.get("_meta", {})
    for name, data in models_trained.items():
        if str(name).startswith("_"):
            continue
        info = {
            "name": name,
            "type": "Classification" if "accuracy" in data else "Regression",
            "train_time": data.get("train_time", "-"),
            "accuracy": data.get("accuracy", None),
            "precision": data.get("precision", None),
            "recall": data.get("recall", None),
            "f1": data.get("f1", None),
            "mse": data.get("mse", None),
            "r2": data.get("r2", None),
            "notes": get_model_description(name)
        }
        # Attempt to add a sample prediction (best-effort)
        try:
            scaler = meta.get("scaler")
            if X_test_global is not None and len(X_test_global) > 0:
                s = X_test_global.sample(1)
                clf = data.get("model")
                Xs = scaler.transform(s.values) if scaler is not None else s.values
                pred = clf.predict(Xs)[0] if clf is not None else None
                info["sample"] = s.iloc[0].to_dict()
                info["predicted"] = int(pred) if pred is not None else "-"
            else:
                info["sample"] = "-"
                info["predicted"] = "-"
        except Exception:
            info["sample"] = "-"
            info["predicted"] = "-"
        models.append(info)
    return models

# --- train minimal set of models (fast & robust) ---
def train_models():
    global models_trained, _meta, X_test_global, y_test_global, target_col, label_encoders
    if TARGET_COLUMN:
        target_col = TARGET_COLUMN if TARGET_COLUMN in df.columns else detect_target(df)
    else:
        target_col = detect_target(df)
    if target_col is None:
        print("Error: target column not found.")
        return

    dproc, encoders, le_target = encode_df(df, target_col)
    label_encoders = encoders

    X = dproc.drop(columns=[target_col])
    y = dproc[target_col]

    # split
    stratify = y if len(np.unique(y)) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=stratify, random_state=42)
    X_test_global, y_test_global = X_test, y_test

    # optional SMOTE
    if HAS_SMOTE:
        try:
            sm = SMOTE(random_state=42)
            X_train, y_train = sm.fit_resample(X_train, y_train)
        except Exception:
            pass

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {}
    start = time.time()
    rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    rf.fit(X_train_s, y_train)
    models["Random Forest"] = eval_classif(rf, X_test_s, y_test)
    models["Random Forest"]["train_time"] = round(time.time() - start, 3)

    start = time.time()
    lr = LogisticRegression(max_iter=1000, class_weight="balanced")
    lr_pipe = lr
    lr_pipe.fit(X_train_s, y_train)
    models["Logistic Regression"] = eval_classif(lr_pipe, X_test_s, y_test)
    models["Logistic Regression"]["train_time"] = round(time.time() - start, 3)

    if HAS_XGB:
        start = time.time()
        xclf = xgb.XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)
        xclf.fit(X_train_s, y_train)
        models["XGBoost"] = eval_classif(xclf, X_test_s, y_test)
        models["XGBoost"]["train_time"] = round(time.time() - start, 3)

    # baselines
    start = time.time()
    knn = KNeighborsRegressor(n_neighbors=5)
    knn.fit(X_train_s, y_train)
    models["KNN Regressor"] = eval_regress(knn, X_test_s, y_test)
    models["KNN Regressor"]["train_time"] = round(time.time() - start, 3)

    start = time.time()
    lr_reg = LinearRegression()
    lr_reg.fit(X_train_s, y_train)
    models["Linear Regression"] = eval_regress(lr_reg, X_test_s, y_test)
    models["Linear Regression"]["train_time"] = round(time.time() - start, 3)

    # save meta and models
    models["_meta"] = {"scaler": scaler, "features": X.columns.tolist(), "le_target": le_target}
    models_trained = models

# train on startup
train_models()

# --- routes (compact) ---
@app.route("/")
def index():
    total_models = len([k for k in models_trained.keys() if not str(k).startswith("_")])
    stats = {
        "total_records": len(df),
        "features": (len(df.columns)-1) if target_col in df.columns else len(df.columns),
        "models": total_models,
        "placement_rate": f"{(df[target_col].value_counts().get(1,0)/len(df)*100):.1f}%" if target_col in df.columns else "N/A"
    }
    return render_template("index.html", stats=stats)

@app.route("/analysis", methods=["GET","POST"])
def analysis():
    result_html = None; summary_html = None
    if request.method == "POST":
        a = request.form.get("action","head")
        if a=="head": result_html = df.head(5).to_html(classes="table table-striped", index=False)
        elif a=="tail": result_html = df.tail(5).to_html(classes="table table-striped", index=False)
        elif a=="describe": summary_html = df.describe(include="all").to_html(classes="table")
        elif a=="info": result_html = f"<p>Shape: {df.shape}</p><p>Missing: {df.isnull().sum().sum()}</p>"
    return render_template("analysis.html", result_html=result_html, summary_html=summary_html)

@app.route("/models")
def models():
    model_details = build_model_list()
    return render_template("models.html", model_details=model_details)

@app.route("/predict", methods=["GET","POST"])
def predict():
    prediction = None
    meta = models_trained.get("_meta", {})
    scaler = meta.get("scaler")
    if request.method=="POST":
        model_name = request.form.get("model")
        if model_name not in models_trained:
            prediction = {"error":"Invalid model"}
        else:
            clf = models_trained[model_name]["model"]
            sample = X_test_global.iloc[0].values.reshape(1,-1)
            Xs = scaler.transform(sample) if scaler is not None else sample
            try:
                pred = clf.predict(Xs)[0]
                conf = None
                if hasattr(clf, "predict_proba"):
                    conf = float(np.max(clf.predict_proba(Xs)) * 100)
                prediction = {"model":model_name, "result": ("Placed ✓" if int(pred)==1 else "Not Placed ✗"), "confidence": f"{conf:.1f}%" if conf is not None else "N/A"}
            except Exception as e:
                prediction = {"error": str(e)}
    return render_template("predict.html", prediction=prediction, models=[m for m in models_trained.keys() if not str(m).startswith("_")])

@app.route("/comparison")
def comparison():
    model_rows = build_model_list()
    summary = {"total_models": len(model_rows), "total_samples": len(df)}
    return render_template("comparison.html", comparison_data=model_rows, summary=summary)

@app.route("/api/models")
def api_models():
    return jsonify(build_model_list())

if __name__=="__main__":
    app.run(debug=True)