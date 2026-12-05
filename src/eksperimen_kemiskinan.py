# Eksperimen klasifikasi kemiskinan kabupaten/kota (algoritma non-ANN)
# Pakai:  python eksperimen_kemiskinan.py path/ke/Klasifikasi_Tingkat_Kemiskinan_di_Indonesia.csv
import sys, json, warnings
import numpy as np, pandas as pd
import os

def load(path):
    df = pd.read_csv(path, sep=';', decimal=',')
    df.columns = ['Provinsi', 'Kabupaten', 'P0', 'LamaSekolah', 'Pengeluaran', 'IPM', 'UHH', 'Sanitasi', 'AirMinum', 'TPT', 'TPAK', 'PDRB', 'Kelas']
    df = df.dropna(how='all').copy()          # buang 485 baris kosong
    for c in df.columns[2:]:
        df[c] = pd.to_numeric(df[c].astype(str).str.strip().str.replace(',', '.'), errors='coerce')
    df['Kelas'] = df['Kelas'].astype(int)
    return df.reset_index(drop=True)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, RepeatedStratifiedKFold,
                                     GroupKFold, cross_validate, train_test_split)
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.inspection import permutation_importance

warnings.filterwarnings('ignore')
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'hasil')   # keluaran ke folder hasil/
os.makedirs(D, exist_ok=True)
df = load(sys.argv[1])
FEATS = ['LamaSekolah', 'Pengeluaran', 'IPM', 'UHH', 'Sanitasi', 'AirMinum', 'TPT', 'TPAK', 'PDRB']
X = df[FEATS].copy(); X['PDRB'] = np.log10(X['PDRB'])   # PDRB sangat menceng -> log10
y = df['Kelas'].values
groups = df['Provinsi'].values
Xv = X.values

def pipe(clf, scale=True):
    steps = [('imp', SimpleImputer(strategy='median'))]
    if scale: steps.append(('sc', StandardScaler()))
    return Pipeline(steps + [('clf', clf)])

MODELS = {
    'Decision Tree': (lambda: pipe(DecisionTreeClassifier(class_weight='balanced', random_state=0), False),
                      {'clf__max_depth': [2, 3, 4, 5, 7, None], 'clf__min_samples_leaf': [1, 3, 5, 10], 'clf__criterion': ['gini', 'entropy']}),
    'KNN': (lambda: pipe(KNeighborsClassifier()),
            {'clf__n_neighbors': [3, 5, 7, 9, 11, 15, 21], 'clf__weights': ['uniform', 'distance'], 'clf__metric': ['euclidean', 'manhattan']}),
    'SVM (RBF)': (lambda: pipe(SVC(class_weight='balanced', random_state=0)),
                  {'clf__C': [0.1, 1, 10, 100], 'clf__gamma': ['scale', 0.01, 0.1, 1]}),
    'Logistic Regression': (lambda: pipe(LogisticRegression(class_weight='balanced', max_iter=2000, random_state=0)),
                            {'clf__C': [0.01, 0.1, 1, 10, 100], 'clf__penalty': ['l2']}),
    'Naive Bayes': (lambda: pipe(GaussianNB()),
                    {'clf__var_smoothing': [1e-9, 1e-8, 1e-7, 1e-5, 1e-3, 1e-1]}),
    'Gradient Boosting': (lambda: pipe(GradientBoostingClassifier(random_state=0), False),
                          {'clf__n_estimators': [50, 100, 200], 'clf__learning_rate': [0.03, 0.1, 0.3], 'clf__max_depth': [1, 2, 3]}),
}
SC = {'accuracy': 'accuracy', 'bal_acc': 'balanced_accuracy', 'precision': 'precision', 'recall': 'recall',
      'f1': 'f1', 'roc_auc': 'roc_auc'}
inner = lambda: StratifiedKFold(5, shuffle=True, random_state=0)
outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=1)

def summarize(cv):
    return {k: [float(np.mean(cv['test_' + k])), float(np.std(cv['test_' + k]))] for k in SC}

R = {'n': int(len(df)), 'pos': int(y.sum()), 'models': {}}
dm = cross_validate(DummyClassifier(strategy='most_frequent'), Xv, y, cv=outer, scoring=SC)
R['dummy'] = summarize(dm)
print('dummy', {k: round(v[0], 4) for k, v in R['dummy'].items()}, flush=True)

for name, (mk, grid) in MODELS.items():
    r = {}
    d = cross_validate(mk(), Xv, y, cv=outer, scoring=SC, n_jobs=-1)
    r['default'] = summarize(d)
    gs = lambda: GridSearchCV(mk(), grid, cv=inner(), scoring='f1', n_jobs=1)
    t = cross_validate(gs(), Xv, y, cv=outer, scoring=SC, n_jobs=-1)
    r['tuned'] = summarize(t)
    # ketahanan antar-provinsi (GroupKFold) - dengan tuning
    gres = {k: [] for k in SC}
    for tr, te in GroupKFold(5).split(Xv, y, groups):
        m = gs().fit(Xv[tr], y[tr])
        p = m.predict(Xv[te]); s = m.decision_function(Xv[te]) if hasattr(m, 'decision_function') else m.predict_proba(Xv[te])[:, 1]
        gres['accuracy'].append(accuracy_score(y[te], p)); gres['bal_acc'].append(balanced_accuracy_score(y[te], p))
        gres['precision'].append(precision_score(y[te], p, zero_division=0)); gres['recall'].append(recall_score(y[te], p))
        gres['f1'].append(f1_score(y[te], p)); gres['roc_auc'].append(roc_auc_score(y[te], s) if len(set(y[te])) > 1 else np.nan)
    r['group'] = {k: [float(np.nanmean(v)), float(np.nanstd(v))] for k, v in gres.items()}
    # hold-out 80:20 untuk confusion matrix + parameter terbaik
    Xtr, Xte, ytr, yte = train_test_split(Xv, y, test_size=0.2, stratify=y, random_state=42)
    m = gs().fit(Xtr, ytr); p = m.predict(Xte)
    r['best_params'] = {k.replace('clf__', ''): (v if not isinstance(v, (np.floating, np.integer)) else v.item()) for k, v in m.best_params_.items()}
    r['holdout'] = {'accuracy': accuracy_score(yte, p), 'bal_acc': balanced_accuracy_score(yte, p), 'precision': precision_score(yte, p, zero_division=0),
                    'recall': recall_score(yte, p), 'f1': f1_score(yte, p), 'cm': confusion_matrix(yte, p).tolist()}
    R['models'][name] = r
    print(name, 'default f1/bal', round(r['default']['f1'][0], 3), round(r['default']['bal_acc'][0], 3),
          '| tuned f1/bal/acc', round(r['tuned']['f1'][0], 3), round(r['tuned']['bal_acc'][0], 3), round(r['tuned']['accuracy'][0], 3),
          '| group f1', round(r['group']['f1'][0], 3), r['best_params'], flush=True)

# --- demonstrasi kebocoran: tambahkan P0 sebagai fitur (Decision Tree default & Logistic Regression)
XL = df[['P0'] + FEATS].copy(); XL['PDRB'] = np.log10(XL['PDRB'])
leak = {}
for name in ['Decision Tree', 'Logistic Regression', 'KNN']:
    mk = MODELS[name][0]
    leak[name] = summarize(cross_validate(mk(), XL.values, y, cv=outer, scoring=SC, n_jobs=-1))
leak['P0 saja (ambang 20%)'] = {'accuracy': [float(((df.P0 > 20).astype(int) == df.Kelas).mean()), 0.0]}
R['leak'] = leak
print('leak', {k: round(v['accuracy'][0], 4) for k, v in leak.items()}, flush=True)

# --- permutation importance pada model terbaik (berdasarkan F1 tuned) di hold-out
best = max(R['models'], key=lambda k: R['models'][k]['tuned']['f1'][0])
R['best'] = best
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
m = GridSearchCV(MODELS[best][0](), MODELS[best][1], cv=inner(), scoring='f1', n_jobs=-1).fit(Xtr, ytr)
pi = permutation_importance(m, Xte, yte, scoring='f1', n_repeats=50, random_state=0)
R['perm'] = {f: [float(a), float(b)] for f, a, b in zip(FEATS, pi.importances_mean, pi.importances_std)}
# juga pentingnya fitur lewat Decision Tree (seluruh data) sebagai pembanding
dt = DecisionTreeClassifier(max_depth=3, class_weight='balanced', random_state=0).fit(SimpleImputer(strategy='median').fit_transform(Xv), y)
R['dt_imp'] = {f: float(v) for f, v in zip(FEATS, dt.feature_importances_)}
json.dump(R, open(os.path.join(D, 'hasil_eksperimen.json'), 'w'), indent=1, default=float)
print('best', best, 'done')
