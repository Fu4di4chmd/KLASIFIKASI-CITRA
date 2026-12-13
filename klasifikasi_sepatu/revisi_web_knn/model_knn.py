"""Satu algoritma KNN; evaluasi nested CV terpisah dari model penggunaan."""
from typing import Optional
import csv
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

BASE = Path(__file__).resolve().parent
CSV_PATH = BASE / 'dataset_24_fitur_sepatu.csv'
FEATURE_COLS = [
    'Mean_R','Mean_G','Mean_B','Std_R','Std_G','Std_B',
    'GLCM_Contrast','GLCM_Energy','GLCM_Correlation','GLCM_Entropy','GLCM_Homogeneity',
    'Mean_Saturation','Colorfulness','Orientation_Entropy','Center_Edge_Ratio','Spatial_Grid_Std',
    'HOG_Bin_1','HOG_Bin_2','HOG_Bin_3','HOG_Bin_4','HOG_Bin_5','HOG_Bin_6','HOG_Bin_7','HOG_Bin_8',
]
LABELS = ['Rapi','Berantakan']
KS = [1,3,5,7,9,11]
SEED = 42

def read_data(path=CSV_PATH):
    with open(path, encoding='utf-8-sig', newline='') as f:
        raw = list(csv.DictReader(f))
    records, seen, removed = [], {}, []
    for row in raw:
        x = tuple(float(row[c]) for c in FEATURE_COLS)
        label = row['Label_Kelas']
        if not np.isfinite(x).all() or label not in LABELS:
            raise ValueError('Fitur atau label tidak valid.')
        if x in seen:
            if seen[x] != label:
                raise ValueError('Fitur identik memiliki label berbeda; periksa dataset.')
            removed.append(row['Nama_Sampel'])
            continue
        seen[x] = label
        records.append(row)
    y = np.array([r['Label_Kelas'] for r in records])
    if min(Counter(y).get(l,0) for l in LABELS) < 10:
        raise ValueError('Setiap kelas memerlukan minimal 10 sampel unik untuk evaluasi ini.')
    X = np.array([[float(r[c]) for c in FEATURE_COLS] for r in records])
    return X,y,records,removed,len(raw)

def pipeline(k=3):
    return Pipeline([('scaler', StandardScaler()),('knn',KNeighborsClassifier(n_neighbors=k, metric='euclidean', weights='uniform'))])

def search():
    return GridSearchCV(pipeline(), {'knn__n_neighbors':KS}, scoring='f1_macro', cv=StratifiedKFold(3,shuffle=True,random_state=SEED), error_score='raise')

def evaluate(X,y,k=None):
    outer = StratifiedKFold(5,shuffle=True,random_state=SEED)
    scores, chosen = [], []
    predictions = np.empty_like(y)
    for tr,te in outer.split(X,y):
        model = (search() if k is None else pipeline(k)).fit(X[tr],y[tr])
        pred = model.predict(X[te]); predictions[te] = pred
        p,r,f,_ = precision_recall_fscore_support(y[te],pred,average='macro',zero_division=0)
        scores.append([accuracy_score(y[te],pred),p,r,f]); chosen.append(model.best_params_['knn__n_neighbors'] if k is None else k)
    a = np.array(scores)*100
    return {'metrics':{name:{'mean':round(float(a[:,i].mean()),2),'sd':round(float(a[:,i].std(ddof=0)),2)} for i,name in enumerate(['accuracy','precision','recall','f1'])}, 'fold_k':chosen, 'confusion_matrix':confusion_matrix(y,predictions,labels=LABELS).tolist(), 'labels':LABELS}

def train(k=None):
    X,y,records,removed,total = read_data()
    max_k = min(len(tr) for tr, _ in StratifiedKFold(5,shuffle=True,random_state=SEED).split(X,y))
    if k is not None and not 1 <= k <= max_k:
        raise ValueError(f'K harus antara 1 dan {max_k} agar valid pada semua fold.')
    result = evaluate(X,y,k)
    model = search().fit(X,y).best_estimator_ if k is None else pipeline(k).fit(X,y)
    result.update({'mode':'auto' if k is None else 'manual','max_k':max_k,'protocol':'Nested Stratified CV 5 × 3' if k is None else 'Stratified CV 5-fold (K tetap)'})
    result.update({'k':model.named_steps['knn'].n_neighbors,'total_csv':total,'total_used':len(y),'duplicates_removed':removed,'distribution':dict(Counter(y)),'majority_baseline':round(100*max(Counter(y).values())/len(y),2),'seed':SEED})
    return model, records, result

if __name__ == '__main__':
    import json
    X,y,_,_,_ = read_data()
    print(json.dumps({'RGB':evaluate(X[:,:6],y),'RGB_GLCM_24':evaluate(X,y),'deployment_k':search().fit(X,y).best_params_},indent=2))
