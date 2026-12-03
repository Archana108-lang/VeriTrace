import numpy as np
import pandas as pd
import joblib
import shap
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, average_precision_score
from xgboost import XGBClassifier
import time

FEATURES = ['amount','hour','distance','foreign','tx_velocity','device_risk','ip_risk','transaction_type','merchant_category','country']
CATEGORIES = {'transaction_type':['card','transfer','atm','online'], 'merchant_category':['retail','food','travel','electronics','other'], 'country':['IN','US','GB','AE','other']}
MODEL_PATH = Path(__file__).parent / 'models' / 'engine.joblib'

def generate_data(n=30000, seed=42):
    r=np.random.default_rng(seed)
    y=np.zeros(n,dtype=int); y[r.choice(n,int(n*.008),replace=False)]=1
    d=pd.DataFrame({'amount':r.lognormal(7.5+y*1.8,1.1), 'hour':r.integers(0,24,n), 'distance':r.exponential(12+y*65), 'tx_velocity':r.poisson(1+y*6)+1, 'device_risk':r.beta(1+y*5,7-y*4), 'ip_risk':r.beta(1+y*4,7-y*4)})
    d['transaction_type']=r.choice(CATEGORIES['transaction_type'],n)
    d['merchant_category']=r.choice(CATEGORIES['merchant_category'],n)
    d['country']=np.where(r.random(n)<(.08+y*.45),r.choice(['US','GB','AE','other'],n),'IN')
    d['foreign']=(d.country!='IN').astype(int)
    d['timestamp']=pd.Timestamp('2025-01-01')+pd.to_timedelta(np.arange(n),unit='min')
    d['is_fraud']=y
    return d

def encode(df):
    d=df[FEATURES].copy()
    for k,v in CATEGORIES.items(): d[k]=pd.Categorical(d[k],categories=v)
    return pd.get_dummies(d,columns=list(CATEGORIES),dtype=float).astype(float)

def augment(df,b):
    x=encode(df); z=b['scaler'].transform(x); recon=b['ae'].predict(z)
    x['anomaly_score']=np.mean((z-recon)**2,axis=1)
    return x

def metrics(y,p,t):
    tn,fp,fn,tp=confusion_matrix(y,p>=t,labels=[0,1]).ravel()
    return {'recall':float(tp/max(tp+fn,1)), 'fpr':float(fp/max(fp+tn,1)), 'precision':float(tp/max(tp+fp,1)), 'cost':int(fn*10000+fp*200), 'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}

def train(df):
    tr,rest=train_test_split(df,test_size=.4,stratify=df.is_fraud,random_state=42)
    va,te=train_test_split(rest,test_size=.5,stratify=rest.is_fraud,random_state=42)
    normal=encode(tr[tr.is_fraud==0]); scaler=StandardScaler().fit(normal); z=scaler.transform(normal)
    ae=MLPRegressor(hidden_layer_sizes=(12,4,12),max_iter=150,random_state=42).fit(z,z)
    b={'scaler':scaler,'ae':ae}; x=augment(tr,b)
    model=XGBClassifier(n_estimators=100,max_depth=4,learning_rate=.1,scale_pos_weight=np.sqrt((tr.is_fraud==0).sum()/(tr.is_fraud==1).sum()),n_jobs=2,random_state=42,eval_metric='logloss').fit(x,tr.is_fraud)
    b['model']=model; p=model.predict_proba(augment(va,b))[:,1]
    candidates=[(float(t),metrics(va.is_fraud,p,t)) for t in np.linspace(.01,.99,99)]
    feasible=[a for a in candidates if a[1]['recall']>.8 and a[1]['fpr']<.05]
    b['threshold'],b['validation']=min(feasible or candidates,key=lambda a:a[1]['cost'])
    b['validation_targets_met']=bool(feasible)
    p=model.predict_proba(augment(te,b))[:,1]; b['test']=metrics(te.is_fraud,p,b['threshold']); b['test']['average_precision']=float(average_precision_score(te.is_fraud,p))
    b['baseline']={k:{'mean':float(tr[k].mean()),'std':float(tr[k].std())} for k in FEATURES if k not in CATEGORIES}
    b['fraud_rate']=float(df.is_fraud.mean()); b['trained_at']=pd.Timestamp.now(tz='UTC').isoformat()
    return b

class FraudDetectorEngine:
    def __init__(self,path=MODEL_PATH):
        self.b=joblib.load(path); self.explainer=shap.TreeExplainer(self.b['model'])
    def analyze(self,tx):
        start=time.perf_counter(); x=augment(pd.DataFrame([tx]),self.b); p=float(self.b['model'].predict_proba(x)[0,1]); values=self.explainer.shap_values(x)[0]
        explanations=sorted([{'feature':k,'impact':float(v)} for k,v in zip(x.columns,values)],key=lambda a:abs(a['impact']),reverse=True)
        return {'risk_score':round(p*100,2),'status':'HIGH RISK - BLOCK' if p>=self.b['threshold'] else 'APPROVED','threshold':self.b['threshold'],'explanations':explanations,'inference_ms':(time.perf_counter()-start)*1000}
