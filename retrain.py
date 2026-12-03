# Scheduled candidate training; never automatically deploy an unvalidated model.
import sqlite3,json,os,joblib,pandas as pd
from ml_engine import train,MODEL_PATH
from drift_detection import check
if __name__=='__main__':
    print(check())
    with sqlite3.connect(os.getenv('DB_PATH','veritrace.db')) as c: rows=c.execute('SELECT transaction_json,actual_fraud FROM logs WHERE actual_fraud IS NOT NULL').fetchall()
    df=pd.DataFrame([dict(json.loads(x),is_fraud=y) for x,y in rows])
    if len(df)<1000 or df.is_fraud.value_counts().min()<30 or df.is_fraud.nunique()<2: print('Insufficient verified feedback for retraining')
    else:
        b=train(df); joblib.dump(b,MODEL_PATH.with_name('candidate.joblib')); print('Candidate only; review independent validation before promotion:',b['test'])
