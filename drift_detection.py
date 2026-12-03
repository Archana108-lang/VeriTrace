import sqlite3,json,joblib,pandas as pd,os
from ml_engine import MODEL_PATH

def check():
    b=joblib.load(MODEL_PATH)
    with sqlite3.connect(os.getenv('DB_PATH','veritrace.db')) as c: rows=c.execute('SELECT transaction_json FROM logs ORDER BY id DESC LIMIT 1000').fetchall()
    if len(rows)<100: return {'enough_data':False,'count':len(rows),'drift':[]}
    d=pd.DataFrame([json.loads(r[0]) for r in rows]); scores={k:abs(float(d[k].mean())-v['mean'])/max(v['std'],1e-8) for k,v in b['baseline'].items()}; return {'enough_data':True,'count':len(rows),'scores':scores,'drift':[k for k,v in scores.items() if v>.5]}
if __name__=='__main__': print(json.dumps(check(),indent=2))
