import sqlite3,json,os,time
from datetime import datetime,timezone
from typing import Literal
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse,Response
from pydantic import BaseModel,Field
from prometheus_client import Counter,Histogram,generate_latest,CONTENT_TYPE_LATEST
from ml_engine import FraudDetectorEngine
from pathlib import Path
app=FastAPI(title='VeriTrace')
engine=FraudDetectorEngine(); DB=os.getenv('DB_PATH','veritrace.db')
COUNT=Counter('veritrace_transactions','Transactions scored',['status'])
LATENCY=Histogram('veritrace_request_seconds','Prediction request latency',buckets=(.005,.01,.025,.05,.1,.25,.5,1,5))
def connect():
    c=sqlite3.connect(DB,timeout=10); c.row_factory=sqlite3.Row; return c
with connect() as c:
    c.execute('PRAGMA journal_mode=WAL'); c.execute('CREATE TABLE IF NOT EXISTS logs(id INTEGER PRIMARY KEY, timestamp TEXT, transaction_json TEXT, risk_score REAL, status TEXT, inference_ms REAL, actual_fraud INTEGER)')
from main_schema import Transaction
class Feedback(BaseModel):
    actual_fraud:Literal[0,1]
@app.get('/')
def home(): return FileResponse(Path(__file__).parent/'index.html')
@app.post('/predict')
def predict(tx:Transaction):
    start=time.perf_counter(); d=tx.model_dump(); d['foreign']=int(d['country']!='IN'); result=engine.analyze(d)
    with connect() as c:
        cur=c.execute('INSERT INTO logs(timestamp,transaction_json,risk_score,status,inference_ms) VALUES(?,?,?,?,?)',(datetime.now(timezone.utc).isoformat(),json.dumps(d),result['risk_score'],result['status'],result['inference_ms'])); result['id']=cur.lastrowid
    COUNT.labels(result['status']).inc(); LATENCY.observe(time.perf_counter()-start); return result
@app.get('/logs')
def logs():
    with connect() as c: return [dict(r) for r in c.execute('SELECT * FROM logs ORDER BY id DESC')]
@app.post('/feedback/{id}')
def feedback(id:int,body:Feedback):
    with connect() as c:
        if not c.execute('UPDATE logs SET actual_fraud=? WHERE id=?',(body.actual_fraud,id)).rowcount: raise HTTPException(404,'Not found')
    return {'saved':True}
@app.get('/evaluation')
def evaluation(): return {k:engine.b[k] for k in ['test','validation','threshold','fraud_rate','validation_targets_met','trained_at']}
@app.get('/metrics')
def prometheus(): return Response(generate_latest(),media_type=CONTENT_TYPE_LATEST)


@app.delete('/logs/{log_id}')
def delete_log(log_id: int):
    with connect() as c:
        cursor = c.execute('DELETE FROM logs WHERE id = ?', (log_id,))
        if cursor.rowcount == 0:
            raise HTTPException(404, 'Transaction not found')
    return {'message': 'Transaction deleted successfully'}

@app.delete('/logs')
def delete_all_logs():
    with connect() as c:
        cursor = c.execute('DELETE FROM logs')
        deleted_count = cursor.rowcount
    return {'message': 'All transactions deleted successfully', 'deleted_count': deleted_count}
