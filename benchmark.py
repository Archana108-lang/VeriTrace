import requests,time,numpy as np
from concurrent.futures import ThreadPoolExecutor
TX=dict(amount=1000,hour=12,distance=5,tx_velocity=1,device_risk=.1,ip_risk=.1,transaction_type='card',merchant_category='retail',country='IN')
def run(_):
    t=time.perf_counter(); r=requests.post('http://localhost:8000/predict',json=TX,timeout=30); r.raise_for_status(); return (time.perf_counter()-t)*1000
if __name__=='__main__':
    t=time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool: a=list(pool.map(run,range(200)))
    print({'p50_ms':float(np.percentile(a,50)),'p95_ms':float(np.percentile(a,95)),'p99_ms':float(np.percentile(a,99)),'requests_per_second':len(a)/(time.perf_counter()-t)})
