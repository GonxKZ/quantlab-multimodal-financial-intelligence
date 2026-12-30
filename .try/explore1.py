"""Throwaway: the doubtful points before the first test."""
import os, time, json
from datetime import date
import numpy as np
t=time.time()
from quantlab.synthetic import invent
from quantlab.assemble import assemble
from quantlab.contracts.models import FitWindow, Runtime
from quantlab.contracts.panel import HORIZONS
from quantlab import models
years = invent(date(2010,1,4), date(2016,12,30)).tables
print('invent', round(time.time()-t,1),'s')
seen=None
for last in ("2012-12-31","2013-06-28","2014-03-31","2014-10-31","2014-12-19","2014-12-31","2015-06-30","2016-06-30"):
    t=time.time(); p=assemble(years,date(2010,1,4),date.fromisoformat(last),"SPX"); 
    new=set(p.assets)-(seen or set()); seen=set(p.assets)
    print(last,len(p.sessions),len(p.assets),'new',sorted(new),round(time.time()-t,2),'s')
spec=models.get("reference.log_har")
a=assemble(years,date(2010,1,4),date(2012,12,31),"SPX"); m=spec.build({},Runtime()); m.fit(a,FitWindow(0,len(a.sessions)-1),HORIZONS,0)
b=assemble(years,date(2010,1,4),date(2016,6,30),"SPX")
try:
    f=m.predict(b,np.arange(len(a.sessions),len(a.sessions)+3)); print('predicts on other columns', f.variance.shape)
except Exception as e: print('other columns ->',type(e).__name__,str(e)[:200])
os.environ["QUANTLAB_SERVE_SLOTS"]="3"
from quantlab.config import environment
print('unknown QUANTLAB_ variable:', environment().port)
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel
class B(BaseModel):
    x: float
app=FastAPI(max_body_size=50, telemetry={"auto_configure":False,"tracing":False,"metrics":False,"logs":False,"operation_spans":False})
@app.post("/x")
def x(b:B): return {"ok":b.x}
c=TestClient(app, raise_server_exceptions=False)
for body in (b'{"x": 1}', b'{"x": NaN}', b'{"x": 1e999}', b'{"x": 1, "pad": "'+b'a'*100+b'"}'):
    r=c.post("/x",content=body,headers={"content-type":"application/json"}); print(body[:20], r.status_code, r.headers.get("content-type"), r.text[:120])
def gen():
    yield b'{"x": 1, "pad": "'; yield b'a'*100; yield b'"}'
r=c.post("/x",content=gen(),headers={"content-type":"application/json"}); print('undeclared', r.status_code, r.headers.get("content-type"), r.text[:80])
