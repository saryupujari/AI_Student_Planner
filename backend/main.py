from __future__ import annotations
import json, os, sqlite3, traceback
from pathlib import Path
from typing import TypedDict
import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from langgraph.graph import StateGraph, START, END

ROOT=Path(__file__).resolve().parent
DATA_DIR=Path(os.getenv("DATA_DIR",str(ROOT/"data"))); DATA_DIR.mkdir(parents=True,exist_ok=True)
CSV=DATA_DIR/"student_data.csv"; MODEL=DATA_DIR/"risk_model.joblib"; CHROMA=DATA_DIR/"chroma_db"; DB=DATA_DIR/"student_planner.db"
MODEL_NAME=os.getenv("GEMINI_MODEL","gemini-flash-lite-latest")
FEATURES=["previous_grade","attendance","study_hours_per_week","available_hours_per_week","assignment_count","completed_assignments","days_to_deadline","workload_hours","late_submissions","workload_pressure"]
NOTES=[
("Time management","Break large assignments into small tasks. Prioritise by deadline, grade weighting and estimated effort. Keep buffer time."),
("Active recall","Use practice questions and retrieval from memory rather than only rereading. Revisit difficult concepts over spaced intervals."),
("Attendance catch-up","Identify topics needed for current assignments, obtain official lecture notes and contact teaching staff about missed material."),
("Pomodoro","A practical starting point is 25 minutes of focused work followed by a 5-minute break. Adapt to the task and student's needs."),
("Assignment planning","Read the rubric, identify deliverables, create milestones, draft early and reserve time for proofreading and referencing."),
("Wellbeing","Build realistic plans with sleep, meals and rest. If the plan becomes unmanageable, adjust it and seek academic support.")]
app=FastAPI(title="AI Student Performance & Study Planning API",version="1.0.0")
app.add_middleware(CORSMiddleware,allow_origins=os.getenv("CORS_ORIGINS","*").split(","),allow_credentials=False,allow_methods=["*"],allow_headers=["*"])
status={"state":"starting","dataset":False,"random_forest":False,"chroma_rag":False,"gemini":False,"langgraph":False,"errors":{}}
students=None; model=None; llm=None; collection=None; graph=None

class RunRequest(BaseModel):
 student_id:str=Field(default="S0001",min_length=5,max_length=10)
 question:str=Field(default="I keep missing study sessions. How can I catch up without burning out?",max_length=2000)
 progress_update:str=Field(default="Initial assessment; no tasks have been marked complete yet.",max_length=4000)
class ProgressRequest(BaseModel):
 student_id:str
 update_text:str=Field(min_length=1,max_length=4000)

def generate_data():
 rng=np.random.default_rng(42); n=2000
 d=pd.DataFrame({"student_id":[f"S{i:04d}" for i in range(1,n+1)],"previous_grade":rng.integers(35,96,n),"attendance":rng.integers(40,101,n),"study_hours_per_week":rng.integers(1,31,n),"available_hours_per_week":rng.integers(5,31,n),"assignment_count":rng.integers(2,9,n),"completed_assignments":rng.integers(0,8,n),"days_to_deadline":rng.integers(1,31,n),"workload_hours":rng.integers(2,41,n),"late_submissions":rng.integers(0,6,n)})
 d["completed_assignments"]=np.minimum(d.completed_assignments,d.assignment_count)
 d["workload_pressure"]=d.workload_hours/d.available_hours_per_week.clip(lower=1)
 score=(100-d.attendance)*.035+(70-d.previous_grade).clip(lower=0)*.035+d.late_submissions*.12+d.workload_pressure*.45-d.study_hours_per_week*.012+rng.normal(0,.18,n)
 d["at_risk"]=(score>1.65).astype(int); return d

def profile_for(sid):
 r=students.loc[students.student_id==sid]
 if r.empty: raise ValueError(f"Unknown student ID: {sid}")
 return r.iloc[0].to_dict()
def ask(prompt):
 if llm is None: raise RuntimeError("Gemini is not configured. Set GOOGLE_API_KEY in Render environment variables.")
 r=llm.invoke(prompt); c=r.content
 return "\n".join(str(x.get("text",x)) if isinstance(x,dict) else str(x) for x in c) if isinstance(c,list) else str(c)
def retrieve(q):
 if collection is None: raise RuntimeError("ChromaDB collection is not ready")
 result=collection.query(query_texts=[q],n_results=3)
 docs=(result.get("documents") or [[]])[0]
 return "\\n\\n".join(docs) or "No matching learning note was retrieved."

class StudentState(TypedDict,total=False):
 student_id:str; student_profile:dict; question:str; progress_update:str
 performance_report:str; risk_probability:float; study_plan:str; retrieved_context:str; learning_answer:str; monitoring_report:str

def performance_agent(s):
 p=s["student_profile"]; x=pd.DataFrame([{k:p[k] for k in FEATURES}]); probability=float(model.predict_proba(x)[0][1])
 report=ask(f"Analyse this student profile: {json.dumps(p,default=str)}\nRandom Forest risk probability: {probability:.2f}\nIdentify strengths, concerns and practical next steps. Explain that this is a model estimate, not a diagnosis or certainty.")
 return {"risk_probability":probability,"performance_report":report}
def planning_agent(s):
 plan=ask(f"Create a realistic 7-day study plan.\nStudent data: {json.dumps(s['student_profile'],default=str)}\nPerformance analysis: {s.get('performance_report','')}\nRespect available_hours_per_week; prioritise imminent deadlines and learning gaps; include short actionable tasks, breaks and buffer time. Do not invent assignment names or exam dates not in the data.")
 return {"study_plan":plan}
def learning_agent(s):
 q=s.get("question","How can I improve my study routine?"); context=retrieve(q)
 answer=ask(f"Answer using this retrieved learning material:\n{context}\nStudent question: {q}\nIf the material does not contain the answer, say so and label any general guidance. Be supportive and actionable.")
 return {"retrieved_context":context,"learning_answer":answer}
def monitoring_agent(s):
 report=ask(f"Review progress update: {s.get('progress_update','No update supplied')}\nPrevious study plan: {s.get('study_plan','No plan supplied')}\nPerformance analysis: {s.get('performance_report','')}\nSummarise completed and outstanding work and recommend adjustments. If information is missing, ask for it instead of inventing details.")
 return {"monitoring_report":report}
def build_graph():
 b=StateGraph(StudentState)
 for n,f in [("performance",performance_agent),("planning",planning_agent),("learning",learning_agent),("monitoring",monitoring_agent)]: b.add_node(n,f)
 b.add_edge(START,"performance"); b.add_edge("performance","planning"); b.add_edge("planning","learning"); b.add_edge("learning","monitoring"); b.add_edge("monitoring",END)
 return b.compile()

@app.on_event("startup")
def startup():
 global students,model,llm,collection,graph
 try:
  students=pd.read_csv(CSV) if CSV.exists() else generate_data()
  if not set(["student_id",*FEATURES,"at_risk"]).issubset(students.columns): raise ValueError("student_data.csv missing required columns")
  students.to_csv(CSV,index=False)
  with sqlite3.connect(DB) as c:
   students.to_sql("students",c,if_exists="replace",index=False)
   c.execute("CREATE TABLE IF NOT EXISTS progress_log(id INTEGER PRIMARY KEY AUTOINCREMENT,student_id TEXT NOT NULL,update_text TEXT NOT NULL,created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")
  status["dataset"]=True
 except Exception as e: status["errors"]["dataset"]=str(e)
 try:
  if students is None: raise RuntimeError("Dataset unavailable")
  if MODEL.exists(): model=joblib.load(MODEL)
  else:
   x,_,y,_=train_test_split(students[FEATURES],students.at_risk,test_size=.2,random_state=42,stratify=students.at_risk)
   model=RandomForestClassifier(n_estimators=250,max_depth=10,class_weight="balanced",random_state=42).fit(x,y); joblib.dump(model,MODEL)
  _,xt,_,yt=train_test_split(students[FEATURES],students.at_risk,test_size=.2,random_state=42,stratify=students.at_risk); yp=model.predict(xt)
  status["model_metrics"]={"accuracy":round(accuracy_score(yt,yp),4),"precision":round(precision_score(yt,yp,zero_division=0),4),"recall":round(recall_score(yt,yp,zero_division=0),4),"f1":round(f1_score(yt,yp,zero_division=0),4)}
  status["random_forest"]=True
 except Exception as e: status["errors"]["random_forest"]=str(e)
 try:
  from langchain_chroma import Chroma
  from langchain_community.embeddings import HuggingFaceEmbeddings
  embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
  store=Chroma(collection_name="student_learning_resources",persist_directory=str(CHROMA),embedding_function=embeddings)
  if store._collection.count()==0: store.add_texts([f"Topic: {t}\n{v}" for t,v in NOTES])
  retriever=store.as_retriever(search_kwargs={"k":3}); status["chroma_rag"]=True
 except Exception as e: status["errors"]["chroma_rag"]=str(e)
 try:
  from langchain_google_genai import ChatGoogleGenerativeAI
  key=os.getenv("GOOGLE_API_KEY")
  if not key: raise RuntimeError("GOOGLE_API_KEY environment variable is missing")
  llm=ChatGoogleGenerativeAI(model=MODEL_NAME,google_api_key=key,max_retries=3,timeout=120); status["gemini"]=True
 except Exception as e: status["errors"]["gemini"]=str(e)
 try: graph=build_graph(); status["langgraph"]=True
 except Exception as e: status["errors"]["langgraph"]=str(e)
 status["state"]="ready" if all(status[k] for k in ["dataset","random_forest","chroma_rag","gemini","langgraph"]) else "degraded"

@app.get("/")
def root(): return {"service":"AI Student Planner API","docs":"/docs","health":"/health"}
@app.get("/health")
def health(): return {**status,"student_count":0 if students is None else int(len(students)),"gemini_model":MODEL_NAME}
@app.get("/students")
def get_students():
 if students is None: raise HTTPException(503,"Student dataset unavailable")
 return [{"student_id":r.student_id,"previous_grade":int(r.previous_grade),"attendance":int(r.attendance),"at_risk":int(r.at_risk)} for r in students.itertuples()]
@app.post("/run")
def run(req:RunRequest):
 missing=[k for k in ["dataset","random_forest","chroma_rag","gemini","langgraph"] if not status.get(k)]
 if missing: raise HTTPException(503,detail={"message":"Workflow dependencies are not ready","components":missing,"errors":status["errors"]})
 try:
  out=graph.invoke({"student_id":req.student_id,"student_profile":profile_for(req.student_id),"question":req.question,"progress_update":req.progress_update})
  with sqlite3.connect(DB) as c: c.execute("INSERT INTO progress_log(student_id,update_text) VALUES (?,?)",(req.student_id,req.progress_update))
  return {"student_id":req.student_id,"risk_probability":out.get("risk_probability"),"performance_report":out.get("performance_report"),"study_plan":out.get("study_plan"),"retrieved_context":out.get("retrieved_context"),"learning_answer":out.get("learning_answer"),"monitoring_report":out.get("monitoring_report"),"model_metrics":status.get("model_metrics"),"workflow":"completed"}
 except ValueError as e: raise HTTPException(404,str(e))
 except Exception as e: raise HTTPException(500,detail={"message":str(e),"trace":traceback.format_exc(limit=2)})
@app.post("/progress")
def save_progress(req:ProgressRequest):
 if students is None or req.student_id not in set(students.student_id): raise HTTPException(404,"Unknown student ID")
 with sqlite3.connect(DB) as c: c.execute("INSERT INTO progress_log(student_id,update_text) VALUES (?,?)",(req.student_id,req.update_text))
 return {"saved":True,"student_id":req.student_id}
@app.get("/progress/{student_id}")
def progress(student_id:str):
 with sqlite3.connect(DB) as c: rows=c.execute("SELECT id,update_text,created_at FROM progress_log WHERE student_id=? ORDER BY id DESC",(student_id,)).fetchall()
 return [{"id":r[0],"update_text":r[1],"created_at":r[2]} for r in rows]
