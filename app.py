from pathlib import Path
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
BASE=Path(__file__).parent
D=pd.read_csv(BASE/'heart_disease_data.csv').drop_duplicates()
X=D.drop(columns='target'); y=D.target
xt,xv,yt,yv=train_test_split(X,y,test_size=.2,stratify=y,random_state=2)
prep=ColumnTransformer([('num',StandardScaler(),['age','trestbps','chol','thalach','oldpeak']),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['sex','cp','fbs','restecg','exang','slope','ca','thal'])])
cv=StratifiedKFold(5,shuffle=True,random_state=42)
models={'Tuned logistic regression':GridSearchCV(make_pipeline(prep,LogisticRegression(solver='liblinear')),{'logisticregression__C':[.01,.03,.1,.3,1,3,10]},cv=cv,scoring='accuracy'),'Tuned SVM':GridSearchCV(make_pipeline(prep,SVC()),{'svc__C':[.1,.3,1,3,10],'svc__gamma':['scale',.01,.03,.1]},cv=cv,scoring='accuracy')}
for m in models.values(): m.fit(xt,yt)
scores={k:float(m.best_score_) for k,m in models.items()}
name=max(scores,key=scores.get); model=models[name]; pred=model.predict(xv)
app=FastAPI(title='HeartCare Pro — educational ML lab')
@app.get('/api/info')
def info():
 return {'model':name,'cv':scores,'accuracy':float(accuracy_score(yv,pred)),'f1':float(f1_score(yv,pred)),'matrix':confusion_matrix(yv,pred,labels=[0,1]).tolist(),'records':len(D),'train':len(xt),'test':len(xv),'synthetic':2000,'features':list(X.columns)}
@app.get('/api/examples')
def examples():
 return pd.read_csv(BASE/'synthetic_demo.csv').head(8).to_dict('records')
class Example(BaseModel):
 age:float; sex:float; cp:float; trestbps:float; chol:float; fbs:float; restecg:float; thalach:float; exang:float; oldpeak:float; slope:float; ca:float; thal:float
@app.post('/api/predict')
def predict(example:Example):
 row=example.model_dump()
 for k,v in row.items():
  if not np.isfinite(v) or v<X[k].min() or v>X[k].max() or (k!='oldpeak' and v!=int(v)) or (X[k].nunique()<10 and v not in X[k].unique()):
   raise HTTPException(422,f'{k} is outside the dataset range')
 return {'prediction':int(model.predict(pd.DataFrame([row],columns=X.columns))[0]),'model':name,'educational':True}
app.mount('/',StaticFiles(directory=BASE/'static',html=True),name='frontend')
