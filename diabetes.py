#%%

import pandas as pd

import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
# %%
df=pd.read_csv(r'E:\streamlitex\streamlitoption2\diabetes (1).csv')
# %%
df.head()
# %%
df.describe()
# %%
df.info()
# %%
df.isnull().sum()
# %%
x=df.drop(columns='Outcome',axis=1)
y=df['Outcome']
# %%
#train test split

xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=0.2,random_state=3)
print(x.shape,xtrain.shape,xtest.shape)
# %%
#model training

model=LogisticRegression()
model.fit(xtrain,ytrain)

# %%
#accuracy and predict

trainprediction=model.predict(xtrain)
trainaccuracy=accuracy_score(trainprediction,ytrain)
print(trainaccuracy)

testprediction=model.predict(xtest)
testaccuracy=accuracy_score(testprediction,ytest)

print(testaccuracy)
# %%
#evaluate predicitve system
input=(1,85,66,29,0,26.6,0.351,31)
inputasarray=np.asarray(input)
inputreshape=inputasarray.reshape(1,-1)

prediction=model.predict(inputreshape)
print(prediction)

if prediction[0]==1:
    print('malingnant')
else:
    print('benign')
# %%




# %%
import pickle
filename='dia_trainedmodel.sav'

pickle.dump(model,open(filename,'wb'))

diabetes_loaded_model=pickle.load(open('dia_trainedmodel.sav','rb'))
input=()
inputasarray=np.asarray(input)
inputreshape=inputasarray.reshape(1,-1)

prediction=diabetes_loaded_model.predict(inputreshape)
print(prediction)

if prediction[0]==1:
    print('malingnant')
else:
    print('benign')

# %%
