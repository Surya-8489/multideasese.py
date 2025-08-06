#%%

import pandas as pd

import numpy as np

from sklearn.model_selection import train_test_split

from sklearn.metrics import accuracy_score

import sklearn.datasets

from sklearn.linear_model import LogisticRegression
# %%
# %%
df=pd.read_csv(r'E:\streamlitex\strealitoption\breast_cancer_data.csv')
# %%
df.head()
# %%
df.tail()
# %%
df.head()
# %%
df.isnull().sum()
# %%
df.info()
# %%

#%%

# %%

# %%
x=df.drop(columns=['diagnosis','id','Unnamed: 32'],axis=1)
y=df['diagnosis']

print(x)
#%%
x.head()
# %%
print(y)
# %%
xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=0.2,random_state=2)
# %%
print(xtrain.shape,x.shape,xtest.shape)
# %%
model=LogisticRegression()
# %%
model.fit(xtrain,ytrain)
# %%
#train accuracy

trainpredict=model.predict(xtrain)

trainaccuracy=accuracy_score(ytrain,trainpredict)

print(trainaccuracy)
# %%
testpredict=model.predict(xtest)

testaccuracy=accuracy_score(ytest,testpredict)

print(testaccuracy)
# %%

input=(19.69,21.25,130,1203,0.1096,0.1599,0.1974,0.1279,0.2069,0.05999,0.7456,0.7869,4.585,94.03,0.00615,0.04006,0.03832,0.02058,0.0225,0.004571,23.57,25.53,152.5,1709,0.1444,0.4245,0.4504,0.243,0.3613,0.08758)

inputasarray=np.asarray(input)

inputreshape=inputasarray.reshape(1,-1)

prediction=model.predict(inputreshape)

print(prediction)

if prediction[0]==0:
    print('breast cancer is malignant state')

else:
    print('breast cancer is bening state')
# %%

import pickle

filename='breast_trained_model'

pickle.dump(model,open(filename,'wb'))

breast_loaded_model=pickle.load(open('breast_trained_model','rb'))
input=()

inputasarray=np.asarray(input)

inputreshape=inputasarray.reshape(1,-1)

prediction=breast_loaded_model.predict(inputreshape)

print(prediction)

if prediction[0]==0:
    print('breast cancer is malignant state')

else:
    print('breast cancer is bening state')


# %%

# %%
