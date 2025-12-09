import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

df=pd.read_csv("C:\\Users\\sajja\\Downloads\\bhargav's appdev\\bhargav's appdev\\50_Startups.csv")
df

df.isnull().sum()

reg=LinearRegression()
reg.fit(df[['RandD_Spend','Administration','Marketing_Spend']],df['Profit'])

reg.coef_

reg.intercept_

reg.predict([[165349.20,136897.80,471784.10]])

reg.predict([[94657.16,145077.58,282574.31]])

sns.lmplot(x='RandD_Spend',y='Profit',data=df)
sns.lmplot(x='Administration',y='Profit',data=df)
sns.lmplot(x='Marketing_Spend',y='Profit',data=df)

# save the model
import pickle
pickle.dump(reg, open("reg.pkl", "wb"))

# load the model
model = pickle.load(open("reg.pkl", "rb"))
model

reg.predict([[542.05,51743.15,0.00]])
