import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.ensemble import IsolationForest

# df = (pd.read_csv("data/forestfires.csv", usecols=['month','day','FFMC','DMC','DC','ISI','temp','RH','wind','rain','area,dayfri,daymon,daysat,daysun,daythu,daytue,daywed,monthapr,monthaug,monthdec,monthfeb,monthjan,monthjul,monthjun,monthmar,monthmay,monthnov,monthoct,monthsep,size_category
# ], index_col=0)
#         .reset_index()
#       )

df = pd.read_csv("data/forestfires.csv")
pd.reset_option('display.max_columns')
df_10 = df.head(10)

#print(df_10)

num_rows= len(df.index)
num_columns= len(df.columns)
#print(f"{rows} X {columns}")

# maxDMC = df['DMC'].max()
# minDMC = df["DMC"].min()
# maxDC = df["DC"].max()
# minDC = df["DC"].min()
# maxISI = df["ISI"].max()
# minISI = df["ISI"].min()
# maxRH = df["RH"].max()
# minRH = df["RH"].min()
# maxWind = df["wind"].max()
# minWind = df["wind"].min()
# maxRain = df["rain"].max()
# minRain = df["rain"].min()
# print(f"Max DMC: {maxDMC}")
# print(f"Min DMC: {minDMC}")
# print(f"Max DC: {maxDC}")
# print(f"Min DC: {minDC}")
# print(f"Max ISI: {maxISI}")
# print(f"Min ISI: {minISI}")
# print(f"Max RH: {maxRH}")
# print(f"Min RH: {minRH}")
# print(f"Max Rain: {maxRain}")
# print(f"Min Rain: {minRain}")
# print(f"Max Wind: {maxWind}")
# print(f"Min Wind: {minWind}")

august_fires = df.loc[df['month'] =='aug']
#print(august_fires)

pd.set_option("display.max_columns", 31)
y_count = august_fires.size_category.value_counts().reset_index().rename(columns={'count': 'counts'})
plt.figure(figsize=(8,8))
plt.pie(y_count.counts, labels=y_count['size_category'], autopct='%1.2f%%', explode=(0,0.02))
#plt.show()

day_df = df.groupby(['size_category', 'day']).size().reset_index().rename(columns={0:'count'}).sort_values('count', ascending=False)
day_df.head(10)

plt.figure(figsize=(12,6))
sns.barplot(x='day', y='count', hue='size_category', data=day_df)
plt.title("Num of fires in each day", fontsize=17, y=1.02)
plt.xlabel('Day', fontsize=14)
plt.ylabel('Count', fontsize=14)
#plt.show()

# lableencoder = LabelEncoder()
# df.iloc[:, -1] = lableencoder.fit_transform(df.iloc[:, -1])
# print(df['size_category'])

# RH_df = df.groupby(['size_category', 'RH']).size().reset_index().rename(columns={0:'count'}).sort_values('count', ascending=False)
# print(RH_df)

# plt.figure(figsize=(12, 6))
# RH_df['size_category'] = RH_df['size_category'].astype(str)
# sns.barplot(x='RH', y='count', hue='size_category', data=RH_df)
# plt.title("RH in diff category of forest", fontsize=17, y=1.02)
# plt.xlabel('RH', fontsize=14)
# plt.ylabel('Count', fontsize=14)
# #plt.show()

# lableencoder = LabelEncoder()
# df.iloc[:, -1] = lableencoder.fit_transform(df.iloc[:, -1])
# print(df['size_category'])

# FFMC_df = df.groupby(['size_category', 'FFMC']).size().reset_index().rename(columns={0:'count'}).sort_values('count', ascending=False)
# FFMC_df_short = FFMC_df.head(50)
# print(FFMC_df_short)


# plt.figure(figsize=(12, 6))
# FFMC_df_short['size_category'] = FFMC_df_short['size_category'].astype(str)
# sns.barplot(x='FFMC', y='count', hue='size_category', data=FFMC_df_short)
# plt.title("FFMC in diff category of forest", fontsize=17, y=1.02)
# plt.xlabel('FFMC', fontsize=14)
# plt.ylabel('Count', fontsize=14)
# #plt.show()

# lableencoder = LabelEncoder()
# df.iloc[:, -1] = lableencoder.fit_transform(df.iloc[:, -1])
# print(df['size_category'])

# ISI_df = df.groupby(['size_category', 'ISI']).size().reset_index().rename(columns={0:'count'}).sort_values('count', ascending=False)
# ISI_df_short = ISI_df.head(50)
# print(ISI_df_short)


# plt.figure(figsize=(12, 6))
# ISI_df_short['size_category'] = ISI_df_short['size_category'].astype(str)
# sns.barplot(x='ISI', y='count', hue='size_category', data=ISI_df_short)
# plt.title("ISI in diff category of forest", fontsize=17, y=1.02)
# plt.xlabel('ISI', fontsize=14)
# plt.ylabel('Count', fontsize=14)
# #plt.show()

# lableencoder = LabelEncoder()
# df.iloc[:, -1] = lableencoder.fit_transform(df.iloc[:, -1])
# print(df['size_category'])

# wind_df = df.groupby(['size_category', 'wind']).size().reset_index().rename(columns={0:'count'}).sort_values('count', ascending=False)
# #wind_df_short = wind_df.head(50)
# print(wind_df)


# plt.figure(figsize=(12, 6))
# wind_df['size_category'] = wind_df['size_category'].astype(str)
# sns.barplot(x='wind', y='count', hue='size_category', data=wind_df)
# plt.title("Wind in diff category of forest", fontsize=17, y=1.02)
# plt.xlabel('wind', fontsize=14)
# plt.ylabel('Count', fontsize=14)
# plt.show()

df.drop(['month', 'day', 'monthjan', 'daymon'], axis=1, inplace=True)
pd.set_option("display.max_columns", 27)
df.head()


data1=df.copy()

clf=IsolationForest(random_state=10, contamination=.01)
clf.fit(data1.drop(columns=['size_category']))
data1['anamoly'] = clf.predict(data1.drop(columns=['size_category']))
outliers = data1[data1['anamoly']==-1]
print(outliers)
data1 = data1[data1['anamoly'] != -1]
data1.drop(columns=['anamoly'], inplace=True)

norm = MinMaxScaler()
std = StandardScaler()

x = data1.drop(columns=['size_category'])
y = data1['size_category']
x_norm = pd.DataFrame(norm.fit_transform(x), columns = x.columns)
x_std = pd.DataFrame(std.fit_transform(x), columns=x.columns)
print(x_std.head())

#seventyfive_pctX = 0.75*x.shape[0]
#train_set, test_set = train_test_split(data1, random_state=42, test_size=0.2)
x_train, x_test, y_train, y_test = train_test_split(x,y , random_state=104, test_size=0.25,  shuffle=True) 
print(x_train.shape, x_test.shape, y_train.shape, y_test.shape)

y_train = y_train.map({'small': 0, 'large': 1})
y_test = y_test.map({'small': 0, 'large': 1})
# y_train=y_train.astype('int')
# y_test = y_test.asytpe('int')

clf = SVC()
param_grids = [{'kernel': ['rbf'], 'C': [15,14,13,12,11,10,1,0.1,0.001]}]
grid = GridSearchCV(clf, param_grids, cv=20)
grid.fit(x_train, y_train)
print(grid.best_score_, grid.best_params_)

c = grid.best_params_['C']
ksv = SVC(kernel='rbf', gamma='scale', C=c)
param_grids = [{'kernel': ['rbf'], 'C': [15,14,13,12,11,10,1,0.1,0.001]}]

ksv.fit(x_train, y_train)
accuracy = ksv.score(x_test, y_test)
print("Accuracy:", accuracy)

ksv2 = SVC(kernel='rbf', gamma='auto', C=c)
param_grids = [{'kernel': ['rbf'], 'C': [15,14,13,12,11,10,1,0.1,0.001]}]

ksv2.fit(x_train, y_train)
accuracy = ksv2.score(x_test, y_test)
print("Accuracy:", accuracy)

clf2 = SVC()
param_grids = [{'kernel': ['poly'], 'C': [15,14,13,12,11,10,1,0.1,0.001]}]
grid = GridSearchCV(clf2, param_grids, cv=20)
grid.fit(x_train, y_train)
print(grid.best_score_, grid.best_params_)

c = grid.best_params_['C']

ksv3 = SVC(kernel='poly', gamma='scale', C=c)
param_grids = [{'kernel': ['poly'], 'C': [15,14,13,12,11,10,1,0.1,0.001]}]

ksv3.fit(x_train, y_train)
accuracy = ksv3.score(x_test, y_test)
print("Accuracy with kernel as polynomial:", accuracy)

clf3 = SVC()
param_grids = [{'kernel': ['linear'], 'C': [15,14,13,12,11,10,1,0.1,0.001]}]
grid = GridSearchCV(clf3, param_grids, cv=20)
grid.fit(x_train, y_train)
print(grid.best_score_, grid.best_params_)
c = grid.best_params_['C']

ksv4 = SVC(kernel='linear', gamma='scale', C=c)
param_grids = [{'kernel': ['linear'], 'C': [15,14,13,12,11,10,1,0.1,0.001]}]

ksv4.fit(x_train, y_train)
accuracy = ksv4.score(x_test, y_test)
print("Accuracy with kernel as linear:", accuracy)
