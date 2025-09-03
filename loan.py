import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
import seaborn as sns 
from sklearn.model_selection import train_test_split 
from sklearn import svm 
from sklearn.metrics import accuracy_score

loan_data = pd.read_csv('loan_data_set.csv')

#print(loan_data.head())


loan_data = loan_data.dropna()

loan_data.replace({"Loan_Status":{"N":0,"Y":1}},inplace=True)

#print(loan_data.head())

#print(loan_data["Dependents"].value_counts())

loan_data["Dependents"].replace("3+",4,inplace=True)

#print(loan_data["Dependents"].value_counts())
loan_data.drop("Loan_ID",axis=1,inplace=True)


#data visualization
#sns.countplot(x="Education",hue="Loan_Status",data=loan_data)
#plt.show()

#sns.countplot(x="Gender",hue="Loan_Status",data=loan_data)
#plt.show()

#sns.countplot(x="Married",hue="Loan_Status",data=loan_data)
#plt.show()


#Convert categorical variables to numerical 
loan_data.replace({"Gender":{"Male":1,"Female":0}},inplace=True)
loan_data.replace({"Married":{"Yes":1,"No":0}},inplace=True)
loan_data.replace({"Education":{"Graduate":1,"Not Graduate":0}},inplace=True)
loan_data.replace({"Self_Employed":{"Yes":1,"No":0}},inplace=True)
loan_data.replace({"Property_Area":{"Urban":2,"Semiurban":1,"Rural":0}},inplace=True)

#print(loan_data.head())


#split the data into features and target variable
X = loan_data.drop("Loan_Status",axis=1)
y = loan_data["Loan_Status"]

#split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,stratify=y, random_state=2)

#train the model
model = svm.SVC(kernel='linear')
model.fit(X_train, y_train)

#make predictions
y_pred = model.predict(X_test)

#evaluate the model
print("Accuracy:", accuracy_score(y_test, y_pred))

