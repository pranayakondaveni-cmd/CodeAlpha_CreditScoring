# CodeAlpha Task 1 - Credit Scoring System
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Dataset URL nundi direct load - download avasaram ledu
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
columns = ['Status','Duration','CreditHistory','Purpose','CreditAmount','Savings','Employment','InstallmentRate','PersonalStatus','OtherDebtors','Residence','Property','Age','OtherInstallment','Housing','ExistingCredits','Job','NumLiable','Telephone','ForeignWorker','CreditRisk']
data = pd.read_csv(url, sep=' ', names=columns)

data['CreditRisk'] = data['CreditRisk'].map({1: 1, 2: 0})
data = pd.get_dummies(data, drop_first=True)

X = data.drop('CreditRisk', axis=1)
y = data['CreditRisk']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))