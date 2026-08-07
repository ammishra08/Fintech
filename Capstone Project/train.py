import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib
# 1. Read Clean Data from ./data directory
df = pd.read_csv("./data/agro_fintech.csv", sep = ',', header=0)

print(df.head())
print(df.shape)

# Drop Columns
df_clean = df.drop(['Land_Size_Acres','Annual_Farm_Income','Credit_Score',
                    'Drought_Index','Flood_Index'], axis = 1)

print(df_clean.columns)

# Split Data into Features & Labels
X = df_clean.drop(columns=["Risk_Level", "Loan_Approval"])
Y_Risk = df_clean["Risk_Level"]
Y_Loan = df_clean["Loan_Approval"]

Y_Risk = Y_Risk.map({'Low': 0, 'Medium' : 1, 'High': 2})
Y_Loan = Y_Loan.map({'Rejected': 1, 'Approved' : 0})

print(Y_Risk.value_counts())
print(Y_Loan.value_counts())

# Identify all categorical columns and apply onehot encoding
categorical_columns = X.select_dtypes(include="object").columns.tolist()
print(categorical_columns)

encoders = {}
# Apply Data Pre-Processing 
from sklearn.preprocessing import LabelEncoder
for col in categorical_columns:
     le_encoder = LabelEncoder()
     X[col] = le_encoder.fit_transform(X[col].astype(str))
     encoders[col] = le_encoder

# Train Test Split - Risk
x_train, x_test, y_train, y_test = train_test_split(X, Y_Risk, test_size=0.2, 
                                                     random_state=2)

# Train Decision Model - Risk
clf_tree = DecisionTreeClassifier(criterion='entropy', max_depth = 12, random_state=2)
clf_tree.fit(x_train, y_train)

# Decision Tree Metrics - Risk
clf_tree.score(x_test, y_test)

# Predictions - Risk
y_pred = clf_tree.predict(x_test)

# Classification Metrics - Risk
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

# save the trained model for Risk prediction
joblib.dump(clf_tree, "./model/lending_risk_model.pkl")

# Train Test Split - Loan
x_train_loan, x_test_loan, y_train_loan, y_test_loan = train_test_split(X, Y_Loan, test_size=0.2, 
                                                     random_state=2)

# Train Decision Tree Model - Loan
clf_tree_loan = DecisionTreeClassifier(criterion='entropy', max_depth = 13,
                                        random_state=2)
clf_tree_loan.fit(x_train_loan, y_train_loan)

# Decision Tree Metrics - Loan
clf_tree_loan.score(x_test_loan, y_test_loan)

# Predictions - Loan
y_pred_loan = clf_tree_loan.predict(x_test_loan)

# Classification Metrics - Loan
print(confusion_matrix(y_test_loan, y_pred_loan))
print(classification_report(y_test_loan, y_pred_loan))

# save the trained model for Loan prediction
import joblib
joblib.dump(clf_tree_loan, "./model/loan_prediction_model.pkl")
joblib.dump(encoders, "./model/label_encoders.pkl")
