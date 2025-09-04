import pandas as pd 
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.impute import SimpleImputer

#Load Titanic Dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

#Display dataset Information
print("Dataset Info: \n")
print(df.info())

#Preview the first few rows
print("\n Dataset Preview;\n")
print(df.head())

# Apply One-Hot Encoding
df_one_hot = pd.get_dummies(df, columns = ['Sex', 'Embarked'], drop_first=True)

# Display encoded dataset
print("\n One-Hot Encoded dataset:")
print(df_one_hot.head()) 

# Apply Label Encoding
label_encoder = LabelEncoder()
df['Pclass_encoded'] = label_encoder.fit_transform(df['Pclass'])

# Display encoded dataset
print("\n Label Encoded Dataset:")
print(df[['Pclass', 'Pclass_encoded']].head())

# Apply Frequency Encoding
df['Ticket_frequency'] = df['Ticket'].map(df['Ticket'].value_counts())

# Display frequency encoded feature
print("\n Frequence Encoded Feature:")
print(df[['Ticket', 'Ticket_frequency']].head())

X = df_one_hot.drop(columns = ['Survived', 'Name', 'Ticket', 'Cabin'])
y = df['Survived']

#Split the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Imputación de valores faltantes con la media
imputer = SimpleImputer(strategy='mean')
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

#Train logistic regression model
model = LogisticRegression(max_iter= 200)
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
print("Accuracy with One-Hot Encoding:", accuracy_score(y_test, y_pred))