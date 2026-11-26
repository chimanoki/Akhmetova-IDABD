import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import export_graphviz
import graphviz
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score


df = pd.read_csv('Доп/diabetes.csv') 

task_data = df.head(690)

len(task_data[task_data['Outcome'] == 1])

train = task_data.head(int(len(task_data)*0.8))
test = task_data.tail(int(len(task_data)*0.2))

features = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
x = train[features]
y = train['Outcome']

tree = DecisionTreeClassifier(criterion='entropy', min_samples_leaf=10, max_leaf_nodes=20, random_state=2020)
clf=tree.fit(x, y)

columns = list(x.columns)
export_graphviz(clf, out_file='Доп/tree.dot', 
                feature_names=columns,
                class_names=['0', '1'],
                rounded = True, proportion = False, 
                precision = 2, filled = True, label='all')

with open('Доп/tree.dot') as f:
    dot_graph = f.read()

graphviz.Source(dot_graph)

max_depth = clf.tree_.max_depth


x = test[features]
y_true = test['Outcome']
y_pred = clf.predict(x)

acc_score = accuracy_score(y_true, y_pred)

f1 = f1_score(y_true, y_pred, average='macro')

print("Глубина дерева: ", max_depth)
print("Доля правильных ответов: ", acc_score)
print("Среднее значение метрик: ", f1)
print("Предсказание для пациента с 727: ", clf.predict([df.loc[727, features].tolist()])[0])
print("Предсказание для пациента с 710: ", clf.predict([df.loc[710, features].tolist()])[0])
print("Предсказание для пациента с 704: ", clf.predict([df.loc[704, features].tolist()])[0])
print("Предсказание для пациента с 729: ", clf.predict([df.loc[729, features].tolist()])[0])