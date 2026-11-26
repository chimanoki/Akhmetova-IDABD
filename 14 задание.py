import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn import metrics

data = pd.read_csv("Доп/candy-data.csv", delimiter=',', index_col='competitorname')

train_data = data.drop(['Chewey Lemonhead Fruit Mix','Runts', 'Sixlets'])

X = pd.DataFrame(train_data.drop(['winpercent', 'Y'], axis=1))
y = pd.DataFrame(train_data['Y'])

reg = LogisticRegression(random_state=2019, solver='lbfgs').fit(X, y.values.ravel())



test_data = pd.read_csv("Доп/candy-test.csv", delimiter=',', index_col='competitorname')
X_test = pd.DataFrame(test_data.drop(['Y'], axis=1))

Y_pred = reg.predict(X_test)
Y_pred_probs = reg.predict_proba(X_test)
Y_pred_probs_class_1 = Y_pred_probs[:, 1]
Y_true = (test_data['Y'].to_frame().T).values.ravel()

sugar_babies = test_data.loc['Sugar Babies',:].to_frame().T
babies = reg.predict_proba(sugar_babies.drop(['Y'], axis=1))

whoppers_candy = test_data.loc['Whoppers',:].to_frame().T
whoppers = reg.predict_proba(whoppers_candy.drop(['Y'], axis=1))

babies_class_1 = babies[:, 1]
whoppers_class_1 = whoppers[:, 1]


fpr, tpr, _ = metrics.roc_curve(Y_true, Y_pred)
auc = metrics.roc_auc_score(Y_true, Y_pred_probs_class_1)
recall = metrics.recall_score(Y_true, Y_pred)
precision = metrics.precision_score(Y_true, Y_pred)


print("Вероятность отнесения конфеты Sugar Babies к классу 1: ", babies_class_1)
print("Вероятность отнесения конфеты Whoppers к классу 1: ", whoppers_class_1)
print("Recall: ", recall)
print("Precision: ", precision)
print("AUC: ", auc)