import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

#1 Задача
df = pd.read_excel('Доп/11 задание.xlsx')

X = pd.DataFrame(df['X'])
y = pd.DataFrame(df['Y'])

mean = y.mean()

model = LinearRegression().fit(X, y)

prediction = model.predict(X)
r2 = r2_score(y, prediction)

coefficient = model.coef_

print("Выборочное среднее: ", mean)
print("Коэффициент регрессии: ", coefficient)
print("Точность модели: ", r2)



#2 Задача
data = pd.read_csv("candy-data.csv", delimiter=',', index_col='competitorname')

train_data = data.drop(['Skittles wildberry','Smarties candy'])

X = pd.DataFrame(train_data.drop(['winpercent', 'Y'], axis=1))
y = pd.DataFrame(train_data['winpercent'])

reg = LinearRegression().fit(X, y)

skittles_wildberry = data.loc['Skittles wildberry',:].to_frame().T
skittles = reg.predict(skittles_wildberry.drop(['winpercent', 'Y'], axis=1))

smarties_candy = data.loc['Smarties candy',:].to_frame().T
smarties = reg.predict(smarties_candy.drop(['winpercent', 'Y'], axis=1))

rand_candy = reg.predict([[1, 1, 1, 0, 1, 0, 1, 1, 1, 0.669, 0.456]])

print("Предсказанное значение winpercent для конфеты Skittles wildberry: ", skittles)
print("Предсказанное значение winpercent для конфеты Smarties candy: ", smarties)
print("Предсказанное значение winpercent для конфеты с параметрами: ", rand_candy)
