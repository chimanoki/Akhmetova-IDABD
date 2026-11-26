import numpy 
import pandas as pd
import matplotlib.pyplot as plt

data_series = pd.read_excel('Доп/7 задание.xlsx')
data_series.index += 1 


def exponential_smoothing(series, alpha):
    result = [series[0]]
    for index in range(1, len(series)):
        result.append(alpha * series[index] + (1 - alpha) * result[index - 1]) 
    return result

data_series['y_exp_norm_user'] = exponential_smoothing(data_series['y'].to_list(), 0.2)

pv = data_series['y_exp_norm_user'].loc[[58]]
print("Сглаженное значение для 58 точки: ", round(pv, 2))
sto = data_series['y_exp_norm_user'].loc[[100]]
print("Сглаженное значение для 100 точки: ", round(sto, 2))

plt.figure(figsize=(20, 8))
plt.plot('y', data = data_series)
plt.plot('y_exp_norm_user', data = data_series)
plt.xlabel('Time step')
plt.ylabel('y')
plt.show()


X = data_series.index.to_numpy().astype(float)   # 1, 2, ..., N
y = data_series['y'].to_numpy().astype(float)
poly = numpy.polyfit(X, y, 1)
a, b = poly   
print("Коэффициент a линейного тренда: ", round(a, 2))
print("Свободный член b: ", round(b, 2))


X = data_series.index.to_numpy()
y = data_series['y'].to_numpy()
poly = numpy.polyfit(X, y, 1)
a = round(poly[0], 2)
b = round(poly[1], 2)
x = numpy.arange(1, 101)
data_series['lin_trend'] = a * x + b


f_i = data_series['lin_trend']
y_avg = data_series['y'].mean()
R2 = 1 - ((y - f_i) ** 2).sum() / ((y - y_avg) ** 2).sum()
print("Коэффициент детерминации: ", round(R2, 2))

y_101 = a * 101 + b
print("Прогноз 101 значения: ", round(y_101, 0))