import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

df = pd.read_excel('Доп/12 задание.xlsx', index_col='id')

X = pd.DataFrame(df.drop(['Class'], axis=1))
y = pd.DataFrame(df['Class']).values.ravel()

new = [74, 92]

neigh = KNeighborsClassifier(n_neighbors=3, p=2)
neigh.fit(X, y)

new_class = neigh.predict([new])
distances = neigh.kneighbors([new])

print("Класс нового объекта для евклидовой метрики: ", new_class)
print("Расстояния до 3 ближайших точек для евклидовой метрики: ", distances)

man_neigh = KNeighborsClassifier(n_neighbors=3, p=1)
man_neigh.fit(X, y)

man_new_class = man_neigh.predict([new])
man_distances = man_neigh.kneighbors([new])

print("Класс нового объекта для метрики городских кварталов: ", man_new_class)
print("Расстояния до 3 ближайших точек для метрики городских кварталов: ", man_distances)