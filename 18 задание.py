import numpy as np 
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


#1 задание
data = pd.read_csv('Доп/71_36.csv', delimiter=',')

X = data.apply(pd.to_numeric).to_numpy(dtype=float)
pca = PCA()
X_pca = pca.fit_transform(X)

first_coordinate_pc1 = X_pca[0, 0]
first_coordinate_pc2 = X_pca[0, 1]

explained_variance_first_two = pca.explained_variance_ratio_[:2].sum()

cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
components_count = np.where(cumulative_variance > 0.85)[0][0] + 1

X_2d = X_pca[:, :2]

best_k = None
best_silhouette = -1

for k in range(2, 11):
    kmeans = KMeans( n_clusters=k, random_state=42, n_init=10)

    labels = kmeans.fit_predict(X_2d)
    score = silhouette_score(X_2d, labels)

    if score > best_silhouette:
        best_silhouette = score
        best_k = k

print('Координата первого объекта относительно первой главной компоненты: ', first_coordinate_pc1)
print('Координата первого объекта относительно второй главной компоненты: ', first_coordinate_pc2)
print('Доля объяснённой дисперсии первыми двумя главной компоненты: ', explained_variance_first_two)
print('Минимальное количество главных компонент: ', components_count)
print('Количество групп объектов: ', best_k)



#2 задание
scores = np.genfromtxt('Доп/X_reduced_428.csv', delimiter=';')
loadings = np.genfromtxt('Доп/X_loadings_428.csv', delimiter=';')

values = np.dot(scores,loadings.T)

plt.figure(figsize=(10, 6))
plt.imshow(values, cmap='Greys_r')
plt.tight_layout()
plt.show()