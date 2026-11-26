import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


data = pd.read_excel('Доп/17 задание.xlsx')

coords = data.drop(['Cluster', 'Object'], axis=1)

centroid = np.array([[5.5, 11.5], [10.57, 7.57], [7.5, 15.0]])

kmeans = KMeans(n_clusters=3, init=centroid, max_iter=100, n_init=1)

model = kmeans.fit(coords)
model.labels_.tolist()

alldistances = kmeans.fit_transform(coords)

print(alldistances.mean())