from IPython.display import Image
from imutils import paths
import numpy as np
import cv2 
import os
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier


def extract_histogram(image, bins=(8, 8, 8)):
    hist = cv2.calcHist([image], [0, 1, 2], None, bins, [0, 256, 0, 256, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()


imagePaths = sorted(list(paths.list_images('Готовые/Доп/19/train')))
trainData = []
labels = []

for (i, imagePath) in enumerate(imagePaths):
    image = cv2.imread(imagePath, 1)
    label = imagePath.split(os.path.sep)[-1].split(".")[0]
    hist = extract_histogram(image)
    trainData.append(hist)
    labels.append(label)


Y = [1 if x == 'cat' else 0 for x in labels]
print(Y[0])
Image(filename=imagePaths[0])


tree = DecisionTreeClassifier(criterion='entropy', min_samples_leaf=10, max_leaf_nodes=20, random_state=288)
bagging = BaggingClassifier(tree, n_estimators=21, random_state=288)
bagging.fit(trainData, Y)

svm = LinearSVC(random_state = 288, C = 1.19)
svm.fit(trainData, Y)

forest = RandomForestClassifier(n_estimators=21, criterion='entropy', min_samples_leaf=10, max_leaf_nodes=20, random_state=288)
forest.fit(trainData, Y)


lr = LogisticRegression(solver='lbfgs', random_state=288)

base_estimators = [('SVM', svm), ('Bagging DT', bagging), ('DecisionForest', forest)]
sclf = StackingClassifier(estimators=base_estimators, final_estimator=lr, cv=2)
sclf.fit(trainData, Y)

sclf.score(trainData, Y)



singleImage1 = cv2.imread('Готовые/Доп/19/test/dog.1025.jpg')
histt1 = extract_histogram(singleImage1)
histt21 = histt1.reshape(1, -1)
prediction1 = sclf.predict(histt21)

Image(filename='Готовые/Доп/19/test/dog.1025.jpg')


first_img = sclf.predict_proba(histt21)

singleImage2 = cv2.imread('Готовые/Доп/19/test/cat.1027.jpg')
histt2 = extract_histogram(singleImage2)
histt22 = histt2.reshape(1, -1)
prediction2 = sclf.predict(histt22)

Image(filename='Готовые/Доп/19/test/cat.1027.jpg')

second_img = sclf.predict_proba(histt22)



print("Вероятность отнесения изображения 1 к классу 1 (cat): ", first_img, prediction1)
print("Вероятность отнесения изображения 2 к классу 1 (cat): ", second_img, prediction2)