from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from IPython.display import Image
from imutils import paths
import numpy as np
import cv2
import os


def extract_histogram(image, bins=(8, 8, 8)):
    hist = cv2.calcHist([image], [0, 1, 2], None, bins, [0, 256, 0, 256, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()


imagePaths = sorted(list(paths.list_images('Доп/15/train')))
data = []
labels = []

for (i, imagePath) in enumerate(imagePaths):
    image = cv2.imread(imagePath, 1)
    label = imagePath.split(os.path.sep)[-1].split(".")[0]
    hist = extract_histogram(image)
    data.append(hist)
    labels.append(label)

le = LabelEncoder()
labels = le.fit_transform(labels)
print(labels[0])
Image(filename=imagePaths[0])

(trainData, testData, trainLabels, testLabels) = train_test_split(np.array(data), labels, test_size=0.25, random_state=2)

model = LinearSVC(random_state = 2, C = 0.94)
model.fit(trainData, trainLabels)

predictions = model.predict(testData)

print(classification_report(testLabels, predictions, target_names=le.classes_))

predictions = model.predict(testData)

f1_score(testLabels, predictions, average='macro')

coef_130 = model.coef_[0][130]


singleImage1 = cv2.imread('Доп/15/test/dog.1033.jpg')
histt1 = extract_histogram(singleImage1)
histt21 = histt1.reshape(1, -1)
prediction1 = model.predict(histt21)

Image(filename='Доп/15/test/dog.1033.jpg')

singleImage2 = cv2.imread('Доп/15/test/cat.1030.jpg')
histt2 = extract_histogram(singleImage2)
histt22 = histt2.reshape(1, -1)
prediction2 = model.predict(histt22)

Image(filename='Доп/15/test/cat.1030.jpg')

singleImage3 = cv2.imread('Доп/15/test/dog.1006.jpg')
histt3 = extract_histogram(singleImage3)
histt23 = histt3.reshape(1, -1)
prediction3 = model.predict(histt23)

Image(filename='Доп/15/test/dog.1006.jpg')

singleImage4 = cv2.imread('Доп/15/test/cat.1024.jpg')
histt4 = extract_histogram(singleImage4)
histt24 = histt2.reshape(1, -1)
prediction4 = model.predict(histt24)

Image(filename='Доп/15/test/cat.1024.jpg')



print('Значение коэффициента  построенной гиперплоскости: ', coef_130)
print('Предсказание для изображения 1: ', prediction1)
print('Предсказание для изображения 2: ', prediction2)
print('Предсказание для изображения 3: ', prediction3)
print('Предсказание для изображения 4: ', prediction4)