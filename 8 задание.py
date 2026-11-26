import pandas as pd

s = pd.read_excel('Доп/8 задание 1.xlsx')

print("Кардинальное число отношения S: ", len(s))


s = pd.read_excel('Доп/8 задание 2.xlsx')
unique = s.drop_duplicates()
removed = len(s) - len(unique)

print("Число строк, которые нужно убрать: ", removed)


s = pd.read_excel('Доп/8 задание 3.xlsx')
degree = s.shape[1]

print("Степень отношения S: ", degree)