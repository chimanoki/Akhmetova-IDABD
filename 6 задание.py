import pandas as pd
import numpy as np

df = pd.read_excel('Доп/6 задание.xlsx', decimal='.', index_col = 'ID')

df = 1 - np.exp(1 - df/df.min())
df

df['TOTAL'] = df['DISTANCE'] + df['STOP_COUNT'] + df['COST']

best_aptm = df.nsmallest(3, 'TOTAL')

print(best_aptm[['TOTAL']])