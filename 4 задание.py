import pandas as pd

df = pd.read_excel('Доп/4 задание.xlsx')

x = df[(df.TG == 0) & (pd.to_numeric(df.MIP) >= 79.8125) & (pd.to_numeric(df.MIP) <= 81.5234375)]
y = df[(df.TG == 1) & (pd.to_numeric(df.MIP) >= 36.4140625) & (pd.to_numeric(df.MIP) <= 41.8828125)]

amount = len(x) + len(y)

mip = pd.to_numeric(df['MIP'])
sr = mip.mean()

print(amount, sr) 
