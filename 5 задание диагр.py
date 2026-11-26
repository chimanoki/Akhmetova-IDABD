import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_excel('Доп/5 задание диаграмма.xlsx')

counts = df['Choice_1'].value_counts().sort_index()

plt.figure(figsize=(10, 8))

bars = plt.bar(counts.index.astype(str), counts.values) 

plt.title('Столбчатая диаграмма по столбцу Choice_1')
plt.xlabel('Choice_1')
plt.ylabel('Кол-во')

plt.xticks(rotation=90, ha='right')
plt.tight_layout()
plt.show()

full_to_plot = pd.DataFrame(pd.DataFrame(df.values.reshape(-1))[0].value_counts())
full_to_plot.columns = ['Amount']
full_to_plot = full_to_plot.sort_index()
full_to_plot

plt.pie(full_to_plot['Amount'], labels = full_to_plot.index)
plt.show()