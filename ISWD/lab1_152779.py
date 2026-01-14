import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pymcdm.helpers import rrankdata

np.set_printoptions(suppress=True, precision=4)
df = pd.read_csv('graphic_card.csv', sep=';')
print('\n' + '='*25 + ' DANE ' + '='*25)
print(df)

prod_dict = {'Gigabyte': 3, 'ASRock': 2, 'ASUS': 3, 'Gainward': 1}
mem_dict = {'GDDR6': 1, 'GDDR7': 2}

df.iloc[:, 1] = df.iloc[:, 1].map(prod_dict)
df.iloc[:, 4] = df.iloc[:, 4].map(mem_dict)

matrix = df.iloc[:, 1:].to_numpy(dtype=float)
print('\n' + '='*25 + ' MATRIX ' + '='*25)
print(matrix)

types = np.array([1,-1,1,1,-1,1,1])
weights = np.array([0.11,0.18,0.15,0.11,0.15,0.15,0.15])

pos_arr = matrix[:, types == 1]
neg_arr = matrix[:, types == -1]

pos_min = np.min(pos_arr, axis=0)
pos_max = np.max(pos_arr, axis=0)
neg_min = np.min(neg_arr, axis=0)
neg_max = np.max(neg_arr, axis=0)

norm_matrix = matrix.copy()

norm_matrix[:, types == 1] = (norm_matrix[:, types == 1] - pos_min)/(pos_max-pos_min)
norm_matrix[:, types == -1] = (neg_max - norm_matrix[:, types == -1])/(neg_max-neg_min)
print('\n' + '='*25 + ' NORMALIZOWANA MATRIX ' + '='*25)
print(norm_matrix)

norm_weighted_matrix = weights*norm_matrix
print('\n' + '='*25 + ' NORM RAZY WAGI MATRIX ' + '='*25)
print(norm_weighted_matrix)

PIS = np.max(norm_weighted_matrix, axis=0)
NIS = np.min(norm_weighted_matrix, axis=0)
print('\n' + '='*25 + ' PIS ' + '='*25)
print(PIS)
print('\n' + '='*25 + ' NIS ' + '='*25)
print(NIS)

eq_pis = np.sum(np.square(norm_weighted_matrix-PIS), axis=1)**0.5
eq_nis = np.sum(np.square(norm_weighted_matrix-NIS), axis=1)**0.5

print('\n' + '='*25 + ' EUCLIDIAN PIS ' + '='*25)
print(eq_pis)
print('\n' + '='*25 + ' EUCLIDIAN NIS ' + '='*25)
print(eq_nis)

ocena = eq_nis/(eq_nis+eq_pis)
print('\n' + '='*25 + ' OCENA ' + '='*25)
print(ocena)

alt_list = [f'A{x}' for x in range(1, 9)]

ranking = rrankdata(ocena)
print('\n' + '='*25 + ' RANKING ' + '='*25)
print(ranking)

base_color = np.array([0.2, 0.5, 0.9])
colors = base_color + np.random.uniform(-0.4, 0.4, (len(alt_list), 3))
colors = np.clip(colors, 0, 1)

plt.figure(figsize=(12,8))
bar = plt.bar(alt_list, ranking, width=1, color=colors, edgecolor="white", linewidth=0.7, zorder=3)
plt.xlabel("Alternatives")
plt.ylabel("Ranks")
plt.grid(linestyle='--', linewidth=0.5, zorder=2)

legends_labels = [f'{alt_name} - {model_name}' for alt_name, model_name in zip(alt_list, df['Model'])]
plt.legend(bar, legends_labels, bbox_to_anchor=(1.02, 1),loc='upper left',fontsize=11, frameon=True)

plt.tight_layout()
plt.show()



