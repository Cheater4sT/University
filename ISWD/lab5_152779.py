# Odesłałem póżniej, bo znowu zapomniałem kod odesłać

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.python.framework.test_ops import out_t

df = pd.read_csv('FuzzyLogic.csv', sep=';')

rules=[]
for _, row in df.iterrows():
    temp = row['SoilMoisture/Sunlight']
    for wilg, pred in row.items():
        if wilg == 'SoilMoisture/Sunlight':
            continue
        rules.append((temp, wilg, pred))

class TFN:
    def __init__(self, a, m, b):
        self.a = a
        self.m = m
        self.b = b

    def mu(self, x):
        mu = 0
        if x <= self.a:
            mu = 0
        elif self.a <= x <= self.m:
            mu = (x - self.a) / (self.m - self.a)
        elif self.m <= x <= self.b:
            mu = (self.b - x) / (self.b - self.m)
        elif x >= self.b:
            mu = 0

        return mu

moisture_dict = {
    'Dry': TFN(0, 10, 25),
    'Slightly_Moist': TFN(20, 35, 50),
    'Moist': TFN(45, 60, 75),
    'Wet': TFN(70, 85, 100)
}

sunlight_dict = {
    'Low': TFN(0, 100, 200),
    'Medium': TFN(150, 300, 450),
    'High': TFN(400, 600, 800),
    'Very_High': TFN(750, 900, 1100)
}

irrigation_dict = {
    'Very_Low': TFN(0, 10, 20),
    'Low': TFN(15, 30, 45),
    'Medium': TFN(40, 55, 70),
    'High': TFN(65, 80, 95),
    'Very_High': TFN(90, 100, 110)
}


soil_moisture = 90
sunlight = 150

rule_act={}

for dict, title in zip([moisture_dict, sunlight_dict, irrigation_dict], ['TFN - Soil Moisture', 'TFN - Sunlight Intensity', 'TFN - Irrigation Level']):
    for name, tfn in dict.items():
        x = np.linspace(0, tfn.b, 500)
        y=[tfn.mu(num) for num in x]
        plt.plot(x,y,label=name, linestyle='--')
    plt.title(title)
    plt.xlabel('Value')
    plt.ylabel('Membership Degree')
    plt.grid(linestyle='--', linewidth=0.5)
    plt.legend()
    plt.show()

x = np.linspace(0, 110, 500)
for rule in rules:
    y=[]
    tfn_and = min(moisture_dict[rule[0]].mu(soil_moisture), sunlight_dict[rule[1]].mu(sunlight))
    if tfn_and !=0:
        tfn = irrigation_dict[rule[2]]
        for num in x:
            y.append(min(tfn.mu(num),tfn_and))
        rule_act[rule[2]] = np.asarray(y)

for key in irrigation_dict:
    y = []
    for num in x:
        y.append(irrigation_dict[key].mu(num))

    plt.plot(x, y, linestyle='--', label=f'{key.capitalize()} TFN')

output=np.zeros_like(x)
defuzzified=0

if rule_act:
    output = np.maximum.reduce(list(rule_act.values()))
    defuzzified = (np.sum(output*x))/np.sum(output)

plt.axvline(defuzzified, color='purple', label=f'Deffuzified y*={defuzzified:.2f}')
plt.plot(x,output, color='black', label='Aggregated output')
plt.ylim(bottom=0)
plt.grid(linewidth=0.5, linestyle='--', zorder=0)
plt.legend()

plt.show()