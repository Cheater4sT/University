import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog

x=np.linspace(0,4000, 500)

y1=(300-0.1*x)/0.2
y2=(300-0.3*x)/0.1

A1 = np.array([[0.1, 0.2],
               [0.3, 0.1]])
b1 = np.array([300, 300])
x12 = np.linalg.solve(A1, b1)

x3 = 400 / 0.5
y13 = (300 - 0.1 * x3) / 0.2

y23 = (300 - 0.3 * x3) / 0.1




plt.plot(x, y1, color='r', label=r'$0.3x + 0.1y = 300$',zorder=1)
plt.plot(x, y2, color='b',label=r'$0.3x + 0.1y = 300$', zorder=2)
plt.axvline(400/0.5, color='g',label=r'$0.5x = 400$',zorder=3)

plt.scatter(*x12, color='black', zorder=5)
plt.scatter(x3, y23, color='black', zorder=5)
plt.scatter(0, 1500, color='black', zorder=5)
plt.scatter(800, 0, color='black', zorder=5)

plt.text(*x12, s='(600, 1200)', fontsize=12)
plt.text(x3, y23, s=f"({int(x3)}, {int(y23)})", fontsize=12)
plt.text(0, 1500, s="(0, 1500)", fontsize=12)
plt.text(800, 0, s="(800,0)", fontsize=12)

plt.xlim((0, 3100))
plt.ylim((0, 3100))
plt.grid(color='gray', linestyle='--', linewidth=0.5, zorder=-1)
plt.fill_between(np.minimum(x, 400/0.5), np.minimum(y1,y2), color='gray', alpha=0.5)
plt.legend()

plt.show()

c=[-90, -55]
A=[[0.1, 0.2], [0.3, 0.1], [0.5, 0]]
b=[300, 300, 400]

x_bounds = (0, None)
y_bounds = (0, None)

res = linprog(c, A_ub=A, b_ub=b, bounds=[x_bounds, y_bounds])
print(res)

