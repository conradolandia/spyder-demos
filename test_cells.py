# %% Math
import math

print("x    sin(x)   cos(x)")
print("-" * 22)
for i in range(0, 8):
    x = i * math.pi / 4
    print(f"{x:4.2f}  {math.sin(x):7.3f}  {math.cos(x):7.3f}")


# %% Random
import random

random.seed(42)
data = [random.randint(1, 10) for _ in range(40)]
bins = {i: data.count(i) for i in range(1, 11)}

print("Histogram (n=40)")
for value, count in bins.items():
    print(f"{value:2d} | {'█' * count} ({count})")


# %% Map
chars = " .:-=+*#%@"
n = 8
print("Distance map to center\n")
for i in range(n):
    row = []
    for j in range(n):
        d = ((i - 3.5) ** 2 + (j - 3.5) ** 2) ** 0.5
        idx = min(int(d / 5 * (len(chars) - 1)), len(chars) - 1)
        row.append(chars[idx])
    print(" ".join(row))






