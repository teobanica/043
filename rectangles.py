"""Count the exponents in the mixed rectangle sum on the two Karlsson axes."""
from collections import Counter
from itertools import product

row_phases = (0, 1, 0, 1, 0, 1)
column_phases = (0, 0, 1, 1, 1, 1)
counts = Counter()
for i, k, j, l in product(range(6), repeat=4):
    first = (row_phases[i] - row_phases[k]) * (column_phases[j] - column_phases[l])
    second = (column_phases[i] - column_phases[k]) * (row_phases[j] - row_phases[l])
    counts[first, second] += 1

weights = {-1: 1, 0: 7, 1: 1}
assert counts == {(a, b): 16 * weights[a] * weights[b] for a, b in product(weights, repeat=2)}
marginal = {a: sum(counts[a, b] for b in weights) for a in weights}
assert marginal == {-1: 144, 0: 1008, 1: 144}
print("Exponents on one axis:", marginal)
print("Joint exponents on opposite axes:", dict(sorted(counts.items())))
