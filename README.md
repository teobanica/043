# Continuous families of complex Hadamard matrices

Computational checks for paper 043 by Banica and Astra. The TeX manuscript compiles independently of these scripts.

Run these commands from the extracted folder with Python 3, NumPy and SymPy installed.

```sh
python dita.py
python grids.py
python orbitals.py
python rectangles.py
```

- **dita.py** checks Smith indices, first differences of walk counts at finite phase orders, sample modular dimensions on two winding circles and their union, and flux formulas for two order-8 windings.
- **grids.py** enumerates small torsion grids, checks indices for one moving phase, and compares numerical values for the theta limit and winding energies.
- **orbitals.py** computes exact component sizes and edge counts for the three regular order-8 charts. It also checks degree-2 and degree-3 matrix ranks at selected specializations over the field of 1201 elements. These ranks are sample computations. The included charts.tex contains the seven matrices read by this script, extracted verbatim from the final manuscript. To use the full source, pass its path as the first argument.
- **rectangles.py** counts all 1296 ordered rectangles in the Karlsson calculation following Question 12.7, including the joint frequencies for samples on opposite axes.
