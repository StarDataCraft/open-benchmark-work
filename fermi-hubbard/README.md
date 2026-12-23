# Fermi-Hubbard ground-state energy — exact diagonalization

Sparse exact diagonalization for the 9 systems of the Open Quantum Challenge Season 1
(open boundary, half filling, up to 3x3 = 9 sites / 18 qubits). The largest sector is
C(9,5) x C(9,4) = 15,876 states, so all nine are solved exactly in well under a second on
one core — no variational method is needed.

`hubbard.py` builds the Hamiltonian and solves it; `verify.py` scans the spin sectors and
checks Lanczos reproducibility. Validation: the two-site dimer matches the analytic
E0 = (U - sqrt(U^2 + 16 t^2)) / 2 to 1e-16 for U = 4, 8 and 12.

Not submitted: the challenge ranks on the lowest reported energy with ties broken by
submission time, and ten entrants were already tied at the optimum.

Note on the task statement: `systems.json` says `"filling": "half"`, but the ranking rule
asks for "the lowest ground-state energy you can achieve". Those disagree — the half-filling
sector sums to -22.79, while the leaderboard consensus (-36.44480) takes the lowest
eigenvalue over all (N_up, N_dn) sectors. Read the ranking rule, not the filling field.
