import warnings
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm, logm, block_diag

np.set_printoptions(precision=6, suppress=True)
warnings.filterwarnings("ignore", message="logm result may be inaccurate")


# ======================================================================
# Output & Companion Matrix Helpers
# ======================================================================
def banner(title):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def sub(title):
    print()
    print("--- " + title + " ---")


def show_matrix(name, M):
    print(name)
    print(np.array2string(np.asarray(M), precision=6, suppress_small=True))


def show(t, cols, names):
    header = f"{'t':>8}" + "".join(f"{n:>16}" for n in names)
    print(header)
    print("-" * len(header))
    for i, tk in enumerate(t):
        row = f"{tk:>8.3f}" + "".join(f"{np.asarray(c)[i]:>16.8f}" for c in cols)
        print(row)


def companion(c):
    """Companion matrix for ascending coefficients c = [c0, c1, ..., c_{n-1}].
    ODE:        y^(n) + c_{n-1} y^(n-1) + ... + c0 y = 0   gives  x' = A x
    Recurrence: y_{k+n} + c_{n-1} y_{k+n-1} + ... + c0 y_k = 0   gives  x_{k+1} = C x_k
    Both use the same matrix: ones on the superdiagonal and -c in the last row."""
    c = np.asarray(c, dtype=float)
    n = len(c)
    M = np.zeros((n, n))
    if n > 1:
        M[:-1, 1:] = np.eye(n - 1)
    M[-1, :] = -c
    return M


def companion_from_roots(roots):
    """
    Actively constructs the n x n Companion Matrix C whose characteristic
    polynomial has the exact given roots:
      Q(r) = (r - r_1)(r - r_2)...(r - r_n) = r^n + a_{n-1}r^{n-1} + ... + a_0
    """
    poly_coeffs = np.poly(roots).real   # [1, a_{n-1}, ..., a_1, a_0]
    a_asc = poly_coeffs[1:][::-1]       # [a_0, a_1, ..., a_{n-1}]
    return companion(a_asc)


def ode_flow(A, X0, t):
    """Exact flow x(t) = expm(A t) x0, returned with shape (len(t), n)."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    X0 = np.asarray(X0, dtype=float)
    return np.array([expm(A * tk) @ X0 for tk in t])


def companion_samples(C, X0, N):
    """Integer-step states x_k = C^k x0 for k = 0, ..., N-1."""
    X0 = np.asarray(X0, dtype=float)
    return np.array([np.linalg.matrix_power(C, k) @ X0 for k in range(N)])


def discrete_continuation(C, X0, T):
    """Continuous-time continuation of x_k = C^k x0 through L = logm(C)/T.
    Returns a function X(t) with X(kT) = C^k x0 and the generator L.
    Only the real part is returned, which matters for reflections."""
    C = np.asarray(C, dtype=complex)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        L = logm(C) / T
    if np.max(np.abs(L.imag)) < 1e-9:
        L = L.real
    X0c = np.asarray(X0, dtype=complex)

    def X(t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        return np.array([(expm(L * tk) @ X0c).real for tk in t])

    return X, L


def char_poly_and_eigs(M):
    return np.poly(M), np.linalg.eigvals(M)


# Stores maximum errors for the final summary
summary = {}


# ======================================================================
# SECTION 7 OF THE ARTICLE: Building Companion Matrices Directly From Roots
# (1st-Degree Poly, Mixed Degree-5 Poly, Mixed Poly-Exponential, and 6th-Order Mix)
# ======================================================================
banner("SECTION 7: Building High-Order Companion Matrices Directly From Roots")

# 7.1 Simple 1st-Degree Polynomial: y_k = 3*k + 2 (m=1 -> two roots at 1: [1, 1])
sub("Section 7.1: 2x2 Companion Matrix for 1st-Degree Polynomial y_k = 3k + 2 (Roots: [1, 1])")
C_lin = companion_from_roots([1, 1])
y_lin = lambda k: 3 * k + 2
X_lin = np.array([y_lin(0), y_lin(1)], dtype=float)
for _ in range(5):
    X_lin = C_lin @ X_lin
print(C_lin.astype(int))
print(f"After 5 matrix steps, y_5 = {int(X_lin[0])} | Closed form 3(5) + 2 = {y_lin(5)}")

# 7.2 Higher-Degree Mixed Polynomial: y_k = k^5 - 3*k^2 + 7 (m=5 -> six roots at 1)
sub("Section 7.2: 6x6 Companion Matrix for Mixed Degree-5 Polynomial y_k = k^5 - 3k^2 + 7")
C_poly6 = companion_from_roots([1, 1, 1, 1, 1, 1])
y_poly5 = lambda k: k**5 - 3*(k**2) + 7
X_poly = np.array([y_poly5(k) for k in range(6)], dtype=float)
for _ in range(4):
    X_poly = C_poly6 @ X_poly
print(C_poly6.astype(int))
print(f"After 4 matrix steps, y_4 = {int(round(X_poly[0]))} | Closed form 4^5 - 3(4^2) + 7 = {y_poly5(4)}")

# 7.3 Mixed Poly-Exponential: y_k = k * 2^k + 5 (Roots: [2, 2, 1])
sub("Section 7.3: 3x3 Companion Matrix for y_k = k*2^k + 5 (Roots: [2, 2, 1])")
C_int = companion_from_roots([2, 2, 1])
y_mix_int = lambda k: k * (2 ** k) + 5
X_int = np.array([y_mix_int(0), y_mix_int(1), y_mix_int(2)], dtype=float)
for _ in range(5):
    X_int = C_int @ X_int
print(C_int.astype(int))
print(f"After 5 matrix steps, y_5 = {int(X_int[0])} | Closed form 5*2^5 + 5 = {y_mix_int(5)}")

# 7.4 6th-Order Mixed Degree-3 Polynomial + Damped Sinusoid: y(t) = 2t^3 - t + 4 + 5*e^(-t)*sin(3t)
sub("Section 7.4: 6x6 Companion Matrices for y(t) = 2t^3 - t + 4 + 5e^(-t)sin(3t) (T = 1.0)")
T = 1.0
C_mix6 = companion_from_roots([1, 1, 1, 1,
                               np.exp((-1 + 3j) * T),
                               np.exp((-1 - 3j) * T)])
A_ode6 = companion_from_roots([0, 0, 0, 0, -1 + 3j, -1 - 3j])
print("6x6 Difference Companion Matrix C_mix (T = 1.0):")
print(np.round(C_mix6, 6) + 0.0)
print("\n6x6 ODE Companion Matrix A_mix (ODE: y^(6) + 2y^(5) + 10y^(4) = 0):")
print(np.round(A_ode6, 6) + 0.0)


# ======================================================================
# 0. Reference Catalog of Closed Forms Across the Equivalent Class
# ======================================================================
banner("0. Reference Catalog of Closed Forms Across the Linear ODE Equivalent Class")
closed_forms = [
    ("1st-Degree Polynomial",
     "y_{k+2} - 2y_{k+1} + y_k = 0,  y = (2, 5),  ODE: y'' = 0",
     "y(t) = 3t + 2"),
    ("Higher-Degree Mixed Polynomial (Degree 5)",
     "(E - 1)^6 y_k = 0,  ODE: y^(6) = 0",
     "y(t) = t^5 - 3t^2 + 7"),
    ("Pure Exponential (Two Real Roots)",
     "y_{k+2} - 2.5y_{k+1} + y_k = 0,  y = (1, 5),  ODE: y'' - (ln 2)^2 y = 0",
     "y(t) = 3 * 2^t - 2 * (0.5)^t"),
    ("Sinusoid",
     "y'' + 4y = 0,  y(0)=1, y'(0)=0",
     "y(t) = cos(2t)"),
    ("Damped oscillator",
     "y'' + 0.4y' + 1.04y = 0,  y(0)=1, y'(0)=0",
     "y(t) = e^(-0.2 t) (cos t + 0.2 sin t)"),
    ("AR(2)",
     "y_{k+2} = 1.6 y_{k+1} - 0.8 y_k,  y_0 = y_1 = 1",
     "y(t) = (sqrt5/2)(2/sqrt5)^t cos((t-1) arctan(1/2))"),
    ("Mixed",
     "y_{k+3} - 5y_{k+2} + 8y_{k+1} - 4y_k = 0,  y = (5, 7, 13)",
     "y(t) = t 2^t + 5"),
    ("Log time",
     "y_{k+2} - 2y_{k+1} + y_k = 0,  y_k = k,  t_k = exp(k delta), delta = 0.1",
     "y(tau) = tau / delta,  tau = ln t"),
    ("Rotation",
     "x' = 2 J x,  x(0) = (1, 0)",
     "x1 = cos(2t),  x2 = sin(2t)"),
    ("Reflection",
     "x_{k+1} = diag(1, -1) x_k,  x_0 = (1, 1),  T = 1",
     "x1 = 1,  x2 = cos(pi t)  (real part of the complex flow)"),
]
for name, eq, closed in closed_forms:
    sub(name)
    print("Equation / data :", eq)
    print("Closed form     :", closed)


# ======================================================================
# 1. Companion matrices, characteristic polynomials, and eigenvalues
# ======================================================================
banner("1. Companion matrices, characteristic polynomials, and eigenvalues")
systems = [
    ("1st-Degree Poly  (E-1)^2 y_k = 0", "rec", [1.0, -2.0]),
    ("Degree-5 Poly  (E-1)^6 y_k = 0", "rec", [1.0, -6.0, 15.0, -20.0, 15.0, -6.0]),
    ("Pure Exponential  y_{k+2} - 2.5y_{k+1} + y_k = 0", "rec", [1.0, -2.5]),
    ("Sinusoid  y'' + 4y = 0", "ode", [4.0, 0.0]),
    ("Damped  y'' + 0.4y' + 1.04y = 0", "ode", [1.04, 0.4]),
    ("AR(2)  y_{k+2} = 1.6y_{k+1} - 0.8y_k", "rec", [0.8, -1.6]),
    ("Mixed  y_{k+3}-5y_{k+2}+8y_{k+1}-4y_k = 0", "rec", [-4.0, 8.0, -5.0]),
    ("Log time  y_{k+2}-2y_{k+1}+y_k = 0", "rec", [1.0, -2.0]),
]
for name, kind, c in systems:
    M = companion(c)
    print()
    print(name)
    show_matrix("Companion matrix:", M)
    poly, eigs = char_poly_and_eigs(M)
    print("Characteristic polynomial coefficients (highest power first):",
          np.array2string(poly, precision=6, suppress_small=True))
    for e in eigs:
        if kind == "ode":
            print(f"    s = {e.real:+.6f} {e.imag:+.6f} i")
        else:
            print(f"    r = {e.real:+.6f} {e.imag:+.6f} i   |r| = {abs(e):.6f}")

print()
print("For ODEs the eigenvalues are values of s, and the sign of Re(s) sets decay or growth.")
print("For recurrences the eigenvalues are values of r. Simple roots with |r| = 1 give")
print("sustained oscillation, and repeated roots at r = 1 give polynomial growth in k.")


# ======================================================================
# 1B. Detailed Flows for Polynomials (1st-Deg, Deg-5) & Pure Exponentials
# ======================================================================
banner("1B. Detailed Flows: Polynomials (1st-Degree to Degree-5) and Pure Exponentials")

# --- 1B-a. 1st-Degree Linear Polynomial: y(t) = 3t + 2 ---
sub("1B-a. 1st-Degree Polynomial y_k = 3k + 2: (E - 1)^2 y_k = 0 and ODE y'' = 0")
C_poly1 = companion_from_roots([1.0, 1.0])
A_poly1 = companion_from_roots([0.0, 0.0])  # ODE y'' = 0 has state (y, y') = (2, 3) at t=0
cl_poly1 = lambda t: 3.0 * t + 2.0
X0_poly1_rec = [cl_poly1(0), cl_poly1(1)]   # [y_0, y_1] = [2, 5]
X0_poly1_ode = [2.0, 3.0]                   # [y(0), y'(0)] = [2, 3]

k_p1 = np.arange(8)
Xs_poly1 = companion_samples(C_poly1, X0_poly1_rec, len(k_p1))
X_poly1_cont, L_poly1 = discrete_continuation(C_poly1, X0_poly1_rec, T=1.0)
show_matrix("Generator L_poly1 = logm(C_poly1) =", L_poly1)
show(k_p1.astype(float),
     [Xs_poly1[:, 0], X_poly1_cont(k_p1)[:, 0], cl_poly1(k_p1)],
     ["C^k X0", "exp(Lt) X0", "3k + 2"])
t_d_p1 = np.linspace(0, 7, 200)
summary["1st-Deg Poly"] = np.max(np.abs(ode_flow(A_poly1, X0_poly1_ode, t_d_p1)[:, 0] - cl_poly1(t_d_p1)))
print(f"Maximum ODE flow error for 3t + 2 on [0, 7]: {summary['1st-Deg Poly']:.3e}")

# --- 1B-b. Higher-Degree Mixed Polynomial: y(t) = t^5 - 3t^2 + 7 ---
sub("1B-b. Mixed Degree-5 Polynomial y_k = k^5 - 3k^2 + 7: (E - 1)^6 y_k = 0 and ODE y^(6) = 0")
C_poly5 = companion_from_roots([1.0] * 6)
A_poly5 = companion_from_roots([0.0] * 6)
cl_poly5 = lambda t: t ** 5 - 3.0 * (t ** 2) + 7.0
X0_poly5_rec = [cl_poly5(k) for k in range(6)]
# For t^5 - 3t^2 + 7 at t=0: y(0)=7, y'(0)=0, y''(0)=-3*2! = -6, y'''(0)=0, y^(4)(0)=0, y^(5)(0)=5! = 120
X0_poly5_ode = [7.0, 0.0, -6.0, 0.0, 0.0, 120.0]

k_p5 = np.arange(9)
Xs_poly5 = companion_samples(C_poly5, X0_poly5_rec, len(k_p5))
X_poly5_ode_nodes = ode_flow(A_poly5, X0_poly5_ode, k_p5)
show(k_p5.astype(float),
     [Xs_poly5[:, 0], X_poly5_ode_nodes[:, 0], cl_poly5(k_p5)],
     ["C^k X0", "expm(At) X0", "k^5-3k^2+7"])
t_d_p5 = np.linspace(0, 8, 300)
summary["Deg-5 Poly"] = np.max(np.abs(ode_flow(A_poly5, X0_poly5_ode, t_d_p5)[:, 0] - cl_poly5(t_d_p5)))
print(f"Maximum ODE & Companion error for t^5 - 3t^2 + 7 on [0, 8]: {summary['Deg-5 Poly']:.3e}")

# --- 1B-c. Pure Exponential: y(t) = 3 * 2^t - 2 * (0.5)^t ---
sub("1B-c. Pure Exponential y_k = 3*(2^k) - 2*(0.5^k): roots r = 2, 1/2")
C_exp = companion_from_roots([2.0, 0.5])
cl_exp = lambda t: 3.0 * (2.0 ** t) - 2.0 * (0.5 ** t)
X0_exp = [cl_exp(0), cl_exp(1)]  # [y_0, y_1] = [1.0, 5.0]
show_matrix("Recurrence Companion C_exp (roots r = 2, 0.5) =", C_exp)

k_exp = np.arange(7)
Xs_exp = companion_samples(C_exp, X0_exp, len(k_exp))
X_exp_cont, L_exp = discrete_continuation(C_exp, X0_exp, T=1.0)
show_matrix("Generator L_exp = logm(C_exp) (eigenvalues +/- ln 2) =", L_exp)
show(k_exp.astype(float),
     [Xs_exp[:, 0], X_exp_cont(k_exp)[:, 0], cl_exp(k_exp)],
     ["C^k X0", "exp(Lt) X0", "3*2^k-2*0.5^k"])

t_mid_exp = np.array([0.25, 0.5, 1.5, 2.5, 4.5])
show(t_mid_exp,
     [X_exp_cont(t_mid_exp)[:, 0], cl_exp(t_mid_exp),
      np.abs(X_exp_cont(t_mid_exp)[:, 0] - cl_exp(t_mid_exp))],
     ["continuation", "closed form", "abs error"])
t_d_exp = np.linspace(0, 6, 300)
summary["Pure Exp"] = np.max(np.abs(X_exp_cont(t_d_exp)[:, 0] - cl_exp(t_d_exp)))
print(f"Maximum continuation error for pure exponential on [0, 6]: {summary['Pure Exp']:.3e}")


# ======================================================================
# 2. Continuous linear ODEs through their companion matrices
# ======================================================================
banner("2. Continuous ODEs: X(t) = expm(A t) X0 with A the companion matrix")
t_tab = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.5, 6.0])

# 2a. Sinusoid
sub("2a. Sinusoid y'' + 4y = 0, state (y, y')")
A_sin = companion([4.0, 0.0])
show_matrix("A_sin =", A_sin)
X_tab = ode_flow(A_sin, [1.0, 0.0], t_tab)
show(t_tab, [X_tab[:, 0], np.cos(2 * t_tab), np.abs(X_tab[:, 0] - np.cos(2 * t_tab))],
     ["y from A", "cos(2t)", "abs error"])
t_d = np.linspace(0, 6, 400)
Xs = ode_flow(A_sin, [1.0, 0.0], t_d)
summary["Sinusoid"] = np.max(np.abs(Xs[:, 0] - np.cos(2 * t_d)))
print(f"Maximum error on 400 points in [0, 6]: {summary['Sinusoid']:.3e}")

# 2b. Damped oscillator
sub("2b. Damped oscillator y'' + 0.4y' + 1.04y = 0, state (y, y')")
A_damp = companion([1.04, 0.4])
show_matrix("A_damp =", A_damp)
exact_damp = lambda t: np.exp(-0.2 * t) * (np.cos(t) + 0.2 * np.sin(t))
X_tab = ode_flow(A_damp, [1.0, 0.0], t_tab)
show(t_tab, [X_tab[:, 0], exact_damp(t_tab), np.abs(X_tab[:, 0] - exact_damp(t_tab))],
     ["y from A", "exact", "abs error"])
t_d = np.linspace(0, 20, 800)
Xd = ode_flow(A_damp, [1.0, 0.0], t_d)
summary["Damped"] = np.max(np.abs(Xd[:, 0] - exact_damp(t_d)))
env = np.sqrt(1.04) * np.exp(-0.2 * t_d)
print(f"Maximum error on 800 points in [0, 20]: {summary['Damped']:.3e}")
print("Envelope |y| <= sqrt(1.04) e^(-0.2 t) holds everywhere: "
      f"{bool(np.all(np.abs(Xd[:, 0]) <= env + 1e-12))}")


# ======================================================================
# 3. AR(2) recurrence through its companion matrix
# ======================================================================
banner("3. AR(2) recurrence: states X_k = C^k X0 and continuation exp(L t) X0")
C_ar = companion([0.8, -1.6])
X0_ar = [1.0, 1.0]
show_matrix("C_ar =", C_ar)
Xs_ar = companion_samples(C_ar, X0_ar, 12)
y_ar_nodes = Xs_ar[:, 0]
X_ar_cont, L_ar = discrete_continuation(C_ar, X0_ar, T=1.0)
show_matrix("Generator L = logm(C_ar):", L_ar)

sub("3a. Matrix powers at integer nodes versus the continuation")
nodes = np.arange(12).astype(float)
show(nodes, [y_ar_nodes[:12], X_ar_cont(nodes)[:, 0]], ["C^k X0", "exp(Lt) X0"])
summary["AR(2) nodes"] = np.max(np.abs(y_ar_nodes[:12] - X_ar_cont(nodes)[:, 0]))
print(f"Maximum node error: {summary['AR(2) nodes']:.3e}")

sub("3b. Between-node values versus the closed form")
theta = np.arctan(0.5)
closed_ar = lambda t: np.sqrt(5) / 2 * (2 / np.sqrt(5)) ** t * np.cos((t - 1) * theta)
t_mid = np.array([0.5, 1.5, 2.5, 7.25, 12.75])
show(t_mid, [X_ar_cont(t_mid)[:, 0], closed_ar(t_mid),
             np.abs(X_ar_cont(t_mid)[:, 0] - closed_ar(t_mid))],
     ["continuation", "closed form", "abs diff"])
t_d = np.linspace(0, 25, 1000)
summary["AR(2) closed form"] = np.max(np.abs(X_ar_cont(t_d)[:, 0] - closed_ar(t_d)))
print(f"Maximum difference on [0, 25]: {summary['AR(2) closed form']:.3e}")


# ======================================================================
# 4. Mixed sequence with repeated root r = 2 (Jordan block)
# ======================================================================
banner("4. Mixed sequence: companion matrix with a Jordan block at r = 2")
C_mix = companion([-4.0, 8.0, -5.0])
X0_mix = [5.0, 7.0, 13.0]
show_matrix("C_mix =", C_mix)
Xs_mix = companion_samples(C_mix, X0_mix, 9)
X_mix_cont, L_mix = discrete_continuation(C_mix, X0_mix, T=1.0)
show_matrix("Generator L = logm(C_mix):", L_mix)

sub("4a. Matrix powers versus k*2^k + 5")
nk = np.arange(9)
closed_nodes = nk * 2.0 ** nk + 5
show(nk.astype(float), [Xs_mix[:, 0], closed_nodes, np.abs(Xs_mix[:, 0] - closed_nodes)],
     ["C^k X0", "k*2^k + 5", "abs diff"])

sub("4b. Continuation between nodes versus the closed form")
t_mix = np.array([0.5, 1.0, 2.0, 2.5, 4.0, 6.5])
cl_mix = lambda t: t * 2.0 ** t + 5
show(t_mix, [X_mix_cont(t_mix)[:, 0], cl_mix(t_mix),
             np.abs(X_mix_cont(t_mix)[:, 0] - cl_mix(t_mix))],
     ["continuation", "t*2^t + 5", "abs error"])
t_d = np.linspace(0, 8, 500)
summary["Mixed"] = np.max(np.abs(X_mix_cont(t_d)[:, 0] - cl_mix(t_d)))
print(f"Maximum error on [0, 8]: {summary['Mixed']:.3e}")
print("This residual comes from the numerical logarithm of a defective matrix.")


# ======================================================================
# 5. Log time: companion matrix sampled on t_k = exp(k delta)
# ======================================================================
banner("5. Log time: companion matrix with a double root at r = 1")
delta = 0.1
C_log = companion([1.0, -2.0])
X0_log = [0.0, 1.0]
show_matrix("C_log =", C_log)

sub("5a. Samples at t_k = exp(k delta)")
Xs_log = companion_samples(C_log, X0_log, 8)
tk = np.exp(np.arange(8) * delta)
show(tk, [np.arange(8).astype(float), Xs_log[:, 0]], ["k", "y_k = C^k X0"])

X_log_cont, L_log = discrete_continuation(C_log, X0_log, T=delta)
show_matrix("Generator L = logm(C_log)/delta:", L_log)

sub("5b. Continuation evaluated at tau = ln t, versus ln(t)/delta")
t_log = np.array([2.0, 5.0, 10.0, 20.0, 50.0])
tau = np.log(t_log)
show(t_log, [X_log_cont(tau)[:, 0], tau / delta,
             np.abs(X_log_cont(tau)[:, 0] - tau / delta)],
     ["continuation", "ln(t)/delta", "abs error"])

t_grid = np.logspace(np.log10(0.5), np.log10(50), 400)
y_grid = X_log_cont(np.log(t_grid))[:, 0]
slope, intercept = np.polyfit(np.log(t_grid), y_grid, 1)
print(f"Fitted slope against ln t: {slope:.6f}  (expected 1/delta = {1 / delta:.1f})")
print(f"Fitted intercept:          {intercept:.6f}  (expected 0)")
summary["Log time"] = np.max(np.abs(y_grid - np.log(t_grid) / delta))
print(f"Maximum error on the log grid: {summary['Log time']:.3e}")


# ======================================================================
# 6. Rotation from the sinusoid companion matrix
# ======================================================================
banner("6. Rotation: components obtained from the companion state (y, y')")
print("With state (y, y') and y = cos(2t), we have y' = -2 sin(2t), so sin(2t) = -y'/2.")
print("This is a fixed linear change of coordinates, so the rotation is still exact.")
A_rot = companion([4.0, 0.0])
show_matrix("A_rot =", A_rot)

sub("6a. Components at selected times")
t_r = np.array([0.0, 0.35, 1.0, 2.0, 3.14159, 5.0])
Xr_tab = ode_flow(A_rot, [1.0, 0.0], t_r)
cos_tab = Xr_tab[:, 0]
sin_tab = -Xr_tab[:, 1] / 2
show(t_r, [cos_tab, np.cos(2 * t_r), sin_tab, np.sin(2 * t_r)],
     ["x1 from A", "cos(2t)", "x2 from A", "sin(2t)"])

sub("6b. Norm conservation and error")
t_d = np.linspace(0, 6, 400)
Xr = ode_flow(A_rot, [1.0, 0.0], t_d)
cos_d, sin_d = Xr[:, 0], -Xr[:, 1] / 2
norms = np.sqrt(cos_d ** 2 + sin_d ** 2)
print(f"Maximum deviation of |x(t)| from 1: {np.max(np.abs(norms - 1)):.3e}")
summary["Rotation"] = np.max(np.abs(np.column_stack([cos_d, sin_d]) -
                                   np.column_stack([np.cos(2 * t_d), np.sin(2 * t_d)])))
print(f"Maximum error against (cos 2t, sin 2t): {summary['Rotation']:.3e}")


# ======================================================================
# 7. Reflection: block-diagonal companion matrices of scalar sign maps
# ======================================================================
banner("7. Reflection: C = block_diag(companion(-1), companion(1)) = diag(1, -1)")
C1 = companion([-1.0])     # y_{k+1} = +y_k
C2 = companion([1.0])      # y_{k+1} = -y_k
show_matrix("C1 (1x1 companion, constant mode) =", C1)
show_matrix("C2 (1x1 companion, sign-flip mode) =", C2)
C_ref = block_diag(C1, C2)
show_matrix("C_ref = block_diag(C1, C2) =", C_ref)
X0_ref = [1.0, 1.0]
X_ref_cont, L_ref = discrete_continuation(C_ref, X0_ref, T=1.0)
show_matrix("Generator L = logm(C_ref) (complex, real part is used):", L_ref)

sub("7a. Samples and continuation")
t_f = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
Xf_samp = companion_samples(C_ref, X0_ref, 4)
print("Integer samples C^k X0 for k = 0..3:")
print(np.array2string(Xf_samp, precision=6, suppress_small=True))
show(t_f, [X_ref_cont(t_f)[:, 0], X_ref_cont(t_f)[:, 1], np.cos(np.pi * t_f)],
     ["x1 cont", "x2 cont", "cos(pi t)"])
t_d = np.linspace(0, 4, 400)
summary["Reflection"] = np.max(np.abs(X_ref_cont(t_d)[:, 1] - np.cos(np.pi * t_d)))
print(f"Maximum error of x2 against cos(pi t): {summary['Reflection']:.3e}")


# ======================================================================
# 8. Summary of Maximum Errors
# ======================================================================
banner("8. Summary of maximum errors")
print(f"{'Example':<22}{'Max error':>16}")
print("-" * 38)
for name, err in summary.items():
    print(f"{name:<22}{err:>16.3e}")
print()
print("Compare each value with double-precision round-off, about 1e-13 to 1e-15.")
print("The mixed example is largest because its generator comes from a defective matrix.")


# ======================================================================
# Plots: all curves are produced from the companion-matrix flows above
# ======================================================================
fig, axes = plt.subplots(3, 4, figsize=(20, 13))

# (1) 1st-Degree Polynomial: y(t) = 3t + 2
t = np.linspace(0, 7, 200)
ax = axes[0, 0]
ax.plot(t, ode_flow(A_poly1, X0_poly1_ode, t)[:, 0], label="expm(A t) X0")
ax.plot(t, cl_poly1(t), "--", label="3t + 2")
ax.plot(k_p1, Xs_poly1[:, 0], "o", label="C^k X0 samples")
ax.set_title("1st-Deg Poly: (E-1)^2 y_k = 0")
ax.legend()

# (2) Mixed Degree-5 Polynomial: y(t) = t^5 - 3t^2 + 7
t = np.linspace(0, 8, 300)
ax = axes[0, 1]
ax.plot(t, ode_flow(A_poly5, X0_poly5_ode, t)[:, 0], label="expm(A t) X0")
ax.plot(t, cl_poly5(t), "--", label="t^5 - 3t^2 + 7")
ax.plot(k_p5, Xs_poly5[:, 0], "o", label="C^k X0 samples")
ax.set_title("Deg-5 Poly: (E-1)^6 y_k = 0")
ax.legend()

# (3) Pure Exponential: y(t) = 3 * 2^t - 2 * 0.5^t
t = np.linspace(0, 6, 300)
ax = axes[0, 2]
ax.plot(t, X_exp_cont(t)[:, 0], label="exp(L t) X0")
ax.plot(t, cl_exp(t), "--", label="3*2^t - 2*0.5^t")
ax.plot(k_exp, Xs_exp[:, 0], "o", label="C^k X0 samples")
ax.set_title("Pure Exponential: roots r = 2, 1/2")
ax.legend()

# (4) Mixed Poly-Exponential: y(t) = t * 2^t + 5
t = np.linspace(0, 8, 500)
ax = axes[0, 3]
ax.plot(t, X_mix_cont(t)[:, 0], label="exp(L t) X0")
ax.plot(t, cl_mix(t), "--", label="t*2^t + 5")
ax.plot(nk, Xs_mix[:, 0], "o", label="C^k X0 samples")
ax.set_title("Mixed: Jordan block at r = 2")
ax.legend()

# (5) Sinusoid
t = np.linspace(0, 6, 400)
X = ode_flow(A_sin, [1.0, 0.0], t)
ax = axes[1, 0]
ax.plot(t, X[:, 0], label="expm(A t) x0")
ax.plot(t, np.cos(2 * t), "--", label="cos(2t)")
ax.set_title("Sinusoid: companion of y'' + 4y = 0")
ax.legend()

# (6) Damped oscillator
t = np.linspace(0, 20, 800)
X = ode_flow(A_damp, [1.0, 0.0], t)
ax = axes[1, 1]
ax.plot(t, X[:, 0], label="expm(A t) x0")
ax.plot(t, exact_damp(t), "--", label="closed form")
ax.plot(t, np.sqrt(1.04) * np.exp(-0.2 * t), ":", color="gray", label="envelope")
ax.plot(t, -np.sqrt(1.04) * np.exp(-0.2 * t), ":", color="gray")
ax.set_title("Damped oscillator")
ax.legend()

# (7) AR(2)
t = np.linspace(0, 25, 1000)
ax = axes[1, 2]
ax.plot(t, X_ar_cont(t)[:, 0], label="exp(L t) X0, T=1")
ax.plot(nodes, y_ar_nodes[:12], "o", label="C^k X0 samples")
ax.set_title("AR(2): companion matrix flow")
ax.legend()

# (8) Log time
t = np.logspace(np.log10(0.5), np.log10(50), 400)
ax = axes[1, 3]
ax.semilogx(t, X_log_cont(np.log(t))[:, 0], label="exp(L ln t) X0")
ax.semilogx(t, np.log(t) / delta, "--", label="ln(t)/delta")
kk = np.arange(0, 40)
Xs_log40 = companion_samples(C_log, X0_log, 40)
ax.semilogx(np.exp(kk * delta), Xs_log40[:, 0], "o", markersize=3, label="C^k X0 samples")
ax.set_xlabel("t (log scale)")
ax.set_title("Log time: straight line in ln t")
ax.legend()

# (9) Rotation components
t = np.linspace(0, 6, 400)
X = ode_flow(A_rot, [1.0, 0.0], t)
ax = axes[2, 0]
ax.plot(t, X[:, 0], label="x1 = y")
ax.plot(t, -X[:, 1] / 2, label="x2 = -y'/2")
ax.set_title("Rotation components from companion state")
ax.legend()

# (10) Rotation phase plane
ax = axes[2, 1]
ax.plot(X[:, 0], -X[:, 1] / 2)
ax.set_aspect("equal")
ax.set_title("Rotation: phase plane (unit circle)")

# (11) Reflection
t = np.linspace(0, 4, 400)
Xf = X_ref_cont(t)
ax = axes[2, 2]
ax.plot(t, Xf[:, 0], label="x1 (constant mode)")
ax.plot(t, Xf[:, 1], label="x2 = cos(pi t)")
ax.set_title("Reflection: block-diagonal companion flow")
ax.legend()

# (12) Summary Table Panel
ax = axes[2, 3]
ax.axis("off")
table_rows = [[name, f"{err:.2e}"] for name, err in summary.items()]
tbl = ax.table(cellText=table_rows, colLabels=["Trajectory", "Max Error"],
               loc="center", cellLoc="left")
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)
tbl.scale(1.0, 1.25)
ax.set_title("Maximum Error Summary")

plt.tight_layout()
plt.show()
