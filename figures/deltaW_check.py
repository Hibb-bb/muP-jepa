"""Verify the final-layer SIGReg gradient norm law.

grad = (2/B) P W Lambda   at layer L, with W muP-scaled (d x n), H generic (n x B),
Sigma-hat = (1/B) W H H^T W^T  (trace-matched by construction: sigma^2 := tr/d).

Claims under test:
 (C1) structure: ||grad||_* ~ (2/(BM)) max_m |beta_m| ||Lambda W^T a_m||  (max-term law)
 (C2) genericity: ||Lambda W^T||_F^2 = Theta(B d^2)  =>  ||Lambda W^T a|| ~ sqrt(B d)
 (C3) scaling:  ||grad||_* = Theta~( g_check / (M sqrt(B)) ),  g_check := ||G_tf||_F/sqrt(d)
      - vs d with n=2d, B=2d, M=16 : slope -1/2   (since g_check ~ sqrt(d/B) = const, 1/sqrt(B))
      - vs B at fixed d=256,n=512  : slope -1     (g_check ~ sqrt(d/B) adds -1/2 to -1/2)
      - vs M at fixed d,n,B        : slope ~ -1 (+ sqrt(log M) flattening)
"""
import numpy as np

rng = np.random.default_rng(11)
kappa = 1.0

def trial(d, n, B, M, N=25):
    out = {'op': [], 'maxterm': [], 'gcheck': [], 'vnorm2': []}
    for _ in range(N):
        W = rng.standard_normal((d, n)) / np.sqrt(n)      # muP: ||W||_* = Theta(sqrt(d/n)) scale
        H = rng.standard_normal((n, B))
        Lam = H @ H.T
        Z = W @ H
        Sig = (Z @ Z.T) / B
        sig2 = np.trace(Sig) / d                          # trace-matched target
        G = Sig - sig2 * np.eye(d)
        A = rng.standard_normal((d, M)); A /= np.linalg.norm(A, axis=0, keepdims=True)
        beta = 2 * kappa * (np.einsum('dm,dm->m', A, Sig @ A) - sig2)
        P = (A * beta) @ A.T / M
        grad = (2 / B) * P @ W @ Lam
        V = Lam @ (W.T @ A)                               # v_m = Lambda W^T a_m
        vnorms = np.linalg.norm(V, axis=0)
        out['op'].append(np.linalg.norm(grad, 2))
        out['maxterm'].append((2 / (B * M)) * np.max(np.abs(beta) * vnorms))
        out['gcheck'].append(np.linalg.norm(G - np.trace(G)/d*np.eye(d), 'fro') / np.sqrt(d))
        out['vnorm2'].append(np.mean(vnorms**2) / (B * d**2 / n * n))   # vs Theta(B d^2): W_F^2=d, Lam~n
    return {k: float(np.mean(v)) for k, v in out.items()}

def slope(xs, ys):
    return np.polyfit(np.log(xs), np.log(ys), 1)[0]

print("=== vs d (n=2d, B=2d, M=16); predict op-slope -1/2 ===")
ds = [32, 64, 128, 256, 512]
res = [trial(d, 2*d, 2*d, 16) for d in ds]
for d, r in zip(ds, res):
    print(f" d={d:4d}  op={r['op']:.4e}  maxterm={r['maxterm']:.4e}  ratio={r['op']/r['maxterm']:.2f}  gcheck={r['gcheck']:.3f}  vnorm2/(Bd^2)={r['vnorm2']:.2f}")
print(" op slope vs d:", round(slope(ds, [r['op'] for r in res]), 3))
print(" pred gcheck/(M sqrtB) slope:", round(slope(ds, [r['gcheck']/(16*np.sqrt(2*d)) for d, r in zip(ds, res)]), 3))

print("\n=== vs B (d=256, n=512, M=16); predict op-slope -1 ===")
Bs = [64, 128, 256, 512, 1024]
res = [trial(256, 512, B, 16) for B in Bs]
for B, r in zip(Bs, res):
    print(f" B={B:4d}  op={r['op']:.4e}  ratio={r['op']/r['maxterm']:.2f}  gcheck={r['gcheck']:.3f}")
print(" op slope vs B:", round(slope(Bs, [r['op'] for r in res]), 3))

print("\n=== vs M (d=256, n=512, B=512); predict op-slope ~ -1 (+log) ===")
Ms = [1, 4, 16, 64, 256]
res = [trial(256, 512, 512, M) for M in Ms]
for M, r in zip(Ms, res):
    print(f" M={M:4d}  op={r['op']:.4e}  ratio={r['op']/r['maxterm']:.2f}")
print(" op slope vs M:", round(slope(Ms, [r['op'] for r in res]), 3))
