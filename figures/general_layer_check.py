"""Verify the general-layer SIGReg gradient norm law (Part A).

Deep linear stack, muP-scale init, widths n_0 = ... = n_{L-1} = n = gamma*d,
n_L = d.  Exact gradient at layer l (sandwich, verified earlier to machine eps):

    grad_l = (2/B) J_l^T P J_l W_l Lam_{l-1},   J_l = W_L ... W_{l+1}, J_L = I.

Claims under test:
 (C1) srank(J_l) = Theta(d) at muP init (path genericity, init version)
 (C2) max-term law survives pullback:
      ||grad_l||_* ~ (2/(BM)) max_m |beta_m| ||J_l^T a_m|| ... via direct ratio
      against the largest rank-one term of the pulled-back sum
 (C3) scaling law: ||grad_l||_* = Theta~( (gcheck/M) sqrt(d/(B n_l)) )
      -> at n_l = n = gamma*d, B = 2d: independent of l for l < L, and
         d-slope -1/2; final layer larger by sqrt(n/d).
 (C4) genericity trace identity: tr(J Lam^2 J^T) ~ (||J||_F^2/n) tr(Lam^2)
"""
import numpy as np

rng = np.random.default_rng(3)
kappa = 1.0
GAMMA = 2      # n = GAMMA * d
L = 4          # layers W_1..W_4

def build(d, B):
    n = GAMMA * d
    widths = [n, n, n, n, d]           # n_0..n_4  (n_L = d)
    Ws = [rng.standard_normal((widths[k+1], widths[k])) / np.sqrt(widths[k])
          for k in range(L)]
    H = [rng.standard_normal((widths[0], B))]
    for W in Ws:
        H.append(W @ H[-1])
    Z = H[-1]
    Sig = (Z @ Z.T) / B
    sig2 = np.trace(Sig) / d           # trace-matched by construction
    G_tf = Sig - sig2 * np.eye(d)
    gcheck = np.linalg.norm(G_tf, 'fro') / np.sqrt(d)
    return widths, Ws, H, Sig, sig2, gcheck

def J_of(Ws, l, d):
    Jl = np.eye(d)
    for k in range(L, l, -1):
        Jl = Jl @ Ws[k - 1]
    return Jl

def trial(d, B, M, N=20):
    n = GAMMA * d
    out = {l: dict(op=[], ratio=[], pred=[]) for l in range(1, L + 1)}
    srJ, gen_id = {l: [] for l in range(1, L)}, []
    for _ in range(N):
        widths, Ws, H, Sig, sig2, gcheck = build(d, B)
        A = rng.standard_normal((d, M)); A /= np.linalg.norm(A, axis=0, keepdims=True)
        beta = 2 * kappa * (np.einsum('dm,dm->m', A, Sig @ A) - sig2)
        P = (A * beta) @ A.T / M
        for l in range(1, L + 1):
            Jl = J_of(Ws, l, d)
            Lam = H[l - 1] @ H[l - 1].T
            grad = (2 / B) * Jl.T @ P @ Jl @ Ws[l - 1] @ Lam
            op = np.linalg.norm(grad, 2)
            # largest rank-one term of the pulled-back sum
            AL = Jl.T @ A                          # a_m^(l) columns
            VL = Lam @ (Ws[l - 1].T @ (Jl.T @ A))  # v_m^(l) = Lam W_l^T J_l^T a_m
            maxterm = (2 / (B * M)) * np.max(
                np.abs(beta) * np.linalg.norm(AL, axis=0) * np.linalg.norm(VL, axis=0))
            pred = (gcheck / M) * np.sqrt(d / (B * widths[l]))   # C3 (n_l = widths[l])
            out[l]['op'].append(op)
            out[l]['ratio'].append(op / maxterm)
            out[l]['pred'].append(pred)
            if l < L:
                srJ[l].append(
                    (np.linalg.norm(Jl, 'fro') / np.linalg.norm(Jl, 2)) ** 2)
                gen_id.append(
                    np.trace(Jl @ Lam @ Lam @ Jl.T)
                    / (np.linalg.norm(Jl, 'fro') ** 2 / widths[l] * np.trace(Lam @ Lam)))
    res = {}
    for l in out:
        res[l] = (np.mean(out[l]['op']), np.mean(out[l]['ratio']),
                  np.mean(out[l]['op']) / np.mean(out[l]['pred']))
    return res, {l: np.mean(v) for l, v in srJ.items()}, np.mean(gen_id)

print(f"stack: widths (n,n,n,n,d) with n={GAMMA}d, L={L}; B=2d, M=16")
print(f"{'d':>5} {'l':>3} {'||grad||':>11} {'op/maxterm':>11} {'op/pred':>9}   srank(J_l)/d, gen-id")
for d in [64, 128, 256]:
    res, srJ, gid = trial(d, 2 * d, 16)
    for l in range(1, L + 1):
        op, ratio, oppred = res[l]
        sr = f"{srJ[l]/d:5.2f}" if l < L else "  1.0"
        print(f"{d:>5} {l:>3} {op:>11.3e} {ratio:>11.2f} {oppred:>9.2f}   srank/d={sr}"
              + (f"  gen-id={gid:.2f}" if l == 1 else ""))

# d-slope of ||grad_1||_* at proportional scaling (predict -1/2 since B=2d, gcheck~const)
ds = np.array([64, 128, 256, 512])
ops = []
for d in ds:
    res, _, _ = trial(d, 2 * d, 16, N=12)
    ops.append(res[1][0])
sl = np.polyfit(np.log(ds), np.log(ops), 1)[0]
print(f"\nd-slope of ||grad_1||_* (predict -0.5): {sl:+.3f}")
# ratio final/hidden ceilings: ||grad_L||/||grad_1|| * target ratio -> predict sqrt(n/d)=sqrt(2)...
# ceilings: eta_l* = sqrt(n_l/n_{l-1}) / ||grad_l||; report ceiling_1/ceiling_L (predict n/d = 2)
res, _, _ = trial(256, 512, 16, N=12)
ceil = {l: (np.sqrt((GAMMA*256 if l < L else 256) / (GAMMA*256)) / res[l][0]) for l in [1, L]}
print(f"ceiling_hidden/ceiling_final at d=256 (predict n/d = {GAMMA}): {ceil[1]/ceil[L]:.2f}")
