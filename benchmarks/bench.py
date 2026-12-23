"""Benchmark tables for weakeq-lab (exact Fraction arithmetic).

Run: python3 -m benchmarks.bench
"""

import random
import statistics
import time
from fractions import Fraction

from weakeqlab.core import (
    SavingModel,
    all_policies,
    capital_mdp,
    deviation_gap,
    embedded_deviation_gap,
    equilibria_dfs,
    exponential,
    hyperbolic,
    naive_policy,
    precommitment_policy,
    pseudo_exponential,
    quasi_hyperbolic,
    random_mdp,
    sophisticated_policy,
    welfare,
)


def census(D, n=120, T=4, S=2, A=2, seed=7):
    rng = random.Random(seed)
    eq_counts, losses, spreads = [], [], []
    pre_pos = reach_pos = naive_not_eq = naive_diff = multi_val = 0
    for _ in range(n):
        mdp = random_mdp(rng, T, S, A)
        eqs = equilibria_dfs(mdp, D)
        eq_counts.append(len(eqs))
        pre = precommitment_policy(mdp, D)
        nai = naive_policy(mdp, D)
        sop = sophisticated_policy(mdp, D)
        ew = [welfare(mdp, e, D) for e in eqs]
        losses.append(float(welfare(mdp, pre, D) - max(ew)))
        spreads.append(float(max(ew) - min(ew)))
        if len(set(ew)) > 1:
            multi_val += 1
        if deviation_gap(mdp, pre, D) > 0:
            pre_pos += 1
        if deviation_gap(mdp, pre, D, s0=0) > 0:
            reach_pos += 1
        if deviation_gap(mdp, nai, D) > 0:
            naive_not_eq += 1
        if welfare(mdp, nai, D) != welfare(mdp, sop, D):
            naive_diff += 1
    return dict(
        n=n, eq_mean=statistics.mean(eq_counts), eq_max=max(eq_counts),
        loss_pos=sum(x > 1e-12 for x in losses),
        loss_mean=statistics.mean(losses), loss_max=max(losses),
        pre_pos=pre_pos, reach_pos=reach_pos,
        naive_not_eq=naive_not_eq, naive_diff=naive_diff,
        multi_val=multi_val, spread_max=max(spreads),
    )


def table1_families():
    print("== Table 1: discount families, census 120 random MDPs "
          "(T=4,S=2,A=2, seed 7) ==")
    fams = [
        ("exponential d=2/3", exponential(Fraction(2, 3))),
        ("hyperbolic rho=1/2", hyperbolic(Fraction(1, 2))),
        ("hyperbolic rho=2", hyperbolic(Fraction(2))),
        ("quasi-hyp b=1/2 d=9/10",
         quasi_hyperbolic(Fraction(1, 2), Fraction(9, 10))),
        ("quasi-hyp b=1/4 d=9/10",
         quasi_hyperbolic(Fraction(1, 4), Fraction(9, 10))),
        ("pseudo-exp w=1/2", pseudo_exponential(
            Fraction(1, 2), Fraction(1, 2), Fraction(19, 20))),
    ]
    for label, D in fams:
        r = census(D)
        print(f"{label:26s} eq/inst {r['eq_mean']:.2f} (max {r['eq_max']}) "
              f"loss>0 {r['loss_pos']}/120 mean {r['loss_mean']:.4f} "
              f"max {r['loss_max']:.3f} preGap>0 {r['pre_pos']} "
              f"reach>0 {r['reach_pos']} naiveNotEq {r['naive_not_eq']} "
              f"naiveW!=sopW {r['naive_diff']}")


def table2_capital():
    print("\n== Table 2: capital temptation model (T=5, bonus=6, start h=1) ==")
    mdp = capital_mdp(5, bonus=6)
    for rho in [Fraction(1, 4), Fraction(1, 2), Fraction(1),
                Fraction(2), Fraction(4)]:
        D = hyperbolic(rho)
        pre = precommitment_policy(mdp, D)
        sop = sophisticated_policy(mdp, D)
        nai = naive_policy(mdp, D)
        print(f"rho={str(rho):4s} eq {len(equilibria_dfs(mdp, D))} "
              f"preW {float(welfare(mdp, pre, D, 1)):.3f} "
              f"sopW {float(welfare(mdp, sop, D, 1)):.3f} "
              f"naiW {float(welfare(mdp, nai, D, 1)):.3f} "
              f"preGap {float(deviation_gap(mdp, pre, D)):.3f} "
              f"preGapReach {float(deviation_gap(mdp, pre, D, s0=1)):.3f} "
              f"naiGap {float(deviation_gap(mdp, nai, D)):.3f}")


def table3_weak_eps():
    print("\n== Table 3: weak-eps share of all policies "
          "(60 MDPs T=4,S=2,A=2, hyperbolic rho=1) ==")
    rng = random.Random(7)
    D = hyperbolic(Fraction(1))
    gaps = []
    for _ in range(60):
        mdp = random_mdp(rng, 4, 2, 2)
        for pol in all_policies(mdp):
            gaps.append(float(deviation_gap(mdp, pol, D)))
    gaps.sort()
    n = len(gaps)
    print(f"policies {n} median gap {gaps[n // 2]:.3f} "
          f"p90 {gaps[int(0.9 * n)]:.3f} p99 {gaps[int(0.99 * n)]:.3f} "
          f"max {gaps[-1]:.3f}")
    for eps in [0, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2]:
        share = sum(g <= eps for g in gaps) / n
        print(f"  eps={eps:<5} weak-eps share {share:.4f}")


def table4_horizon():
    print("\n== Table 4: horizon scaling (100 MDPs S=2,A=2, "
          "quasi-hyp b=1/3 d=9/10) ==")
    D = quasi_hyperbolic(Fraction(1, 3), Fraction(9, 10))
    for T in [3, 4, 5, 6, 8]:
        r = census(D, n=100, T=T, seed=5)
        print(f"T={T} loss>0 {r['loss_pos']}/100 preGap>0 {r['pre_pos']} "
              f"eq/inst {r['eq_mean']:.2f} naiveNotEq {r['naive_not_eq']}")


def table5_naive():
    print("\n== Table 5: naive vs sophisticated ==")
    D = quasi_hyperbolic(Fraction(1, 3), Fraction(9, 10))
    for (T, S, A) in [(6, 3, 2), (8, 2, 2), (5, 2, 3)]:
        r = census(D, n=150, T=T, S=S, A=A, seed=5)
        print(f"random T{T}S{S}A{A}: naiveNotEq {r['naive_not_eq']}/150 "
              f"naiveW!=sopW {r['naive_diff']}/150 loss>0 {r['loss_pos']}/150")
    for gamma, rho in [(Fraction(1, 2), Fraction(3)),
                       (Fraction(1, 4), Fraction(3))]:
        m = SavingModel(8, 32, rho, gamma)
        eq = m.equilibrium_policy()
        nai = m.naive_policy()
        print(f"saving gamma={gamma} rho={rho} N=8: "
              f"preW {float(m.precommitment_value(32)):.4f} "
              f"eqW {float(m.policy_value(eq, 32)):.4f} "
              f"naiW {float(m.policy_value(nai, 32)):.4f} "
              f"rate0 eq {float(m.grid[eq[0][32]] / m.h):.3f} "
              f"naive {float(m.grid[nai[0][32]] / m.h):.3f}")


def table6_mesh():
    print("\n== Table 6: mesh embedding gap (saving model, rho=1, "
          "wealth grid M=4N) ==")
    for gamma, label in [(None, "linear"), (Fraction(1, 2), "quadratic g=1/2")]:
        prev = prev_r = None
        for N in [2, 4, 8, 16]:
            m = SavingModel(N, 4 * N, Fraction(1), gamma)
            gap, reach, fine, arg = embedded_deviation_gap(m, None)
            ratio = float(prev / gap) if prev and gap else 0.0
            ratio_r = float(prev_r / reach) if prev_r and reach else 0.0
            print(f"{label:16s} N={N:2d} h=1/{N:<2d} gap {float(gap):.6f} "
                  f"(x{ratio:.2f}) reachable {float(reach):.6f} "
                  f"(x{ratio_r:.2f}) argmax fine step {arg[0]}/{fine.N}")
            prev, prev_r = gap, reach


def table7_commitment():
    print("\n== Table 7: commitment locks (capital model, bonus=6) ==")
    mdp = capital_mdp(5, bonus=6)
    for rho in [Fraction(2), Fraction(4)]:
        D = hyperbolic(rho)
        pre = precommitment_policy(mdp, D)
        sop = sophisticated_policy(mdp, D)
        print(f"rho={rho} preW {float(welfare(mdp, pre, D, 1)):.4f} "
              f"sopW {float(welfare(mdp, sop, D, 1)):.4f}")
        for label, times in [("lock t=4", [4]), ("lock t=3", [3]),
                             ("lock t=2", [2]), ("lock t=1", [1]),
                             ("lock t>=3", [3, 4]), ("lock t>=2", [2, 3, 4])]:
            locked = {(t, s): pre[t * 3 + s] for t in times for s in range(3)}
            pol = sophisticated_policy(mdp, D, locked=locked)
            print(f"  {label:9s} W {float(welfare(mdp, pol, D, 1)):.4f}")


def table8_selection():
    print("\n== Table 8: equilibrium selection (150 MDPs T=5,S=2,A=3, "
          "hyperbolic rho=1) ==")
    D = hyperbolic(Fraction(1))
    rng = random.Random(5)
    multi = tie_diff = 0
    spreads, eq_counts = [], []
    for _ in range(150):
        mdp = random_mdp(rng, 5, 2, 3)
        eqs = equilibria_dfs(mdp, D)
        eq_counts.append(len(eqs))
        ew = [welfare(mdp, e, D) for e in eqs]
        spreads.append(float(max(ew) - min(ew)))
        if len(set(ew)) > 1:
            multi += 1
        low = sophisticated_policy(mdp, D, tie_break="low")
        high = sophisticated_policy(mdp, D, tie_break="high")
        if welfare(mdp, low, D) != welfare(mdp, high, D):
            tie_diff += 1
    print(f"eq/inst mean {statistics.mean(eq_counts):.2f} "
          f"max {max(eq_counts)} multi-welfare eq {multi}/150 "
          f"max spread {max(spreads):.3f} "
          f"tie-break changes welfare {tie_diff}/150")


def main():
    t0 = time.time()
    table1_families()
    table2_capital()
    table3_weak_eps()
    table4_horizon()
    table5_naive()
    table6_mesh()
    table7_commitment()
    table8_selection()
    print(f"\n(total {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
