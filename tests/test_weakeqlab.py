import random
import unittest
from fractions import Fraction

from weakeqlab.core import (
    MDP,
    SavingModel,
    all_policies,
    capital_mdp,
    deviation_gap,
    deviation_gains,
    embedded_deviation_gap,
    equilibria,
    equilibria_dfs,
    exponential,
    hyperbolic,
    is_equilibrium,
    is_weak_equilibrium,
    naive_policy,
    precommitment_policy,
    pseudo_exponential,
    quasi_hyperbolic,
    random_mdp,
    reachable_states,
    self_value,
    shifted_values,
    sophisticated_policy,
    welfare,
)


def brute_self_value(mdp, policy, D, t0, s0):
    """Independent oracle: plain recursion over the future path."""
    def rec(t, s):
        if t >= mdp.T:
            return Fraction(0)
        a = policy[t * mdp.S + s]
        v = D(t - t0) * mdp.rewards[t][s][a]
        for s2, p in enumerate(mdp.transitions[t][s][a]):
            if p:
                v += p * rec(t + 1, s2)
        return v
    return rec(t0, s0)


class TestDiscounts(unittest.TestCase):
    def test_all_families_start_at_one(self):
        for D in [exponential(Fraction(2, 3)), hyperbolic(Fraction(1)),
                  quasi_hyperbolic(Fraction(1, 2), Fraction(9, 10)),
                  pseudo_exponential(Fraction(1, 2), Fraction(1, 2),
                                     Fraction(19, 20))]:
            self.assertEqual(D(0), 1)

    def test_hyperbolic_values(self):
        D = hyperbolic(Fraction(1, 2))
        self.assertEqual([D(k) for k in range(4)],
                         [Fraction(1), Fraction(2, 3), Fraction(1, 2),
                          Fraction(2, 5)])

    def test_inconsistency_wedge(self):
        # Exponential: D(t+k)/D(t) == D(k).  Hyperbolic: strictly more
        # patient about distant trade-offs than about near ones.
        De = exponential(Fraction(2, 3))
        Dh = hyperbolic(Fraction(1))
        for t in range(1, 5):
            for k in range(1, 5):
                self.assertEqual(De(t + k) / De(t), De(k))
                self.assertGreater(Dh(t + k) / Dh(t), Dh(k))


class TestEvaluation(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(3)
        self.mdp = random_mdp(self.rng, 4, 2, 2)
        self.D = hyperbolic(Fraction(1))

    def test_shifted_values_match_brute_oracle(self):
        for pol in [(0,) * 8, (1,) * 8, (0, 1, 1, 0, 1, 0, 0, 1)]:
            G = shifted_values(self.mdp, pol, self.D)
            for t in range(4):
                for s in range(2):
                    self.assertEqual(
                        G[0][t][s],
                        brute_self_value(self.mdp, pol, self.D, t, s))

    def test_deviation_gain_matches_brute_oracle(self):
        pol = (0, 1, 1, 0, 1, 0, 0, 1)
        gains = deviation_gains(self.mdp, pol, self.D)
        for t in range(4):
            for s in range(2):
                base = brute_self_value(self.mdp, pol, self.D, t, s)
                best = None
                for a in range(2):
                    if a == pol[t * 2 + s]:
                        continue
                    dev = list(pol)
                    dev[t * 2 + s] = a
                    # One-step deviation: only the action at (t, s)
                    # changes; later selves keep the policy.  The
                    # brute oracle on the modified policy agrees
                    # because the policy is only consulted at (t, s)
                    # for the first step and unchanged afterwards.
                    gain = brute_self_value(
                        self.mdp, tuple(dev), self.D, t, s) - base
                    best = gain if best is None else max(best, gain)
                self.assertEqual(gains[t][s], best)

    def test_reachable_states(self):
        mdp = capital_mdp(5, bonus=6)
        pol = sophisticated_policy(mdp, hyperbolic(Fraction(2)))
        reach = reachable_states(mdp, pol, s0=1)
        self.assertIn((0, 1), reach)
        self.assertTrue(all(t < 5 for t, _ in reach))


class TestEquilibria(unittest.TestCase):
    def test_dfs_matches_exhaustive_census(self):
        rng = random.Random(11)
        for D in [hyperbolic(Fraction(1, 2)),
                  quasi_hyperbolic(Fraction(1, 2), Fraction(9, 10)),
                  exponential(Fraction(2, 3))]:
            for _ in range(8):
                mdp = random_mdp(rng, 4, 2, 2)
                self.assertEqual(set(equilibria(mdp, D)),
                                 set(equilibria_dfs(mdp, D)))

    def test_equilibrium_always_exists(self):
        rng = random.Random(9)
        D = quasi_hyperbolic(Fraction(1, 3), Fraction(9, 10))
        for _ in range(30):
            mdp = random_mdp(rng, 5, 3, 2)
            eqs = equilibria_dfs(mdp, D)
            self.assertGreaterEqual(len(eqs), 1)
            sop = sophisticated_policy(mdp, D)
            self.assertTrue(is_equilibrium(mdp, sop, D))

    def test_exponential_is_time_consistent(self):
        rng = random.Random(7)
        D = exponential(Fraction(2, 3))
        for _ in range(40):
            mdp = random_mdp(rng, 4, 2, 2)
            pre = precommitment_policy(mdp, D)
            # The commitment plan is already an equilibrium, and
            # naive/sophisticated/precommitment welfare coincide.
            self.assertLessEqual(deviation_gap(mdp, pre, D), 0)
            self.assertEqual(welfare(mdp, pre, D),
                             welfare(mdp, naive_policy(mdp, D), D))
            self.assertEqual(welfare(mdp, pre, D),
                             welfare(mdp, sophisticated_policy(mdp, D), D))

    def test_precommitment_dominates_welfare(self):
        rng = random.Random(13)
        D = hyperbolic(Fraction(2))
        for _ in range(40):
            mdp = random_mdp(rng, 4, 2, 2)
            pre_w = welfare(mdp, precommitment_policy(mdp, D), D)
            for pol in [naive_policy(mdp, D), sophisticated_policy(mdp, D)]:
                self.assertGreaterEqual(pre_w, welfare(mdp, pol, D))
            for eq in equilibria_dfs(mdp, D):
                self.assertGreaterEqual(pre_w, welfare(mdp, eq, D))

    def test_weak_equilibrium_monotone_in_eps(self):
        mdp = capital_mdp(5, bonus=6)
        D = hyperbolic(Fraction(2))
        pre = precommitment_policy(mdp, D)
        gap = deviation_gap(mdp, pre, D)
        self.assertGreater(gap, 0)
        self.assertFalse(is_weak_equilibrium(mdp, pre, D, gap - Fraction(1, 100)))
        self.assertTrue(is_weak_equilibrium(mdp, pre, D, gap))

    def test_capital_threshold(self):
        mdp = capital_mdp(5, bonus=6)
        # Mild present bias: equilibrium reaches the commitment value.
        D = hyperbolic(Fraction(1, 2))
        self.assertEqual(
            welfare(mdp, sophisticated_policy(mdp, D), D, 1),
            welfare(mdp, precommitment_policy(mdp, D), D, 1))
        # Strong present bias: it does not, and the commitment plan
        # invites a profitable deviation even on the reachable path.
        D = hyperbolic(Fraction(2))
        self.assertLess(
            welfare(mdp, sophisticated_policy(mdp, D), D, 1),
            welfare(mdp, precommitment_policy(mdp, D), D, 1))
        pre = precommitment_policy(mdp, D)
        self.assertGreater(deviation_gap(mdp, pre, D, s0=1), 0)
        # Off-path states inflate the all-states gap.
        self.assertGreater(deviation_gap(mdp, pre, D),
                           deviation_gap(mdp, pre, D, s0=1))

    def test_commitment_locks(self):
        mdp = capital_mdp(5, bonus=6)
        D = hyperbolic(Fraction(2))
        pre = precommitment_policy(mdp, D)
        # Locking the single pivotal step t=2 recovers everything.
        locked = {(2, s): pre[2 * 3 + s] for s in range(3)}
        pol = sophisticated_policy(mdp, D, locked=locked)
        self.assertEqual(welfare(mdp, pol, D, 1), welfare(mdp, pre, D, 1))
        # Locking everything is exactly precommitment.
        locked_all = {(t, s): pre[t * 3 + s]
                      for t in range(5) for s in range(3)}
        pol_all = sophisticated_policy(mdp, D, locked=locked_all)
        self.assertEqual(pol_all, pre)
        # At rho=4, locking only t=2 is worse than no commitment.
        D4 = hyperbolic(Fraction(4))
        pre4 = precommitment_policy(mdp, D4)
        locked4 = {(2, s): pre4[2 * 3 + s] for s in range(3)}
        pol4 = sophisticated_policy(mdp, D4, locked=locked4)
        self.assertLess(welfare(mdp, pol4, D4, 1),
                        welfare(mdp, sophisticated_policy(mdp, D4), D4, 1))


class TestSavingModel(unittest.TestCase):
    def test_linear_consumes_immediately(self):
        m = SavingModel(4, 16, Fraction(1), None)
        pol = m.equilibrium_policy()
        self.assertEqual(pol[0][16], 16)
        self.assertEqual(m.policy_value(pol, 16), 1)

    def test_equilibrium_below_precommitment_quadratic(self):
        m = SavingModel(8, 32, Fraction(3), Fraction(1, 2))
        eq = m.equilibrium_policy()
        self.assertLess(m.policy_value(eq, 32), m.precommitment_value(32))

    def test_naive_can_beat_sophisticated(self):
        m = SavingModel(8, 32, Fraction(3), Fraction(1, 2))
        self.assertGreater(m.policy_value(m.naive_policy(), 32),
                           m.policy_value(m.equilibrium_policy(), 32))

    def test_embedded_gap_quadratic_halves(self):
        gaps = []
        for N in [4, 8, 16]:
            m = SavingModel(N, 4 * N, Fraction(1), Fraction(1, 2))
            gap, reach, fine, arg = embedded_deviation_gap(m, None)
            gaps.append(gap)
            self.assertGreater(gap, 0)
            self.assertLessEqual(reach, gap)
        self.assertEqual(gaps[0], 2 * gaps[1])
        self.assertEqual(gaps[1], 2 * gaps[2])

    def test_embedded_gap_linear_constant(self):
        for N in [4, 8]:
            m = SavingModel(N, 4 * N, Fraction(1), None)
            gap, reach, fine, arg = embedded_deviation_gap(m, None)
            self.assertEqual(gap, Fraction(1, 2))
            self.assertLess(reach, gap)


class TestValidation(unittest.TestCase):
    def test_bad_transition_row_rejected(self):
        with self.assertRaises(ValueError):
            MDP(1, 1, 1, [[[Fraction(0)]]], [[[(Fraction(1, 2),)]]])

    def test_random_mdp_rows_sum_to_one(self):
        rng = random.Random(1)
        mdp = random_mdp(rng, 3, 3, 2)
        for t in range(3):
            for s in range(3):
                for a in range(2):
                    self.assertEqual(sum(mdp.transitions[t][s][a]), 1)

    def test_policy_count(self):
        mdp = random_mdp(random.Random(1), 4, 2, 2)
        self.assertEqual(len(list(all_policies(mdp))), 256)


if __name__ == "__main__":
    unittest.main()
