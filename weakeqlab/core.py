"""Weak epsilon-equilibria for time-inconsistent control: exact toy lab.

Lab-defined finite-horizon model inspired by the abstract of
"Weak eps-tilde-Equilibria for Time-Inconsistent Control in
Continuous-Time" (Dong, Wang & Zhou, arXiv:2612.36342).  Only the
abstract was read; nothing here reproduces the authors' continuous-time
definitions, proofs, or numerics.

Model
-----
Horizon ``T``, states ``0..S-1``, actions ``0..A-1``.  Rewards and
transition probabilities are exact ``Fraction`` objects.  A discount
function ``D`` maps a delay ``k >= 0`` to a ``Fraction`` with
``D(0) = 1``.  The "self" acting at time ``t`` evaluates a policy by

    sum_{k>=0} D(k) * E[reward at time t+k],

so different selves generally disagree about trade-offs between two
future dates whenever ``D`` is not exponential: that disagreement is
time inconsistency.

A policy is a tuple of ``T*S`` actions, ``policy[t*S + s]``.  The
*deviation gap* of a policy is the largest gain any single self can
obtain by changing its action at one ``(t, s)`` while every later self
keeps following the policy.  Gap ``<= 0`` is an (exact) equilibrium in
the lab's sense; gap ``<= eps`` is a weak eps-equilibrium.  Two
variants are tracked: the gap over all ``(t, s)`` and the gap over
states reachable with positive probability from a given start state
under the policy itself.
"""

from fractions import Fraction
from itertools import product

ZERO = Fraction(0)
ONE = Fraction(1)


class MDP:
    """Finite-horizon MDP with exact rational rewards/transitions."""

    def __init__(self, T, S, A, rewards, transitions):
        if T <= 0 or S <= 0 or A <= 0:
            raise ValueError("T, S, A must be positive")
        if len(rewards) != T or len(transitions) != T:
            raise ValueError("rewards/transitions must have T layers")
        for t in range(T):
            if len(rewards[t]) != S or len(transitions[t]) != S:
                raise ValueError("each layer must have S states")
            for s in range(S):
                if len(rewards[t][s]) != A or len(transitions[t][s]) != A:
                    raise ValueError("each state must have A actions")
                for a in range(A):
                    probs = transitions[t][s][a]
                    if len(probs) != S:
                        raise ValueError("transition row must have S entries")
                    if sum(probs) != ONE:
                        raise ValueError("transition probabilities must sum to 1")
                    if any(p < 0 for p in probs):
                        raise ValueError("negative transition probability")
        self.T, self.S, self.A = T, S, A
        self.rewards = rewards
        self.transitions = transitions


# ----------------------------------------------------------------------
# Discount families (all exact, D(0) = 1)
# ----------------------------------------------------------------------

def exponential(delta):
    """Time-consistent discounting D(k) = delta^k."""
    return lambda k: delta ** k


def hyperbolic(rho):
    """D(k) = 1 / (1 + rho*k): present bias that fades with delay."""
    return lambda k: Fraction(1, 1 + rho * k)


def quasi_hyperbolic(beta, delta):
    """D(0) = 1, D(k) = beta * delta^k for k >= 1 (beta-delta model)."""
    return lambda k: ONE if k == 0 else beta * delta ** k


def pseudo_exponential(w, d1, d2):
    """Mixture of two exponentials: D(k) = w*d1^k + (1-w)*d2^k."""
    return lambda k: w * d1 ** k + (1 - w) * d2 ** k


# ----------------------------------------------------------------------
# Policy evaluation
# ----------------------------------------------------------------------

def shifted_values(mdp, policy, D):
    """G[j][t][s] = sum_k D(j+k) * E[reward at t+k | start (t, s), policy].

    ``j`` is how far in the future the evaluating self sits relative to
    time ``t``: ``G[0][t][s]`` is self ``t``'s own valuation, and
    ``G[1][t+1][s']`` is what self ``t`` thinks of the suffix after
    moving to ``s'``.  Computed by backward recursion
    ``G[j][t][s] = D(j)*r + sum_s' p(s') * G[j+1][t+1][s']``.
    """
    T, S = mdp.T, mdp.S
    # j ranges 0..T; the recursion also touches G[T+1][T][*] (value 0).
    G = [[[ZERO] * S for _ in range(T + 1)] for _ in range(T + 2)]
    for t in range(T - 1, -1, -1):
        for s in range(S):
            a = policy[t * S + s]
            r = mdp.rewards[t][s][a]
            row = mdp.transitions[t][s][a]
            for j in range(T + 1):
                v = D(j) * r
                Gj1 = G[j + 1][t + 1]
                for s2, p in enumerate(row):
                    if p:
                        v += p * Gj1[s2]
                G[j][t][s] = v
    return G


def self_value(mdp, policy, D, t, s):
    """Value of ``policy`` to self ``t`` starting in state ``s``."""
    return shifted_values(mdp, policy, D)[0][t][s]


def welfare(mdp, policy, D, s0=0):
    """Value to self 0 starting in ``s0`` (the lab's welfare yardstick)."""
    return self_value(mdp, policy, D, 0, s0)


def reachable_states(mdp, policy, s0=0):
    """Set of (t, s) reached with positive probability from (0, s0)."""
    seen = {(0, s0)}
    frontier = {s0}
    for t in range(mdp.T):
        nxt = set()
        for s in frontier:
            a = policy[t * mdp.S + s]
            for s2, p in enumerate(mdp.transitions[t][s][a]):
                if p > 0:
                    nxt.add(s2)
                    seen.add((t + 1, s2))
        frontier = nxt
    return {(t, s) for (t, s) in seen if t < mdp.T}


def deviation_gains(mdp, policy, D, G=None):
    """Best one-step deviation gain at every (t, s), as a T x S table.

    Gain of deviating to ``a`` at ``(t, s)`` for self ``t`` is
    ``r(t,s,a) + sum_s' p(s') G[1][t+1][s'] - G[0][t][s]``.
    The gain of the prescribed action itself is 0 by construction, so
    entries are >= 0 only when a strictly better deviation exists;
    the table stores the max over *other* actions (negative when the
    prescribed action is strictly best).
    """
    if G is None:
        G = shifted_values(mdp, policy, D)
    gains = [[None] * mdp.S for _ in range(mdp.T)]
    for t in range(mdp.T):
        for s in range(mdp.S):
            prescribed = policy[t * mdp.S + s]
            base = G[0][t][s]
            best = None
            for a in range(mdp.A):
                if a == prescribed:
                    continue
                v = mdp.rewards[t][s][a]
                row = mdp.transitions[t][s][a]
                G1 = G[1][t + 1]
                for s2, p in enumerate(row):
                    if p:
                        v += p * G1[s2]
                gain = v - base
                if best is None or gain > best:
                    best = gain
            gains[t][s] = best if best is not None else ZERO
    return gains


def deviation_gap(mdp, policy, D, s0=None):
    """Largest deviation gain; over all (t, s), or only reachable ones
    from ``(0, s0)`` when ``s0`` is given."""
    gains = deviation_gains(mdp, policy, D)
    if s0 is None:
        cells = [(t, s) for t in range(mdp.T) for s in range(mdp.S)]
    else:
        cells = sorted(reachable_states(mdp, policy, s0))
    return max(gains[t][s] for t, s in cells)


def is_equilibrium(mdp, policy, D):
    return deviation_gap(mdp, policy, D) <= 0


def is_weak_equilibrium(mdp, policy, D, eps):
    return deviation_gap(mdp, policy, D) <= eps


def all_policies(mdp):
    return product(range(mdp.A), repeat=mdp.T * mdp.S)


def equilibria(mdp, D):
    """Every exact equilibrium, by exhaustive policy census."""
    return [pol for pol in all_policies(mdp)
            if deviation_gap(mdp, pol, D) <= 0]


def equilibria_dfs(mdp, D):
    """Every exact equilibrium, by backward depth-first search.

    The equilibrium condition at ``(t, s)`` depends only on the future
    policy (steps ``> t``), through ``G[1][t+1]``.  So fixing steps
    from last to first, at step ``t`` each state must play a best
    response to the already-fixed future; branching only over exact
    ties enumerates all equilibria without visiting non-equilibrium
    policies.  Cross-checked against :func:`equilibria` in the tests.
    """
    T, S, A = mdp.T, mdp.S, mdp.A
    policy = [0] * (T * S)
    out = []

    def rec(t):
        if t < 0:
            out.append(tuple(policy))
            return
        G = shifted_values(mdp, tuple(policy), D)
        best_sets = []
        for s in range(S):
            values = []
            for a in range(A):
                v = mdp.rewards[t][s][a]
                row = mdp.transitions[t][s][a]
                G1 = G[1][t + 1]
                for s2, p in enumerate(row):
                    if p:
                        v += p * G1[s2]
                values.append(v)
            top = max(values)
            best_sets.append([a for a in range(A) if values[a] == top])
        for combo in product(*best_sets):
            for s, a in enumerate(combo):
                policy[t * S + s] = a
            rec(t - 1)

    rec(T - 1)
    return out


# ----------------------------------------------------------------------
# Canonical policies
# ----------------------------------------------------------------------

def precommitment_policy(mdp, D):
    """Policy self 0 would lock in if it could bind all future selves.

    Dynamic programming with self 0's weights: reward at time ``t``
    counts ``D(t)``.  Defined at every state (optimal continuation
    for self 0), so its deviation gap is not inflated by arbitrary
    off-path actions.
    """
    T, S, A = mdp.T, mdp.S, mdp.A
    V = [ZERO] * S
    policy = [0] * (T * S)
    for t in range(T - 1, -1, -1):
        newV = [ZERO] * S
        for s in range(S):
            best, best_a = None, 0
            for a in range(A):
                v = D(t) * mdp.rewards[t][s][a]
                for s2, p in enumerate(mdp.transitions[t][s][a]):
                    if p:
                        v += p * V[s2]
                if best is None or v > best:
                    best, best_a = v, a
            newV[s] = best
            policy[t * S + s] = best_a
        V = newV
    return tuple(policy)


def naive_policy(mdp, D):
    """Each self plans as if future selves will obey its plan, then the
    next self replans from scratch.  Only the first action of each
    plan is ever executed."""
    T, S, A = mdp.T, mdp.S, mdp.A
    policy = [0] * (T * S)
    for t in range(T):
        # Optimal continuation under self t's weights D(u - t).
        V = [ZERO] * S
        choice = [0] * S
        for u in range(T - 1, t - 1, -1):
            newV = [ZERO] * S
            for s in range(S):
                best, best_a = None, 0
                for a in range(A):
                    v = D(u - t) * mdp.rewards[u][s][a]
                    for s2, p in enumerate(mdp.transitions[u][s][a]):
                        if p:
                            v += p * V[s2]
                    if best is None or v > best:
                        best, best_a = v, a
                newV[s] = best
                if u == t:
                    choice[s] = best_a
            V = newV
        for s in range(S):
            policy[t * S + s] = choice[s]
    return tuple(policy)


def sophisticated_policy(mdp, D, tie_break="low", locked=None):
    """Equilibrium by backward induction: self ``t`` best-responds to
    the already-fixed future policy.  ``locked`` optionally maps
    ``(t, s)`` to a forced action (a commitment device); locked selves
    cannot deviate.  ``tie_break`` picks the lowest/highest action
    among exact ties."""
    T, S, A = mdp.T, mdp.S, mdp.A
    locked = locked or {}
    policy = [0] * (T * S)
    for t in range(T - 1, -1, -1):
        G = shifted_values(mdp, tuple(policy), D)
        for s in range(S):
            if (t, s) in locked:
                policy[t * S + s] = locked[(t, s)]
                continue
            best, best_a = None, 0
            actions = range(A) if tie_break == "low" else range(A - 1, -1, -1)
            for a in actions:
                v = mdp.rewards[t][s][a]
                row = mdp.transitions[t][s][a]
                G1 = G[1][t + 1]
                for s2, p in enumerate(row):
                    if p:
                        v += p * G1[s2]
                if best is None or v > best:
                    best, best_a = v, a
            policy[t * S + s] = best_a
    return tuple(policy)


# ----------------------------------------------------------------------
# Instance families
# ----------------------------------------------------------------------

def random_mdp(rng, T, S, A, rmax=4):
    """Random instance: integer rewards in [0, rmax], rational
    transition rows from small integer weights."""
    rewards, transitions = [], []
    for _t in range(T):
        rt, pt = [], []
        for _s in range(S):
            ra, pa = [], []
            for _a in range(A):
                ra.append(Fraction(rng.randint(0, rmax)))
                w = [rng.randint(0, 3) for _ in range(S)]
                if sum(w) == 0:
                    w[rng.randrange(S)] = 1
                total = sum(w)
                pa.append(tuple(Fraction(x, total) for x in w))
            rt.append(ra)
            pt.append(pa)
        rewards.append(rt)
        transitions.append(pt)
    return MDP(T, S, A, rewards, transitions)


def capital_mdp(T, bonus=6, indulge_base=2):
    """Temptation/investment toy: state = capital h in {0, 1, 2}.

    Action 0 (indulge): reward ``indulge_base + h`` now, capital drops.
    Action 1 (invest): reward 0 now, capital rises.  At the final step
    both actions also collect ``bonus * h`` (the capital is cashed in),
    so the last self always indulges on top of the bonus.
    """
    S, A = 3, 2
    rewards, transitions = [], []

    def one(x):
        row = [ZERO] * S
        row[x] = ONE
        return tuple(row)

    for t in range(T):
        rt, pt = [], []
        for h in range(S):
            cash = bonus * h if t == T - 1 else 0
            rt.append([Fraction(indulge_base + h + cash), Fraction(cash)])
            pt.append([one(max(0, h - 1)), one(min(S - 1, h + 1))])
        rewards.append(rt)
        transitions.append(pt)
    return MDP(T, S, A, rewards, transitions)


# ----------------------------------------------------------------------
# Mesh-refinement saving model (lab analogue of the O(h) / O(h^2) claim)
# ----------------------------------------------------------------------

class SavingModel:
    """Deterministic consumption/saving on a time mesh.

    Horizon 1 split into ``N`` steps of length ``h = 1/N``.  Wealth
    ``x`` lives on a grid of ``M + 1`` points in [0, 1]; at each step
    the agent consumes an amount ``c`` on the same grid, ``c <= x``,
    and wealth becomes ``x - c`` (no interest, no income).  Flow
    payoff of consuming at rate ``c/h`` for one step is ``h*u(c/h)``
    with ``u(z) = z`` (linear) or ``u(z) = z - (gamma/2) z^2``
    (strongly concave quadratic).  Discounting is hyperbolic in
    continuous time: ``D(k) = 1 / (1 + rho * k * h)``.

    The equilibrium policy is computed by backward induction: self
    ``t`` chooses consumption anticipating that later selves follow
    the equilibrium policy from whatever wealth remains.
    """

    def __init__(self, N, M, rho, gamma=None):
        self.N, self.M = N, M
        self.h = Fraction(1, N)
        self.rho = rho
        self.gamma = gamma  # None means linear utility
        self.grid = [Fraction(i, M) for i in range(M + 1)]

    def discount(self, k):
        return Fraction(1, 1 + self.rho * k * self.h)

    def payoff(self, c):
        """Flow payoff of consuming amount c over one step."""
        if self.gamma is None:
            return c
        return c - self.gamma * c * c / (2 * self.h)

    def _suffix_payoffs(self, policy, t, x_idx):
        """Payoff sequence from step t at wealth grid index x_idx."""
        seq = []
        x = x_idx
        for u in range(t, self.N):
            c_idx = policy[u][x]
            seq.append(self.payoff(self.grid[c_idx]))
            x -= c_idx
        return seq

    def equilibrium_policy(self):
        """policy[t][x_idx] = consumption grid index chosen by self t.

        Backward induction with shifted suffix tables
        ``G[j][t][x]`` (payoffs from step ``t`` at wealth ``x`` weighted
        ``D(j), D(j+1), ...`` under the already-fixed future policy):
        self ``t`` maximises ``payoff(c) + G[1][t+1][x-c]``.
        """
        N, M = self.N, self.M
        policy = [[0] * (M + 1) for _ in range(N)]
        G = [[[ZERO] * (M + 1) for _ in range(N + 1)]
             for _ in range(N + 2)]
        for t in range(N - 1, -1, -1):
            for x in range(M + 1):
                best, best_c = None, 0
                G1 = G[1][t + 1]
                for c in range(x + 1):
                    v = self.payoff(self.grid[c]) + G1[x - c]
                    if best is None or v > best:
                        best, best_c = v, c
                policy[t][x] = best_c
            for x in range(M + 1):
                c = policy[t][x]
                pay = self.payoff(self.grid[c])
                for j in range(N + 1):
                    G[j][t][x] = self.discount(j) * pay + G[j + 1][t + 1][x - c]
        return policy

    def naive_policy(self):
        """Each self plans as if later selves obey its plan, replans
        every step; only the first action of each plan is executed."""
        N, M = self.N, self.M
        policy = [[0] * (M + 1) for _ in range(N)]
        for t in range(N):
            V = [ZERO] * (M + 1)
            choice = [0] * (M + 1)
            for u in range(N - 1, t - 1, -1):
                newV = [ZERO] * (M + 1)
                for x in range(M + 1):
                    best, best_c = None, 0
                    for c in range(x + 1):
                        v = self.discount(u - t) * self.payoff(
                            self.grid[c]) + V[x - c]
                        if best is None or v > best:
                            best, best_c = v, c
                    newV[x] = best
                    if u == t:
                        choice[x] = best_c
                V = newV
            policy[t] = choice
        return policy

    def precommitment_value(self, x_idx):
        """Self 0's value if it could bind every later self (DP)."""
        N, M = self.N, self.M
        V = [ZERO] * (M + 1)
        for t in range(N - 1, -1, -1):
            newV = [ZERO] * (M + 1)
            for x in range(M + 1):
                newV[x] = max(
                    self.discount(t) * self.payoff(self.grid[c]) + V[x - c]
                    for c in range(x + 1)
                )
            V = newV
        return V[x_idx]

    def policy_value(self, policy, x_idx):
        """Value to self 0 of following ``policy`` from wealth x_idx."""
        seq = self._suffix_payoffs(policy, 0, x_idx)
        return sum(self.discount(k) * pay for k, pay in enumerate(seq))


def embedded_deviation_gap(coarse, fine_policy):
    """Weak-eps gap of a coarse-mesh equilibrium embedded in a finer
    mesh, measured on the fine mesh (lab-defined analogue).

    ``coarse`` is a SavingModel with N steps; ``fine_policy`` is its
    equilibrium consumption embedded into the 2N-step model by
    splitting each coarse consumption amount into two equal halves
    (same consumption rate).  The gap is the largest gain any fine-mesh
    self can get by deviating for one fine step and then returning to
    the embedded policy, over all fine steps and wealth grid points.
    Returns (gap, reachable_gap, fine_model, argmax) with argmax =
    (fine step, wealth index, embedded consumption index,
    deviating consumption index).
    """
    fine = SavingModel(2 * coarse.N, 2 * coarse.M, coarse.rho, coarse.gamma)
    coarse_policy = coarse.equilibrium_policy()
    # Embedded policy on the fine grid: at fine step 2t and 2t+1,
    # consume half of what the coarse policy consumes at wealth
    # rounded down to the coarse grid.  Consumption indices are on
    # the fine grid (step 1/(2M)); coarse consumption index c (step
    # 1/M) split in half is fine index c.
    embedded = [[0] * (fine.M + 1) for _ in range(fine.N)]
    for t in range(coarse.N):
        for x_fine in range(fine.M + 1):
            x_coarse = min(x_fine // 2, coarse.M)
            c = coarse_policy[t][x_coarse]
            # never consume more than current wealth
            embedded[2 * t][x_fine] = min(c, x_fine)
            embedded[2 * t + 1][x_fine] = min(c, x_fine)

    # G[j][t][x]: suffix payoff from fine step t, wealth index x,
    # weighted D(j), D(j+1), ... following the embedded policy.
    N, M = fine.N, fine.M
    G = [[[ZERO] * (M + 1) for _ in range(N + 1)] for _ in range(N + 2)]
    for t in range(N - 1, -1, -1):
        for x in range(M + 1):
            c = embedded[t][x]
            pay = fine.payoff(fine.grid[c])
            for j in range(N + 1):
                G[j][t][x] = fine.discount(j) * pay + G[j + 1][t + 1][x - c]

    def best_gain(t, x):
        base = G[0][t][x]
        return max(
            fine.payoff(fine.grid[c]) + G[1][t + 1][x - c] - base
            for c in range(x + 1)
        )

    gap = None
    argmax = None
    for t in range(N):
        for x in range(M + 1):
            base = G[0][t][x]
            prescribed = embedded[t][x]
            for c in range(x + 1):
                if c == prescribed:
                    continue
                v = fine.payoff(fine.grid[c]) + G[1][t + 1][x - c]
                gain = v - base
                if gap is None or gain > gap:
                    gap = gain
                    argmax = (t, x, prescribed, c)
    # Gap along the deterministic path actually reached from wealth 1.
    reachable_gap = None
    x = M
    for t in range(N):
        gain = best_gain(t, x)
        if reachable_gap is None or gain > reachable_gap:
            reachable_gap = gain
        x -= embedded[t][x]
    return gap, reachable_gap, fine, argmax
