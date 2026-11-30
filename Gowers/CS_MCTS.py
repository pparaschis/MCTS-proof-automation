"""Cauchy--Schwarz proof search: one CS rule, one finite action set, MCTS.

Only standard-library Python (compatible with Python 3.7).  A row is a linear
form on the averaging variables over F_p.  Every step is checked by exact
linear algebra; the program never evaluates the input functions.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import sqrt, log
from functools import lru_cache
from itertools import combinations
from random import Random
from time import perf_counter

import linear as la


@dataclass(frozen=True)
class Factor:
    label: str
    row: tuple
    conjugate: bool = False


@dataclass(frozen=True)
class State:
    factors: tuple
    power: Fraction = Fraction(1)
    steps: int = 0


@dataclass(frozen=True)
class Move:
    """Keep each row in fixed. Remove every factor depending only on fixed*x."""
    fixed: tuple


def initial(rows, prime, labels=None, conjugates=None, power=Fraction(1)):
    if not la.is_prime(prime):
        raise ValueError('PRIME must be prime')
    if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError('ROWS must be a nonempty rectangular matrix')
    if any(type(a) is not int for r in rows for a in r):
        raise ValueError('All matrix entries must be integers')
    labels = labels if labels is not None else ['f' + str(i + 1) for i in range(len(rows))]
    conjugates = conjugates if conjugates is not None else [False] * len(rows)
    if len(labels) != len(rows) or len(conjugates) != len(rows):
        raise ValueError('Each row needs one label and conjugation flag')
    if any(type(c) is not bool for c in conjugates):
        raise ValueError('Conjugation flags must be True or False')
    if Fraction(power) <= 0:
        raise ValueError('The outer power must be positive')
    fs = tuple(Factor(str(l), tuple(int(x) % prime for x in r), bool(c))
               for r, l, c in zip(rows, labels, conjugates))
    return simplify(State(fs, Fraction(power)), prime)


def simplify(s, p):
    """Exact equality: retain independent columns of the factor matrix."""
    if not s.factors:
        return s
    keep = la.independent_columns([f.row for f in s.factors], p)
    return State(tuple(Factor(f.label, tuple(f.row[j] for j in keep), f.conjugate)
                       for f in s.factors), s.power, s.steps)


def cube_power(s, p, order, target):
    """Recognize a full additive cube, regardless of factor ordering."""
    fs = s.factors
    if len(fs) != 2 ** order or any(f.label != target for f in fs):
        return None
    if len(set((f.row, f.conjugate) for f in fs)) != len(fs):
        return None
    base = fs[0]
    actual = set((f.row, f.conjugate) for f in fs)
    # A neighboring vertex has the opposite conjugation of the base.
    neighbors = [f for f in fs[1:] if f.conjugate != base.conjugate]
    for chosen in combinations(neighbors, order):
        steps = [tuple((a - b) % p for a, b in zip(f.row, base.row))
                 for f in chosen]
        if la.rank([base.row] + steps, p) != order + 1:
            continue
        expected = set()
        for k in range(2 ** order):
            row = tuple((base.row[i] + sum(steps[j][i]
                         for j in range(order) if (k >> j) & 1)) % p
                        for i in range(len(base.row)))
            flag = base.conjugate ^ (bin(k).count('1') % 2 == 1)
            expected.add((row, flag))
        if expected == actual:
            return s.power * (2 ** order)
    return None


def apply_cs(s, move, p):
    """One conditional CS inequality; no hidden lookahead or finishing lemma."""
    d = len(s.factors[0].row)
    basis = la.row_basis(move.fixed, p)
    if not basis or len(basis) >= d:
        raise ValueError('Expected a nonzero, proper space of retained forms')
    discarded = tuple(i for i, f in enumerate(s.factors)
                      if la.in_span(f.row, basis, p))
    if not discarded:
        raise ValueError('This CS action removes no factors')
    remaining = [f for i, f in enumerate(s.factors) if i not in discarded]
    kernel = la.nullspace((row for _, row in basis), d, p)
    front = [Factor(f.label, f.row + (0,) * len(kernel), f.conjugate) for f in remaining]
    back = [Factor(f.label, f.row + tuple(la.dot(f.row, u, p) for u in kernel),
                   not f.conjugate) for f in remaining]
    return simplify(State(tuple(front + back), s.power / 2, s.steps + 1), p), discarded


def orthogonal_space(u, p):
    """Rows defining the hyperplane {v: u.v = 0}."""
    d = len(u)
    pivot = next(i for i, x in enumerate(u) if x % p)
    inverse = la.inverse_mod(u[pivot], p)
    rows = []
    for i in range(d):
        if i == pivot:
            continue
        row = [0] * d
        row[i] = 1
        row[pivot] = (-u[i] * inverse) % p
        rows.append(tuple(row))
    return tuple(row for _, row in la.row_basis(rows, p))


@lru_cache(maxsize=4096)
def moves(s, p, target, cap, max_factors, max_variables, trials):
    """Elementary one-CS moves. Every proposal is checked, never multi-step.

    Candidates arise (a) from holding one function's arguments fixed and
    (b) from a separating direction built greedily from the current rows.
    The latter only proposes a SINGLE CS action; it never tests the next step,
    partitions the whole problem, or recognizes a Gowers norm.
    """
    if s.steps >= cap or not s.factors or len(s.factors) > max_factors:
        return ()
    d = len(s.factors[0].row)
    if d > max_variables or d < 2:
        return ()
    fs = s.factors
    proposals = []
    # First, the simplest possible choice: fix the arguments of one label.
    for label in sorted(set(f.label for f in fs if f.label != target)):
        proposals.append(tuple(f.row for f in fs if f.label == label))

    # Additional choices, still just a single CS step: fix a hyperplane.
    target_indices = [i for i, f in enumerate(fs) if f.label == target]
    if target_indices and trials:
        distinguished = target_indices[0]  # fixed finite subdomain for runtime
        star = fs[distinguished].row
        others = tuple(i for i in range(len(fs)) if i != distinguished)
        orders = []
        for reverse in (False, True):
            seq = others[::-1] if reverse else others
            for shift in range(min(len(seq), max(0, trials - len(orders)))):
                orders.append(seq[shift:] + seq[:shift])
        rng = Random(repr((p, star, tuple((f.label, f.row) for f in fs))))
        while len(orders) < trials and others:
            seq = list(others)
            rng.shuffle(seq)
            orders.append(tuple(seq))
        for ordering in orders:
            selected = ()
            for i in ordering:
                enlarged = la.add_row(selected, fs[i].row, p)
                if not la.in_span(star, enlarged, p):
                    selected = enlarged
            try:
                direction = la.separating_direction((r for _, r in selected), star, p)
            except ValueError:
                continue
            proposals.append(orthogonal_space(direction, p))

    answer, seen = [], set()
    for rows in proposals:
        basis = la.row_basis(rows, p)
        if not basis or len(basis) >= d:
            continue
        fixed = tuple(r for _, r in basis)
        if fixed in seen:
            continue
        seen.add(fixed)
        discarded = set(i for i, f in enumerate(fs) if la.in_span(f.row, basis, p))
        if not discarded or not any(i not in discarded for i in target_indices):
            continue
        if 2 * (len(fs) - len(discarded)) > max_factors:
            continue
        if 2 * d - len(basis) > max_variables:
            continue
        answer.append(Move(fixed))
    return tuple(answer)


class Node:
    def __init__(self, state, available):
        self.state = state
        self.available = list(available)
        self.children = []
        self.visits = 1      # FGP convention
        self.score = 0.0
        self.parent = None
        self.move = None


def mcts(start, actions, terminal_score, rng, iterations, exploration, check_time, counts):
    """FGP Algorithm 1: UCB selection, uniform expansion and rollout."""
    root = Node(start, actions(start))
    if not root.available:
        return None
    for _ in range(iterations):
        check_time()
        node = root
        while True:
            if node.available:
                j = rng.randrange(len(node.available))
                a = node.available.pop(j)
                s, _ = apply_cs(node.state, a, counts['p'])
                child = Node(s, actions(s) if terminal_score(s) is None else ())
                child.parent, child.move = node, a
                node.children.append(child)
                node = child
                break
            if not node.children:
                break
            log_n = log(max(1, node.visits))
            scores = [ch.score/ch.visits + exploration*sqrt(log_n/ch.visits)
                      for ch in node.children]
            best = max(scores)
            node = rng.choice([ch for ch, val in zip(node.children, scores) if val == best])
        state = node.state
        while terminal_score(state) is None:
            check_time()
            options = actions(state)
            if not options:
                break
            state, _ = apply_cs(state, rng.choice(options), counts['p'])
            counts['rollout_moves'] += 1
        value = terminal_score(state) or 0.0
        while node is not None:
            node.visits += 1
            node.score += value
            node = node.parent
        counts['simulations'] += 1
    if not root.children:
        return None
    highest = max(ch.score / ch.visits for ch in root.children)
    return rng.choice([ch.move for ch in root.children if ch.score / ch.visits == highest])


def prove(first, p, order, target_label, desired, *, niter=2000, seconds=300,
          seed=0, exploration=1.0, max_cs=6, max_factors=16,
          max_variables=12, proposals=32, verbose=True):
    """FGP Algorithm 2: run fresh MCTS and commit one CS move at a time.

    Return the actual committed proof path, never an uncommitted rollout path.
    """
    desired = Fraction(desired)
    if desired <= 0 or order < 2 or niter < 1:
        raise ValueError('Invalid target norm order, exponent or iteration count')
    rng = Random(seed)  # Exactly ONE seed at the start of a whole run.
    started = perf_counter()
    limit = started + seconds
    def check_time():
        if perf_counter() > limit:
            raise TimeoutError('The global time budget was exhausted')
    def actions(s):
        return moves(s, p, target_label, max_cs, max_factors, max_variables, proposals)
    def terminal_score(s):
        exponent = cube_power(s, p, order, target_label)
        return min(1.0, float(exponent / desired)) if exponent is not None else None
    counts = {'p': p, 'mcts_calls': 0, 'simulations': 0, 'rollout_moves': 0}
    trace = []
    s = first
    status = 'not_found'
    try:
        while terminal_score(s) is None:
            check_time()
            if not actions(s):
                break
            counts['mcts_calls'] += 1
            a = mcts(s, actions, terminal_score, rng, niter, exploration,
                     check_time, counts)
            if a is None:
                break
            next_s, deleted = apply_cs(s, a, p)
            trace.append((s, a, deleted, next_s))
            s = next_s
            if verbose:
                print('CS step {0}: deleted {1}; {2} factors left'.format(
                      s.steps, list(deleted), len(s.factors)), flush=True)
        power = cube_power(s, p, order, target_label)
        if power is not None:
            status = 'proved' if power >= desired else 'weaker_bound'
    except TimeoutError:
        status = 'time_limit'
        power = cube_power(s, p, order, target_label)
    return {'status': status, 'initial': first, 'final': s,
            'trace': trace, 'exponent': power, 'target': target_label,
            'order': order, 'desired': desired, 'elapsed': perf_counter()-started,
            'counts': counts, 'seed': seed, 'niter': niter}


def replay(result, p):
    """Check each stated inequality from the stored exact CS data."""
    state = result['initial']
    for before, move, discarded, after in result['trace']:
        if state != before:
            return False
        state, actual_discarded = apply_cs(state, move, p)
        if state != after or actual_discarded != discarded:
            return False
    return state == result['final'] and (cube_power(state, p, result['order'], result['target'])
                                        == result['exponent'])
