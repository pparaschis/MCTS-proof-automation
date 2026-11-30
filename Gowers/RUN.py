"""Edit this file and run: python RUN.py   (Python 3.7+, no pip needed)."""
from fractions import Fraction
from pathlib import Path

from CS_MCTS import initial, prove, replay
from examples import get
from report import write_report

# ---------------------------------------------------------------------------
# All settings in one place.  No CLI options, JSON, action modes or macros.
# ---------------------------------------------------------------------------
EXAMPLE = 'lambda6'         # 'lambda3', 'lambda6', 'ap5', 'cube16'
ROWS = None                # Or set e.g. [[1,0],[1,1],[1,2]]
LABELS = None              # None gives f1, f2, ... for each row
CONJUGATES = None          # None gives False for each row
NORM_ORDER = 2             # Only used when ROWS is not None
GOAL_POWER = '1/4'         # Only used when ROWS is not None
TARGET_LABEL = 'f1'         # Which input function to bound
INITIAL_POWER = '1'
PRIME = 101

NITER = 1600               # MCTS iterations per committed CS step
TIME_LIMIT = 300          # Seconds for entire proof search
MAX_CS = 6                 # At most this many CS applications
MAX_FACTORS = 16          # Runtime cap; increase for bigger examples
MAX_VARIABLES = 12        # Runtime cap; increase for bigger examples
PROPOSALS = 32            # Number of elementary one-step row orders
SEED = 0                  # Set None for nondeterministic search
EXPLORATION = 1.0
MAKE_PDF = True            # Optional: requires pdflatex to be installed
# ---------------------------------------------------------------------------


def main():
    if ROWS is None:
        rows, q, goal = get(EXAMPLE)
        name = EXAMPLE
    else:
        rows, q, goal = ROWS, NORM_ORDER, GOAL_POWER
        name = 'my_example'
    start = initial(rows, PRIME, LABELS, CONJUGATES, Fraction(INITIAL_POWER))
    print('Example:', name, '| CS actions only | seed:', SEED, flush=True)
    result = prove(start, PRIME, q, TARGET_LABEL, Fraction(goal),
                   niter=NITER, seconds=TIME_LIMIT, seed=SEED,
                   exploration=EXPLORATION, max_cs=MAX_CS,
                   max_factors=MAX_FACTORS, max_variables=MAX_VARIABLES,
                   proposals=PROPOSALS)
    print('Status:', result['status'])
    print('Norm power:', result['exponent'])
    print('Committed CS steps:', len(result['trace']))
    print('Total MCTS simulations:', result['counts']['simulations'])
    print('Exact replay:', replay(result, PRIME))
    folder = Path(__file__).parent / 'results'
    folder.mkdir(exist_ok=True)
    stem = folder / ('{0}_seed{1}'.format(name, SEED))
    write_report(result, PRIME, stem, MAKE_PDF)


if __name__ == '__main__':
    main()
