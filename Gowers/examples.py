"""Example matrices. Each row is one linear form on the averaging variables."""
LAMBDA3 = [[1, 0], [1, 1], [1, 2]]
LAMBDA6 = [[1, 0, 0], [1, 0, 1], [1, 1, 0],
           [1, 1, 1], [1, 2, 3], [2, 3, 6]]
AP5 = [[1, k] for k in range(5)]


def get(name):
    if name == 'lambda3':
        return LAMBDA3, 2, '1'
    if name == 'lambda6':
        return LAMBDA6, 2, '1/4'
    if name == 'ap5':
        return AP5, 4, '1'
    if name == 'cube16':
        from itertools import product
        return [[1] + list(bits) for bits in product((0, 1), repeat=4)], 4, '1'
    raise ValueError('Unknown example: ' + name)
