"""Compares ``lists14.py`` with the second computation ``crosscheck14.py``, which uses another field and exact matrices.

The two plane restrictions of ``crosscheck14.py`` represent the product ``z_1 z_4`` of the classes of the first and the
fourth line, so both programs can evaluate this number for any list that starts with the pairs (0, 1), (1, 2). The first
nine lists have no two CNOTs in a row on one pair. The letters are those of ``lists14.py``. Needs NumPy.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

LISTS = """xyxyzxzyzyzxzy xyxzxyzxyzyxzx xyzxzxzyzyzxyx xyxzxyxzxyzyxy xyzxzxzyzyzxyz xyxzxzxzxyxzyz xyxyzxzyzxyxyz
xyxzyxzxyzxzxz xyzyzyzyxyxzyx xyyxxzxyyxyzzx xyzxzxyxzzyyxz xyzxxzxzxyxyzz xyzzyzyxyyxxyy""".split()


def first(name: str) -> int:
    from lists14 import CLASSES, HALF, PRODUCT, TABLE, half

    word = tuple("xyz".index(c) for c in name)
    left = half(word[:HALF], True)[CLASSES.index((0, 3))]
    right = half(word[HALF:][::-1], False)[CLASSES.index(())]
    return TABLE[17][int(np.bitwise_xor.reduce(PRODUCT[left, right]))]  # e(o) = 17


def second(name: str) -> int:
    from crosscheck14 import CUTS, degree

    return degree([{"x": (0, 1), "y": (1, 2), "z": (0, 2)}[c] for c in name], CUTS)[0].pop()


def main():
    with ProcessPoolExecutor(6) as pool:
        one, two = list(pool.map(first, LISTS)), list(pool.map(second, LISTS))
    for name, a, b in zip(LISTS, one, two):
        print(name, a, b)
    if one != two:
        raise ArithmeticError("the two programs differ")
    print(f"the programs agree for {len(LISTS)} lists, {sum(one)} of the numbers are 1")


if __name__ == "__main__":
    main()
