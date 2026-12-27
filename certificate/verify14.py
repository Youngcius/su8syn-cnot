"""Exact degree certificate in Python."""
def mul(a, b):
    c = 0
    while b:
        if b & 1:
            c ^= a
        b >>= 1
        a <<= 1
        if a & 64:
            a ^= 67              # t^6 + t + 1
    return c

M = [[mul(a, b) for b in range(64)] for a in range(64)]
inv = [0] + [row.index(1) for row in M[1:]]
base = ((1, 2, 3), (4, 8, 12), (16, 32, 48))

def choices(A, cut):
    for x in (A[:2] if cut else A):
        w = 1
        for z in (A[:2] if cut else A):
            if z != x:
                w = M[w][inv[x ^ z]]
        yield x, w

def move(A, x, y):
    a, b, c = [z if z == x else z ^ x ^ y for z in A]
    flip = (a > b) ^ (a > c) ^ (b > c)
    return tuple(sorted((a, b, c))), int(flip)

def certificate():
    F = {(base, 0): 1}
    for j in range(14):
        i, k = j % 2, j % 2 + 1
        G = {}
        for (S, p), v in F.items():
            for x, u in choices(S[i], j == 0):
                for y, w in choices(S[k], j == 1):
                    L = list(S)
                    L[i], f = move(S[i], x, y)
                    L[k], g = move(S[k], y, x)
                    key = tuple(L), p ^ f ^ g
                    G[key] = G.get(key, 0) ^ M[v][M[u][w]]
        F = G
        print(j+1, len(F), F.get((base, 0), 0), F.get((base, 1), 0))
    e = 1
    for x in range(1, 64):
        if all(x not in A for A in base):
            e = M[e][x]
    return e, F[base, 0], M[e][F[base, 0]]

if __name__ == "__main__":
    answer = certificate()
    print("Euler, sum, degree =", answer)
    if answer != (17, 54, 1):
        raise ArithmeticError("certificate failed")
