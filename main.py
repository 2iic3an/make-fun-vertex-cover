# Minimum Vertex Cover, exact, N <= 40, batch of graphs.
# Bitmask branch and bound:
#   - reductions: isolated vertices vanish; a degree-1 vertex forces its
#     neighbour into some optimal cover.
#   - component decomposition: solve each connected component separately.
#   - branch on a maximum-degree vertex v: either v is in the cover, or
#     every neighbour of v is. Memoised on the vertex mask.
#   - a greedy maximal matching gives a lower bound; a greedy cover gives
#     an upper bound; when they meet the component is solved outright.
import os
import sys

sys.setrecursionlimit(10000)


def cover_size(adj, n):
    full = (1 << n) - 1
    memo = {}

    def greedy_ub(mask):
        # repeatedly take a max-degree vertex
        cnt = 0
        m = mask
        while m:
            best_v = -1
            best_d = 0
            mm = m
            while mm:
                lsb = mm & -mm
                v = lsb.bit_length() - 1
                d = (adj[v] & m).bit_count()
                if d > best_d:
                    best_d = d
                    best_v = v
                mm ^= lsb
            if best_d == 0:
                break
            cnt += 1
            m &= ~(1 << best_v)
        return cnt

    def matching_lb(mask):
        # greedy maximal matching: each matched edge needs its own cover vertex
        cnt = 0
        m = mask
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            nb = adj[v] & m
            if nb:
                u = (nb & -nb).bit_length() - 1
                cnt += 1
                m &= ~((1 << v) | (1 << u))
            else:
                m &= ~lsb
        return cnt

    def solve(mask):
        # strip isolated vertices and apply degree-1 reductions
        forced = 0
        while True:
            changed = False
            mm = mask
            while mm:
                lsb = mm & -mm
                v = lsb.bit_length() - 1
                nb = adj[v] & mask
                if nb == 0:
                    mask &= ~lsb
                    changed = True
                elif nb & (nb - 1) == 0:
                    # leaf v: take its only neighbour u
                    forced += 1
                    mask &= ~nb          # remove u
                    mask &= ~lsb         # v becomes isolated, drop it too
                    changed = True
                    break
                mm ^= lsb
            if not changed:
                break
        if mask == 0:
            return forced
        got = memo.get(mask)
        if got is not None:
            return forced + got
        # component decomposition
        comps = []
        rest = mask
        while rest:
            seed = rest & -rest
            comp = seed
            frontier = seed
            while frontier:
                nxt = 0
                f = frontier
                while f:
                    lsb = f & -f
                    nxt |= adj[lsb.bit_length() - 1]
                    f ^= lsb
                frontier = nxt & rest & ~comp
                comp |= frontier
            comps.append(comp)
            rest &= ~comp
        if len(comps) > 1:
            total = sum(solve(c) for c in comps)
            memo[mask] = total
            return forced + total
        lb = matching_lb(mask)
        ub = greedy_ub(mask)
        if lb == ub:
            memo[mask] = lb
            return forced + lb
        # branch on max-degree vertex
        best_v = -1
        best_d = -1
        mm = mask
        while mm:
            lsb = mm & -mm
            v = lsb.bit_length() - 1
            d = (adj[v] & mask).bit_count()
            if d > best_d:
                best_d = d
                best_v = v
            mm ^= lsb
        v = best_v
        nb = adj[v] & mask
        # branch 1: v in the cover
        a = 1 + solve(mask & ~(1 << v))
        if a == lb:  # cannot beat the matching bound
            memo[mask] = a
            return forced + a
        # branch 2: all neighbours of v in the cover
        b = best_d + solve(mask & ~nb & ~(1 << v))
        ans = a if a < b else b
        memo[mask] = ans
        return forced + ans

    return solve(full)


def solve_all(data):
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    t = nums[0]
    i = 1
    out = []
    for _ in range(t):
        n = nums[i]; m = nums[i + 1]; i += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[i]; v = nums[i + 1]; i += 2
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        out.append(str(cover_size(adj, n)))
    return ("\n".join(out) + "\n").encode()


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(indir)[0]
    with open(os.path.join(indir, name), "rb") as f:
        data = f.read()
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, name.rsplit(".", 1)[0] + ".out"), "wb") as f:
        f.write(solve_all(data))


if __name__ == "__main__":
    main()
