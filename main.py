import os
from _heapq import heappop, heappush

INF = 1 << 62


def solve(data):
    a = list(map(int, data.split()))
    if not a:
        return ""
    pos = 1
    out = []
    for _ in range(a[0]):
        n = a[pos]
        m = a[pos + 1]
        s = a[pos + 2]
        pos += 3
        hubs = a[pos:pos + s]
        pos += s
        dist = [INF] * n
        for h in hubs:
            dist[h] = 0
        adj = [[] for _ in range(n)]
        end = pos + 3 * m
        if m > 16 * n * n and m > 2000:
            # Extremely dense map: keep only the shortest parallel road.
            # The factor is large on purpose: pruning through a dict only
            # pays when parallel roads vastly outnumber node pairs.
            best = {}
            it = iter(a[pos:end])
            for u, v, w in zip(it, it, it):
                if u != v and dist[v]:
                    k = (u << 13) | v
                    if w < best.get(k, INF):
                        best[k] = w
            for k, w in best.items():
                adj[k >> 13].append(((k & 8191) << 20) | w)
        else:
            # Edges packed as (v << 20) | w (w <= 10^6 < 2^20). Self loops
            # and roads into a hub (distance already 0) can never help.
            it = iter(a[pos:end])
            for u, v, w in zip(it, it, it):
                if u != v and dist[v]:
                    adj[u].append((v << 20) | w)
        # Small integer weights: Dial bucket queue beats a heap. Sample first
        # so large-weight maps do not pay for a full max scan.
        small = False
        if m:
            sample_end = pos + 3 * (m if m < 256 else 256)
            if max(a[pos + 2:sample_end:3]) <= 32:
                small = max(a[pos + 2:end:3]) <= 32
        pos = end
        count = 0
        total = 0
        if small:
            buckets = {0: list(hubs)}
            while buckets:
                cur = min(buckets)
                lst = buckets.pop(cur)
                while lst:
                    u = lst.pop()
                    if dist[u] != cur:
                        continue
                    dist[u] = -1
                    count += 1
                    total += cur
                    if count == n:
                        buckets = {}
                        break
                    for e in adj[u]:
                        v = e >> 20
                        nd = cur + (e & 1048575)
                        if nd < dist[v]:
                            dist[v] = nd
                            if nd == cur:
                                lst.append(v)
                            else:
                                b = buckets.get(nd)
                                if b is None:
                                    buckets[nd] = [v]
                                else:
                                    b.append(v)
        else:
            # Heap entries packed as (dist << 13) | node (node < 8192).
            # The hub list needs no heapify: every entry has distance 0,
            # so the array is already heap-ordered by distance, and the
            # packed order respects distance order under push/pop.
            heap = list(hubs)
            pop = heappop
            push = heappush
            while heap:
                x = pop(heap)
                u = x & 8191
                d = x >> 13
                if d != dist[u]:
                    continue
                count += 1
                total += d
                if count == n:
                    # All settled; whatever remains in the heap is stale.
                    break
                for e in adj[u]:
                    v = e >> 20
                    nd = d + (e & 1048575)
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd << 13) | v)
        out.append(f"{count} {total}")
    return "\n".join(out) + "\n"


def main():
    try:
        names = [f for f in os.listdir("/input") if f.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as f:
            data = f.read()
        result = solve(data)
        with open("/output/" + name[:-3] + ".out", "w") as f:
            f.write(result)
    else:
        import sys
        sys.stdout.write(solve(sys.stdin.buffer.read()))


main()
