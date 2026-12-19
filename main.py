import os

# Byte translation tables: OPEN_TAB maps wall/newline to 0, open cells to 1.
# BIT_TAB maps open cells to the character '1' and everything else to '0',
# so int(translated, 2) yields a bitset with one bit per grid byte.
OPEN_TAB = bytes(0 if i in (35, 10) else 1 for i in range(256))
BIT_TAB = bytes(49 if i not in (35, 10) else 48 for i in range(256))


def plain_bfs(grid, stride, start, goal):
    """Level-by-level BFS on a wall-padded byte grid.

    The grid carries a pad row of walls above and below, and each row's
    trailing newline byte reads as a wall, so neighbour indices never
    wrap and need no bounds checks. Visited cells are cleared in place.
    """
    seen = bytearray(grid.translate(OPEN_TAB))
    seen[start] = 0
    frontier = [start]
    depth = 0
    st = stride
    while frontier:
        depth += 1
        nxt = []
        push = nxt.append
        for cell in frontier:
            nb = cell - 1
            if seen[nb]:
                if nb == goal:
                    return depth
                seen[nb] = 0
                push(nb)
            nb = cell + 1
            if seen[nb]:
                if nb == goal:
                    return depth
                seen[nb] = 0
                push(nb)
            nb = cell - st
            if seen[nb]:
                if nb == goal:
                    return depth
                seen[nb] = 0
                push(nb)
            nb = cell + st
            if seen[nb]:
                if nb == goal:
                    return depth
                seen[nb] = 0
                push(nb)
        frontier = nxt
    return -1


def bitset_bfs(open_bits, stride, start, goal, level_cap):
    """BFS by repeated dilation of a bigint frontier.

    One dilation step widens the whole reached area by one move using
    bigint shifts, so the per-level cost runs in C. Returns the exact
    distance, -1 when the goal is unreachable, or None when the level
    cap is exceeded (the caller then falls back to plain BFS).
    """
    remaining = open_bits
    front = 1 << start
    remaining ^= front
    goal_bit = 1 << goal
    st = stride
    level = 0
    while front:
        level += 1
        if level > level_cap:
            return None
        front = ((front << 1) | (front >> 1) | (front << st) | (front >> st)) & remaining
        if front & goal_bit:
            return level
        remaining ^= front
    return -1


def segment_solve(block):
    """Shortest path over maximal open row-runs (segments).

    Travelling inside one run costs the horizontal distance, and runs in
    neighbouring rows connect where their column ranges overlap. Each
    run carries a cone envelope env(x) = min_i(d_i + |x - x_i|) of entry
    costs; a label-correcting Dial order propagates envelopes until the
    exit column's value can no longer improve. Exact, and near-instant
    on serpentine or otherwise long-run mazes.
    """
    import heapq

    row_bytes = block.split(b'\n')
    nrows = len(row_bytes)
    ncols = len(row_bytes[0])
    run_lo = []
    run_hi = []
    runs_in_row = []
    s_run = e_run = -1
    s_col = e_col = -1
    for r, row in enumerate(row_bytes):
        marks = row.translate(OPEN_TAB)
        ids = []
        pos = 0
        while True:
            i = marks.find(b'\x01', pos)
            if i < 0:
                break
            j = marks.find(b'\x00', i)
            if j < 0:
                j = ncols
            run_lo.append(i)
            run_hi.append(j - 1)
            ids.append(len(run_lo) - 1)
            pos = j
        runs_in_row.append(ids)
        si = row.find(b'S')
        if si >= 0:
            s_col = si
            for rid in ids:
                if run_lo[rid] <= si <= run_hi[rid]:
                    s_run = rid
                    break
        ei = row.find(b'E')
        if ei >= 0:
            e_col = ei
            for rid in ids:
                if run_lo[rid] <= ei <= run_hi[rid]:
                    e_run = rid
                    break
    nruns = len(run_lo)
    links = [[] for _ in range(nruns)]
    for r in range(nrows - 1):
        upper = runs_in_row[r]
        lower = runs_in_row[r + 1]
        i = j = 0
        while i < len(upper) and j < len(lower):
            a = upper[i]
            b = lower[j]
            lo = run_lo[a] if run_lo[a] > run_lo[b] else run_lo[b]
            hi = run_hi[a] if run_hi[a] < run_hi[b] else run_hi[b]
            if lo <= hi:
                links[a].append((b, lo, hi))
                links[b].append((a, lo, hi))
            if run_hi[a] < run_hi[b]:
                i += 1
            else:
                j += 1
    env = [None] * nruns

    def env_at(cones, x):
        best = None
        for cx, cd in cones:
            v = cd + (x - cx if x >= cx else cx - x)
            if best is None or v < best:
                best = v
        return best

    def add_cone(rid, x, d):
        cones = env[rid]
        if cones is None:
            env[rid] = [(x, d)]
            return True
        if env_at(cones, x) <= d:
            return False
        kept = [(cx, cd) for cx, cd in cones if d + (cx - x if cx >= x else x - cx) > cd]
        kept.append((x, d))
        env[rid] = kept
        return True

    if s_run == e_run:
        return abs(s_col - e_col)
    add_cone(s_run, s_col, 0)
    stamp = [0] * nruns
    pq = [(0, 0, s_run)]
    answer = None
    while pq:
        d, ver, u = heapq.heappop(pq)
        if ver != stamp[u]:
            continue
        if answer is not None and d >= answer:
            break
        for v, lo, hi in links[u]:
            changed = False
            for cx, cd in env[u]:
                if cx < lo:
                    nx, nd = lo, cd + (lo - cx) + 1
                elif cx > hi:
                    nx, nd = hi, cd + (cx - hi) + 1
                else:
                    nx, nd = cx, cd + 1
                if add_cone(v, nx, nd):
                    changed = True
            if changed:
                stamp[v] += 1
                heapq.heappush(pq, (min(cd for _, cd in env[v]), stamp[v], v))
                if v == e_run:
                    val = env_at(env[v], e_col)
                    if answer is None or val < answer:
                        answer = val
    if answer is None:
        if env[e_run] is not None:
            return env_at(env[e_run], e_col)
        return -1
    return answer


def astar_search(grid, stride, start, goal, expansion_cap):
    """A* with a Manhattan heuristic and Dial buckets used as stacks.

    Popping each bucket last-in-first-out makes equal-f expansions run
    depth-first toward the goal, which collapses the wide equal-cost
    plateau of open grids. Neighbours are pushed away-from-goal first
    and toward-goal last, with the axis holding the larger remaining
    distance pushed last inside each group, so the stack dives along
    the dominant axis first. Returns the exact distance, -1 when the
    goal is unreachable, or None when the expansion cap is exceeded.
    """
    open_cells = grid.translate(OPEN_TAB)
    st = stride
    er, ec = divmod(goal, st)
    sr, sc = divmod(start, st)
    h0 = abs(sr - er) + abs(sc - ec)
    gscore = [0] * len(grid)
    gscore[start] = 1
    buckets = {h0: [start]}
    bucket_get = buckets.get
    f_now = h0
    expansions = 0
    while buckets:
        bucket = bucket_get(f_now)
        if not bucket:
            if bucket is not None:
                del buckets[f_now]
            f_now += 1
            continue
        cell = bucket.pop()
        r, c = divmod(cell, st)
        dr = r - er
        dc = c - ec
        adr = dr if dr >= 0 else -dr
        adc = dc if dc >= 0 else -dc
        g_cell = f_now - adr - adc
        if gscore[cell] != g_cell + 1:
            continue
        if cell == goal:
            return g_cell
        expansions += 1
        if expansions > expansion_cap:
            return None
        stored = g_cell + 2
        f_lo = f_now
        f_hi = f_now + 2
        if dr > 0:
            v_lo = cell - st
            v_hi = cell + st
            fv_lo = f_lo
        elif dr < 0:
            v_lo = cell + st
            v_hi = cell - st
            fv_lo = f_lo
        else:
            v_lo = cell - st
            v_hi = cell + st
            fv_lo = f_hi
        if dc > 0:
            h_lo = cell - 1
            h_hi = cell + 1
            fh_lo = f_lo
        elif dc < 0:
            h_lo = cell + 1
            h_hi = cell - 1
            fh_lo = f_lo
        else:
            h_lo = cell - 1
            h_hi = cell + 1
            fh_lo = f_hi
        if adr >= adc:
            seq = ((h_hi, f_hi), (v_hi, f_hi), (h_lo, fh_lo), (v_lo, fv_lo))
        else:
            seq = ((v_hi, f_hi), (h_hi, f_hi), (v_lo, fv_lo), (h_lo, fh_lo))
        for nb, f_val in seq:
            if open_cells[nb] and (not gscore[nb] or stored < gscore[nb]):
                gscore[nb] = stored
                bk = bucket_get(f_val)
                if bk is None:
                    buckets[f_val] = [nb]
                else:
                    bk.append(nb)
    return -1


def solve_maze(block):
    nl = block.find(b'\n')
    if nl < 0:
        cols = len(block)
        rows = 1
    else:
        cols = nl
        rows = block.count(b'\n') + 1
    stride = cols + 1
    start = block.find(b'S')
    goal = block.find(b'E')
    walls = block.count(b'#')
    if walls == 0:
        sr, sc = divmod(start, stride)
        er, ec = divmod(goal, stride)
        return abs(sr - er) + abs(sc - ec)
    pad = b'#' * cols + b'\n'
    padded = pad + block + b'\n' + pad
    if rows * cols <= 400:
        return plain_bfs(padded, stride, start + stride, goal + stride)
    open_bits = int(block.translate(BIT_TAB)[::-1], 2)
    left = (open_bits << 1) & open_bits
    open_count = open_bits.bit_count()
    run_starts = (open_bits & ~left).bit_count()
    mean_run = open_count / run_starts
    wall_density = walls / (rows * cols)
    level_cap = int(1200.0 * open_count / len(block)) + 64
    if mean_run >= 40.0 and wall_density <= 0.05:
        # Long runs with almost no walls: an open grid with scattered
        # obstacles. A* dives straight at the goal there, while the
        # segment solver pays per run; with few runs the segment
        # solver is cheaper and also settles no-path grids at once.
        if run_starts >= 800:
            result = astar_search(padded, stride, start + stride, goal + stride, open_count // 4 + 500)
            if result is not None:
                return result
            result = bitset_bfs(open_bits, stride, start, goal, level_cap)
            if result is not None:
                return result
        return segment_solve(block)
    if mean_run >= 55.0:
        return segment_solve(block)
    right = (open_bits >> 1) & open_bits
    up = (open_bits << stride) & open_bits
    down = (open_bits >> stride) & open_bits
    junctions = open_bits & ((left & right & up) | (left & right & down)
                               | (left & up & down) | (right & up & down))
    corridor_share = (open_count - junctions.bit_count()) / open_count
    if mean_run >= 40.0 and corridor_share >= 0.5:
        return segment_solve(block)
    if corridor_share >= 0.87:
        return plain_bfs(padded, stride, start + stride, goal + stride)
    if wall_density <= 0.20 or (corridor_share <= 0.40 and wall_density <= 0.32 and mean_run <= 4.5) or (corridor_share >= 0.55 and mean_run <= 3.5 and wall_density <= 0.30):
        result = astar_search(padded, stride, start + stride, goal + stride, open_count // 4 + 500)
        if result is not None:
            return result
    result = bitset_bfs(open_bits, stride, start, goal, level_cap)
    if result is None:
        return plain_bfs(padded, stride, start + stride, goal + stride)
    return result


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR') or '/input'
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR') or '/output'
    names = [n for n in os.listdir(in_dir) if n.endswith('.in')]
    if not names:
        names = os.listdir(in_dir)
    name = names[0]
    with open(os.path.join(in_dir, name), 'rb') as fh:
        data = fh.read()
    answers = []
    for block in data.split(b'\n\n'):
        block = block.rstrip(b'\n')
        if block:
            answers.append(str(solve_maze(block)))
    stem = name[:-3] if name.endswith('.in') else name
    with open(os.path.join(out_dir, stem + '.out'), 'wb') as fh:
        fh.write(('\n'.join(answers) + '\n').encode())


if __name__ == '__main__':
    main()
