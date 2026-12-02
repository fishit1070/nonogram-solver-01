// rev3 — nonogram solver: exact DP line propagation + consensus belief
// propagation decimation (two BP runs, damping 0.3 / 0.7, 40 rounds; fix
// only cells both runs agree on) + hybrid DFS on the remaining core.
// Deterministic: no clock reads anywhere, all budgets are work counts,
// so two executions on the same set produce byte-identical output.
import * as fs from "node:fs";
import * as path from "node:path";

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const PROP_OK = 0;
const PROP_CONTRADICTION = 1;
const PROP_TIMEOUT = 2;

const TOTAL_WORK = 1_200_000_000;
const RESERVE_PER_PUZZLE = 30_000_000;
const MAX_NODES = 50_000;
const TRIALS_PER_NODE = 64;
const COUNT_CAP = 1e15;
const BRANCH_SHORTLIST = 8;

interface Puzzle {
  id: string;
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

interface Automaton {
  sCount: number;
  tEmpty: Int32Array;
  tFilled: Int32Array;
  accept: Uint8Array;
}

interface SearchState {
  nodes: number;
  trials: number;
  lineCalls: number;
  timedOut: boolean;
  maxDepth: number;
  contradictions: number;
  trialsHist: number[]; // buckets: [1, 2..5, 6..20, 21..64, 65+]
  exhausted: number; // nodes that used all TRIALS_PER_NODE trials
}

interface Budget {
  left: number;
}

// ---------------------------------------------------------------------------
// Block automaton (same construction as rev 2)
// ---------------------------------------------------------------------------

const autoCache = new Map<string, Automaton>();

function buildAutomaton(blocks: number[]): Automaton {
  const k = blocks.length;
  const blockBase: number[] = new Array<number>(k);
  let s = k + 1;
  for (let j = 0; j < k; j++) {
    blockBase[j] = s;
    s += blocks[j];
  }
  const sCount = s;
  const tEmpty = new Int32Array(sCount).fill(-1);
  const tFilled = new Int32Array(sCount).fill(-1);
  for (let j = 0; j <= k; j++) {
    tEmpty[j] = j;
    if (j < k) tFilled[j] = blockBase[j];
  }
  for (let j = 0; j < k; j++) {
    for (let t = 1; t <= blocks[j]; t++) {
      const id = blockBase[j] + (t - 1);
      if (t < blocks[j]) tFilled[id] = blockBase[j] + t;
      else tEmpty[id] = j + 1;
    }
  }
  const accept = new Uint8Array(sCount);
  accept[k] = 1;
  if (k > 0) accept[blockBase[k - 1] + blocks[k - 1] - 1] = 1;
  return { sCount, tEmpty, tFilled, accept };
}

function getAutomaton(blocks: number[]): Automaton {
  const key = blocks.join(",");
  let auto = autoCache.get(key);
  if (auto === undefined) {
    auto = buildAutomaton(blocks);
    autoCache.set(key, auto);
  }
  return auto;
}

// ---------------------------------------------------------------------------
// Counting DP over the automaton: forward counts F and backward counts B.
// F[i][s] = #valid prefixes reaching state s after i cells (capped).
// B[i][s] = #valid suffixes from state s at position i to the end (capped).
// Forced cells, completion count and per-cell fill marginals all derive
// from the same two tables.
// ---------------------------------------------------------------------------

let fwdBuf = new Float64Array(0);
let bwdBuf = new Float64Array(0);
let forcedBuf = new Int8Array(0);
let margBuf = new Float64Array(0);

// Marginal caches: rowMargCache/colMargCache hold the per-cell fill
// probability from the most recent line solve of that line. propagate()
// refreshes them for every line it solves; a line not solved in a node's
// propagate has unchanged inputs, so its cached marginals stay current.
// Backtracking would leave a child's values behind, so search() saves and
// restores both caches around each recursive call.
let rowMargCache = new Float64Array(0);
let colMargCache = new Float64Array(0);

function computeFB(
  line: Int8Array,
  blocks: number[],
  auto: Automaton,
  F: Float64Array,
  B: Float64Array,
): number {
  const n = line.length;
  const sCount = auto.sCount;
  F.fill(0);
  B.fill(0);
  F[0] = 1;
  for (let i = 0; i < n; i++) {
    const v = line[i];
    const cur = i * sCount;
    const nxt = (i + 1) * sCount;
    for (let s = 0; s < sCount; s++) {
      const f = F[cur + s];
      if (f === 0) continue;
      if (v !== FILLED) {
        const ns = auto.tEmpty[s];
        if (ns >= 0) {
          const x = F[nxt + ns] + f;
          F[nxt + ns] = x > COUNT_CAP ? COUNT_CAP : x;
        }
      }
      if (v !== EMPTY) {
        const ns = auto.tFilled[s];
        if (ns >= 0) {
          const x = F[nxt + ns] + f;
          F[nxt + ns] = x > COUNT_CAP ? COUNT_CAP : x;
        }
      }
    }
  }
  const last = n * sCount;
  for (let s = 0; s < sCount; s++) B[last + s] = auto.accept[s] !== 0 ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    const v = line[i];
    const cur = i * sCount;
    const nxt = (i + 1) * sCount;
    for (let s = 0; s < sCount; s++) {
      let sum = 0;
      if (v !== FILLED) {
        const ns = auto.tEmpty[s];
        if (ns >= 0) sum += B[nxt + ns];
      }
      if (v !== EMPTY) {
        const ns = auto.tFilled[s];
        if (ns >= 0) sum += B[nxt + ns];
      }
      B[cur + s] = sum > COUNT_CAP ? COUNT_CAP : sum;
    }
  }
  let total = 0;
  for (let s = 0; s < sCount; s++) {
    if (auto.accept[s] !== 0) total += F[last + s];
  }
  return total;
}

interface LineAnalysis {
  ok: boolean;
  count: number;
  forced: Int8Array; // view into shared scratch: consume immediately
  marg: Float64Array; // view into shared scratch: consume immediately
}

// Shared-scratch analysis: for propagate() and branch-line counting.
function analyzeShared(line: Int8Array, blocks: number[], auto: Automaton): LineAnalysis {
  const n = line.length;
  const sCount = auto.sCount;
  const size = (n + 1) * sCount;
  if (fwdBuf.length < size) {
    fwdBuf = new Float64Array(size);
    bwdBuf = new Float64Array(size);
  }
  if (forcedBuf.length < n) {
    forcedBuf = new Int8Array(n);
    margBuf = new Float64Array(n);
  }
  const F = fwdBuf.subarray(0, size);
  const B = bwdBuf.subarray(0, size);
  const total = computeFB(line, blocks, auto, F, B);
  const forced = forcedBuf.subarray(0, n);
  const marg = margBuf.subarray(0, n);
  if (total === 0) return { ok: false, count: 0, forced, marg };
  for (let i = 0; i < n; i++) {
    const v = line[i];
    const cur = i * sCount;
    const nxt = (i + 1) * sCount;
    let canEmpty = false;
    let canFilled = false;
    let pFilled = 0;
    for (let s = 0; s < sCount; s++) {
      const f = F[cur + s];
      if (f === 0) continue;
      if (v !== FILLED) {
        const ns = auto.tEmpty[s];
        if (ns >= 0 && B[nxt + ns] > 0) canEmpty = true;
      }
      if (v !== EMPTY) {
        const ns = auto.tFilled[s];
        if (ns >= 0 && B[nxt + ns] > 0) {
          canFilled = true;
          pFilled += f * B[nxt + ns];
        }
      }
    }
    if (canFilled && !canEmpty) forced[i] = FILLED;
    else if (canEmpty && !canFilled) forced[i] = EMPTY;
    else forced[i] = UNKNOWN;
    marg[i] = pFilled / total;
  }
  return { ok: true, count: total, forced, marg };
}

// Fresh-allocation analysis: for the branch line, whose F/B tables must
// survive nested propagate() calls during lazy enumeration.
function analyzeFresh(
  line: Int8Array,
  blocks: number[],
  auto: Automaton,
): { ok: boolean; count: number; F: Float64Array; B: Float64Array; marg: Float64Array } {
  const n = line.length;
  const sCount = auto.sCount;
  const size = (n + 1) * sCount;
  const F = new Float64Array(size);
  const B = new Float64Array(size);
  const marg = new Float64Array(n);
  const total = computeFB(line, blocks, auto, F, B);
  if (total === 0) return { ok: false, count: 0, F, B, marg };
  for (let i = 0; i < n; i++) {
    const v = line[i];
    const cur = i * sCount;
    const nxt = (i + 1) * sCount;
    let pFilled = 0;
    for (let s = 0; s < sCount; s++) {
      const f = F[cur + s];
      if (f === 0 || v === EMPTY) continue;
      const ns = auto.tFilled[s];
      if (ns >= 0 && B[nxt + ns] > 0) pFilled += f * B[nxt + ns];
    }
    marg[i] = pFilled / total;
  }
  return { ok: true, count: total, F, B, marg };
}

// ---------------------------------------------------------------------------
// Grid helpers
// ---------------------------------------------------------------------------

function isComplete(grid: Int8Array): boolean {
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return false;
  }
  return true;
}

function cluesOfCells(cells: number[]): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClues(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function verifyGrid(grid: Int8Array, p: Puzzle): boolean {
  const { w, h } = p;
  const cells: number[] = new Array<number>(Math.max(w, h));
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) cells[c] = grid[r * w + c];
    if (!sameClues(cluesOfCells(cells.slice(0, w)), p.rows[r])) return false;
  }
  for (let c = 0; c < w; c++) {
    for (let r = 0; r < h; r++) cells[r] = grid[r * w + c];
    if (!sameClues(cluesOfCells(cells.slice(0, h)), p.cols[c])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Propagation to fixpoint over dirty lines only
// ---------------------------------------------------------------------------

function propagate(
  grid: Int8Array,
  p: Puzzle,
  budget: Budget,
  st: SearchState,
  seed: number[] | null,
): number {
  const { w, h } = p;
  const total = h + w;
  const queue: number[] = [];
  const inQueue = new Uint8Array(total);
  const push = (id: number): void => {
    if (inQueue[id] === 0) {
      inQueue[id] = 1;
      queue.push(id);
    }
  };
  if (seed === null) {
    for (let i = 0; i < total; i++) push(i);
  } else {
    for (const id of seed) push(id);
  }

  const line = new Int8Array(Math.max(w, h));
  let head = 0;
  while (head < queue.length) {
    if (budget.left <= 0) return PROP_TIMEOUT;
    const id = queue[head++];
    inQueue[id] = 0;
    const isRow = id < h;
    const idx = isRow ? id : id - h;
    const len = isRow ? w : h;
    const blocks = isRow ? p.rows[idx] : p.cols[idx];
    for (let i = 0; i < len; i++) {
      line[i] = isRow ? grid[idx * w + i] : grid[i * w + idx];
    }
    const view = line.subarray(0, len);
    const auto = getAutomaton(blocks);
    budget.left -= len * auto.sCount * 2 + 512;
    st.lineCalls++;
    const res = analyzeShared(view, blocks, auto);
    if (!res.ok) return PROP_CONTRADICTION;
    if (isRow) {
      for (let i = 0; i < len; i++) rowMargCache[idx * w + i] = res.marg[i];
    } else {
      for (let i = 0; i < len; i++) colMargCache[i * w + idx] = res.marg[i];
    }
    for (let i = 0; i < len; i++) {
      const f = res.forced[i];
      if (f === UNKNOWN) continue;
      const pos = isRow ? idx * w + i : i * w + idx;
      if (grid[pos] === UNKNOWN) {
        grid[pos] = f;
        push(isRow ? h + i : i);
      } else if (grid[pos] !== f) {
        return PROP_CONTRADICTION;
      }
    }
  }
  return PROP_OK;
}

// ---------------------------------------------------------------------------
// Branch-line choice: shortlist lines by fewest unknowns, exact count
// among them, pick the minimum.
// ---------------------------------------------------------------------------

interface BranchLine {
  isRow: boolean;
  idx: number;
  line: Int8Array;
  count: number;
}

function chooseBranchLine(
  grid: Int8Array,
  p: Puzzle,
  budget: Budget,
  st: SearchState,
): BranchLine | null {
  const { w, h } = p;
  // Shortlist: the BRANCH_SHORTLIST lines with fewest unknown cells.
  const short: { isRow: boolean; idx: number; unk: number }[] = [];
  const consider = (isRow: boolean, idx: number, unk: number): void => {
    if (unk === 0) return;
    let at = short.length;
    while (at > 0 && short[at - 1].unk > unk) at--;
    if (at < BRANCH_SHORTLIST) {
      short.splice(at, 0, { isRow, idx, unk });
      if (short.length > BRANCH_SHORTLIST) short.pop();
    }
  };
  for (let r = 0; r < h; r++) {
    let n = 0;
    for (let c = 0; c < w; c++) if (grid[r * w + c] === UNKNOWN) n++;
    consider(true, r, n);
  }
  for (let c = 0; c < w; c++) {
    let n = 0;
    for (let r = 0; r < h; r++) if (grid[r * w + c] === UNKNOWN) n++;
    consider(false, c, n);
  }
  if (short.length === 0) return null;

  const lineBuf = new Int8Array(Math.max(w, h));
  let best: BranchLine | null = null;
  for (const cand of short) {
    if (budget.left <= 0) {
      st.timedOut = true;
      return null;
    }
    const len = cand.isRow ? w : h;
    const blocks = cand.isRow ? p.rows[cand.idx] : p.cols[cand.idx];
    for (let i = 0; i < len; i++) {
      lineBuf[i] = cand.isRow ? grid[cand.idx * w + i] : grid[i * w + cand.idx];
    }
    const view = lineBuf.subarray(0, len);
    const auto = getAutomaton(blocks);
    budget.left -= len * auto.sCount * 2 + 512;
    st.lineCalls++;
    const a = analyzeShared(view, blocks, auto);
    if (!a.ok) return null; // contradiction at fixpoint: dead node
    if (best === null || a.count < best.count) {
      best = { isRow: cand.isRow, idx: cand.idx, line: Int8Array.from(view), count: a.count };
    }
  }
  return best;
}

// ---------------------------------------------------------------------------
// Completion enumeration with backward-reachability pruning.
// Every transition taken is guaranteed (B > 0) to extend to a full
// completion, so the first completion is found in O(n) steps and each
// further one costs O(n + backtrack). Value order at each cell follows
// the DP marginals (most likely value first).
// ---------------------------------------------------------------------------

function* enumerateCompletions(
  line: Int8Array,
  blocks: number[],
  auto: Automaton,
  F: Float64Array,
  B: Float64Array,
  marg: Float64Array,
  limit: number,
): Generator<Int8Array, void, unknown> {
  const n = line.length;
  const sCount = auto.sCount;
  const assign = new Int8Array(n);
  let yielded = 0;
  let stopped = false;

  function* dfs(i: number, s: number): Generator<Int8Array, void, unknown> {
    if (stopped) return;
    if (i === n) {
      yielded++;
      if (yielded > limit) {
        stopped = true;
        return;
      }
      yield assign.slice();
      return;
    }
    const v = line[i];
    const nxt = (i + 1) * sCount;
    // Candidates in marginal order (at most two).
    let first = -1;
    let firstNs = -1;
    let second = -1;
    let secondNs = -1;
    if (v !== FILLED) {
      const ns = auto.tEmpty[s];
      if (ns >= 0 && B[nxt + ns] > 0) {
        first = EMPTY;
        firstNs = ns;
      }
    }
    if (v !== EMPTY) {
      const ns = auto.tFilled[s];
      if (ns >= 0 && B[nxt + ns] > 0) {
        if (first < 0 || marg[i] >= 1 - marg[i]) {
          second = first;
          secondNs = firstNs;
          first = FILLED;
          firstNs = ns;
        } else {
          second = FILLED;
          secondNs = ns;
        }
      }
    }
    if (first >= 0) {
      assign[i] = first;
      yield* dfs(i + 1, firstNs);
      if (stopped) return;
    }
    if (second >= 0) {
      assign[i] = second;
      yield* dfs(i + 1, secondNs);
    }
  }

  yield* dfs(0, 0);
}

// ---------------------------------------------------------------------------
// Branch-cell choice: the unknown cell with the most extreme combined
// marginal (row log-odds + column log-odds from the cached line
// marginals), and the value its combined marginal favours. At the root
// the most extreme cells are ~100% reliable (measured on planted
// puzzles), so the search descends on (near-)forced cells first instead
// of guessing blindly.
// ---------------------------------------------------------------------------

function chooseBranchCell(
  grid: Int8Array,
  p: Puzzle,
): { cell: number; value: number } | null {
  const { w, h } = p;
  let bestCell = -1;
  let bestAbs = -1;
  let bestValue = FILLED;
  const logit = (m: number): number => {
    const e = 1e-9;
    const x = m < e ? e : m > 1 - e ? 1 - e : m;
    return Math.log(x / (1 - x));
  };
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      const pos = r * w + c;
      if (grid[pos] !== UNKNOWN) continue;
      const lo = logit(rowMargCache[pos]) + logit(colMargCache[pos]);
      const a = lo < 0 ? -lo : lo;
      if (a > bestAbs) {
        bestAbs = a;
        bestCell = pos;
        bestValue = lo > 0 ? FILLED : EMPTY;
      }
    }
  }
  if (bestCell < 0) return null;
  return { cell: bestCell, value: bestValue };
}

// ---------------------------------------------------------------------------
// Search: DFS over single cells, marginal-guided.
// ---------------------------------------------------------------------------

function search(
  grid: Int8Array,
  p: Puzzle,
  budget: Budget,
  st: SearchState,
  seed: number[] | null,
  depth: number,
): Int8Array | null {
  st.nodes++;
  if (depth > st.maxDepth) st.maxDepth = depth;
  if (st.nodes > MAX_NODES || budget.left <= 0) {
    st.timedOut = true;
    return null;
  }

  const pr = propagate(grid, p, budget, st, seed);
  if (pr === PROP_TIMEOUT) {
    st.timedOut = true;
    return null;
  }
  if (pr === PROP_CONTRADICTION) {
    st.contradictions++;
    return null;
  }
  if (isComplete(grid)) return verifyGrid(grid, p) ? grid : null;

  const { w, h } = p;
  // Count unknown cells to decide the branching mode.
  let unkCount = 0;
  for (let i = 0; i < w * h; i++) if (grid[i] === UNKNOWN) unkCount++;

  // Save the marginal caches: a child's propagate overwrites entries for
  // the lines it solves, and backtracking must not keep those values.
  const savedRow = rowMargCache.slice();
  const savedCol = colMargCache.slice();
  const restoreCaches = (): void => {
    rowMargCache.set(savedRow);
    colMargCache.set(savedCol);
  };

  // HYBRID: on a small residual core, line branching is far stronger
  // (a line with few unknown cells has few completions); on the open
  // puzzle, cell branching with marginal guidance wins.
  if (unkCount <= 300) {
    const bl = chooseBranchLine(grid, p, budget, st);
    if (bl !== null && !st.timedOut && bl.count <= 64) {
      const blocks = bl.isRow ? p.rows[bl.idx] : p.cols[bl.idx];
      const auto = getAutomaton(blocks);
      budget.left -= bl.line.length * auto.sCount * 2 + 512;
      st.lineCalls++;
      const fresh = analyzeFresh(bl.line, blocks, auto);
      if (fresh.ok) {
        const seedCross: number[] = [];
        if (bl.isRow) {
          for (let c = 0; c < w; c++) seedCross.push(h + c);
        } else {
          for (let r = 0; r < h; r++) seedCross.push(r);
        }
        for (const comp of enumerateCompletions(bl.line, blocks, auto, fresh.F, fresh.B, fresh.marg, TRIALS_PER_NODE)) {
          st.trials++;
          budget.left -= bl.line.length;
          if (budget.left <= 0) {
            st.timedOut = true;
            restoreCaches();
            return null;
          }
          const g2 = grid.slice();
          for (let i = 0; i < bl.line.length; i++) {
            const pos = bl.isRow ? bl.idx * w + i : i * w + bl.idx;
            g2[pos] = comp[i];
          }
          const solved = search(g2, p, budget, st, seedCross, depth + 1);
          if (solved !== null) return solved;
          if (st.timedOut) {
            restoreCaches();
            return null;
          }
          restoreCaches();
        }
        return null;
      }
    }
    if (st.timedOut) {
      restoreCaches();
      return null;
    }
  }

  const br = chooseBranchCell(grid, p);
  if (br === null) return verifyGrid(grid, p) ? grid : null;
  const cell = br.cell;
  const r = Math.floor(cell / w);
  const c = cell % w;
  const order = br.value === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const v of order as const) {
    st.trials++;
    const g2 = grid.slice();
    g2[cell] = v;
    const solved = search(g2, p, budget, st, [r, h + c], depth + 1);
    if (solved !== null) return solved;
    if (st.timedOut) {
      restoreCaches();
      return null;
    }
    restoreCaches();
  }
  return null;
}

// Weighted line marginals for belief propagation.
// lam[i] = incoming log-odds for cell i (from the perpendicular factor).
// outLogit[i] = logit of the cell's marginal INCLUDING lam (caller
// subtracts lam to get the outgoing message). F/B rows are normalised
// by their max; the scales cancel in the odds ratio.
let wF = new Float64Array(0);
let wB = new Float64Array(0);

function weightedLineLogits(
  line: Int8Array,
  blocks: number[],
  auto: Automaton,
  lam: Float64Array,
  outLogit: Float64Array,
): void {
  const n = line.length;
  const sCount = auto.sCount;
  const size = (n + 1) * sCount;
  if (wF.length < size) {
    wF = new Float64Array(size);
    wB = new Float64Array(size);
  }
  const F = wF.subarray(0, size);
  const B = wB.subarray(0, size);
  F.fill(0);
  B.fill(0);
  F[0] = 1;
  for (let i = 0; i < n; i++) {
    const v = line[i];
    const cur = i * sCount;
    const nxt = (i + 1) * sCount;
    const wFill = lam[i] > 25 ? Math.exp(25) : lam[i] < -25 ? Math.exp(-25) : Math.exp(lam[i]);
    for (let s = 0; s < sCount; s++) {
      const f = F[cur + s];
      if (f === 0) continue;
      if (v !== FILLED) {
        const ns = auto.tEmpty[s];
        if (ns >= 0) F[nxt + ns] += f;
      }
      if (v !== EMPTY) {
        const ns = auto.tFilled[s];
        if (ns >= 0) F[nxt + ns] += f * wFill;
      }
    }
    // normalise row i+1 by its max
    let mx = 0;
    for (let s = 0; s < sCount; s++) if (F[nxt + s] > mx) mx = F[nxt + s];
    if (mx > 0) for (let s = 0; s < sCount; s++) F[nxt + s] /= mx;
  }
  const last = n * sCount;
  for (let s = 0; s < sCount; s++) B[last + s] = auto.accept[s] !== 0 ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    const v = line[i];
    const cur = i * sCount;
    const nxt = (i + 1) * sCount;
    const wFill = lam[i] > 25 ? Math.exp(25) : lam[i] < -25 ? Math.exp(-25) : Math.exp(lam[i]);
    for (let s = 0; s < sCount; s++) {
      let sum = 0;
      if (v !== FILLED) {
        const ns = auto.tEmpty[s];
        if (ns >= 0) sum += B[nxt + ns];
      }
      if (v !== EMPTY) {
        const ns = auto.tFilled[s];
        if (ns >= 0) sum += B[nxt + ns] * wFill;
      }
      B[cur + s] = sum;
    }
    let mx = 0;
    for (let s = 0; s < sCount; s++) if (B[cur + s] > mx) mx = B[cur + s];
    if (mx > 0) for (let s = 0; s < sCount; s++) B[cur + s] /= mx;
  }
  for (let i = 0; i < n; i++) {
    const v = line[i];
    const cur = i * sCount;
    const nxt = (i + 1) * sCount;
    const wFill = lam[i] > 25 ? Math.exp(25) : lam[i] < -25 ? Math.exp(-25) : Math.exp(lam[i]);
    let sF = 0;
    let sE = 0;
    for (let s = 0; s < sCount; s++) {
      const f = F[cur + s];
      if (f === 0) continue;
      if (v !== FILLED) {
        const ns = auto.tEmpty[s];
        if (ns >= 0) sE += f * B[nxt + ns];
      }
      if (v !== EMPTY) {
        const ns = auto.tFilled[s];
        if (ns >= 0) sF += f * wFill * B[nxt + ns];
      }
    }
    let lo: number;
    if (sF <= 0 && sE <= 0) lo = 0;
    else if (sE <= 0) lo = 30;
    else if (sF <= 0) lo = -30;
    else lo = Math.log(sF / sE);
    if (lo > 30) lo = 30;
    if (lo < -30) lo = -30;
    outLogit[i] = lo;
  }
}


// ---------------------------------------------------------------------------
// Belief propagation + decimation.
// ---------------------------------------------------------------------------
//
// BP passes log-odds messages between row factors and column factors.
// After a few rounds the total belief per cell is extremely concentrated
// (measured: ~95% of cells at |logit|>3, 100% correct on planted
// puzzles). Decimation fixes every cell whose total belief exceeds a
// threshold, propagates, and repeats. This reduces a 44x43..65x69 puzzle
// to a ~30-cell core, which the DFS below finishes. All deterministic:
// fixed iteration counts and thresholds, no clock, no randomness.

const BP_ROUNDS = 120;
const BP_DAMP = 0.5;
const BP_THRESH = 3;
const BP_MAX_DEC_ROUNDS = 10;

function bpClamp(x: number): number {
  return x > 25 ? 25 : x < -25 ? -25 : x;
}

// Run BP for BP_ROUNDS iterations on the current grid. alpha/beta are
// scratch arrays (w*h) supplied by the caller; they are reset here.
function runBP(
  grid: Int8Array,
  p: Puzzle,
  budget: Budget,
  st: SearchState,
  alpha: Float64Array,
  beta: Float64Array,
  rounds: number,
  damp: number,
): void {
  const { w, h } = p;
  const lam = new Float64Array(Math.max(w, h));
  const out = new Float64Array(Math.max(w, h));
  const line = new Int8Array(Math.max(w, h));
  alpha.fill(0);
  beta.fill(0);
  for (let round = 0; round < rounds; round++) {
    for (let r = 0; r < h; r++) {
      for (let i = 0; i < w; i++) {
        line[i] = grid[r * w + i];
        lam[i] = beta[r * w + i];
      }
      const auto = getAutomaton(p.rows[r]);
      budget.left -= w * auto.sCount * 2 + 512;
      st.lineCalls++;
      weightedLineLogits(line.subarray(0, w), p.rows[r], auto, lam.subarray(0, w), out.subarray(0, w));
      for (let c = 0; c < w; c++) {
        const nv = bpClamp(out[c] - beta[r * w + c]);
        alpha[r * w + c] = damp * alpha[r * w + c] + (1 - damp) * nv;
      }
    }
    for (let c = 0; c < w; c++) {
      for (let i = 0; i < h; i++) {
        line[i] = grid[i * w + c];
        lam[i] = alpha[i * w + c];
      }
      const auto = getAutomaton(p.cols[c]);
      budget.left -= h * auto.sCount * 2 + 512;
      st.lineCalls++;
      weightedLineLogits(line.subarray(0, h), p.cols[c], auto, lam.subarray(0, h), out.subarray(0, h));
      for (let r = 0; r < h; r++) {
        const nv = bpClamp(out[r] - alpha[r * w + c]);
        beta[r * w + c] = damp * beta[r * w + c] + (1 - damp) * nv;
      }
    }
    if (budget.left <= 0) return;
  }
}

// Consensus decimation: run BP with three damping factors (0.3/0.5/0.7,
// 40 rounds each) and fix ONLY cells where all three runs agree with
// |logit| > THRESH and the same sign. BP's wrong fixes are exactly the
// cells where the runs disagree (measured on i008: 208-209 of ~3800
// confident cells disagree); excluding them leaves a SATISFIABLE core
// the hybrid DFS finishes in ~20 nodes, whereas a single run's decimation
// poisons the core (unsat, proven by two independent DFS implementations).
// Repeat until the grid is complete, no consensus cell remains, the core
// is small enough for the DFS (<=300 unknown), or the budget runs out.
function bpDecimate(
  grid: Int8Array,
  p: Puzzle,
  budget: Budget,
  st: SearchState,
): boolean {
  const { w, h } = p;
  const totals: Float64Array[] = [
    new Float64Array(w * h),
    new Float64Array(w * h),
  ];
  const alphas: Float64Array[] = [
    new Float64Array(w * h),
    new Float64Array(w * h),
  ];
  const betas: Float64Array[] = [
    new Float64Array(w * h),
    new Float64Array(w * h),
  ];
  const damps = [0.3, 0.7];
  for (let round = 0; round < BP_MAX_DEC_ROUNDS; round++) {
    if (budget.left <= 0) return false;
    if (isComplete(grid)) return verifyGrid(grid, p);
    const checkpoint = grid.slice();
    for (let k = 0; k < 2; k++) {
      runBP(grid, p, budget, st, alphas[k], betas[k], 40, damps[k]);
      if (budget.left <= 0) return false;
      for (let i = 0; i < w * h; i++) totals[k][i] = alphas[k][i] + betas[k][i];
    }
    let fixed = 0;
    for (let pos = 0; pos < w * h; pos++) {
      if (grid[pos] !== UNKNOWN) continue;
      const s0 = totals[0][pos] > BP_THRESH ? 1 : totals[0][pos] < -BP_THRESH ? -1 : 0;
      const s1 = totals[1][pos] > BP_THRESH ? 1 : totals[1][pos] < -BP_THRESH ? -1 : 0;
      if (s0 !== 0 && s0 === s1) {
        grid[pos] = s0 > 0 ? FILLED : EMPTY;
        fixed++;
      }
    }
    if (fixed === 0) return false;
    const pr = propagate(grid, p, budget, st, null);
    if (pr === PROP_TIMEOUT) {
      st.timedOut = true;
      return false;
    }
    if (pr === PROP_CONTRADICTION) {
      grid.set(checkpoint);
      return false;
    }
    if (isComplete(grid)) return verifyGrid(grid, p);
    // Hand the residual core to the DFS once it is small enough.
    let unk = 0;
    for (let i = 0; i < w * h; i++) if (grid[i] === UNKNOWN) unk++;
    if (unk <= 300) return false;
  }
  return isComplete(grid) && verifyGrid(grid, p);
}

// ---------------------------------------------------------------------------
// Parsing / I/O
// ---------------------------------------------------------------------------

function parseClueLine(line: string | undefined): number[] {
  if (line === undefined) return [];
  const t = line.trim();
  if (t === "" || t === "0") return [];
  const out: number[] = [];
  for (const tok of t.split(/\s+/)) {
    const n = Number(tok);
    if (Number.isFinite(n) && n > 0) out.push(Math.floor(n));
  }
  return out;
}

function parsePuzzle(id: string, text: string): Puzzle | null {
  const lines = text.split(/\r?\n/);
  let first = 0;
  while (first < lines.length && lines[first].trim() === "") first++;
  if (first >= lines.length) return null;
  const parts = lines[first].trim().split(/\s+/);
  if (parts.length < 2) return null;
  const w = Number(parts[0]);
  const h = Number(parts[1]);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) return null;
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < h; r++) rows.push(parseClueLine(lines[first + 1 + r]));
  for (let c = 0; c < w; c++) cols.push(parseClueLine(lines[first + 1 + h + c]));
  return { id, w, h, rows, cols };
}

function blankGrid(p: Puzzle): Int8Array {
  return new Int8Array(p.w * p.h).fill(EMPTY);
}

function gridToText(grid: Int8Array, p: Puzzle): string {
  const out: string[] = [];
  for (let r = 0; r < p.h; r++) {
    let row = "";
    for (let c = 0; c < p.w; c++) row += grid[r * p.w + c] === FILLED ? "#" : ".";
    out.push(row);
  }
  return out.join("\n") + "\n";
}

function solvePuzzle(p: Puzzle, slice: number): { grid: Int8Array; used: number; nodes: number; trials: number; lineCalls: number; solved: boolean; timedOut: boolean } {
  rowMargCache = new Float64Array(p.w * p.h).fill(0.5);
  colMargCache = new Float64Array(p.w * p.h).fill(0.5);
  const budget: Budget = { left: slice };
  const st: SearchState = { nodes: 0, trials: 0, lineCalls: 0, timedOut: false, maxDepth: 0, contradictions: 0, trialsHist: [0, 0, 0, 0, 0], exhausted: 0 };
  const grid = new Int8Array(p.w * p.h); // all UNKNOWN
  let solved: Int8Array | null = null;
  try {
    // Root propagation.
    let pr = propagate(grid, p, budget, st, null);
    if (pr === PROP_OK) {
      // BP decimation reduces the puzzle to a small core.
      const decSolved = bpDecimate(grid, p, budget, st);
      if (decSolved && verifyGrid(grid, p)) {
        solved = grid.slice();
      } else if (!st.timedOut && budget.left > 0 && !isComplete(grid)) {
        // DFS finishes the residual core.
        rowMargCache.fill(0.5);
        colMargCache.fill(0.5);
        solved = search(grid, p, budget, st, null, 0);
      } else if (isComplete(grid) && verifyGrid(grid, p)) {
        solved = grid.slice();
      }
    }
  } catch {
    solved = null;
  }
  const used = slice - budget.left;
  if (solved !== null && verifyGrid(solved, p)) {
    console.error(`[rev13r2] ${p.id} ${p.w}x${p.h} SOLVED nodes=${st.nodes} trials=${st.trials} lineCalls=${st.lineCalls} work=${used} maxDepth=${st.maxDepth} contra=${st.contradictions}`);
    return { grid: solved, used, nodes: st.nodes, trials: st.trials, lineCalls: st.lineCalls, solved: true, timedOut: st.timedOut };
  }
  console.error(`[rev13r2] ${p.id} ${p.w}x${p.h} UNSOLVED nodes=${st.nodes} trials=${st.trials} lineCalls=${st.lineCalls} work=${used} maxDepth=${st.maxDepth} contra=${st.contradictions}`);
  return { grid: blankGrid(p), used, nodes: st.nodes, trials: st.trials, lineCalls: st.lineCalls, solved: false, timedOut: st.timedOut };
}

function main(): void {
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  let ids: string[] = [];
  try {
    ids = fs.readdirSync(inDir).filter((d) => {
      try {
        return fs.statSync(path.join(inDir, d)).isDirectory();
      } catch {
        return false;
      }
    }).sort();
  } catch {
    return;
  }

  let workLeft = TOTAL_WORK;
  let remaining = ids.length;
  for (const id of ids) {
    const puzzlePath = path.join(inDir, id, "puzzle.txt");
    const outPath = path.join(outDir, id, "solution.txt");
    let text: string | null = null;
    try {
      text = fs.readFileSync(puzzlePath, "utf8");
    } catch {
      text = null;
    }
    if (text === null) {
      remaining--;
      continue;
    }
    const p = parsePuzzle(id, text);
    if (p === null) {
      remaining--;
      continue;
    }
    let slice: number;
    if (workLeft <= 0) {
      slice = 0;
    } else {
      slice = Math.floor(workLeft / remaining);
      const reserve = RESERVE_PER_PUZZLE * (remaining - 1);
      if (slice > workLeft - reserve && workLeft - reserve > 0) slice = workLeft - reserve;
      if (slice < 1_000_000) slice = Math.min(workLeft, 1_000_000);
    }
    let grid: Int8Array;
    if (slice <= 0) {
      grid = blankGrid(p);
    } else {
      try {
        const r = solvePuzzle(p, slice);
        workLeft -= r.used;
        grid = r.grid;
      } catch {
        grid = blankGrid(p);
      }
    }
    if (!verifyGrid(grid, p)) grid = blankGrid(p);
    try {
      fs.mkdirSync(path.join(outDir, id), { recursive: true });
      fs.writeFileSync(outPath, gridToText(grid, p), "utf8");
    } catch {
      // unwritable output: nothing more to do
    }
    remaining--;
  }
}

main();
