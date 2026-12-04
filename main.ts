// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Exact DP line solving + propagation fixpoint + failed-literal /
// consensus probing + deterministic DFS. Fully deterministic: no
// Date, no Math.random, no wall clock; work is bounded by counted
// solver steps scaled by puzzle area, so output is byte-identical
// across runs. If the step budget exhausts, the partial grid is
// emitted so the instance stays answered.
import * as fs from "node:fs";
import * as path from "node:path";

// Grid cell: -1 unknown, 0 empty, 1 filled.
type Grid = Int8Array[];

// Work budget for the current puzzle, counted in solver steps.
let budget = 0;
// Probing stops when the budget falls to this floor (0 = no floor).
// DFS sets it so one node cannot spend the whole puzzle budget.
let probeFloor = 0;
function spend(n: number): boolean {
  budget -= n;
  return budget > 0;
}

// ---------- exact line solver (DP over placement states) ----------
// A state is (blocksPlaced, nextFreeCell). Forward reachability from
// (0,0) and backward reachability to any accepting state give, for
// every cell, whether it can be filled / empty in some completion.
// Results are memoised on (clue, known pattern).
const lineCache = new Map<string, { ok: boolean; forced: Int8Array }>();

function solveLine(clue: number[], known: Int8Array): { ok: boolean; forced: Int8Array } {
  const n = known.length;
  let key = clue.join(",");
  key += "|";
  for (let i = 0; i < n; i++) key += known[i] < 0 ? "?" : known[i] ? "#" : ".";
  const hit = lineCache.get(key);
  if (hit) {
    spend(1);
    return hit;
  }
  spend(40);
  const m = clue.length;
  // fwd[j][pos] / bwd[j][pos]: Uint8Array rows of length n+1.
  const fwd: Uint8Array[] = [];
  const bwd: Uint8Array[] = [];
  for (let j = 0; j <= m; j++) {
    fwd.push(new Uint8Array(n + 1));
    bwd.push(new Uint8Array(n + 1));
  }
  fwd[0][0] = 1;
  for (let j = 0; j <= m; j++) {
    for (let pos = 0; pos <= n; pos++) {
      if (!fwd[j][pos]) continue;
      // Skip cell pos (leave it empty).
      if (pos < n && known[pos] !== 1) fwd[j][pos + 1] = 1;
      // Place block j starting at pos.
      if (j < m) {
        const len = clue[j];
        const end = pos + len;
        if (end <= n) {
          let okFill = true;
          for (let k = pos; k < end; k++) if (known[k] === 0) { okFill = false; break; }
          if (okFill) {
            if (end === n) fwd[j + 1][end] = 1;
            else if (known[end] !== 1) fwd[j + 1][end + 1] = 1;
          }
        }
      }
    }
  }
  // Accepting: all blocks placed and the tail can stay empty.
  for (let pos = 0; pos <= n; pos++) {
    let tailOk = true;
    for (let k = pos; k < n; k++) if (known[k] === 1) { tailOk = false; break; }
    if (tailOk) bwd[m][pos] = 1;
  }
  for (let j = m; j >= 0; j--) {
    for (let pos = n; pos >= 0; pos--) {
      if (j === m) continue;
      if (bwd[j][pos]) continue;
      // Skip transition (j,pos) -> (j,pos+1).
      if (pos < n && known[pos] !== 1 && bwd[j][pos + 1]) { bwd[j][pos] = 1; continue; }
      // Place transition (j,pos) -> (j+1, end or end+1).
      const len = clue[j];
      const end = pos + len;
      if (end <= n) {
        let okFill = true;
        for (let k = pos; k < end; k++) if (known[k] === 0) { okFill = false; break; }
        if (okFill) {
          if (end === n && bwd[j + 1][end]) bwd[j][pos] = 1;
          else if (end < n && known[end] !== 1 && bwd[j + 1][end + 1]) bwd[j][pos] = 1;
        }
      }
    }
  }
  const forced = new Int8Array(n);
  forced.fill(-1);
  const result = { ok: !!bwd[0][0], forced };
  if (!result.ok) {
    lineCache.set(key, result);
    return result;
  }
  for (let i = 0; i < n; i++) {
    let canFill = false;
    let canEmpty = false;
    // Empty via a skip transition at i.
    for (let j = 0; j <= m; j++) {
      if (fwd[j][i] && bwd[j][i + 1] && known[i] !== 1) { canEmpty = true; break; }
    }
    // Empty as the mandatory gap cell right after a placed block.
    if (!canEmpty) {
      for (let j = 0; j < m; j++) {
        const len = clue[j];
        const s = i - len;
        if (s < 0 || known[i] === 1) continue;
        if (!fwd[j][s] || !bwd[j + 1][i + 1]) continue;
        let okFill = true;
        for (let k = s; k < i; k++) if (known[k] === 0) { okFill = false; break; }
        if (okFill) { canEmpty = true; break; }
      }
    }
    // Filled via a place transition covering i.
    for (let j = 0; j < m; j++) {
      const len = clue[j];
      for (let s = i - len + 1; s <= i; s++) {
        if (s < 0) continue;
        const end = s + len;
        if (end > n) continue;
        const nxt = end === n ? end : end + 1;
        if (end < n && known[end] === 1) continue;
        if (!fwd[j][s] || !bwd[j + 1][nxt]) continue;
        let okFill = true;
        for (let k = s; k < end; k++) if (known[k] === 0) { okFill = false; break; }
        if (okFill) { canFill = true; break; }
      }
      if (canFill) break;
    }
    if (canFill && !canEmpty) forced[i] = 1;
    else if (!canFill && canEmpty) forced[i] = 0;
  }
  lineCache.set(key, result);
  return result;
}

// ---------- placement enumeration (for branching) ----------
// All completions of one line consistent with its known cells, up
// to `cap` of them; `over` is true when more than `cap` exist.
// Memoised on the same key as solveLine.
const placementCache = new Map<string, { list: Int8Array[]; over: boolean }>();

function enumPlacements(clue: number[], known: Int8Array, cap: number): { list: Int8Array[]; over: boolean } {
  const n = known.length;
  let key = clue.join(",");
  key += "|";
  for (let i = 0; i < n; i++) key += known[i] < 0 ? "?" : known[i] ? "#" : ".";
  const hit = placementCache.get(key);
  if (hit) return hit;
  const m = clue.length;
  const list: Int8Array[] = [];
  let over = false;
  let steps = 0;
  const cur = new Int8Array(n);
  function rec(j: number, pos: number): void {
    if (over || ++steps > 20000) { over = true; return; }
    spend(1);
    if (list.length >= cap) { over = true; return; }
    if (j === m) {
      for (let k = pos; k < n; k++) { if (known[k] === 1) return; cur[k] = 0; }
      list.push(Int8Array.from(cur));
      return;
    }
    if (pos < n && known[pos] !== 1) { cur[pos] = 0; rec(j, pos + 1); }
    const len = clue[j];
    const end = pos + len;
    if (end <= n) {
      let ok = true;
      for (let k = pos; k < end; k++) if (known[k] === 0) { ok = false; break; }
      if (ok && (end === n || known[end] !== 1)) {
        for (let k = pos; k < end; k++) cur[k] = 1;
        if (end < n) cur[end] = 0;
        rec(j + 1, end === n ? end : end + 1);
      }
    }
  }
  rec(0, 0);
  const res = { list, over };
  placementCache.set(key, res);
  return res;
}

// Pick the branch line: among the lines with the fewest unknowns,
// the one with the fewest placements (at least 2, at most 48).
// Returns null when no line is branchable that way.
function chooseBranchLine(g: Grid, W: number, H: number, rowClues: number[][], colClues: number[][]): { isRow: boolean; idx: number; placements: Int8Array[] } | null {
  const cands: { isRow: boolean; idx: number; unk: number }[] = [];
  for (let r = 0; r < H; r++) {
    let unk = 0;
    for (let c = 0; c < W; c++) if (g[r][c] < 0) unk++;
    if (unk > 0) cands.push({ isRow: true, idx: r, unk });
  }
  const col = new Int8Array(H);
  for (let c = 0; c < W; c++) {
    let unk = 0;
    for (let r = 0; r < H; r++) if (g[r][c] < 0) unk++;
    if (unk > 0) cands.push({ isRow: false, idx: c, unk });
  }
  cands.sort((a, b) => a.unk - b.unk);
  let best: { isRow: boolean; idx: number; placements: Int8Array[] } | null = null;
  for (let i = 0; i < cands.length && i < 12; i++) {
    if (budget <= 0) break;
    const cd = cands[i];
    let known: Int8Array;
    let clue: number[];
    if (cd.isRow) { known = g[cd.idx]; clue = rowClues[cd.idx]; }
    else {
      for (let r = 0; r < H; r++) col[r] = g[r][cd.idx];
      known = col; clue = colClues[cd.idx];
    }
    const res = enumPlacements(clue, known, 48);
    if (res.over || res.list.length < 2) continue;
    if (!best || res.list.length < best.placements.length) {
      best = { isRow: cd.isRow, idx: cd.idx, placements: res.list };
      if (best.placements.length === 2) break;
    }
  }
  return best;
}

// ---------- grid helpers ----------
function cloneGrid(g: Grid): Grid {
  return g.map((row) => Int8Array.from(row));
}
function isComplete(g: Grid): boolean {
  for (const row of g) for (let i = 0; i < row.length; i++) if (row[i] < 0) return false;
  return true;
}
function countUnknown(g: Grid): number {
  let c = 0;
  for (const row of g) for (let i = 0; i < row.length; i++) if (row[i] < 0) c++;
  return c;
}

// Propagate all rows and columns to a fixpoint. Work-queue based:
// only lines touched by a newly forced cell are re-solved, so a
// trial propagation (probing / DFS) touches a small neighbourhood
// instead of re-sweeping the whole grid. Returns false on
// contradiction. Mutates the grid.
function propagate(g: Grid, W: number, H: number, rowClues: number[][], colClues: number[][], initRows?: number[], initCols?: number[]): boolean {
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  const rowQ: number[] = [];
  const colQ: number[] = [];
  const seedRows = initRows ?? Array.from({ length: H }, (_, i) => i);
  const seedCols = initCols ?? Array.from({ length: W }, (_, i) => i);
  for (const r of seedRows) { rowDirty[r] = 1; rowQ.push(r); }
  for (const c of seedCols) { colDirty[c] = 1; colQ.push(c); }
  const col = new Int8Array(H);
  while (rowQ.length > 0 || colQ.length > 0) {
    if (budget <= 0) return true;
    while (rowQ.length > 0) {
      const r = rowQ.pop() as number;
      rowDirty[r] = 0;
      const res = solveLine(rowClues[r], g[r]);
      if (!res.ok) return false;
      for (let c = 0; c < W; c++) {
        if (res.forced[c] >= 0 && g[r][c] < 0) {
          g[r][c] = res.forced[c];
          if (!colDirty[c]) { colDirty[c] = 1; colQ.push(c); }
        }
      }
    }
    while (colQ.length > 0) {
      const c = colQ.pop() as number;
      colDirty[c] = 0;
      for (let r = 0; r < H; r++) col[r] = g[r][c];
      const res = solveLine(colClues[c], col);
      if (!res.ok) return false;
      for (let r = 0; r < H; r++) {
        if (res.forced[r] >= 0 && g[r][c] < 0) {
          g[r][c] = res.forced[r];
          if (!rowDirty[r]) { rowDirty[r] = 1; rowQ.push(r); }
        }
      }
    }
  }
  return true;
}

// ---------- probing: failed-literal + consensus ----------
// For one unknown cell, run propagation under both trial values.
// One side contradicting forces the other value; both sides
// agreeing on any other cell adopts that value. Returns false on
// contradiction. Mutates the grid when a deduction is made.
function probeRound(g: Grid, W: number, H: number, rowClues: number[][], colClues: number[][]): boolean {
  // Candidate cells in deterministic row-major order. At most 120
  // fruitless probes per round: probing must not burn the whole
  // step budget before DFS gets a chance, and a round that adopts
  // something restarts from the top anyway.
  let probed = 0;
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      if (g[r][c] >= 0) continue;
      if (budget <= probeFloor || probed >= 120) return true;
      probed++;
      const results: (Grid | null)[] = [];
      let contradiction = -1;
      for (let v = 0; v <= 1; v++) {
        if (budget <= probeFloor) return true;
        spend(200);
        const trial = cloneGrid(g);
        trial[r][c] = v;
        if (!propagate(trial, W, H, rowClues, colClues, [r], [c])) {
          contradiction = v;
          results.push(null);
        } else {
          results.push(trial);
        }
      }
      if (contradiction >= 0) {
        // Failed literal: the other value is forced.
        g[r][c] = 1 - contradiction;
        return true;
      }
      // Consensus: cells where both trials agree and differ from g.
      const a = results[0] as Grid;
      const b = results[1] as Grid;
      let adopted = false;
      for (let rr = 0; rr < H; rr++) {
        for (let cc = 0; cc < W; cc++) {
          if (g[rr][cc] < 0 && a[rr][cc] >= 0 && a[rr][cc] === b[rr][cc]) {
            g[rr][cc] = a[rr][cc];
            adopted = true;
          }
        }
      }
      if (adopted) return true;
    }
  }
  return true;
}

// ---------- line-placement probing ----------
// For a line with few placements, try each one: propagate under it.
// Placements that contradict are dead; if one survives, apply it;
// otherwise adopt every cell all surviving trials agree on.
// Returns false on contradiction.
function placementProbeRound(g: Grid, W: number, H: number, rowClues: number[][], colClues: number[][], limitLines = 0): boolean {
  const lines: { isRow: boolean; idx: number; unk: number }[] = [];
  for (let r = 0; r < H; r++) {
    let unk = 0;
    for (let c = 0; c < W; c++) if (g[r][c] < 0) unk++;
    if (unk > 0) lines.push({ isRow: true, idx: r, unk });
  }
  const col = new Int8Array(H);
  for (let c = 0; c < W; c++) {
    let unk = 0;
    for (let r = 0; r < H; r++) if (g[r][c] < 0) unk++;
    if (unk > 0) lines.push({ isRow: false, idx: c, unk });
  }
  lines.sort((a, b) => a.unk - b.unk);
  const scan = limitLines > 0 ? lines.slice(0, limitLines) : lines;
  for (const ln of scan) {
    if (budget <= probeFloor) return true;
    let known: Int8Array;
    let clue: number[];
    if (ln.isRow) { known = g[ln.idx]; clue = rowClues[ln.idx]; }
    else {
      for (let r = 0; r < H; r++) col[r] = g[r][ln.idx];
      known = col; clue = colClues[ln.idx];
    }
    const res = enumPlacements(clue, known, 9);
    if (res.over || res.list.length < 2) continue;
    const trials: Grid[] = [];
    for (const pl of res.list) {
      if (budget <= probeFloor) return true;
      spend(300);
      const trial = cloneGrid(g);
      if (ln.isRow) {
        for (let c = 0; c < W; c++) trial[ln.idx][c] = pl[c];
      } else {
        for (let r = 0; r < H; r++) trial[r][ln.idx] = pl[r];
      }
      const ok = propagate(trial, W, H, rowClues, colClues, ln.isRow ? [ln.idx] : undefined, ln.isRow ? undefined : [ln.idx]);
      if (ok) trials.push(trial);
    }
    if (trials.length === 0) return false;
    if (trials.length === 1) {
      for (let r = 0; r < H; r++) g[r].set(trials[0][r]);
      return true;
    }
    let adopted = false;
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        if (g[r][c] >= 0) continue;
        const v = trials[0][r][c];
        if (v < 0) continue;
        let agree = true;
        for (let t = 1; t < trials.length; t++) if (trials[t][r][c] !== v) { agree = false; break; }
        if (agree) { g[r][c] = v; adopted = true; }
      }
    }
    if (adopted) return true;
  }
  return true;
}

function probeFixpoint(g: Grid, W: number, H: number, rowClues: number[][], colClues: number[][]): boolean {
  for (;;) {
    const before = countUnknown(g);
    if (!placementProbeRound(g, W, H, rowClues, colClues)) return false;
    if (!probeRound(g, W, H, rowClues, colClues)) return false;
    if (!propagate(g, W, H, rowClues, colClues)) return false;
    if (countUnknown(g) >= before) return true;
    if (budget <= probeFloor) return true;
  }
}

// ---------- DFS ----------
// Branch on an unknown cell of the most-constrained line (fewest
// unknowns), filled first, with propagation after each guess.
let dfsNodes = 0;
let dfsNodeCap = 0;

function pickCell(g: Grid, W: number, H: number): [number, number] {
  let bestR = -1;
  let bestC = -1;
  let bestScore = 1e9;
  for (let r = 0; r < H; r++) {
    let unk = 0;
    let firstC = -1;
    for (let c = 0; c < W; c++) if (g[r][c] < 0) { unk++; if (firstC < 0) firstC = c; }
    if (unk > 0 && unk < bestScore) { bestScore = unk; bestR = r; bestC = firstC; }
  }
  for (let c = 0; c < W; c++) {
    let unk = 0;
    let firstR = -1;
    for (let r = 0; r < H; r++) if (g[r][c] < 0) { unk++; if (firstR < 0) firstR = r; }
    if (unk > 0 && unk < bestScore) { bestScore = unk; bestR = firstR; bestC = c; }
  }
  return [bestR, bestC];
}

function dfs(g: Grid, W: number, H: number, rowClues: number[][], colClues: number[][], seedRows?: number[], seedCols?: number[]): boolean {
  if (budget <= 0 || dfsNodes >= dfsNodeCap) return false;
  dfsNodes++;
  spend(100);
  if (!propagate(g, W, H, rowClues, colClues, seedRows, seedCols)) return false;
  if (isComplete(g)) return true;
  // Probe at this node, with a per-node floor: a guess above may
  // have tightened the grid enough for probing to cascade. One
  // probeFixpoint per node; the next level probes again.
  const savedFloor = probeFloor;
  probeFloor = Math.max(0, budget - 200000);
  const probeOk = probeFixpoint(g, W, H, rowClues, colClues);
  probeFloor = savedFloor;
  if (!probeOk) return false;
  if (!propagate(g, W, H, rowClues, colClues)) return false;
  if (isComplete(g)) return true;
  // Branch on a whole line placement first: far stronger than a
  // single cell when propagation alone is weak.
  const branch = chooseBranchLine(g, W, H, rowClues, colClues);
  if (branch) {
    for (const pl of branch.placements) {
      if (budget <= 0 || dfsNodes >= dfsNodeCap) return false;
      const trial = cloneGrid(g);
      if (branch.isRow) {
        for (let c = 0; c < W; c++) trial[branch.idx][c] = pl[c];
      } else {
        for (let r = 0; r < H; r++) trial[r][branch.idx] = pl[r];
      }
      const sRows = branch.isRow ? [branch.idx] : undefined;
      const sCols = branch.isRow ? undefined : [branch.idx];
      if (dfs(trial, W, H, rowClues, colClues, sRows, sCols)) {
        for (let rr = 0; rr < H; rr++) g[rr].set(trial[rr]);
        return true;
      }
    }
    return false;
  }
  const [r, c] = pickCell(g, W, H);
  if (r < 0) return true;
  for (let v = 1; v >= 0; v--) {
    if (budget <= 0 || dfsNodes >= dfsNodeCap) return false;
    const trial = cloneGrid(g);
    trial[r][c] = v;
    if (dfs(trial, W, H, rowClues, colClues, [r], [c])) {
      for (let rr = 0; rr < H; rr++) g[rr].set(trial[rr]);
      return true;
    }
  }
  return false;
}

// ---------- solve one puzzle ----------
function solvePuzzle(text: string): string {
  const lines = text.split(/\r?\n/).map((s) => s.trim()).filter((s) => s.length > 0);
  const [W, H] = lines[0].split(/\s+/).map(Number);
  const rowClues: number[][] = [];
  const colClues: number[][] = [];
  for (let r = 0; r < H; r++) {
    const nums = lines[1 + r].split(/\s+/).map(Number);
    rowClues.push(nums.length === 1 && nums[0] === 0 ? [] : nums);
  }
  for (let c = 0; c < W; c++) {
    const nums = lines[1 + H + c].split(/\s+/).map(Number);
    colClues.push(nums.length === 1 && nums[0] === 0 ? [] : nums);
  }
  const area = W * H;
  budget = 1500000 + area * 200;
  dfsNodeCap = 3000 + area;
  const g: Grid = [];
  for (let r = 0; r < H; r++) {
    const row = new Int8Array(W);
    row.fill(-1);
    g.push(row);
  }
  propagate(g, W, H, rowClues, colClues);
  probeFixpoint(g, W, H, rowClues, colClues);
  if (!isComplete(g)) dfs(g, W, H, rowClues, colClues);
  const out: string[] = [];
  for (let r = 0; r < H; r++) {
    let s = "";
    for (let c = 0; c < W; c++) s += g[r][c] === 1 ? "#" : ".";
    out.push(s);
  }
  return out.join("\n") + "\n";
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const ids = fs.readdirSync(inputDir).filter((d) => {
    try { return fs.statSync(path.join(inputDir, d)).isDirectory(); } catch { return false; }
  }).sort();
  for (const id of ids) {
    const text = fs.readFileSync(path.join(inputDir, id, "puzzle.txt"), "utf8");
    const solution = solvePuzzle(text);
    const outDir = path.join(outputDir, id);
    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(path.join(outDir, "solution.txt"), solution, "utf8");
  }
}

main();
