// Nonogram solver, v2: exact line solving (forward/backward placement DP) to a
// fixed point, then line-placement probing, then single-cell probing, then
// depth-first search that branches on whole lines (every feasible placement of
// the most constrained line) and falls back to a balanced single cell when a
// line has too many placements to enumerate.
//
// Deterministic: every budget is counted in line solves, never the wall clock,
// so two runs on the same set write the same bytes.
//
// Usage: node main.ts  (reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt)
// Local practice run:
//   MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=<out> node main.ts
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------- puzzle input
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------- scratch
// One reusable workspace, sized for the largest line the competition allows
// (70 cells, at most 35 blocks). Single-threaded, no reentrancy: solveLine
// never calls itself, so sharing is safe.
const MAXL = 70;
const MAXK = 35;
const S = {
  emptyBefore: new Int32Array(MAXL + 1),
  filledBefore: new Int32Array(MAXL + 1),
  fwd: new Uint8Array((MAXK + 1) * (MAXL + 1)),
  bwd: new Uint8Array((MAXK + 1) * (MAXL + 2)),
  canEmpty: new Uint8Array(MAXL),
  fillMark: new Int32Array(MAXL + 1),
  rowBuf: new Int8Array(MAXL),
  rowOut: new Int8Array(MAXL),
  colBuf: new Int8Array(MAXL),
  colOut: new Int8Array(MAXL),
  // Counting DP tables (capped counts).
  cntF: new Float64Array((MAXK + 1) * (MAXL + 1)),
  cntB: new Float64Array((MAXK + 1) * (MAXL + 2)),
  fillCnt: new Float64Array(MAXL),
};

// ---------------------------------------------------------------- line solving
// solveLine(line, clue, out): every placement of the blocks consistent with the
// known cells is considered; out[c] is the value every placement agrees on.
// Returns false when no placement fits (contradiction).
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark } = S;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const hasEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] > 0;
  const hasFilled = (a, b) => filledBefore[b] - filledBefore[a] > 0;

  const W = L + 1;
  fwd.fill(0, 0, (k + 1) * W);
  for (let i = 0; i <= L; i++) fwd[i] = hasFilled(0, i) ? 0 : 1;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (line[i - 1] !== FILLED && fwd[base + i - 1]) ok = 1;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && !hasEmpty(s, i)) {
          if (j === 1) {
            if (fwd[s]) ok = 1;
          } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) {
            ok = 1;
          }
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W + L]) return false;

  const W2 = L + 2;
  bwd.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = hasFilled(i, L) ? 0 : 1;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && !hasEmpty(i, e)) {
          if (j === k - 1) {
            if (bwd[k * W2 + e]) ok = 1;
          } else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) {
            ok = 1;
          }
        }
      }
      bwd[base + i] = ok;
    }
  }

  canEmpty.fill(0, 0, L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] && bwd[j * W2 + c + 1]) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const prev = j * W;
    const next = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      if (hasEmpty(s, s + len)) continue;
      const left =
        j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------- placement counting
// countLine(line, clue, cap): how many placements fit the known cells, capped
// at cap+1, plus per-cell capped counts of placements that fill the cell.
// Returns {total, fill: Float64Array(L)} (fill is S.fillCnt, reused).
function countLine(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const { emptyBefore, filledBefore, cntF, cntB, fillCnt } = S;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const hasEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] > 0;
  const hasFilled = (a, b) => filledBefore[b] - filledBefore[a] > 0;
  const W = L + 1;
  cntF.fill(0, 0, (k + 1) * W);
  for (let i = 0; i <= L; i++) cntF[i] = hasFilled(0, i) ? 0 : 1;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let n = 0;
      if (line[i - 1] !== FILLED) n += cntF[base + i - 1];
      const s = i - len;
      if (s >= 0 && !hasEmpty(s, i)) {
        if (j === 1) n += cntF[s];
        else if (s >= 1 && line[s - 1] !== FILLED) n += cntF[prev + s - 1];
      }
      cntF[base + i] = n > cap ? cap + 1 : n;
    }
  }
  const total = cntF[k * W + L];
  if (total === 0) return { total: 0, fill: fillCnt };
  const W2 = L + 2;
  cntB.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i <= L; i++) cntB[k * W2 + i] = hasFilled(i, L) ? 0 : 1;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let n = 0;
      if (line[i] !== FILLED) n += cntB[base + i + 1];
      const e = i + len;
      if (e <= L && !hasEmpty(i, e)) {
        if (j === k - 1) n += cntB[k * W2 + e];
        else if (e < L && line[e] !== FILLED) n += cntB[next + e + 1];
      }
      cntB[base + i] = n > cap ? cap + 1 : n;
    }
  }
  // Per-cell fill counts: sum over blocks covering the cell of
  // (ways to place earlier blocks before it) x (ways to place later blocks
  // after it), each factor capped, the product capped at cap+1.
  fillCnt.fill(0, 0, L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const prev = j * W;
    const next = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      if (hasEmpty(s, s + len)) continue;
      const left =
        j === 0 ? cntF[s] : s >= 1 && line[s - 1] !== FILLED ? cntF[prev + s - 1] : 0;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1 ? cntB[k * W2 + e] : e < L && line[e] !== FILLED ? cntB[next + e + 1] : 0;
      if (!right) continue;
      let ways = left * right;
      if (ways > cap) ways = cap + 1;
      for (let c = s; c < e; c++) {
        fillCnt[c] += ways;
        if (fillCnt[c] > cap) fillCnt[c] = cap + 1;
      }
    }
  }
  return { total, fill: fillCnt };
}

// Enumerate up to `limit` feasible placements of a line (each a full line:
// FILLED where a block sits, EMPTY elsewhere), in left-to-right order.
function enumPlacements(line, clue, limit) {
  const L = line.length;
  const k = clue.length;
  // Feasibility tables first (solveLine's fwd/bwd in S).
  const tmp = new Int8Array(L);
  if (!solveLine(line, clue, tmp)) return [];
  const { emptyBefore, filledBefore, fwd, bwd } = S;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const hasEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] > 0;
  const W = L + 1;
  const W2 = L + 2;
  const out = [];
  const cur = new Int8Array(L).fill(EMPTY);
  const rec = (j, pos) => {
    if (out.length >= limit) return;
    if (j === k) {
      // No blocks left: the rest must hold no FILLED cell.
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    for (let s = pos; s + len <= L; s++) {
      if (out.length >= limit) return;
      if (hasEmpty(s, s + len)) continue;
      // Prefix: blocks 0..j-1 fit before s (with a separator unless j == 0).
      const left =
        j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      // The gap [pos, s) must hold no FILLED cell.
      let gapOk = true;
      for (let i = pos; i < s; i++) if (line[i] === FILLED) { gapOk = false; break; }
      if (!gapOk) continue;
      // Suffix: blocks j+1..k-1 fit after s+len (with a separator unless last).
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      for (let c = s; c < e; c++) cur[c] = FILLED;
      rec(j + 1, e + 1);
      for (let c = s; c < e; c++) cur[c] = EMPTY;
    }
  };
  rec(0, 0);
  return out;
}

// ---------------------------------------------------------------- propagation
// Line-solve dirty rows/cols to a fixed point, in place.
// Returns 'solved' | 'stuck' | 'contradiction'. ctx.work counts line solves.
function propagate(p, grid, ctx, rowDirty, colDirty) {
  const { width: W, height: H, rows, cols } = p;
  const { rowBuf, rowOut, colBuf, colOut } = S;
  const rd = rowDirty ?? new Uint8Array(H).fill(1);
  const cd = colDirty ?? new Uint8Array(W).fill(1);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rd[y]) continue;
      rd[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++ctx.work > ctx.limit) return 'stuck';
      if (!solveLine(rowBuf.subarray(0, W), rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          cd[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!cd[x]) continue;
      cd[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++ctx.work > ctx.limit) return 'stuck';
      if (!solveLine(colBuf.subarray(0, H), cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rd[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

function verify(p, grid) {
  const { width: W, height: H, rows, cols } = p;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const clueOf = (cells, n) => {
    const out = [];
    let r = 0;
    for (let i = 0; i < n; i++) {
      if (cells[i] === FILLED) r++;
      else if (r > 0) {
        out.push(r);
        r = 0;
      }
    }
    if (r > 0) out.push(r);
    return out;
  };
  const line = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    if (!same(clueOf(line, W), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    if (!same(clueOf(line, H), cols[x])) return false;
  }
  return true;
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// ---------------------------------------------------------------- probing
function trial(p, grid, cell, value, ctx) {
  const { width: W, height: H } = p;
  const g = grid.slice();
  g[cell] = value;
  const rd = new Uint8Array(H);
  const cd = new Uint8Array(W);
  rd[(cell / W) | 0] = 1;
  cd[cell % W] = 1;
  const status = propagate(p, g, ctx, rd, cd);
  return { grid: g, status };
}

// One full pass of single-cell probing; returns {status, settled} where
// settled counts the cells this pass fixed.
function cellProbePass(p, grid, ctx) {
  let settled = 0;
  for (let cell = 0; cell < grid.length; cell++) {
    if (grid[cell] !== UNKNOWN) continue;
    if (ctx.work > ctx.limit) return { status: 'stuck', settled };
    const a = trial(p, grid, cell, FILLED, ctx);
    if (a.status === 'solved') {
      grid.set(a.grid);
      return { status: 'solved', settled: settled + countUnknown(a.grid) };
    }
    const b = trial(p, grid, cell, EMPTY, ctx);
    if (ctx.work > ctx.limit) return { status: 'stuck', settled };
    if (a.status === 'contradiction' && b.status === 'contradiction') {
      return { status: 'contradiction', settled };
    }
    if (b.status === 'solved' && a.status === 'contradiction') {
      grid.set(b.grid);
      return { status: 'solved', settled };
    }
    if (a.status === 'contradiction') {
      const before = countUnknown(grid);
      grid.set(b.grid);
      settled += before - countUnknown(grid);
    } else if (b.status === 'contradiction') {
      const before = countUnknown(grid);
      grid.set(a.grid);
      settled += before - countUnknown(grid);
    } else {
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
          grid[i] = a.grid[i];
          changed = true;
        }
      }
      if (changed) {
        const before = countUnknown(grid);
        const s = propagate(p, grid, ctx);
        settled += before - countUnknown(grid);
        if (s !== 'stuck') return { status: s, settled };
      }
    }
  }
  return { status: 'stuck', settled };
}

// Line-placement probing: for every line with at most LP_MAX feasible
// placements, try each placement with propagation and keep the cells every
// surviving placement agrees on. Returns {status, settled}.
function lineProbePass(p, grid, ctx, LP_MAX) {
  const { width: W, height: H, rows, cols } = p;
  const line = new Int8Array(Math.max(W, H));
  let settled = 0;
  for (let y = 0; y < H; y++) {
    if (ctx.work > ctx.limit) return { status: 'stuck', settled };
    let unknown = 0;
    for (let x = 0; x < W; x++) {
      line[x] = grid[y * W + x];
      if (line[x] === UNKNOWN) unknown++;
    }
    if (unknown === 0) continue;
    const { total } = countLine(line.subarray(0, W), rows[y], LP_MAX);
    if (total === 0) return { status: 'contradiction', settled };
    if (total === 1 || total > LP_MAX) continue;
    const placements = enumPlacements(line.subarray(0, W), rows[y], LP_MAX);
    const res = tryPlacements(p, grid, y, true, placements, ctx);
    if (res.status !== 'stuck') return res;
    settled += res.settled;
  }
  for (let x = 0; x < W; x++) {
    if (ctx.work > ctx.limit) return { status: 'stuck', settled };
    let unknown = 0;
    for (let y = 0; y < H; y++) {
      line[y] = grid[y * W + x];
      if (line[y] === UNKNOWN) unknown++;
    }
    if (unknown === 0) continue;
    const { total } = countLine(line.subarray(0, H), cols[x], LP_MAX);
    if (total === 0) return { status: 'contradiction', settled };
    if (total === 1 || total > LP_MAX) continue;
    const placements = enumPlacements(line.subarray(0, H), cols[x], LP_MAX);
    const res = tryPlacements(p, grid, x, false, placements, ctx);
    if (res.status !== 'stuck') return res;
    settled += res.settled;
  }
  return { status: 'stuck', settled };
}

// Try each placement of one line (row when isRow, else column) on a copy with
// propagation; intersect the survivors onto the grid. Returns
// {status, settled}.
function tryPlacements(p, grid, index, isRow, placements, ctx) {
  const { width: W, height: H } = p;
  let survivors = null;
  let settled = 0;
  for (const pl of placements) {
    if (ctx.work > ctx.limit) return { status: 'stuck', settled };
    const g = grid.slice();
    const rd = new Uint8Array(H);
    const cd = new Uint8Array(W);
    if (isRow) {
      for (let x = 0; x < W; x++) g[index * W + x] = pl[x];
      rd[index] = 1;
      cd.fill(1);
    } else {
      for (let y = 0; y < H; y++) g[y * W + index] = pl[y];
      cd[index] = 1;
      rd.fill(1);
    }
    const status = propagate(p, g, ctx, rd, cd);
    if (status === 'solved') {
      grid.set(g);
      return { status: 'solved', settled };
    }
    if (status === 'contradiction') continue;
    if (!survivors) {
      survivors = g;
    } else {
      for (let i = 0; i < g.length; i++) {
        if (survivors[i] !== g[i]) survivors[i] = UNKNOWN;
      }
    }
  }
  if (!survivors) return { status: 'contradiction', settled };
  const before = countUnknown(grid);
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN && survivors[i] !== UNKNOWN) grid[i] = survivors[i];
  }
  settled = before - countUnknown(grid);
  if (settled > 0) {
    const s = propagate(p, grid, ctx);
    if (s !== 'stuck') return { status: s, settled };
  }
  return { status: 'stuck', settled };
}

// Settle a grid: propagate, then alternate line-placement probing and
// single-cell probing until a full round moves nothing. Probing runs at the
// root (where it converges the medium puzzles) and, deeper in the search,
// only once the grid has narrowed enough for it to be cheap: a full probing
// pass over thousands of unknowns costs more than the search nodes it would
// save. A round that settles almost nothing stops the probing; the budget
// itself is the other cap.
function settle(p, grid, ctx, depth, rowDirty, colDirty) {
  // The root's probing is the one phase that can eat the whole budget in a
  // single pass: cap it below the budget, keeping a reserve for the search
  // that follows. Deeper nodes settle cheaply, so they may use it all.
  ctx.limit = depth === 0 ? ctx.budget - Math.max(500, ctx.budget >> 5) : ctx.budget;
  let status = propagate(p, grid, ctx, rowDirty, colDirty);
  if (status !== 'stuck') return status;
  for (let round = 0; round < 40; round++) {
    if (ctx.work > ctx.limit) return 'stuck';
    const before = countUnknown(grid);
    const allowProbe = depth === 0 || before <= 400;
    if (!allowProbe) return 'stuck';
    // Line-placement probing is the expensive half of a round (each placement
    // is a full propagation): run it only in the endgame, where few unknowns
    // are left and it is cheap. The root's heavy lifting is the cell probing.
    let afterLine = before;
    if (before <= 400) {
      const lp = lineProbePass(p, grid, ctx, 24);
      if (lp.status !== 'stuck') return lp.status;
      afterLine = countUnknown(grid);
    }
    const cp = cellProbePass(p, grid, ctx);
    if (cp.status !== 'stuck') return cp.status;
    const afterCell = countUnknown(grid);
    if (afterCell === 0) return verify(p, grid) ? 'solved' : 'contradiction';
    // Stop when a whole round settles almost nothing: deeper probing will
    // not pay for itself; leave the rest to the search.
    if (before - afterCell < Math.max(4, before >> 7)) {
      if (process.env.MAKEFUN_DEBUG) {
        console.error(`  settle round ${round}: ${before} -> ${afterCell} (line ${before - afterLine}, cell ${afterLine - afterCell}), stopping`);
      }
      return 'stuck';
    }
    if (process.env.MAKEFUN_DEBUG) {
      console.error(`  settle round ${round}: ${before} -> ${afterCell} work=${ctx.work}`);
    }
  }
  return 'stuck';
}

// ---------------------------------------------------------------- search
// The most constrained line: smallest placement count above 1, plus the
// per-cell fill ratios of that line for balanced cell branching.
function bestLine(p, grid) {
  const { width: W, height: H, rows, cols } = p;
  const line = new Int8Array(Math.max(W, H));
  let best = null;
  const consider = (isRow, index, cells, clue) => {
    let unknown = 0;
    for (let i = 0; i < cells; i++) {
      line[i] = grid[isRow ? index * W + i : i * W + index];
      if (line[i] === UNKNOWN) unknown++;
    }
    if (unknown === 0) return;
    const { total, fill } = countLine(line.subarray(0, cells), clue, 100000);
    if (total <= 1) return;
    if (!best || total < best.total) {
      best = { isRow, index, total, fill: Float64Array.from(fill.subarray(0, cells)), cells };
    }
  };
  for (let y = 0; y < H; y++) consider(true, y, W, rows[y]);
  for (let x = 0; x < W; x++) consider(false, x, H, cols[x]);
  return best;
}

// Depth-first search with settling at every node. Returns a solved grid or
// null (budget spent). rd/cd name the lines that changed since the parent's
// settle, so the first propagation is incremental.
function search(p, grid, ctx, depth, rd, cd) {
  const status = settle(p, grid, ctx, depth, rd, cd);
  if (status === 'solved') return grid;
  if (status !== 'stuck' || ctx.work > ctx.budget) return null;
  ctx.nodes++;
  const bl = bestLine(p, grid);
  if (!bl) return null;
  if (process.env.MAKEFUN_DEBUG && depth === 0) {
    console.error(`  root branch: ${bl.isRow ? 'row' : 'col'} ${bl.index} placements=${bl.total} unknowns=${countUnknown(grid)}`);
  }
  const { width: W, height: H } = p;
  if (bl.total <= 64) {
    // Branch over every placement of the most constrained line.
    const line = new Int8Array(bl.cells);
    for (let i = 0; i < bl.cells; i++) {
      line[i] = grid[bl.isRow ? bl.index * W + i : i * W + bl.index];
    }
    const clue = bl.isRow ? p.rows[bl.index] : p.cols[bl.index];
    const placements = enumPlacements(line, clue, 64);
    for (const pl of placements) {
      if (ctx.work > ctx.budget) return null;
      const g = grid.slice();
      const nrd = new Uint8Array(H);
      const ncd = new Uint8Array(W);
      if (bl.isRow) {
        for (let x = 0; x < W; x++) g[bl.index * W + x] = pl[x];
        nrd[bl.index] = 1;
        ncd.fill(1);
      } else {
        for (let y = 0; y < H; y++) g[y * W + bl.index] = pl[y];
        ncd[bl.index] = 1;
        nrd.fill(1);
      }
      const found = search(p, g, ctx, depth + 1, nrd, ncd);
      if (found) return found;
    }
    return null;
  }
  // Too many placements: branch on the most balanced unknown cell of that
  // line (fill ratio closest to one half), majority value first.
  let cell = -1;
  let bestScore = Infinity;
  let firstVal = FILLED;
  for (let i = 0; i < bl.cells; i++) {
    if (grid[bl.isRow ? bl.index * W + i : i * W + bl.index] !== UNKNOWN) continue;
    const ratio = bl.fill[i] / bl.total;
    const score = Math.abs(ratio - 0.5);
    if (score < bestScore) {
      bestScore = score;
      cell = bl.isRow ? bl.index * W + i : i * W + bl.index;
      firstVal = ratio >= 0.5 ? FILLED : EMPTY;
    }
  }
  if (cell < 0) return null;
  for (const value of [firstVal, firstVal === FILLED ? EMPTY : FILLED]) {
    if (ctx.work > ctx.budget) return null;
    const g = grid.slice();
    g[cell] = value;
    const nrd = new Uint8Array(H);
    const ncd = new Uint8Array(W);
    nrd[(cell / W) | 0] = 1;
    ncd[cell % W] = 1;
    const found = search(p, g, ctx, depth + 1, nrd, ncd);
    if (found) return found;
  }
  return null;
}

// ---------------------------------------------------------------- driver
const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budget in line solves, shared across the whole set. A puzzle's share
// scales with its cell count. Budgets are work, never the clock, so two runs
// on the same set are byte-identical.
const TOTAL_BUDGET = 1000000;

function solveOne(p) {
  const cells = p.width * p.height;
  const grid = new Int8Array(cells);
  const ctx = {
    work: 0,
    // A puzzle's share scales with its cell count, but the largest puzzles
    // burn their whole share without solving (even five times the share did
    // not crack one): cap a single puzzle so the set's wall stays well
    // inside the 60 s budget on a slower sandbox. The medium puzzles that
    // do solve sit far below the cap.
    budget: Math.min(
      Math.max(20000, Math.floor((TOTAL_BUDGET * cells) / 22000)),
      120000,
    ),
    limit: 0,
    nodes: 0,
  };
  ctx.limit = ctx.budget;
  const found = search(p, grid, ctx, 0, undefined, undefined);
  const solved = found !== null;
  if (process.env.MAKEFUN_DEBUG) {
    console.error(
      `${p.width}x${p.height} nodes=${ctx.nodes} work=${ctx.work} solved=${solved}`,
    );
  }
  return { grid: found ?? grid, solved, work: ctx.work };
}

for (const id of readdirSync(INPUT).sort()) {
  const p = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solveOne(p);
  const lines = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), lines.join('\n') + '\n');
  if (process.env.MAKEFUN_VERBOSE) console.error(id, 'done');
}
