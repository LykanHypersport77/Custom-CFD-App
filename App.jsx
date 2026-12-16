import React, { useState, useEffect, useRef, useMemo, useCallback } from 'react';
import * as THREE from 'three';
import {
  Wind, Play, Cpu, Layers, Terminal, FileCode, Sparkles, Activity, Gauge, Compass, Upload,
  Check, Copy, RefreshCw, Send, Sliders, Box, FileText, Download, X, AlertCircle, Loader,
  Scale, ClipboardCheck, Crosshair, Plus, Trash2, Plane, Mail
} from 'lucide-react';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, ReferenceLine, Legend,
  ComposedChart, Scatter
} from 'recharts';

// AeroFlow MCP Studio — upload-driven external aerodynamics viewer.
// Physics: geometry-derived vortex-lattice lift + empirical drag build-up (fast estimate),
// streamlines traced through a Biot–Savart vortex field with signed-distance wall tangency.
// For real CFD, run the generated PyFluent / FastMCP script.

// ============================================================================
// 1. CORE ENGINE — FILE PARSERS, AUTO-ORIENTATION, VOXEL SDF, VORTEX LATTICE
//    (pure JavaScript — no three.js dependency in this section)
// ============================================================================
const DISPLAY_SIZE = 4.0; // longest model dimension in scene units
const UNIT_SCALE = { m: 1, cm: 0.01, mm: 0.001, in: 0.0254, ft: 0.3048 };
const UNIT_LABELS = { m: 'Meters', cm: 'Centimeters', mm: 'Millimeters', in: 'Inches', ft: 'Feet' };

function guessUnits(maxDimRaw) {
  if (maxDimRaw > 300) return 'mm';
  if (maxDimRaw > 90) return 'cm';
  return 'm';
}

// ---------------------------------------------------------------------------
// 1A. PARSERS — every parser returns a flat, non-indexed triangle soup
// ---------------------------------------------------------------------------
function parseSTL(buffer) {
  const dv = new DataView(buffer);
  if (buffer.byteLength >= 84) {
    const n = dv.getUint32(80, true);
    const expected = 84 + n * 50;
    if (n > 0 && expected <= buffer.byteLength && buffer.byteLength - expected < 4096) {
      const pos = new Float32Array(n * 9);
      let o = 84 + 12;
      let k = 0;
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < 9; j++) pos[k++] = dv.getFloat32(o + j * 4, true);
        o += 50;
      }
      return { positions: pos, format: 'Binary STL' };
    }
  }
  const text = new TextDecoder('utf-8').decode(buffer);
  const re = /vertex\s+([^\s]+)\s+([^\s]+)\s+([^\s]+)/g;
  const arr = [];
  let m;
  while ((m = re.exec(text)) !== null) arr.push(+m[1], +m[2], +m[3]);
  const usable = Math.floor(arr.length / 9) * 9;
  if (usable < 9) throw new Error('No triangles found in this STL file.');
  return { positions: Float32Array.from(arr.length === usable ? arr : arr.slice(0, usable)), format: 'ASCII STL' };
}

function parseOBJ(text) {
  const verts = [];
  const out = [];
  const lines = text.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const c0 = line.charCodeAt(0);
    if (c0 !== 118 && c0 !== 102) continue; // 'v' or 'f'
    if (line.startsWith('v ')) {
      const p = line.trim().split(/\s+/);
      verts.push(+p[1], +p[2], +p[3]);
    } else if (line.startsWith('f ')) {
      const p = line.trim().split(/\s+/);
      const idx = [];
      const nv = verts.length / 3;
      for (let k = 1; k < p.length; k++) {
        const v = parseInt(p[k], 10);
        if (Number.isFinite(v)) idx.push(v < 0 ? nv + v : v - 1);
      }
      for (let k = 1; k < idx.length - 1; k++) {
        const a = idx[0] * 3, b = idx[k] * 3, c = idx[k + 1] * 3;
        if (c + 2 < verts.length + 3 && a >= 0 && b >= 0 && c >= 0) {
          out.push(verts[a], verts[a + 1], verts[a + 2], verts[b], verts[b + 1], verts[b + 2], verts[c], verts[c + 1], verts[c + 2]);
        }
      }
    }
  }
  if (out.length < 9) throw new Error('No faces found in this OBJ file.');
  return { positions: Float32Array.from(out), format: 'Wavefront OBJ' };
}

function parsePLY(buffer) {
  const bytes = new Uint8Array(buffer);
  let headerEnd = -1;
  const scanLen = Math.min(bytes.length, 65536);
  const headText = new TextDecoder('ascii').decode(bytes.subarray(0, scanLen));
  const endIdx = headText.indexOf('end_header');
  if (endIdx < 0) throw new Error('Invalid PLY header.');
  headerEnd = endIdx + 'end_header'.length;
  while (headerEnd < bytes.length && (bytes[headerEnd] === 13 || bytes[headerEnd] === 10)) {
    headerEnd++;
    if (bytes[headerEnd - 1] === 10) break;
  }
  const header = headText.slice(0, endIdx).split(/\r?\n/);
  let format = 'ascii';
  const elements = [];
  for (const raw of header) {
    const t = raw.trim().split(/\s+/);
    if (t[0] === 'format') format = t[1];
    else if (t[0] === 'element') elements.push({ name: t[1], count: parseInt(t[2], 10), props: [] });
    else if (t[0] === 'property' && elements.length) {
      const el = elements[elements.length - 1];
      if (t[1] === 'list') el.props.push({ list: true, countType: t[2], type: t[3], name: t[4] });
      else el.props.push({ list: false, type: t[1], name: t[2] });
    }
  }
  const verts = [];
  const tris = [];
  if (format === 'ascii') {
    const body = new TextDecoder('utf-8').decode(bytes.subarray(headerEnd)).split(/\s+/).filter(Boolean);
    let p = 0;
    for (const el of elements) {
      for (let i = 0; i < el.count; i++) {
        const rec = {};
        for (const pr of el.props) {
          if (pr.list) {
            const n = +body[p++];
            const arr = [];
            for (let k = 0; k < n; k++) arr.push(+body[p++]);
            rec[pr.name] = arr;
          } else rec[pr.name] = +body[p++];
        }
        if (el.name === 'vertex') verts.push(rec.x, rec.y, rec.z);
        else if (el.name === 'face') {
          const f = rec.vertex_indices || rec.vertex_index || [];
          for (let k = 1; k < f.length - 1; k++) tris.push(f[0], f[k], f[k + 1]);
        }
      }
    }
  } else {
    const little = format === 'binary_little_endian';
    const dv = new DataView(buffer);
    let o = headerEnd;
    const size = { char: 1, int8: 1, uchar: 1, uint8: 1, short: 2, int16: 2, ushort: 2, uint16: 2, int: 4, int32: 4, uint: 4, uint32: 4, float: 4, float32: 4, double: 8, float64: 8 };
    const read = (type) => {
      let v;
      switch (type) {
        case 'char': case 'int8': v = dv.getInt8(o); break;
        case 'uchar': case 'uint8': v = dv.getUint8(o); break;
        case 'short': case 'int16': v = dv.getInt16(o, little); break;
        case 'ushort': case 'uint16': v = dv.getUint16(o, little); break;
        case 'int': case 'int32': v = dv.getInt32(o, little); break;
        case 'uint': case 'uint32': v = dv.getUint32(o, little); break;
        case 'double': case 'float64': v = dv.getFloat64(o, little); break;
        default: v = dv.getFloat32(o, little);
      }
      o += size[type] || 4;
      return v;
    };
    for (const el of elements) {
      for (let i = 0; i < el.count; i++) {
        let x = 0, y = 0, z = 0, face = null;
        for (const pr of el.props) {
          if (pr.list) {
            const n = read(pr.countType);
            const arr = new Array(n);
            for (let k = 0; k < n; k++) arr[k] = read(pr.type);
            if (pr.name === 'vertex_indices' || pr.name === 'vertex_index') face = arr;
          } else {
            const v = read(pr.type);
            if (pr.name === 'x') x = v;
            else if (pr.name === 'y') y = v;
            else if (pr.name === 'z') z = v;
          }
        }
        if (el.name === 'vertex') verts.push(x, y, z);
        else if (el.name === 'face' && face) for (let k = 1; k < face.length - 1; k++) tris.push(face[0], face[k], face[k + 1]);
      }
    }
  }
  if (tris.length < 3) throw new Error('PLY file has no faces (point clouds are not supported).');
  const out = new Float32Array(tris.length * 3);
  for (let i = 0; i < tris.length; i++) {
    const v = tris[i] * 3;
    out[i * 3] = verts[v];
    out[i * 3 + 1] = verts[v + 1];
    out[i * 3 + 2] = verts[v + 2];
  }
  return { positions: out, format: `PLY (${format.replace(/_/g, ' ')})` };
}

function parseModelFile(fileName, buffer) {
  const ext = (fileName.split('.').pop() || '').toLowerCase();
  if (ext === 'stl') return parseSTL(buffer);
  if (ext === 'obj') return parseOBJ(new TextDecoder('utf-8').decode(buffer));
  if (ext === 'ply') return parsePLY(buffer);
  if (['step', 'stp', 'iges', 'igs'].includes(ext)) {
    throw new Error('STEP/IGES are B-rep CAD formats that need a CAD kernel to tessellate. Export the model as STL (binary) or OBJ from your CAD tool and upload that instead.');
  }
  throw new Error(`Unsupported file type ".${ext}". Use STL, OBJ or PLY.`);
}

// Drop degenerate / NaN triangles
function sanitizeTriangles(pos) {
  const n = pos.length / 9;
  let bad = 0;
  for (let t = 0; t < n; t++) {
    for (let j = 0; j < 9; j++) if (!Number.isFinite(pos[t * 9 + j])) { bad++; break; }
  }
  if (!bad) return pos;
  const out = new Float32Array((n - bad) * 9);
  let k = 0;
  for (let t = 0; t < n; t++) {
    let ok = true;
    for (let j = 0; j < 9; j++) if (!Number.isFinite(pos[t * 9 + j])) { ok = false; break; }
    if (ok) { out.set(pos.subarray(t * 9, t * 9 + 9), k); k += 9; }
  }
  return out;
}

function computeBBox(pos) {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < pos.length; i += 3) {
    for (let a = 0; a < 3; a++) {
      const v = pos[i + a];
      if (v < min[a]) min[a] = v;
      if (v > max[a]) max[a] = v;
    }
  }
  return { min, max, size: [max[0] - min[0], max[1] - min[1], max[2] - min[2]] };
}

// ---------------------------------------------------------------------------
// 1B. AUTO-ORIENTATION: thin axis → up (Y), mirror-symmetric axis → span (Z),
//     remaining axis → length (X, nose at −X so the wind blows along +X)
// ---------------------------------------------------------------------------
function detectOrientation(pos, bbox) {
  const ext = bbox.size;
  const c = [0, 1, 2].map((a) => 0.5 * (bbox.min[a] + bbox.max[a]));
  const order = [0, 1, 2].sort((p, q) => ext[p] - ext[q]);
  const t = order[0];
  const [a, b] = [order[1], order[2]];
  const nV = pos.length / 3;
  const step = Math.max(1, Math.floor(nV / 300000));

  // Top-projection occupancy for the mirror-symmetry test
  const N = 64;
  const occ = new Uint8Array(N * N);
  for (let i = 0; i < nV; i += step) {
    const ia = Math.min(N - 1, Math.floor(((pos[i * 3 + a] - bbox.min[a]) / Math.max(ext[a], 1e-9)) * N));
    const ib = Math.min(N - 1, Math.floor(((pos[i * 3 + b] - bbox.min[b]) / Math.max(ext[b], 1e-9)) * N));
    occ[ia * N + ib] = 1;
  }
  let tot = 0, ma = 0, mb = 0;
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      if (!occ[i * N + j]) continue;
      tot++;
      if (occ[(N - 1 - i) * N + j]) ma++;
      if (occ[i * N + (N - 1 - j)]) mb++;
    }
  }
  const sa = ma / Math.max(tot, 1);
  const sb = mb / Math.max(tot, 1);
  let span;
  if (sa > sb + 0.03) span = a;
  else if (sb > sa + 0.03) span = b;
  else span = ext[a] >= ext[b] ? a : b;
  const len = span === a ? b : a;

  // Slice along the length axis: vertical extent per slice (a fin marks the tail)
  const S = 24;
  const tMin = new Float64Array(S).fill(Infinity);
  const tMax = new Float64Array(S).fill(-Infinity);
  let wingSum = 0, wingCnt = 0, tipLenSum = 0, tipCnt = 0;
  const halfSpan = 0.5 * ext[span];
  for (let i = 0; i < nV; i += step) {
    const l = pos[i * 3 + len];
    const tv = pos[i * 3 + t];
    const s = Math.abs(pos[i * 3 + span] - c[span]);
    const k = Math.min(S - 1, Math.floor(((l - bbox.min[len]) / Math.max(ext[len], 1e-9)) * S));
    if (tv < tMin[k]) tMin[k] = tv;
    if (tv > tMax[k]) tMax[k] = tv;
    if (s > 0.55 * halfSpan) { wingSum += tv; wingCnt++; }
    if (s > 0.85 * halfSpan) { tipLenSum += l; tipCnt++; }
  }
  const heights = [];
  let finK = -1, finH = -Infinity;
  for (let k = 0; k < S; k++) {
    if (!Number.isFinite(tMin[k])) continue;
    const h = tMax[k] - tMin[k];
    heights.push(h);
    if (h > finH) { finH = h; finK = k; }
  }
  heights.sort((p, q) => p - q);
  const medH = heights.length ? heights[Math.floor(heights.length / 2)] : 0;
  const wingLevel = wingCnt ? wingSum / wingCnt : c[t];

  // Airfoil cue: on the outer wing, max thickness sits at ~25–40 % chord (nearer the nose)
  const B = 6, SL = 16;
  const bl = [], bh = [];
  for (let q = 0; q < B; q++) { bl.push([Infinity, -Infinity]); bh.push({ mn: new Float64Array(SL).fill(Infinity), mx: new Float64Array(SL).fill(-Infinity) }); }
  const sBin = (s) => Math.floor(((s / halfSpan - 0.4) / 0.5) * B);
  for (let i = 0; i < nV; i += step) {
    const q = sBin(Math.abs(pos[i * 3 + span] - c[span]));
    if (q < 0 || q >= B) continue;
    const l = pos[i * 3 + len];
    if (l < bl[q][0]) bl[q][0] = l;
    if (l > bl[q][1]) bl[q][1] = l;
  }
  for (let i = 0; i < nV; i += step) {
    const q = sBin(Math.abs(pos[i * 3 + span] - c[span]));
    if (q < 0 || q >= B || !(bl[q][1] > bl[q][0])) continue;
    const j = Math.min(SL - 1, Math.floor(((pos[i * 3 + len] - bl[q][0]) / (bl[q][1] - bl[q][0])) * SL));
    const tv = pos[i * 3 + t];
    if (tv < bh[q].mn[j]) bh[q].mn[j] = tv;
    if (tv > bh[q].mx[j]) bh[q].mx[j] = tv;
  }
  let fSum = 0, fCnt = 0;
  for (let q = 0; q < B; q++) {
    let best = -1, bestH = -Infinity;
    for (let j = 0; j < SL; j++) {
      const hgt = bh[q].mx[j] - bh[q].mn[j];
      if (Number.isFinite(hgt) && hgt > bestH) { bestH = hgt; best = j; }
    }
    if (best >= 0) { fSum += (best + 0.5) / SL; fCnt++; }
  }
  const fThick = fCnt ? fSum / fCnt : 0.5;

  let tailSign = 1; // +1 → tail toward +len
  let upSign = 1;
  const hasFin = finK >= 0 && finH > 1.8 * medH && (finK < S * 0.3 || finK > S * 0.7);
  if (hasFin) {
    tailSign = finK > S / 2 ? 1 : -1;
    upSign = tMax[finK] - wingLevel >= wingLevel - tMin[finK] ? 1 : -1;
  } else if (fCnt >= 2 && Math.abs(fThick - 0.5) > 0.06) {
    tailSign = fThick < 0.5 ? 1 : -1;
  } else if (tipCnt) {
    tailSign = tipLenSum / tipCnt >= c[len] ? 1 : -1; // swept-back tips sit aft
  }

  const ex = [0, 0, 0]; ex[len] = tailSign;
  const ey = [0, 0, 0]; ey[t] = upSign;
  const ez = [ex[1] * ey[2] - ex[2] * ey[1], ex[2] * ey[0] - ex[0] * ey[2], ex[0] * ey[1] - ex[1] * ey[0]];
  return { R: [ex, ey, ez], center: c, info: { spanAxis: 'XYZ'[span], upAxis: 'XYZ'[t], lengthAxis: 'XYZ'[len], hasFin, symmetry: Math.max(sa, sb) } };
}

// Transform raw positions into the body frame (display units, centered)
function toBodyFrame(pos, R, center, scale) {
  const out = new Float32Array(pos.length);
  for (let i = 0; i < pos.length; i += 3) {
    const x = pos[i] - center[0], y = pos[i + 1] - center[1], z = pos[i + 2] - center[2];
    out[i] = (R[0][0] * x + R[0][1] * y + R[0][2] * z) * scale;
    out[i + 1] = (R[1][0] * x + R[1][1] * y + R[1][2] * z) * scale;
    out[i + 2] = (R[2][0] * x + R[2][1] * y + R[2][2] * z) * scale;
  }
  // re-center on bbox
  const bb = computeBBox(out);
  const cx = 0.5 * (bb.min[0] + bb.max[0]), cy = 0.5 * (bb.min[1] + bb.max[1]), cz = 0.5 * (bb.min[2] + bb.max[2]);
  for (let i = 0; i < out.length; i += 3) { out[i] -= cx; out[i + 1] -= cy; out[i + 2] -= cz; }
  return out;
}

// 90° / 180° re-orientation in the body frame (user "Align" buttons)
function rotateBody(pos, axis, quarterTurns) {
  const q = ((quarterTurns % 4) + 4) % 4;
  const out = new Float32Array(pos.length);
  const cs = [1, 0, -1, 0][q], sn = [0, 1, 0, -1][q];
  for (let i = 0; i < pos.length; i += 3) {
    const x = pos[i], y = pos[i + 1], z = pos[i + 2];
    if (axis === 'x') { out[i] = x; out[i + 1] = cs * y - sn * z; out[i + 2] = sn * y + cs * z; }
    else if (axis === 'y') { out[i] = cs * x + sn * z; out[i + 1] = y; out[i + 2] = -sn * x + cs * z; }
    else { out[i] = cs * x - sn * y; out[i + 1] = sn * x + cs * y; out[i + 2] = z; }
  }
  return out;
}

// Face normals (Int8, normalized) + barycentric coordinates for the wireframe shader
function buildRenderAttributes(pos) {
  const n = pos.length / 9;
  const normals = new Int8Array(pos.length);
  const bary = new Uint8Array(pos.length);
  for (let t = 0; t < n; t++) {
    const o = t * 9;
    const ux = pos[o + 3] - pos[o], uy = pos[o + 4] - pos[o + 1], uz = pos[o + 5] - pos[o + 2];
    const vx = pos[o + 6] - pos[o], vy = pos[o + 7] - pos[o + 1], vz = pos[o + 8] - pos[o + 2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const l = Math.hypot(nx, ny, nz) || 1;
    nx = Math.round((nx / l) * 127); ny = Math.round((ny / l) * 127); nz = Math.round((nz / l) * 127);
    for (let k = 0; k < 3; k++) {
      normals[o + k * 3] = nx; normals[o + k * 3 + 1] = ny; normals[o + k * 3 + 2] = nz;
      bary[o + k * 3 + k] = 255;
    }
  }
  return { normals, bary };
}

// ---------------------------------------------------------------------------
// 1C. VOXELIZATION + SIGNED DISTANCE FIELD (Felzenszwalb exact EDT)
// ---------------------------------------------------------------------------
function edt1d(f, n, d, v, z) {
  let k = 0;
  v[0] = 0; z[0] = -Infinity; z[1] = Infinity;
  for (let q = 1; q < n; q++) {
    let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k--;
      s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k++; v[k] = q; z[k] = s; z[k + 1] = Infinity;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    const dq = q - v[k];
    d[q] = dq * dq + f[v[k]];
  }
}

function edt3d(feature, nx, ny, nz) {
  const BIG = 1e10;
  const N = nx * ny * nz;
  const g = new Float32Array(N);
  for (let i = 0; i < N; i++) g[i] = feature[i] ? 0 : BIG;
  const m = Math.max(nx, ny, nz);
  const f = new Float64Array(m), d = new Float64Array(m), v = new Int32Array(m), z = new Float64Array(m + 1);
  // x
  for (let iz = 0; iz < nz; iz++) for (let iy = 0; iy < ny; iy++) {
    const base = nx * (iy + ny * iz);
    for (let ix = 0; ix < nx; ix++) f[ix] = g[base + ix];
    edt1d(f, nx, d, v, z);
    for (let ix = 0; ix < nx; ix++) g[base + ix] = d[ix];
  }
  // y
  for (let iz = 0; iz < nz; iz++) for (let ix = 0; ix < nx; ix++) {
    for (let iy = 0; iy < ny; iy++) f[iy] = g[ix + nx * (iy + ny * iz)];
    edt1d(f, ny, d, v, z);
    for (let iy = 0; iy < ny; iy++) g[ix + nx * (iy + ny * iz)] = d[iy];
  }
  // z
  for (let iy = 0; iy < ny; iy++) for (let ix = 0; ix < nx; ix++) {
    for (let iz = 0; iz < nz; iz++) f[iz] = g[ix + nx * (iy + ny * iz)];
    edt1d(f, nz, d, v, z);
    for (let iz = 0; iz < nz; iz++) g[ix + nx * (iy + ny * iz)] = d[iz];
  }
  return g;
}

function buildVoxelSDF(pos, bbox, targetRes = 150) {
  const maxDim = Math.max(...bbox.size);
  const pad = 0.1 * maxDim;
  const h = (maxDim + 2 * pad) / targetRes;
  const origin = bbox.min.map((m) => m - pad);
  const nx = Math.ceil((bbox.size[0] + 2 * pad) / h) + 1;
  const ny = Math.ceil((bbox.size[1] + 2 * pad) / h) + 1;
  const nz = Math.ceil((bbox.size[2] + 2 * pad) / h) + 1;
  const N = nx * ny * nz;
  const surf = new Uint8Array(N);
  const inv = 1 / h;
  const mark = (x, y, z) => {
    const ix = Math.floor((x - origin[0]) * inv), iy = Math.floor((y - origin[1]) * inv), iz = Math.floor((z - origin[2]) * inv);
    if (ix >= 0 && iy >= 0 && iz >= 0 && ix < nx && iy < ny && iz < nz) surf[ix + nx * (iy + ny * iz)] = 1;
  };
  const nT = pos.length / 9;
  let wetArea = 0;
  for (let t = 0; t < nT; t++) {
    const o = t * 9;
    const ax = pos[o], ay = pos[o + 1], az = pos[o + 2];
    const ux = pos[o + 3] - ax, uy = pos[o + 4] - ay, uz = pos[o + 5] - az;
    const vx = pos[o + 6] - ax, vy = pos[o + 7] - ay, vz = pos[o + 8] - az;
    const cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
    wetArea += 0.5 * Math.sqrt(cx * cx + cy * cy + cz * cz);
    const e = Math.sqrt(Math.max(ux * ux + uy * uy + uz * uz, vx * vx + vy * vy + vz * vz, (ux - vx) ** 2 + (uy - vy) ** 2 + (uz - vz) ** 2));
    if (e < 0.5 * h) {
      mark(ax, ay, az); mark(ax + ux, ay + uy, az + uz); mark(ax + vx, ay + vy, az + vz);
    } else {
      const s = Math.min(400, Math.ceil(e / (0.35 * h)));
      for (let i = 0; i <= s; i++) for (let j = 0; j <= s - i; j++) {
        const a = i / s, b = j / s;
        mark(ax + ux * a + vx * b, ay + uy * a + vy * b, az + uz * a + vz * b);
      }
    }
  }
  // Flood-fill the exterior from the domain boundary
  const ext = new Uint8Array(N);
  const queue = new Int32Array(N);
  let head = 0, tail = 0;
  const push = (i) => { if (!surf[i] && !ext[i]) { ext[i] = 1; queue[tail++] = i; } };
  for (let iz = 0; iz < nz; iz++) for (let iy = 0; iy < ny; iy++) for (let ix = 0; ix < nx; ix++) {
    if (ix === 0 || iy === 0 || iz === 0 || ix === nx - 1 || iy === ny - 1 || iz === nz - 1) push(ix + nx * (iy + ny * iz));
  }
  const sxy = nx * ny;
  while (head < tail) {
    const i = queue[head++];
    const ix = i % nx, iy = Math.floor(i / nx) % ny, iz = Math.floor(i / sxy);
    if (ix > 0) push(i - 1);
    if (ix < nx - 1) push(i + 1);
    if (iy > 0) push(i - nx);
    if (iy < ny - 1) push(i + nx);
    if (iz > 0) push(i - sxy);
    if (iz < nz - 1) push(i + sxy);
  }
  const solid = new Uint8Array(N);
  let solidCount = 0;
  for (let i = 0; i < N; i++) if (!ext[i]) { solid[i] = 1; solidCount++; }
  const dOut = edt3d(solid, nx, ny, nz);
  const dIn = edt3d(ext, nx, ny, nz);
  const sdf = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    sdf[i] = solid[i] ? -(Math.sqrt(dIn[i]) - 0.5) * h : (Math.sqrt(dOut[i]) - 0.5) * h;
  }
  const g = { nx, ny, nz, h, origin, sdf };
  // Wetted area = outer skin only: skip internal parts and faces buried inside overlapping CAD bodies
  let skinArea = 0;
  for (let t = 0; t < nT; t++) {
    const o = t * 9;
    const cx = (pos[o] + pos[o + 3] + pos[o + 6]) / 3, cy = (pos[o + 1] + pos[o + 4] + pos[o + 7]) / 3, cz = (pos[o + 2] + pos[o + 5] + pos[o + 8]) / 3;
    if (sampleSDF(g, cx, cy, cz) > -0.9 * h) {
      const ux = pos[o + 3] - pos[o], uy = pos[o + 4] - pos[o + 1], uz = pos[o + 5] - pos[o + 2];
      const vx = pos[o + 6] - pos[o], vy = pos[o + 7] - pos[o + 1], vz = pos[o + 8] - pos[o + 2];
      skinArea += 0.5 * Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
    }
  }
  return { nx, ny, nz, h, origin, sdf, solid, wetArea: skinArea, rawArea: wetArea, volume: solidCount * h * h * h };
}

function sampleSDF(g, x, y, z) {
  const fx = (x - g.origin[0]) / g.h - 0.5, fy = (y - g.origin[1]) / g.h - 0.5, fz = (z - g.origin[2]) / g.h - 0.5;
  if (fx < 0 || fy < 0 || fz < 0 || fx >= g.nx - 1 || fy >= g.ny - 1 || fz >= g.nz - 1) return 1e3;
  const ix = Math.floor(fx), iy = Math.floor(fy), iz = Math.floor(fz);
  const tx = fx - ix, ty = fy - iy, tz = fz - iz;
  const nx = g.nx, sxy = g.nx * g.ny, s = g.sdf;
  const i0 = ix + nx * iy + sxy * iz;
  const c00 = s[i0] * (1 - tx) + s[i0 + 1] * tx;
  const c10 = s[i0 + nx] * (1 - tx) + s[i0 + nx + 1] * tx;
  const c01 = s[i0 + sxy] * (1 - tx) + s[i0 + sxy + 1] * tx;
  const c11 = s[i0 + sxy + nx] * (1 - tx) + s[i0 + sxy + nx + 1] * tx;
  return (c00 * (1 - ty) + c10 * ty) * (1 - tz) + (c01 * (1 - ty) + c11 * ty) * tz;
}

// ---------------------------------------------------------------------------
// 1D. BIOT–SAVART KERNELS (unit-strength vortex segments with smoothed core)
// ---------------------------------------------------------------------------
const INV4PI = 1 / (4 * Math.PI);
function segInduced(px, py, pz, ax, ay, az, bx, by, bz, rc2, out, G) {
  const r1x = px - ax, r1y = py - ay, r1z = pz - az;
  const r2x = px - bx, r2y = py - by, r2z = pz - bz;
  const cx = r1y * r2z - r1z * r2y, cy = r1z * r2x - r1x * r2z, cz = r1x * r2y - r1y * r2x;
  const r0x = bx - ax, r0y = by - ay, r0z = bz - az;
  const r0sq = r0x * r0x + r0y * r0y + r0z * r0z;
  const den = cx * cx + cy * cy + cz * cz + rc2 * r0sq;
  const r1n = Math.sqrt(r1x * r1x + r1y * r1y + r1z * r1z), r2n = Math.sqrt(r2x * r2x + r2y * r2y + r2z * r2z);
  if (den < 1e-14 || r1n < 1e-9 || r2n < 1e-9) return;
  const k = (G * INV4PI * ((r0x * r1x + r0y * r1y + r0z * r1z) / r1n - (r0x * r2x + r0y * r2y + r0z * r2z) / r2n)) / den;
  out[0] += k * cx; out[1] += k * cy; out[2] += k * cz;
}
// Semi-infinite vortex starting at A and running to infinity along unit vector u
function semiInduced(px, py, pz, ax, ay, az, ux, uy, uz, rc2, out, G) {
  const r1x = px - ax, r1y = py - ay, r1z = pz - az;
  const r1n = Math.sqrt(r1x * r1x + r1y * r1y + r1z * r1z);
  if (r1n < 1e-9) return;
  const cx = r1y * uz - r1z * uy, cy = r1z * ux - r1x * uz, cz = r1x * uy - r1y * ux;
  const den = cx * cx + cy * cy + cz * cz + rc2;
  if (den < 1e-14) return;
  const k = (-G * INV4PI * (1 + (ux * r1x + uy * r1y + uz * r1z) / r1n)) / den;
  out[0] += k * cx; out[1] += k * cy; out[2] += k * cz;
}
// Horseshoe: from +∞ into A, A→B (bound), B → +∞ along u
function horseshoeInduced(px, py, pz, ax, ay, az, bx, by, bz, ux, uy, uz, rcB2, rcT2, out, G) {
  semiInduced(px, py, pz, ax, ay, az, ux, uy, uz, rcT2, out, -G);
  segInduced(px, py, pz, ax, ay, az, bx, by, bz, rcB2, out, G);
  semiInduced(px, py, pz, bx, by, bz, ux, uy, uz, rcT2, out, G);
}

function luSolve(A, n, rhsList) {
  const piv = new Int32Array(n);
  for (let i = 0; i < n; i++) piv[i] = i;
  for (let k = 0; k < n; k++) {
    let p = k, maxv = Math.abs(A[k * n + k]);
    for (let i = k + 1; i < n; i++) { const v = Math.abs(A[i * n + k]); if (v > maxv) { maxv = v; p = i; } }
    if (maxv < 1e-14) { A[k * n + k] = 1e-14; }
    if (p !== k) {
      for (let j = 0; j < n; j++) { const tmp = A[k * n + j]; A[k * n + j] = A[p * n + j]; A[p * n + j] = tmp; }
      const tp = piv[k]; piv[k] = piv[p]; piv[p] = tp;
    }
    const akk = A[k * n + k];
    for (let i = k + 1; i < n; i++) {
      const f = (A[i * n + k] /= akk);
      if (f === 0) continue;
      const ri = i * n, rk = k * n;
      for (let j = k + 1; j < n; j++) A[ri + j] -= f * A[rk + j];
    }
  }
  return rhsList.map((rhs) => {
    const x = new Float64Array(n);
    for (let i = 0; i < n; i++) x[i] = rhs[piv[i]];
    for (let i = 0; i < n; i++) { let s = x[i]; for (let j = 0; j < i; j++) s -= A[i * n + j] * x[j]; x[i] = s; }
    for (let i = n - 1; i >= 0; i--) { let s = x[i]; for (let j = i + 1; j < n; j++) s -= A[i * n + j] * x[j]; x[i] = s / A[i * n + i]; }
    return x;
  });
}

// ---------------------------------------------------------------------------
// 1E. FULL GEOMETRY ANALYSIS: planform stations, reference wing, VLM solve
// ---------------------------------------------------------------------------
function analyzeGeometry(pos, onStage) {
  const t0 = Date.now();
  const bbox = computeBBox(pos);
  onStage && onStage('Voxelizing surface & building signed-distance field…');
  const grid = buildVoxelSDF(pos, bbox);
  const { nx, ny, nz, h, origin, solid } = grid;

  // Column (x,z) data: occupancy + precise upper/lower surface from vertices
  const colTop = new Float32Array(nx * nz).fill(-Infinity);
  const colBot = new Float32Array(nx * nz).fill(Infinity);
  const colOcc = new Uint8Array(nx * nz);
  for (let iz = 0; iz < nz; iz++) for (let ix = 0; ix < nx; ix++) {
    for (let iy = 0; iy < ny; iy++) {
      if (solid[ix + nx * (iy + ny * iz)]) {
        const c = ix + nx * iz;
        colOcc[c] = 1;
        const yv = origin[1] + (iy + 0.5) * h;
        if (yv + 0.5 * h > colTop[c]) colTop[c] = yv + 0.5 * h;
        if (yv - 0.5 * h < colBot[c]) colBot[c] = yv - 0.5 * h;
      }
    }
  }
  const vTop = new Float32Array(nx * nz).fill(-Infinity);
  const vBot = new Float32Array(nx * nz).fill(Infinity);
  for (let i = 0; i < pos.length; i += 3) {
    const ix = Math.floor((pos[i] - origin[0]) / h), iz = Math.floor((pos[i + 2] - origin[2]) / h);
    const c = ix + nx * iz;
    if (pos[i + 1] > vTop[c]) vTop[c] = pos[i + 1];
    if (pos[i + 1] < vBot[c]) vBot[c] = pos[i + 1];
  }
  let projCells = 0;
  for (let c = 0; c < nx * nz; c++) {
    if (Number.isFinite(vTop[c])) { colOcc[c] = 1; colTop[c] = vTop[c]; colBot[c] = vBot[c]; }
    if (colOcc[c]) projCells++;
  }
  const projArea = projCells * h * h;
  // Side-projected (lateral) area and its centroid — used for the directional-stability heuristic
  let sideCells = 0, sideX = 0;
  for (let iy = 0; iy < ny; iy++) for (let ix = 0; ix < nx; ix++) {
    for (let iz = 0; iz < nz; iz++) {
      if (solid[ix + nx * (iy + ny * iz)]) { sideCells++; sideX += origin[0] + (ix + 0.5) * h; break; }
    }
  }
  const sideArea = sideCells * h * h;
  const xSideCentroid = sideCells ? sideX / sideCells : 0.5 * (bbox.min[0] + bbox.max[0]);

  // Spanwise stations
  onStage && onStage('Extracting planform, sweep and thickness…');
  const zMin = bbox.min[2], zMax = bbox.max[2];
  const Ns = 40;
  const dz = (zMax - zMin) / Ns;
  const Lx = bbox.size[0];
  const stations = [];
  for (let k = 0; k < Ns; k++) {
    const z0 = zMin + k * dz, z1 = z0 + dz;
    let iz0 = Math.ceil((z0 - origin[2]) / h - 0.5);
    let iz1 = Math.floor((z1 - origin[2]) / h - 0.5 - 1e-9);
    if (iz1 < iz0) iz0 = iz1 = Math.round((0.5 * (z0 + z1) - origin[2]) / h - 0.5);
    iz0 = Math.max(0, Math.min(nz - 1, iz0));
    iz1 = Math.max(iz0, Math.min(nz - 1, iz1));
    const cnt = iz1 - iz0 + 1;
    const covered = new Uint8Array(nx);
    const yc = new Float32Array(nx);
    const th = new Float32Array(nx);
    for (let ix = 0; ix < nx; ix++) {
      let occ = 0, ys = 0, ts = 0;
      for (let iz = iz0; iz <= iz1; iz++) {
        const c = ix + nx * iz;
        if (colOcc[c]) { occ++; ys += 0.5 * (colTop[c] + colBot[c]); ts += colTop[c] - colBot[c]; }
      }
      if (occ > 0) { yc[ix] = ys / occ; th[ix] = ts / occ; }
      if (occ >= 0.5 * cnt) covered[ix] = 1;
    }
    for (let ix = 1; ix < nx - 1; ix++) if (!covered[ix] && covered[ix - 1] && covered[ix + 1]) covered[ix] = 1;
    const runs = [];
    let s = -1;
    for (let ix = 0; ix <= nx; ix++) {
      const cv = ix < nx && covered[ix];
      if (cv && s < 0) s = ix;
      if (!cv && s >= 0) {
        if (ix - s >= 2) {
          let tmax = 0, ysum = 0;
          for (let q = s; q < ix; q++) { tmax = Math.max(tmax, th[q]); ysum += yc[q]; }
          runs.push({ ixs: s, ixe: ix - 1, xs: origin[0] + s * h, xe: origin[0] + ix * h, tmax, yMean: ysum / (ix - s) });
        }
        s = -1;
      }
    }
    runs.forEach((r) => { r.c = r.xe - r.xs; r.tc = r.tmax / Math.max(r.c, 1e-6); });
    stations.push({ k, z0, z1, zc: 0.5 * (z0 + z1), yc, th, runs });
  }
  const ycAt = (st, x, run) => {
    let f = (x - origin[0]) / h - 0.5;
    if (run) f = Math.max(run.ixs, Math.min(run.ixe, f));
    const i = Math.max(0, Math.min(nx - 2, Math.floor(f)));
    const t = Math.max(0, Math.min(1, f - i));
    return st.yc[i] * (1 - t) + st.yc[i + 1] * t;
  };

  // Reference wing: fit chord & quarter-chord line over 30–90 % semi-span
  const halfB = 0.5 * (zMax - zMin);
  const zMid = 0.5 * (zMax + zMin);
  const fitPts = [];
  for (const st of stations) {
    const eta = Math.abs(st.zc - zMid) / halfB;
    if (eta < 0.3 || eta > 0.9 || !st.runs.length) continue;
    const main = st.runs.reduce((p, q) => (q.c > p.c ? q : p));
    fitPts.push({ s: Math.abs(st.zc - zMid), c: main.c, xqc: main.xs + 0.25 * main.c, tc: main.tc });
  }
  const linfit = (xs, ys) => {
    const n = xs.length;
    const mx = xs.reduce((a, b) => a + b, 0) / n, my = ys.reduce((a, b) => a + b, 0) / n;
    let sxx = 0, sxy = 0;
    for (let i = 0; i < n; i++) { sxx += (xs[i] - mx) ** 2; sxy += (xs[i] - mx) * (ys[i] - my); }
    const b = sxx > 1e-12 ? sxy / sxx : 0;
    return { a: my - b * mx, b };
  };
  let Sref, cMAC, tanSweep = 0, tcAvg = 0.12, c0, c1, xqc0;
  if (fitPts.length >= 3) {
    const cf = linfit(fitPts.map((p) => p.s), fitPts.map((p) => p.c));
    const xf = linfit(fitPts.map((p) => p.s), fitPts.map((p) => p.xqc));
    c0 = Math.max(cf.a, 0.2 * Math.max(...fitPts.map((p) => p.c)));
    c1 = cf.b;
    const cTip = Math.max(0.15 * c0, c0 + c1 * halfB);
    c1 = (cTip - c0) / halfB;
    Sref = 2 * halfB * c0 + c1 * halfB * halfB;
    const intC2 = c0 * c0 * halfB + c0 * c1 * halfB * halfB + (c1 * c1 * halfB ** 3) / 3;
    cMAC = (2 * intC2) / Sref;
    tanSweep = xf.b;
    xqc0 = xf.a;
    tcAvg = fitPts.reduce((a, p) => a + p.tc, 0) / fitPts.length;
  } else {
    Sref = projArea;
    cMAC = projArea / Math.max(2 * halfB, 1e-6);
    c0 = cMAC; c1 = 0; xqc0 = bbox.min[0] + 0.4 * Lx;
  }
  tcAvg = Math.max(0.02, Math.min(0.4, tcAvg));
  const AR = (4 * halfB * halfB) / Sref;
  const lambda = Math.max(0.05, (c0 + c1 * halfB) / c0);
  const sMAC = (halfB / 3) * ((1 + 2 * lambda) / (1 + lambda));
  const xQcMAC = xqc0 + tanSweep * sMAC;
  const xRef = xQcMAC; // CG assumed at 25 % MAC

  // Vortex-lattice panels
  onStage && onStage('Solving vortex lattice on your planform…');
  const panels = [];
  const dxTarget = Lx / 30;
  stations.forEach((st) => {
    st.runs.forEach((run, ri) => {
      const np = Math.max(2, Math.min(6, Math.round(run.c / dxTarget)));
      const dx = run.c / np;
      // A run far thicker than the wing (winglet / fin seen from above) has no meaningful mean line:
      // treat it as a flat lifting strip at the wing's own level instead of a hugely cambered one.
      const finLike = run.tc > Math.max(0.28, 2.5 * tcAvg) && Math.abs(st.zc - zMid) > 0.6 * halfB;
      for (let p = 0; p < np; p++) {
        const xl = run.xs + p * dx, xr = xl + dx;
        let slope = Math.max(-0.35, Math.min(0.35, (ycAt(st, xr, run) - ycAt(st, xl, run)) / dx));
        let y = ycAt(st, xl + 0.5 * dx, run);
        if (finLike) {
          const f = (xl + 0.5 * dx - origin[0]) / h - 0.5;
          const ix = Math.max(0, Math.min(nx - 1, Math.round(f)));
          const bot = st.yc[ix] - 0.5 * st.th[ix];
          slope = 0;
          y = bot + 0.5 * Math.min(st.th[ix], tcAvg * run.c);
        }
        panels.push({ st: st.k, run: ri, xl, xr, dx, xb: xl + 0.25 * dx, xc: xl + 0.75 * dx, y, z0: st.z0, z1: st.z1, zc: st.zc, slope });
      }
    });
  });
  const n = panels.length;
  const A = new Float64Array(n * n);
  const rhsA = new Float64Array(n), rhsC = new Float64Array(n);
  const tmp = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    const P = panels[i];
    const nl = Math.hypot(P.slope, 1);
    const nX = -P.slope / nl, nY = 1 / nl;
    rhsA[i] = -nY; rhsC[i] = -nX;
    for (let j = 0; j < n; j++) {
      const Q = panels[j];
      tmp[0] = tmp[1] = tmp[2] = 0;
      const rc2 = (0.05 * dz) ** 2;
      horseshoeInduced(P.xc, P.y, P.zc, Q.xb, Q.y, Q.z0, Q.xb, Q.y, Q.z1, 1, 0, 0, rc2, rc2, tmp, 1);
      A[i * n + j] = tmp[0] * nX + tmp[1] * nY;
    }
  }
  const [GamA, GamC] = n ? luSolve(A, n, [rhsA, rhsC]) : [new Float64Array(0), new Float64Array(0)];

  // Per-run sectional data (for loads, ΔCp texture & charts)
  const runData = stations.map((st) => st.runs.map((r) => ({ ...r, gA: 0, gC: 0, xbA: 0, xbC: 0 })));
  const GsA = new Float64Array(Ns), GsC = new Float64Array(Ns);
  for (let i = 0; i < n; i++) {
    const P = panels[i];
    const rd = runData[P.st][P.run];
    rd.gA += -GamA[i]; rd.gC += -GamC[i];
    rd.xbA += -GamA[i] * P.xb; rd.xbC += -GamC[i] * P.xb;
    GsA[P.st] += -GamA[i]; GsC[P.st] += -GamC[i];
  }
  runData.forEach((rs) => rs.forEach((r) => {
    r.clA = (2 * r.gA) / r.c; r.clC = (2 * r.gC) / r.c;
  }));

  // Incompressible coefficients per unit sin(α) / cos(α) — referenced to Sref
  let LA = 0, LC = 0, xLA = 0;
  for (let i = 0; i < n; i++) {
    const dZ = panels[i].z1 - panels[i].z0;
    LA += -GamA[i] * dZ; LC += -GamC[i] * dZ; xLA += -GamA[i] * dZ * panels[i].xb;
  }
  const CLa = (2 * LA) / Sref, CLc = (2 * LC) / Sref;
  const xNP = Math.abs(LA) > 1e-12 ? xLA / LA : xRef;
  const zEdges = new Float64Array(Ns + 1);
  for (let e = 0; e <= Ns; e++) zEdges[e] = zMin + e * dz;

  const xLEmac = xQcMAC - 0.25 * cMAC;
  onStage && onStage(`Analysis complete (${n} vortex panels)`);
  return {
    bbox, grid, stations, runData, panels, GamA, GamC, GsA, GsC, zEdges, Ns, dz,
    projArea, wetArea: grid.wetArea, volume: grid.volume, sideArea, xSideCentroid,
    ref: { S: Sref, c: cMAC, b: 2 * halfB, AR, tanSweep, sweepDeg: (Math.atan(tanSweep) * 180) / Math.PI, tc: tcAvg, taper: lambda, xRef, xNP, xLEmac, zMid },
    CLa, CLc, length: Lx, height: bbox.size[1], nPanels: n, ms: Date.now() - t0
  };
}

// Aerodynamic loads at a given α (incompressible VLM, Γ already per unit V∞)
function vlmLoads(an, alphaRad, scale) {
  const sa = Math.sin(alphaRad), ca = Math.cos(alphaRad);
  const { Ns, GsA, GsC, zEdges, dz, panels, GamA, GamC, ref } = an;
  const G = new Float64Array(Ns);
  for (let k = 0; k < Ns; k++) G[k] = scale * (sa * GsA[k] + ca * GsC[k]);
  // Trefftz-plane downwash & induced drag
  const w = new Float64Array(Ns);
  let Di = 0, L = 0;
  for (let k = 0; k < Ns; k++) {
    const zk = 0.5 * (zEdges[k] + zEdges[k + 1]);
    let s = 0;
    for (let e = 0; e <= Ns; e++) {
      const gr = e < Ns ? G[e] : 0, gl = e > 0 ? G[e - 1] : 0;
      s += (gr - gl) / (zk - zEdges[e]);
    }
    w[k] = s / (2 * Math.PI);
    Di += G[k] * w[k] * dz;
    L += G[k] * dz;
  }
  // Pitching moment about xRef & center of pressure
  let M = 0, Lx = 0, Lsum = 0;
  for (let i = 0; i < panels.length; i++) {
    const P = panels[i];
    const g = scale * (sa * GamA[i] + ca * GamC[i]);
    const dZ = P.z1 - P.z0;
    M += g * dZ * ((P.xb - ref.xRef) * ca + P.y * sa);
    Lx += -g * dZ * P.xb;
    Lsum += -g * dZ;
  }
  return {
    G, w,
    CL: (2 * L) / ref.S,
    CDi: Di / ref.S,
    CM: (2 * M) / (ref.S * ref.c),
    xCp: Math.abs(Lsum) > 1e-12 ? Lx / Lsum : ref.xRef
  };
}

// ---------------------------------------------------------------------------
// 1F. ATMOSPHERE + FULL AERODYNAMIC BUILD-UP (VLM + empirical drag)
// ---------------------------------------------------------------------------
function isaAtmosphere(altitude) {
  const T0 = 288.15, P0 = 101325, L = 0.0065, R = 287.058, g0 = 9.80665;
  let T, p;
  if (altitude <= 11000) { T = T0 - L * altitude; p = P0 * Math.pow(T / T0, g0 / (L * R)); }
  else {
    T = 216.65;
    const p11 = P0 * Math.pow(216.65 / T0, g0 / (L * R));
    p = p11 * Math.exp((-g0 * (altitude - 11000)) / (R * T));
  }
  const rho = p / (R * T);
  const a = Math.sqrt(1.4 * R * T);
  const mu = (1.458e-6 * Math.pow(T, 1.5)) / (T + 110.4);
  return { T, p, rho, a, mu };
}

function compressibilityFactor(an, mach) {
  const A = Math.max(0.5, an.ref.AR);
  const tL = an.ref.tanSweep;
  const datcom = (M) => {
    const b2 = Math.max(1 - M * M, 0.1);
    return (2 * Math.PI * A) / (2 + Math.sqrt(4 + ((A * A * b2) / 0.9025) * (1 + (tL * tL) / b2)));
  };
  const sub = datcom(Math.min(mach, 0.95)) / datcom(0);
  if (mach <= 0.95) return sub;
  const clVlm = Math.max(0.5, an.CLa);
  const supAt = (M) => {
    const beta = Math.sqrt(M * M - 1);
    return Math.max(0.35, Math.min(1.6, ((4 / beta) * Math.max(0.3, 1 - 1 / (2 * A * beta))) / clVlm));
  };
  if (mach >= 1.15) return supAt(mach);
  const t = (mach - 0.95) / 0.2;
  return sub * (1 - t) + supAt(1.15) * t;
}

// How far to trust the fast estimate at a given Mach (shown next to the Mach slider,
// on the presets, in the viewport and in the reports)
function methodFidelity(mach) {
  if (mach < 0.3) return { rough: false, tag: 'VLM · incompressible', short: 'Subsonic',
    text: 'Vortex-lattice lift and induced drag with empirical profile drag. This is the method\'s design range.' };
  if (mach < 0.7) return { rough: false, tag: 'VLM + compressibility', short: 'Subsonic',
    text: 'Vortex-lattice with the DATCOM (Prandtl–Glauert-type) lift-slope correction. Reliable while the flow stays fully subsonic.' };
  if (mach < 1.2) return { rough: true, tag: 'Transonic · rough estimate', short: 'Transonic',
    text: 'Linear vortex-lattice with DATCOM compressibility and Korn-equation wave drag. Shocks, shock-induced separation and buffet are not modelled, so treat CL, CD and Cp as rough estimates; use the Fluent setup (density-based) for numbers.' };
  return { rough: true, tag: 'Supersonic · rough estimate', short: 'Supersonic',
    text: 'Linearised supersonic lift slope (4/β with a tip correction) and Sears–Haack/Korn wave drag; the subsonic vortex lattice is only blended in. Not a supersonic panel or shock method, so treat the results as rough estimates; use the Fluent setup for numbers.' };
}

function computeFlightAero(p) {
  const { an, mach, aoa, sideslip, altitude, metersPerUnit, sRefOverride, cRefOverride, targetYPlus, prismLayers, meshDensity } = p;
  const atm = isaAtmosphere(altitude);
  const V = Math.max(mach * atm.a, 1);
  const q = 0.5 * atm.rho * V * V;
  const meshSpecs = {
    coarse: { cells: 680000, surfMax: 0.15, surfMin: 0.008, estMin: 1.2 },
    medium: { cells: 1850000, surfMax: 0.08, surfMin: 0.003, estMin: 2.5 },
    fine: { cells: 4400000, surfMax: 0.04, surfMin: 0.0012, estMin: 5.4 },
    ultra: { cells: 9200000, surfMax: 0.02, surfMin: 0.0005, estMin: 11.0 }
  };
  const meshSpec = meshSpecs[meshDensity] || meshSpecs.medium;
  const totalCells = Math.round(meshSpec.cells * (1 + prismLayers / 25));
  const solverType = mach < 0.3 ? 'Pressure-Based Coupled (Incompressible)' : 'Density-Based Implicit + Energy + Ideal Gas';
  let regimeLabel = 'Subsonic Incompressible';
  if (mach >= 0.3 && mach < 0.75) regimeLabel = 'Subsonic Compressible';
  else if (mach >= 0.75 && mach < 1.2) regimeLabel = 'Transonic';
  else if (mach >= 1.2) regimeLabel = 'Supersonic';

  const mu = metersPerUnit;
  const Sauto = an ? an.ref.S * mu * mu : 1;
  const cAuto = an ? an.ref.c * mu : 1;
  const Sref = sRefOverride > 0 ? sRefOverride : Sauto;
  const cRef = cRefOverride > 0 ? cRefOverride : cAuto;
  const reynolds = (atm.rho * V * Math.max(cRef, 0.01)) / atm.mu;

  const safeRe = Math.max(reynolds, 5e4);
  const cfBL = Math.pow(2.0 * Math.log10(safeRe) - 0.65, -2.3);
  const uTau = Math.sqrt(Math.max((0.5 * atm.rho * V * V * cfBL) / atm.rho, 1e-8));
  const firstLayerHeightM = (targetYPlus * atm.mu) / (atm.rho * uTau);
  const growth = 1.2;
  const totalBLThicknessMm = firstLayerHeightM * ((Math.pow(growth, prismLayers) - 1) / (growth - 1)) * 1000;

  const alpha = (aoa * Math.PI) / 180;
  const beta = (sideslip * Math.PI) / 180;
  const flowVector = [
    Number((Math.cos(alpha) * Math.cos(beta)).toFixed(4)),
    Number(Math.sin(beta).toFixed(4)),
    Number((Math.sin(alpha) * Math.cos(beta)).toFixed(4))
  ];
  const base = {
    temperature: atm.T, pressure: atm.p, density: atm.rho, speedOfSound: atm.a, velocity: V, dynamicPressure: q, mu: atm.mu,
    reynolds, firstLayerHeightM, firstLayerHeightUm: firstLayerHeightM * 1e6, totalBLThicknessMm,
    totalCells, meshSpec, solverType, regimeLabel, flowVector, Sref, cRef, Sauto, cAuto, fidelity: methodFidelity(mach)
  };
  if (!an) return { ...base, hasModel: false };

  const r = Sauto / Sref;
  const fM = compressibilityFactor(an, mach);
  const tc = an.ref.tc;
  const cosL = 1 / Math.sqrt(1 + an.ref.tanSweep * an.ref.tanSweep);

  const evalAt = (aRad) => {
    const lin = vlmLoads(an, aRad, fM);
    const CLaEff = Math.max(0.3, fM * an.CLa);
    const alpha0 = -Math.atan2(an.CLc, an.CLa);
    const clmax2d = Math.min(1.75, 1.05 + 3.2 * tc);
    let CLmax = 0.88 * clmax2d * cosL * Math.max(0.5, 1 - 0.55 * Math.max(0, mach - 0.25));
    let aStall = alpha0 + CLmax / CLaEff;
    if (an.ref.AR < 3) aStall = Math.max(aStall, (22 * Math.PI) / 180);
    aStall = Math.min(aStall, (30 * Math.PI) / 180);
    const aStallNeg = alpha0 - (0.8 * CLmax) / CLaEff;
    const w = (1.3 * Math.PI) / 180;
    const sig = 1 / (1 + Math.exp(-(aRad - aStall) / w)) + 1 / (1 + Math.exp(-(aStallNeg - aRad) / w));
    const CLfp = 0.95 * Math.sin(2 * aRad);
    const CLauto = (1 - sig) * lin.CL + sig * CLfp;
    const ratio = Math.abs(lin.CL) > 1e-6 ? CLauto / lin.CL : 1;
    let CDiAuto = lin.CDi * ratio * ratio;
    const CL = CLauto * r * Math.cos(beta);

    // Parasite (skin friction + form) from the real wetted area
    const cfTurb = 0.455 / Math.pow(Math.log10(safeRe), 2.58) / Math.pow(1 + 0.144 * mach * mach, 0.65);
    const FF = 1 + 2 * tc + 100 * Math.pow(tc, 4);
    const Swet = an.wetArea * mu * mu;
    const CD0 = 1.05 * cfTurb * FF * (Swet / Sref) + 0.045 * Math.sin(beta) ** 2;
    let CDi = CDiAuto * r;
    // Wave drag (Korn + Sears-Haack)
    const Mdd = 0.87 / cosL - tc / (cosL * cosL) - Math.abs(CL) / (10 * cosL ** 3);
    const Mcr = Mdd - 0.1077;
    const korn = (M) => (M > Mcr ? Math.min(0.05, 20 * Math.pow(M - Mcr, 4)) : 0);
    const volM3 = an.volume * mu ** 3;
    const lenM = an.length * mu;
    // Sears-Haack volume wave drag with an empirical E_WD ≈ 1.8 (independent of M above M≈1.2)
    const supWave = () => Math.min(0.08, (1.8 * 128 * volM3 * volM3) / (Math.PI * lenM ** 4 * Sref));
    let CDw = 0;
    if (mach <= 1) CDw = korn(mach);
    else if (mach >= 1.2) {
      CDw = supWave();
      CDi = Math.max(CDi, (CL * CL * Math.sqrt(mach * mach - 1)) / 4);
    } else {
      const t = (mach - 1) / 0.2;
      CDw = korn(1) * (1 - t) + supWave() * t;
    }
    CDw = Math.min(CDw, 0.12);
    const preStall = Math.max(0, Math.abs(aRad) / Math.max(aStall, 0.05) - 0.8);
    const CDsep = sig * 1.5 * Math.sin(aRad) ** 2 + 0.06 * preStall * preStall;
    const CD = CD0 + CDi + CDw + CDsep;
    const CMauto = (1 - sig) * lin.CM + sig * (lin.CM - 0.18 * Math.sin(aRad));
    const CM = CMauto * ((an.ref.S * an.ref.c * mu ** 3) / (Sref * cRef));
    return { CL, CD, CD0, CDi, CDw, CDsep, CM, lin, sig, aStall, CLmax, LD: CD > 1e-6 ? CL / CD : 0 };
  };

  const cur = evalAt(alpha);
  const liftN = q * Sref * cur.CL;
  const dragN = q * Sref * cur.CD;
  const sideForceN = -q * Sref * 0.5 * beta;
  const parasite = cur.CD0 + cur.CDsep;
  const pct = (v) => Math.round((v / Math.max(cur.CD, 1e-6)) * 100);
  const skinFrictionPct = pct(parasite), inducedDragPct = pct(cur.CDi);
  const waveDragPct = Math.max(0, 100 - skinFrictionPct - inducedDragPct);
  const xCpFraction = (cur.lin.xCp - an.ref.xLEmac) / an.ref.c;
  const xNpFraction = (an.ref.xNP - an.ref.xLEmac) / an.ref.c;
  const staticMargin = (an.ref.xNP - an.ref.xRef) / an.ref.c;
  const ARref = (an.ref.b * mu) ** 2 / Sref;
  const oswald = cur.CDi > 1e-7 ? (cur.CL * cur.CL) / (Math.PI * ARref * cur.CDi) : 0;

  const stallSigma = cur.sig;
  const loadScale = fM * (Math.abs(cur.lin.CL) > 1e-6 ? (cur.CL / r / Math.cos(beta)) / cur.lin.CL : 1);

  const polar = [];
  for (let a = -6; a <= 24; a += 1) {
    const e = evalAt((a * Math.PI) / 180);
    polar.push({ aoa: a, CL: +e.CL.toFixed(4), CD: +e.CD.toFixed(5), LD: +e.LD.toFixed(2), CM: +e.CM.toFixed(4), CDi: +e.CDi.toFixed(5) });
  }

  // Spanwise loading (normalized by cRef, in display-consistent units)
  const span = [];
  const Gsc = cur.lin.G.map((g) => g * (loadScale / fM));
  const totalG = Gsc.reduce((a2, g) => a2 + g, 0) * an.dz;
  const halfB = 0.5 * an.ref.b;
  const G0 = (4 * totalG) / (Math.PI * an.ref.b);
  for (let k = 0; k < an.Ns; k++) {
    const zc = 0.5 * (an.zEdges[k] + an.zEdges[k + 1]);
    const eta = (zc - an.ref.zMid) / halfB;
    const ell = G0 * Math.sqrt(Math.max(0, 1 - eta * eta));
    span.push({
      eta: +eta.toFixed(3),
      LocalCL: +((2 * Gsc[k]) / an.ref.c).toFixed(4),
      EllipticalCL: +((2 * ell) / an.ref.c).toFixed(4),
      LocalCD: +((Gsc[k] * cur.lin.w[k] * (loadScale / fM) * 10) / an.ref.c).toFixed(4)
    });
  }

  return {
    ...base,
    hasModel: true,
    CL: cur.CL, CD: cur.CD, LD: cur.LD, CM: cur.CM,
    cdParasitic: cur.CD0, cdInduced: cur.CDi, cdWave: cur.CDw, cdSeparation: cur.CDsep,
    skinFrictionPct, inducedDragPct, waveDragPct,
    liftN, dragN, sideForceN, resultantForceN: Math.hypot(liftN, dragN, sideForceN),
    xCpFraction, xNpFraction, staticMargin, oswald, fM, stallSigma, loadScale,
    aStallDeg: (cur.aStall * 180) / Math.PI, CLmax: cur.CLmax * r,
    stationG: Gsc, stationW: cur.lin.w, xCpBody: cur.lin.xCp,
    polar, span, ARref,
    geom: { name: 'Uploaded model', critMach: 0.87 / cosL - tc / (cosL * cosL) - 0.1077 }
  };
}


// ---------------------------------------------------------------------------
// 1I. ENVELOPE AUDIT — five deterministic screening tests on the fast model
//     (preliminary design screening, not certification)
// ---------------------------------------------------------------------------
const AUDIT_CRITERIA = {
  minLD: 10,                 // 1. max L/D must reach this
  minStallSpeedRatio: 1.2,   // 2. V_op / V_stall (FAR-style 1.2 Vs margin)
  minStallAlphaMargin: 4,    // 2. α_stall − α_op [deg]
  waveDragCounts: 0.002,     // 3. M_dd defined where wave drag reaches 20 counts
  crosswindBeta: 8,          // 4. sideslip angle [deg]
  minLiftRetention: 0.95,    // 4. CL(β) / CL(0)
  minSideCentroidAft: 0.03,  // 4. lateral-area centroid aft of CG, fraction of length
  minStaticMargin: 0.05,     // 5. (x_np − x_cg) / MAC
  maxStaticMargin: 0.30      // 5. above this: flagged as sluggish (still passes)
};

function runEnvelopeAudit(an, base, cgPctMac = 25, crit = AUDIT_CRITERIA) {
  const run = (o) => computeFlightAero({ ...base, ...o });
  const op = run({});
  const mpu = base.metersPerUnit;
  const results = [];
  const fmt = (v, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : 'n/a');

  // α sweep shared by tests 1, 2 and 5
  const sweep = [];
  for (let i = 0; i <= 112; i++) {
    const a = -4 + i * 0.25;
    const r = run({ aoa: a });
    sweep.push({ a, CL: r.CL, CD: r.CD, LD: r.LD, CM: r.CM, end: r.CL > 0 ? Math.pow(r.CL, 1.5) / r.CD : 0 });
  }
  const opCL = op.CL;
  const speedFor = (cl) => (opCL > 0 && cl > 0 ? op.velocity * Math.sqrt(opCL / cl) : NaN); // same weight as current lift

  // 1. Max-efficiency loiter sweep
  const best = sweep.reduce((p, q) => (q.LD > p.LD ? q : p));
  const endur = sweep.reduce((p, q) => (q.end > p.end ? q : p));
  results.push({
    id: 'loiter', title: 'Max-efficiency loiter sweep',
    pass: best.LD >= crit.minLD,
    value: `(L/D)max ${fmt(best.LD, 1)} at α ${fmt(best.a, 2)}°`,
    criterion: `(L/D)max ≥ ${crit.minLD}`,
    details: [
      `CL at best L/D: ${fmt(best.CL, 3)}, CD ${fmt(best.CD, 4)}`,
      Number.isFinite(speedFor(best.CL)) ? `Best-range speed ≈ ${fmt(speedFor(best.CL), 1)} m/s (at the current lift as weight)` : 'Speed not computed (current lift ≤ 0)',
      `Best endurance (max CL^1.5/CD) at α ${fmt(endur.a, 2)}°, CL ${fmt(endur.CL, 3)}`
    ],
    data: { best, endur }
  });

  // 2. Stall & high-alpha departure
  const preStall = sweep.filter((p) => p.a >= 0);
  const peak = preStall.reduce((p, q) => (q.CL > p.CL ? q : p));
  const ratio = opCL > 0 ? Math.sqrt(peak.CL / opCL) : NaN;
  const aMargin = peak.a - base.aoa;
  results.push({
    id: 'stall', title: 'Stall & high-alpha departure check',
    pass: Number.isFinite(ratio) && ratio >= crit.minStallSpeedRatio && aMargin >= crit.minStallAlphaMargin,
    value: `CLmax ${fmt(peak.CL, 3)} at α_stall ${fmt(peak.a, 2)}°`,
    criterion: `V/Vs ≥ ${crit.minStallSpeedRatio} and α margin ≥ ${crit.minStallAlphaMargin}°`,
    details: [
      `Operating point α ${fmt(base.aoa, 1)}°, CL ${fmt(opCL, 3)} → V/Vs = ${fmt(ratio, 2)}, α margin ${fmt(aMargin, 1)}°`,
      Number.isFinite(ratio) ? `Stall speed at current weight ≈ ${fmt(op.velocity / ratio, 1)} m/s` : 'Stall speed not computed (current lift ≤ 0)',
      'Stall uses an empirical CLmax model (thickness, sweep, Mach); confirm with CFD or wind-tunnel data'
    ],
    data: { peak, ratio, aMargin }
  });

  // 3. Transonic wave-drag check (Mach sweep at the current α and altitude)
  const msweep = [];
  for (let i = 0; i <= 95; i++) {
    const M = 0.05 + i * 0.01;
    const r = run({ mach: M });
    msweep.push({ M, CDw: r.cdWave, CD: r.CD, CL: r.CL });
  }
  const crossing = (thr) => { const p = msweep.find((q) => q.CDw > thr); return p ? p.M : NaN; };
  const Mcr = crossing(1e-5);
  const Mdd = crossing(crit.waveDragCounts);
  results.push({
    id: 'wave', title: 'Transonic wave-drag check',
    pass: base.mach < (Number.isFinite(Mdd) ? Mdd : 1.0),
    value: `M_cr ${Number.isFinite(Mcr) ? fmt(Mcr, 2) : '> 1.0'}, M_dd ${Number.isFinite(Mdd) ? fmt(Mdd, 2) : '> 1.0'}`,
    criterion: 'Operating Mach < M_dd (wave drag < 20 counts)',
    details: [
      `Operating Mach ${fmt(base.mach, 2)} → margin to M_dd ${Number.isFinite(Mdd) ? fmt(Mdd - base.mach, 2) : '> ' + fmt(1 - base.mach, 2)}`,
      `Korn equation with t/c ${fmt(an.ref.tc * 100, 1)}% and c/4 sweep ${fmt(an.ref.sweepDeg, 1)}° at the operating α`
    ],
    data: { msweep, Mcr, Mdd }
  });

  // 4. Crosswind sideslip (β = 8°)
  const xb = run({ sideslip: crit.crosswindBeta });
  const liftRet = opCL > 0 ? xb.CL / opCL : NaN;
  const xCG = an.ref.xLEmac + (cgPctMac / 100) * an.ref.c;
  const aft = (an.xSideCentroid - xCG) / an.length;
  results.push({
    id: 'crosswind', title: `Crosswind sideslip check (β = ${crit.crosswindBeta}°)`,
    pass: Number.isFinite(liftRet) && liftRet >= crit.minLiftRetention && aft >= crit.minSideCentroidAft,
    value: `Lift retained ${fmt(liftRet * 100, 1)}%, side force ${fmt(xb.sideForceN / 1000, 3)} kN`,
    criterion: `Lift ≥ ${crit.minLiftRetention * 100}% and lateral-area centroid ≥ ${crit.minSideCentroidAft * 100}% of length aft of CG`,
    details: [
      `Lateral-area centroid ${fmt(aft * 100, 1)}% of length ${aft >= 0 ? 'aft of' : 'ahead of'} the CG (${aft >= crit.minSideCentroidAft ? 'weathercock-stable tendency' : 'weak or unstable directional tendency'})`,
      `L/D at β: ${fmt(xb.LD, 1)} vs ${fmt(op.LD, 1)} at β = 0`,
      'Directional check is a geometric heuristic (side area vs CG), not a computed Cnβ'
    ],
    data: { liftRet, aft, xb }
  });

  // 5. Longitudinal static stability
  const xnpPct = op.xNpFraction * 100;
  const SM = op.xNpFraction - cgPctMac / 100;
  const dx = ((cgPctMac / 100 - 0.25) * an.ref.c * mpu) / Math.max(op.cRef, 1e-9);
  const trimPts = sweep.filter((p) => p.a <= peak.a).map((p) => ({ ...p, CMcg: p.CM + p.CL * dx }));
  let trim = null;
  for (let i = 1; i < trimPts.length; i++) {
    const p = trimPts[i - 1], q = trimPts[i];
    if (p.CMcg >= 0 && q.CMcg < 0) {
      const t = p.CMcg / (p.CMcg - q.CMcg);
      trim = { a: p.a + t * (q.a - p.a), CL: p.CL + t * (q.CL - p.CL) };
      break;
    }
  }
  results.push({
    id: 'stability', title: 'Longitudinal static stability check',
    pass: SM >= crit.minStaticMargin,
    value: `Static margin ${fmt(SM * 100, 1)}% MAC (NP at ${fmt(xnpPct, 1)}% MAC, CG at ${fmt(cgPctMac, 1)}%)`,
    criterion: `Static margin ≥ ${crit.minStaticMargin * 100}% MAC`,
    details: [
      SM < crit.minStaticMargin
        ? `Move the CG forward by ≥ ${fmt((crit.minStaticMargin - SM) * an.ref.c * mpu * 1000, 0)} mm (to ≤ ${fmt(xnpPct - crit.minStaticMargin * 100, 1)}% MAC) for a ${crit.minStaticMargin * 100}% margin`
        : SM > crit.maxStaticMargin ? `Above ${crit.maxStaticMargin * 100}% MAC: very stable, expect high trim drag / sluggish pitch` : 'Within the usual 5–30% MAC band',
      !trim
        ? 'No equilibrium without control deflection between −4° and stall: needs elevator/elevon trim or reflex'
        : trim.CL < 0.05
          ? `Natural trim only at CL ≈ ${fmt(trim.CL, 3)} (α ≈ ${fmt(trim.a, 1)}°): positive-lift flight needs up-elevon or a reflexed airfoil`
          : `Trims with no control deflection at α ≈ ${fmt(trim.a, 2)}°, CL ≈ ${fmt(trim.CL, 3)}`,
      `Neutral point from the vortex lattice on your planform (MAC ${fmt(an.ref.c * mpu * 1000, 0)} mm, LE of MAC at x = ${fmt((an.ref.xLEmac - an.bbox.min[0]) * mpu * 1000, 0)} mm from the nose)`
    ],
    data: { SM, xnpPct, trim, trimPts }
  });

  const passed = results.filter((r) => r.pass).length;
  return {
    results, passed, total: results.length, overall: passed === results.length,
    condition: { mach: base.mach, aoa: base.aoa, altitude: base.altitude, cgPctMac, V: op.velocity, CL: opCL, LD: op.LD },
    sweep, criteria: crit
  };
}

// ---------------------------------------------------------------------------
// 1G. 3D FLOW FIELD (freestream + lumped vortex system + SDF wall tangency)
//     and RK2 STREAMLINE / TIP-VORTEX TRACING
// ---------------------------------------------------------------------------
function buildFlowField(an, aoaDeg, betaDeg, loadScale) {
  const a = (aoaDeg * Math.PI) / 180, b = (betaDeg * Math.PI) / 180;
  const Vb = [Math.cos(a) * Math.cos(b), Math.sin(a) * Math.cos(b), Math.sin(b)];
  const sa = Math.sin(a), ca = Math.cos(a);
  const hs = [];
  let gMax = 1e-9;
  an.runData.forEach((runs, k) => {
    const st = an.stations[k];
    runs.forEach((r) => {
      const g = loadScale * (sa * r.gA + ca * r.gC); // lifting-positive circulation
      const wsum = sa * r.gA + ca * r.gC;
      const xb = Math.abs(wsum) > 1e-12 ? (sa * r.xbA + ca * r.xbC) / wsum : r.xs + 0.25 * r.c;
      const xbC = Math.max(r.xs, Math.min(r.xe, xb));
      hs.push({ G: -g, ax: xbC, ay: r.yMean, az: st.z0, bz: st.z1, rcB2: (0.18 * r.c) ** 2, c: r.c });
      gMax = Math.max(gMax, Math.abs(g));
    });
  });
  const list = hs.filter((h) => Math.abs(h.G) > 0.01 * gMax);
  const rcT2 = (0.55 * an.dz) ** 2;
  const packed = new Float64Array(list.length * 6);
  list.forEach((h, i) => { packed.set([h.G, h.ax, h.ay, h.az, h.bz, h.rcB2], i * 6); });
  return { Vb, hs: packed, nHs: list.length, rcT2, grid: an.grid, sa, ca, loadScale };
}

function fieldVelocity(F, px, py, pz, out, withWall = true) {
  out[0] = F.Vb[0]; out[1] = F.Vb[1]; out[2] = F.Vb[2];
  const ux = F.Vb[0], uy = F.Vb[1], uz = F.Vb[2];
  const H = F.hs;
  for (let i = 0; i < F.nHs; i++) {
    const o = i * 6;
    horseshoeInduced(px, py, pz, H[o + 1], H[o + 2], H[o + 3], H[o + 1], H[o + 2], H[o + 4], ux, uy, uz, H[o + 5], F.rcT2, out, H[o]);
  }
  if (!withWall) return 1e3;
  const g = F.grid;
  const d = sampleSDF(g, px, py, pz);
  const band = 3.5 * g.h;
  if (d < band) {
    const e = 0.75 * g.h;
    const gx = sampleSDF(g, px + e, py, pz) - sampleSDF(g, px - e, py, pz);
    const gy = sampleSDF(g, px, py + e, pz) - sampleSDF(g, px, py - e, pz);
    const gz = sampleSDF(g, px, py, pz + e) - sampleSDF(g, px, py, pz - e);
    const gl = Math.hypot(gx, gy, gz);
    if (gl > 1e-9) {
      const nx = gx / gl, ny = gy / gl, nz = gz / gl;
      const wgt = Math.min(1, Math.max(0, (band - d) / (band - 0.5 * g.h)));
      const vn = out[0] * nx + out[1] * ny + out[2] * nz;
      if (vn < 0) { out[0] -= wgt * vn * nx; out[1] -= wgt * vn * ny; out[2] -= wgt * vn * nz; }
      if (d < 0.6 * g.h) {
        const push = (0.6 * g.h - d) * 4;
        out[0] += push * nx; out[1] += push * ny; out[2] += push * nz;
      }
    }
  }
  return d;
}

function traceLine(F, seed, dir, ds, xStop, maxSteps, withWall) {
  const pts = [seed[0], seed[1], seed[2]];
  const v = [0, 0, 0], v2 = [0, 0, 0];
  let x = seed[0], y = seed[1], z = seed[2];
  const sp0 = fieldVelocity(F, x, y, z, v, withWall);
  const speeds = [Math.hypot(v[0], v[1], v[2])];
  void sp0;
  for (let s = 0; s < maxSteps; s++) {
    const d1 = fieldVelocity(F, x, y, z, v, withWall);
    let m = Math.hypot(v[0], v[1], v[2]) || 1;
    const h = (d1 < 4 * F.grid.h ? 0.5 : 1) * ds * dir;
    const mx = x + 0.5 * h * v[0] / m, my = y + 0.5 * h * v[1] / m, mz = z + 0.5 * h * v[2] / m;
    fieldVelocity(F, mx, my, mz, v2, withWall);
    m = Math.hypot(v2[0], v2[1], v2[2]) || 1;
    x += h * v2[0] / m; y += h * v2[1] / m; z += h * v2[2] / m;
    if (!Number.isFinite(x)) break;
    if (withWall && sampleSDF(F.grid, x, y, z) < -1.5 * F.grid.h) break;
    pts.push(x, y, z);
    speeds.push(m);
    if (dir > 0 ? x > xStop : x < xStop) break;
  }
  return { pts, speeds };
}

function traceStreamlines(an, F, density = 1) {
  const bb = an.bbox;
  const L = Math.max(...bb.size);
  const ds = L / 115;
  const xUp = bb.min[0] - Math.max(0.55 * an.length, 0.3 * an.ref.b);
  const xDn = bb.max[0] + Math.max(1.1 * an.length, 0.7 * an.ref.b);
  const lines = [];
  const halfB = 0.5 * an.ref.b;
  const nStations = Math.round(26 * density);
  for (let i = 0; i < nStations; i++) {
    const eta = -0.97 + (1.94 * i) / (nStations - 1);
    const z = an.ref.zMid + eta * halfB;
    const k = Math.max(0, Math.min(an.Ns - 1, Math.floor((z - an.zEdges[0]) / an.dz)));
    const st = an.stations[k];
    if (!st.runs.length) continue;
    const run = st.runs.reduce((p, q) => (q.xs < p.xs ? q : p));
    const c = Math.max(run.c, 0.05 * an.length);
    const yLE = st.yc[Math.max(0, run.ixs)];
    const offsets = [0.42, 0.16, 0.05, -0.05, -0.2];
    offsets.forEach((o) => {
      const seed = [run.xs - 0.04 * c, yLE + o * c + (o > 0 ? 0.5 : -0.5) * run.tmax, z];
      const fwd = traceLine(F, seed, 1, ds, xDn, 420, true);
      const bwd = traceLine(F, seed, -1, ds, xUp, 260, true);
      const pts = [], spd = [];
      for (let j = bwd.speeds.length - 1; j >= 1; j--) { pts.push(bwd.pts[j * 3], bwd.pts[j * 3 + 1], bwd.pts[j * 3 + 2]); spd.push(bwd.speeds[j]); }
      for (let j = 0; j < fwd.speeds.length; j++) { pts.push(fwd.pts[j * 3], fwd.pts[j * 3 + 1], fwd.pts[j * 3 + 2]); spd.push(fwd.speeds[j]); }
      lines.push({ pts, spd, kind: 0 });
    });
  }
  // Outboard rake (flow wrapping around the tips)
  for (const side of [-1, 1]) {
    for (const yo of [-0.08, 0.0, 0.08]) {
      const z = an.ref.zMid + side * halfB * 1.06;
      const seed = [bb.min[0] - 0.1 * an.length, yo * L * 0.25, z];
      const fwd = traceLine(F, seed, 1, ds, xDn, 520, true);
      lines.push({ pts: fwd.pts, spd: fwd.speeds, kind: 0 });
    }
  }
  return packLines(lines, ds);
}

// Rolled-up wake: each half-wing's trailing vorticity concentrated into one tip vortex
function traceTipVortices(an, F) {
  const lines = [];
  const L = Math.max(...an.bbox.size);
  const ds = L / 170;
  const xDn = an.bbox.max[0] + Math.max(1.7 * an.length, 1.0 * an.ref.b);
  const halfB = 0.5 * an.ref.b;
  // root circulation (lifting-positive) and tip location from the outboard stations
  let G0 = 0;
  an.runData.forEach((runs) => {
    let g = 0;
    runs.forEach((r) => { g += F.loadScale * (F.sa * r.gA + F.ca * r.gC); });
    if (Math.abs(g) > Math.abs(G0)) G0 = g;
  });
  if (Math.abs(G0) < 1e-6) return packLines([], ds);
  const kTip = Math.max(0, Math.min(an.Ns - 1, Math.round(0.92 * (an.Ns - 1))));
  const stTip = an.stations[kTip];
  const tipRun = stTip.runs.length ? stTip.runs.reduce((p, q) => (q.c > p.c ? q : p)) : { xe: an.bbox.max[0], yMean: 0, c: 0.1 * an.length };
  const zv = 0.9 * halfB;
  const rc = 0.02 * an.ref.b;
  const x0 = tipRun.xe, y0 = tipRun.yMean;
  const hs = new Float64Array([-G0, x0, y0, an.ref.zMid - zv, an.ref.zMid + zv, (0.3 * tipRun.c) ** 2]);
  const VF = { Vb: F.Vb, hs, nHs: 1, rcT2: rc * rc, grid: an.grid };
  for (const side of [-1, 1]) {
    const zc = an.ref.zMid + side * zv;
    for (const rr of [0.4, 0.75, 1.15, 1.7]) {
      for (let j = 0; j < 5; j++) {
        const th = (j / 5) * Math.PI * 2 + rr * 1.7;
        const seed = [x0 - 0.15 * tipRun.c, y0 + Math.sin(th) * rr * rc, zc + Math.cos(th) * rr * rc];
        const fwd = traceLine(VF, seed, 1, ds, xDn, 600, false);
        lines.push({ pts: fwd.pts, spd: fwd.speeds, kind: 1 });
      }
    }
  }
  return packLines(lines, ds);
}

function packLines(lines, ds) {
  let nSeg = 0;
  lines.forEach((l) => { nSeg += Math.max(0, l.spd.length - 1); });
  const position = new Float32Array(nSeg * 6);
  const speed = new Float32Array(nSeg * 2);
  const time = new Float32Array(nSeg * 2);
  const seed = new Float32Array(nSeg * 2);
  let o = 0;
  lines.forEach((l, li) => {
    let t = 0;
    const rnd = ((li * 9301 + 49297) % 233280) / 233280;
    for (let j = 0; j < l.spd.length - 1; j++) {
      const t1 = t + ds / Math.max(0.2, l.spd[j]);
      position.set([l.pts[j * 3], l.pts[j * 3 + 1], l.pts[j * 3 + 2], l.pts[j * 3 + 3], l.pts[j * 3 + 4], l.pts[j * 3 + 5]], o * 6);
      speed[o * 2] = l.spd[j]; speed[o * 2 + 1] = l.spd[j + 1];
      time[o * 2] = t; time[o * 2 + 1] = t1;
      seed[o * 2] = rnd; seed[o * 2 + 1] = rnd;
      t = t1;
      o++;
    }
  });
  return { position, speed, time, seed, lineCount: lines.length, segCount: nSeg };
}

// ---------------------------------------------------------------------------
// 1H. SURFACE LOADING TEXTURE (ΔCp thin-airfoil fit to VLM sectional cl)
// ---------------------------------------------------------------------------
function buildLoadTexture(an, res = 256) {
  const bb = an.bbox;
  const x0 = bb.min[0], x1 = bb.max[0], z0 = an.zEdges[0], z1 = an.zEdges[an.Ns];
  const data = new Uint8Array(res * res * 4);
  const vals = new Float32Array(res * res * 2);
  let maxA = 1e-6, maxC = 1e-6;
  for (let j = 0; j < res; j++) {
    const z = z0 + ((j + 0.5) / res) * (z1 - z0);
    const k = Math.max(0, Math.min(an.Ns - 1, Math.floor((z - z0) / an.dz)));
    const runs = an.runData[k];
    for (let i = 0; i < res; i++) {
      const x = x0 + ((i + 0.5) / res) * (x1 - x0);
      const idx = j * res + i;
      let xc = -1, wl = 0, dA = 0, dC = 0;
      for (const r of runs) {
        if (x >= r.xs && x <= r.xe) {
          xc = (x - r.xs) / r.c;
          const xx = Math.max(0.02, Math.min(0.995, xc));
          // thick, fuselage-like runs carry less of the thin-airfoil loading pattern
          const wLift = Math.max(0.2, Math.min(1, (0.32 - r.tc) / 0.14, (0.06 - r.tmax / an.ref.b) / 0.03));
          wl = wLift;
          dA = wLift * ((2 * r.clA) / Math.PI) * Math.sqrt((1 - xx) / xx);
          dC = wLift * ((8 * r.clC) / Math.PI) * Math.sqrt(xx * (1 - xx));
          break;
        }
      }
      vals[idx * 2] = dA; vals[idx * 2 + 1] = dC;
      maxA = Math.max(maxA, Math.abs(dA)); maxC = Math.max(maxC, Math.abs(dC));
      // B = local x/c (body-relative where no lifting run exists), A = "liftingness" (0 = none)
      const xcOut = xc < 0 || wl < 0.45 ? (x - x0) / (x1 - x0) : xc; // fuselage-like: measure from the nose
      data[idx * 4 + 2] = Math.round(Math.max(0, Math.min(1, xcOut)) * 255);
      data[idx * 4 + 3] = Math.round(wl * 255);
    }
  }
  // separable box blur (2 passes) removes station-to-station steps
  const tmpB = new Float32Array(vals.length);
  const R = 2;
  for (let pass = 0; pass < 2; pass++) {
    for (let j = 0; j < res; j++) for (let i = 0; i < res; i++) for (let ch = 0; ch < 2; ch++) {
      let sum = 0, n = 0;
      for (let d = -R; d <= R; d++) { const ii = i + d; if (ii >= 0 && ii < res) { sum += vals[(j * res + ii) * 2 + ch]; n++; } }
      tmpB[(j * res + i) * 2 + ch] = sum / n;
    }
    for (let j = 0; j < res; j++) for (let i = 0; i < res; i++) for (let ch = 0; ch < 2; ch++) {
      let sum = 0, n = 0;
      for (let d = -R; d <= R; d++) { const jj = j + d; if (jj >= 0 && jj < res) { sum += tmpB[(jj * res + i) * 2 + ch]; n++; } }
      vals[(j * res + i) * 2 + ch] = sum / n;
    }
  }
  maxA = 1e-6; maxC = 1e-6;
  for (let i = 0; i < res * res; i++) { maxA = Math.max(maxA, Math.abs(vals[i * 2])); maxC = Math.max(maxC, Math.abs(vals[i * 2 + 1])); }
  for (let i = 0; i < res * res; i++) {
    data[i * 4] = Math.round((vals[i * 2] / maxA) * 127.5 + 127.5);
    data[i * 4 + 1] = Math.round((vals[i * 2 + 1] / maxC) * 127.5 + 127.5);
  }
  return { data, res, box: [x0, z0, 1 / (x1 - x0), 1 / (z1 - z0)], scaleA: maxA, scaleC: maxC };
}

// Turbo colormap (Google AI, polynomial approximation)
function turboColor(x) {
  const t = Math.max(0, Math.min(1, x));
  const t2 = t * t, t3 = t2 * t, t4 = t3 * t, t5 = t4 * t;
  return [
    Math.max(0, Math.min(1, 0.13572138 + 4.6153926 * t - 42.66032258 * t2 + 132.13108234 * t3 - 152.94239396 * t4 + 59.28637943 * t5)),
    Math.max(0, Math.min(1, 0.09140261 + 2.19418839 * t + 4.84296658 * t2 - 14.18503333 * t3 + 4.27729857 * t4 + 2.82956604 * t5)),
    Math.max(0, Math.min(1, 0.1066733 + 12.64194608 * t - 60.58204836 * t2 + 110.36276771 * t3 - 89.90310912 * t4 + 27.34824973 * t5))
  ];
}

// ---------------------------------------------------------------------------
// 1K. VALIDATION BENCHMARK — fast estimate vs reference RANS / wind tunnel / flight test
// ---------------------------------------------------------------------------
const RESULT_SCHEMA = 'aeroflow-cfd-result/1';
const REF_SOURCES = ['Fluent RANS', 'Other CFD', 'Wind tunnel', 'Flight test'];
// Agreement bands used in the report (typical conceptual-design accuracy for a
// vortex-lattice + empirical-drag method versus RANS)
const AGREEMENT_BANDS = { CL: { good: 10, fair: 20 }, CD: { good: 15, fair: 30 }, LD: { good: 15, fair: 30 } };

const numOrNull = (v) => {
  const x = typeof v === 'string' ? parseFloat(v) : v;
  return typeof x === 'number' && Number.isFinite(x) ? x : null;
};

// Printed Python dict → JSON text (single quotes, True/False/None, nan/inf, np.float64(...), tuples)
function pythonReprToJSON(text) {
  const s = String(text).trim().replace(/np\.(?:float|int|uint)\d*\(([^()]*)\)/g, '$1');
  let out = '';
  let i = 0;
  while (i < s.length) {
    const ch = s[i];
    if (ch === "'" || ch === '"') {
      const q = ch;
      let j = i + 1;
      out += '"';
      while (j < s.length && s[j] !== q) {
        const c = s[j];
        if (c === '\\' && j + 1 < s.length) {
          const n = s[j + 1];
          if (n === "'") out += "'";
          else if (n === 'x' && /^[0-9a-fA-F]{2}$/.test(s.slice(j + 2, j + 4))) { out += '\\u00' + s.slice(j + 2, j + 4); j += 2; }
          else if ('\\"/bfnrtu'.includes(n)) out += '\\' + n;
          else out += '\\\\' + n;
          j += 2;
          continue;
        }
        out += c === '"' ? '\\"' : c === '\n' ? '\\n' : c;
        j++;
      }
      out += '"';
      i = j + 1;
      continue;
    }
    if (/[A-Za-z_]/.test(ch)) {
      let j = i;
      while (j < s.length && /[A-Za-z0-9_]/.test(s[j])) j++;
      const w = s.slice(i, j);
      out += { True: 'true', False: 'false', None: 'null', nan: 'null', NaN: 'null', inf: 'null', Infinity: 'null' }[w] ?? w;
      i = j;
      continue;
    }
    out += ch === '(' ? '[' : ch === ')' ? ']' : ch;
    i++;
  }
  return out.replace(/-null/g, 'null').replace(/,\s*([}\]])/g, '$1');
}

function makeRefCase(o, defaults = {}) {
  const pick = (...keys) => { for (const k of keys) { const v = numOrNull(o[k]); if (v !== null) return v; } return null; };
  const CL = pick('CL', 'cl', 'C_L');
  const CD = pick('CD', 'cd', 'C_D');
  const c = {
    id: `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 7)}`,
    source: o.source || defaults.source || 'Other CFD',
    label: o.label || o.name || o.case || defaults.label || '',
    mach: pick('mach', 'Mach', 'M') ?? defaults.mach ?? null,
    aoa: pick('aoa', 'aoa_deg', 'alpha', 'alpha_deg', 'AoA') ?? defaults.aoa ?? null,
    beta: pick('beta', 'sideslip', 'sideslip_deg', 'beta_deg') ?? defaults.beta ?? 0,
    alt: pick('alt', 'altitude', 'altitude_m') ?? defaults.alt ?? 0,
    velocity: pick('velocity', 'velocity_ms', 'airspeed', 'airspeed_ms', 'V', 'tas_ms'),
    Sref: pick('Sref', 'ref_area_m2', 's_ref') ?? defaults.Sref ?? null,
    cRef: pick('cRef', 'ref_chord_m', 'c_ref') ?? defaults.cRef ?? null,
    CL, CD,
    CM: pick('CM', 'cm', 'C_M', 'Cm'),
    LD: pick('LD', 'L_over_D', 'l_over_d') ?? (CL !== null && CD ? CL / CD : null),
    wallTimeS: pick('wallTimeS', 'wall_time_s'),
    cells: pick('cells', 'estimated_cells'),
    status: o.status || defaults.status || '',
    converged: typeof o.converged === 'boolean' ? o.converged : null,
    geometryMode: o.geometry_mode_used || o.geometryMode || '',
    meshLevel: o.mesh_level || o.meshLevel || '',
    momentRef: o.momentRef || defaults.momentRef || 'quarter_mac',
    assumed: [...(defaults.assumed || [])],
    file: defaults.file || ''
  };
  if (c.mach === null && c.velocity !== null) {
    c.mach = c.velocity / isaAtmosphere(c.alt || 0).a;
  }
  return c;
}

function caseFromResultDict(r, file, fallback) {
  const cond = r.conditions || r.inputs || {};
  const res = r.result || r;
  const assumed = [];
  const get = (k, fk, label) => {
    const v = numOrNull(cond[k]);
    if (v !== null) return v;
    assumed.push(label);
    return fallback[fk];
  };
  const defaults = {
    source: 'Fluent RANS',
    file,
    label: (r.cad_file || res.prepared_stl || file || '').toString().split(/[\\/]/).pop(),
    mach: get('mach', 'mach', 'Mach'),
    aoa: get('aoa_deg', 'aoa', 'α'),
    beta: get('sideslip_deg', 'beta', 'β'),
    alt: get('altitude_m', 'alt', 'altitude'),
    Sref: numOrNull(cond.ref_area_m2) ?? fallback.Sref,
    cRef: numOrNull(cond.ref_chord_m) ?? fallback.cRef,
    status: res.status,
    momentRef: 'bbox_center',
    assumed
  };
  if (numOrNull(cond.ref_area_m2) === null) assumed.push('S_ref');
  const c = makeRefCase({ ...res, wall_time_s: r.wall_time_s ?? res.wall_time_s }, defaults);
  return c;
}

// Reads an AeroFlow results JSON, a pasted Python result dict, a JSON array or a CSV table.
// `fallback` = current app conditions, used (and flagged) when a pasted dict has no conditions.
function parseReferenceText(text, file, fallback) {
  const t = String(text || '').trim();
  const warnings = [];
  if (!t) return { cases: [], warnings: ['Nothing to import.'] };
  let obj = null;
  if (t[0] === '{' || t[0] === '[') {
    try { obj = JSON.parse(t); } catch (e) {
      try { obj = JSON.parse(pythonReprToJSON(t)); } catch (e2) { warnings.push(`Could not read ${file || 'the pasted text'} as JSON or a Python dict (${e2.message}).`); return { cases: [], warnings }; }
    }
  }
  const cases = [];
  const fromObj = (o) => {
    if (!o || typeof o !== 'object') return;
    if (o.schema === RESULT_SCHEMA || o.result || o.conditions || ('status' in o && ('CL' in o || 'detail' in o))) {
      const res = o.result || o;
      if (numOrNull(res.CL) === null || numOrNull(res.CD) === null) {
        warnings.push(`${file || 'Pasted result'}: no CL/CD in the result (status ${res.status || 'unknown'}${res.detail ? ': ' + String(res.detail).slice(0, 120) : ''}). Skipped.`);
        return;
      }
      cases.push(caseFromResultDict(o, file, fallback));
    } else {
      const c = makeRefCase(o, { file, source: o.source || 'Other CFD', alt: fallback.alt, beta: 0 });
      if (c.CL === null && c.CD === null) { warnings.push('A row without CL or CD was skipped.'); return; }
      if (c.mach === null || c.aoa === null) { warnings.push(`Row "${c.label || '?'}" needs Mach (or airspeed) and α. Skipped.`); return; }
      cases.push(c);
    }
  };
  if (obj !== null) {
    (Array.isArray(obj) ? obj : [obj]).forEach(fromObj);
    return { cases, warnings };
  }
  // CSV / TSV with a header row
  const lines = t.split(/\r?\n/).filter((l) => l.trim() && !l.trim().startsWith('#'));
  if (lines.length < 2) return { cases, warnings: ['Expected a header row plus data rows (CSV), an AeroFlow results JSON, or the printed result dictionary.'] };
  const sep = lines[0].includes('\t') ? '\t' : lines[0].includes(';') && !lines[0].includes(',') ? ';' : ',';
  const head = lines[0].split(sep).map((h) => h.trim().replace(/^"|"$/g, ''));
  const norm = (h) => h.toLowerCase().replace(/[\s()[\]°/]+/g, '_').replace(/_+$/, '');
  const alias = (h) => {
    const n = norm(h);
    if (/^(mach|m|mach_number)$/.test(n)) return 'mach';
    if (/^(aoa|alpha|α|aoa_deg|alpha_deg|angle_of_attack.*)$/.test(n)) return 'aoa';
    if (/^(beta|sideslip.*|β|beta_deg)$/.test(n)) return 'beta';
    if (/^(alt|altitude.*|alt_m|h_m)$/.test(n)) return 'alt';
    if (/^(v|tas|airspeed.*|velocity.*|v_ms|tas_ms|speed.*)$/.test(n)) return 'velocity';
    if (/^(cl|c_l)$/.test(n)) return 'CL';
    if (/^(cd|c_d)$/.test(n)) return 'CD';
    if (/^(cm|c_m|cmy)$/.test(n)) return 'CM';
    if (/^(l_d|ld|l_over_d)$/.test(n)) return 'LD';
    if (/^(source|method|type)$/.test(n)) return 'source';
    if (/^(label|name|case|run|id)$/.test(n)) return 'label';
    if (/^(sref|s_ref|ref_area.*|area_m2)$/.test(n)) return 'Sref';
    if (/^(cref|c_ref|mac|ref_chord.*)$/.test(n)) return 'cRef';
    if (/^(wall_time.*|runtime.*|time_s)$/.test(n)) return 'wall_time_s';
    return n;
  };
  const keys = head.map(alias);
  if (!keys.includes('CL') && !keys.includes('CD')) return { cases, warnings: [`No CL or CD column found in ${file || 'the table'} (header: ${head.join(', ')}).`] };
  for (let r = 1; r < lines.length; r++) {
    const cells = lines[r].split(sep).map((x) => x.trim().replace(/^"|"$/g, ''));
    const o = {};
    keys.forEach((k, j) => { o[k] = cells[j]; });
    fromObj(o);
  }
  return { cases, warnings };
}

const linFit = (xs, ys) => {
  const n = xs.length;
  const mx = xs.reduce((a, b) => a + b, 0) / n, my = ys.reduce((a, b) => a + b, 0) / n;
  let sxy = 0, sxx = 0;
  for (let i = 0; i < n; i++) { sxy += (xs[i] - mx) * (ys[i] - my); sxx += (xs[i] - mx) ** 2; }
  const slope = sxx > 1e-12 ? sxy / sxx : NaN;
  return { slope, intercept: my - slope * mx };
};
const gradeOf = (pct, band) => (pct === null ? null : Math.abs(pct) <= band.good ? 'good' : Math.abs(pct) <= band.fair ? 'fair' : 'poor');
const median = (a) => { if (!a.length) return null; const s = [...a].sort((x, y) => x - y); const m = s.length >> 1; return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]); };

// base = the computeFlightAero parameter set of the current session (an, metersPerUnit, overrides…)
function runValidation(an, base, cases, meta = {}) {
  const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());
  const xMid = 0.5 * (an.bbox.min[0] + an.bbox.max[0]);
  const rows = cases.map((c) => {
    const p = {
      ...base, mach: c.mach, aoa: c.aoa, sideslip: c.beta || 0, altitude: c.alt || 0,
      sRefOverride: c.Sref > 0 ? c.Sref : base.sRefOverride, cRefOverride: c.cRef > 0 ? c.cRef : base.cRefOverride
    };
    const t0 = now();
    const r = computeFlightAero(p);
    const ms = now() - t0;
    const h = 0.5;
    const rp = computeFlightAero({ ...p, aoa: c.aoa + h }), rm = computeFlightAero({ ...p, aoa: c.aoa - h });
    // Fluent reports the pitching moment about the geometry bounding-box centre; move the
    // estimate there (lift acting through the 25 % MAC reference, wind-axis lift ⟂ freestream)
    const toRef = (res) => (c.momentRef === 'bbox_center'
      ? res.CM + res.CL * Math.cos((c.aoa * Math.PI) / 180) * ((xMid - an.ref.xRef) * base.metersPerUnit) / res.cRef
      : res.CM);
    const vlm = {
      CL: r.CL, CD: r.CD, CM: toRef(r), LD: r.LD,
      CLa: (rp.CL - rm.CL) / (2 * h), CMa: (toRef(rp) - toRef(rm)) / (2 * h),
      xNpPct: r.xNpFraction * 100, Sref: r.Sref, cRef: r.cRef, V: r.velocity, Re: r.reynolds, q: r.dynamicPressure,
      liftN: r.liftN, dragN: r.dragN, stalled: r.stallSigma > 0.5, cd0: r.cdParasitic, cdi: r.cdInduced, cdw: r.cdWave
    };
    const refLD = c.LD ?? (c.CL !== null && c.CD ? c.CL / c.CD : null);
    const d = (a, b) => (a === null || b === null || a === undefined || b === undefined ? null : a - b);
    const pct = (a, b) => (a === null || b === null || b === undefined || Math.abs(b) < 1e-9 ? null : (100 * (a - b)) / Math.abs(b));
    const row = {
      c, vlm, ms, refLD,
      dCL: d(vlm.CL, c.CL), pCL: pct(vlm.CL, c.CL),
      dCD: d(vlm.CD, c.CD), pCD: pct(vlm.CD, c.CD),
      dCM: d(vlm.CM, c.CM), pLD: pct(vlm.LD, refLD)
    };
    row.grade = { CL: gradeOf(row.pCL, AGREEMENT_BANDS.CL), CD: gradeOf(row.pCD, AGREEMENT_BANDS.CD), LD: gradeOf(row.pLD, AGREEMENT_BANDS.LD) };
    row.flags = [];
    if (c.assumed.length) row.flags.push(`${c.assumed.join(', ')} not in the file: assumed from the app's current settings`);
    if (c.status && !/CONVERGED/i.test(c.status)) row.flags.push(`reference status ${c.status}`);
    if (/legacy/i.test(c.geometryMode)) row.flags.push('reference used the inflated legacy geometry (CD biased high)');
    if (vlm.stalled) row.flags.push('beyond the estimate\'s stall point (empirical separation model)');
    if (c.mach > 0.3 && /fluent/i.test(c.source)) row.flags.push('M > 0.3 with constant-density Fluent setup');
    return row;
  });

  const stat = (key) => {
    const v = rows.map((r) => r[key]).filter((x) => x !== null && Number.isFinite(x));
    if (!v.length) return null;
    const n = v.length;
    return {
      n, bias: v.reduce((a, b) => a + b, 0) / n,
      mae: v.reduce((a, b) => a + Math.abs(b), 0) / n,
      rms: Math.sqrt(v.reduce((a, b) => a + b * b, 0) / n),
      max: Math.max(...v.map(Math.abs))
    };
  };
  const summary = { pCL: stat('pCL'), pCD: stat('pCD'), pLD: stat('pLD'), dCL: stat('dCL'), dCD: stat('dCD'), dCM: stat('dCM') };

  // Lift-curve / pitch-moment slopes per sweep (same source, Mach, altitude, β; ≥ 2 distinct α)
  const groups = new Map();
  rows.forEach((r) => {
    const k = `${r.c.source}|${(r.c.mach ?? 0).toFixed(2)}|${Math.round((r.c.alt ?? 0) / 50)}|${(r.c.beta || 0).toFixed(1)}`;
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(r);
  });
  const slopes = [];
  groups.forEach((g) => {
    const pts = g.filter((r) => r.c.CL !== null && !r.vlm.stalled && !r.c.assumed.length);
    const as = pts.map((r) => r.c.aoa);
    if (pts.length < 2 || Math.max(...as) - Math.min(...as) < 0.9) return;
    const ref = linFit(as, pts.map((r) => r.c.CL));
    const est = linFit(as, pts.map((r) => r.vlm.CL));
    const cmPts = pts.filter((r) => r.c.CM !== null);
    let cm = null;
    if (cmPts.length >= 2) {
      const ca = cmPts.map((r) => r.c.aoa);
      const rr = linFit(ca, cmPts.map((r) => r.c.CM)), ee = linFit(ca, cmPts.map((r) => r.vlm.CM));
      cm = { ref: rr.slope, est: ee.slope };
    }
    slopes.push({
      source: g[0].c.source, mach: g[0].c.mach, alt: g[0].c.alt, n: pts.length, aRange: [Math.min(...as), Math.max(...as)],
      CLa: { ref: ref.slope, est: est.slope, pct: (100 * (est.slope - ref.slope)) / Math.abs(ref.slope || 1e-9) },
      alpha0: { ref: -ref.intercept / ref.slope, est: -est.intercept / est.slope },
      CMa: cm,
      // neutral point shift relative to the moment reference: Δx/c = −CMα/CLα
      npShift: cm ? { ref: -cm.ref / ref.slope, est: -cm.est / est.slope } : null
    });
  });

  // estimate polars at each distinct reference condition (for charts)
  const curves = [];
  rows.forEach((r) => {
    const key = `${(r.c.mach ?? 0).toFixed(2)}|${Math.round((r.c.alt ?? 0) / 50)}|${(r.vlm.Sref).toFixed(4)}`;
    if (curves.some((cv) => cv.key === key) || curves.length >= 3) return;
    const res = computeFlightAero({ ...base, mach: r.c.mach, aoa: 0, sideslip: 0, altitude: r.c.alt || 0,
      sRefOverride: r.c.Sref > 0 ? r.c.Sref : base.sRefOverride, cRefOverride: r.c.cRef > 0 ? r.c.cRef : base.cRefOverride });
    curves.push({ key, mach: r.c.mach, alt: r.c.alt || 0, polar: res.polar.filter((p) => p.aoa <= 20) });
  });

  const vlmMs = median(rows.map((r) => r.ms));
  const refWall = median(rows.map((r) => r.c.wallTimeS).filter((x) => x !== null && x > 0));
  const runtime = {
    perConditionMs: vlmMs,
    geometrySetupMs: an.ms ?? null,
    refWallS: refWall,
    speedupPerCondition: refWall && vlmMs ? (refWall * 1000) / Math.max(vlmMs, 1e-3) : null,
    speedupIncludingSetup: refWall && vlmMs && an.ms ? (refWall * 1000) / (vlmMs + an.ms) : null
  };
  return {
    rows, summary, slopes, runtime, curves,
    meta: {
      ...meta,
      bands: AGREEMENT_BANDS,
      geometry: {
        spanM: an.ref.b * base.metersPerUnit, macM: an.ref.c * base.metersPerUnit, sAutoM2: an.ref.S * base.metersPerUnit ** 2,
        AR: an.ref.AR, sweepDeg: an.ref.sweepDeg, tc: an.ref.tc, wetAreaM2: an.wetArea * base.metersPerUnit ** 2, panels: an.nPanels,
        xNpPctMac: ((an.ref.xNP - an.ref.xLEmac) / an.ref.c) * 100
      }
    }
  };
}

function validationToCSV(v) {
  const head = ['case', 'source', 'label', 'file', 'mach', 'aoa_deg', 'beta_deg', 'altitude_m', 'S_ref_m2', 'c_ref_m',
    'CL_ref', 'CL_est', 'dCL', 'CL_err_pct', 'CD_ref', 'CD_est', 'dCD_counts', 'CD_err_pct', 'CM_ref', 'CM_est', 'LD_ref', 'LD_est', 'LD_err_pct',
    'CLalpha_est_per_deg', 'CMalpha_est_per_deg', 'est_runtime_ms', 'ref_wall_time_s', 'ref_status', 'ref_cells', 'ref_geometry_mode', 'flags'];
  const f = (x, d = 6) => (x === null || x === undefined || !Number.isFinite(x) ? '' : (+x.toFixed(d)).toString());
  const q = (s) => `"${String(s ?? '').replace(/"/g, '""')}"`;
  const lines = [head.join(',')];
  v.rows.forEach((r, i) => {
    const c = r.c;
    lines.push([i + 1, q(c.source), q(c.label), q(c.file), f(c.mach, 4), f(c.aoa, 3), f(c.beta, 3), f(c.alt, 1), f(r.vlm.Sref, 6), f(r.vlm.cRef, 6),
      f(c.CL), f(r.vlm.CL), f(r.dCL), f(r.pCL, 2), f(c.CD), f(r.vlm.CD), f(r.dCD === null ? null : r.dCD * 1e4, 1), f(r.pCD, 2),
      f(c.CM), f(c.CM === null ? null : r.vlm.CM), f(r.refLD, 3), f(r.vlm.LD, 3), f(r.pLD, 2),
      f(r.vlm.CLa), f(r.vlm.CMa), f(r.ms, 3), f(c.wallTimeS, 1), q(c.status), f(c.cells, 0), q(c.geometryMode), q(r.flags.join('; '))].join(','));
  });
  return lines.join('\n');
}

function validationToJSON(v) {
  const r6 = (x) => (x === null || x === undefined || !Number.isFinite(x) ? null : +x.toPrecision(6));
  return {
    schema: 'aeroflow-validation/1',
    generated: new Date().toISOString(),
    tool: v.meta.tool || 'AeroFlow MCP Studio',
    model: v.meta.model || null,
    method: {
      estimate: 'Geometry-derived vortex-lattice method (planform and camber extracted from the uploaded mesh via a voxel signed-distance field), Trefftz-plane induced drag, flat-plate turbulent skin friction on the measured wetted area with a thickness form factor, Korn/Sears-Haack wave drag, empirical CLmax.',
      agreementBandsPct: v.meta.bands,
      momentReference: 'CM is compared about the same point as the reference: Fluent cases about the geometry bounding-box centre, other sources about 25 % MAC.'
    },
    geometry: Object.fromEntries(Object.entries(v.meta.geometry).map(([k, x]) => [k, r6(x)])),
    runtime: Object.fromEntries(Object.entries(v.runtime).map(([k, x]) => [k, r6(x)])),
    summary: Object.fromEntries(Object.entries(v.summary).map(([k, s]) => [k, s && Object.fromEntries(Object.entries(s).map(([a, b]) => [a, r6(b)]))])),
    slopes: v.slopes.map((s) => ({
      source: s.source, mach: r6(s.mach), altitude_m: r6(s.alt), points: s.n, alpha_range_deg: s.aRange,
      CLalpha_per_deg: { reference: r6(s.CLa.ref), estimate: r6(s.CLa.est), error_pct: r6(s.CLa.pct) },
      zero_lift_alpha_deg: { reference: r6(s.alpha0.ref), estimate: r6(s.alpha0.est) },
      CMalpha_per_deg: s.CMa && { reference: r6(s.CMa.ref), estimate: r6(s.CMa.est) },
      neutral_point_aft_of_moment_ref_cref: s.npShift && { reference: r6(s.npShift.ref), estimate: r6(s.npShift.est) }
    })),
    cases: v.rows.map((r) => ({
      source: r.c.source, label: r.c.label, file: r.c.file,
      conditions: { mach: r6(r.c.mach), aoa_deg: r6(r.c.aoa), sideslip_deg: r6(r.c.beta), altitude_m: r6(r.c.alt), ref_area_m2: r6(r.vlm.Sref), ref_chord_m: r6(r.vlm.cRef), velocity_ms: r6(r.vlm.V), reynolds: r6(r.vlm.Re) },
      reference: { CL: r6(r.c.CL), CD: r6(r.c.CD), CM: r6(r.c.CM), L_over_D: r6(r.refLD), status: r.c.status || null, wall_time_s: r6(r.c.wallTimeS), cells: r6(r.c.cells), geometry_mode: r.c.geometryMode || null, moment_reference: r.c.momentRef },
      estimate: { CL: r6(r.vlm.CL), CD: r6(r.vlm.CD), CD0: r6(r.vlm.cd0), CDi: r6(r.vlm.cdi), CDw: r6(r.vlm.cdw), CM: r6(r.vlm.CM), L_over_D: r6(r.vlm.LD), CLalpha_per_deg: r6(r.vlm.CLa), CMalpha_per_deg: r6(r.vlm.CMa), runtime_ms: r6(r.ms) },
      error: { dCL: r6(r.dCL), CL_pct: r6(r.pCL), dCD_counts: r6(r.dCD === null ? null : r.dCD * 1e4), CD_pct: r6(r.pCD), dCM: r6(r.dCM), LD_pct: r6(r.pLD) },
      grade: r.grade,
      flags: r.flags
    }))
  };
}

// ---------------------------------------------------------------------------
// 1L. PAYLOAD & CG — mass build-up, static margin, payload drag, trim
// ---------------------------------------------------------------------------
const PAYLOAD_PRESETS = [
  { name: 'EO gimbal camera', massKg: 0.30, cdaCm2: 25 },
  { name: 'Thermal camera', massKg: 0.18, cdaCm2: 15 },
  { name: 'Galvo laser turret', massKg: 0.45, cdaCm2: 35 },
  { name: 'Extra battery (internal)', massKg: 0.35, cdaCm2: 0 },
  { name: 'Custom item', massKg: 0.10, cdaCm2: 0 }
];

// aero = computeFlightAero at the current flight condition (its polar is at that Mach/altitude)
// cfg: { emptyMassKg, emptyCgMm, items:[{name, massKg, xMm, cdaCm2, on}], control: 'elevon'|'elevator',
//       flapChordPct (control chord % of its surface), flapSpanPct (elevons), tailVolume (elevator) }
function computeMassBalance(an, aero, mpu, cfg) {
  const g0 = 9.80665;
  const macMm = an.ref.c * mpu * 1000;
  const xLEmacMm = (an.ref.xLEmac - an.bbox.min[0]) * mpu * 1000;
  const lengthMm = an.length * mpu * 1000;
  const npPct = aero.xNpFraction * 100;
  const pctOf = (xMm) => ((xMm - xLEmacMm) / macMm) * 100;
  const items = (cfg.items || []).filter((it) => it.on !== false && it.massKg > 0 && Number.isFinite(it.xMm));
  const m0 = Math.max(cfg.emptyMassKg, 1e-6);
  const M = m0 + items.reduce((s, it) => s + it.massKg, 0);
  const xcgMm = (m0 * cfg.emptyCgMm + items.reduce((s, it) => s + it.massKg * it.xMm, 0)) / M;
  const cgPct = pctOf(xcgMm), cg0Pct = pctOf(cfg.emptyCgMm);
  const SM = npPct - cgPct, SM0 = npPct - cg0Pct;
  const dragItems = (cfg.items || []).filter((it) => it.on !== false);
  const dCD = dragItems.reduce((s, it) => s + Math.max(0, it.cdaCm2 || 0), 0) * 1e-4 / aero.Sref;

  const q = aero.dynamicPressure, S = aero.Sref;
  const W = M * g0, W0 = m0 * g0;
  const CLreq = W / (q * S), CLreq0 = W0 / (q * S);
  const Vstall = Math.sqrt((2 * W) / (aero.density * S * Math.max(aero.CLmax, 0.05)));
  const Vstall0 = Math.sqrt((2 * W0) / (aero.density * S * Math.max(aero.CLmax, 0.05)));

  const pol = aero.polar;
  let iPeak = 0;
  pol.forEach((p, i) => { if (p.aoa >= -2 && p.CL > pol[iPeak].CL) iPeak = i; });
  const atCL = (cl) => {
    for (let i = 1; i <= iPeak; i++) {
      const a = pol[i - 1], b = pol[i];
      if ((a.CL - cl) * (b.CL - cl) <= 0 && b.CL !== a.CL) {
        const t = (cl - a.CL) / (b.CL - a.CL);
        const L = (k) => a[k] + t * (b[k] - a[k]);
        return { aoa: L('aoa'), CL: cl, CD: L('CD'), CM: L('CM'), CLa: ((b.CL - a.CL) * 180) / Math.PI };
      }
    }
    return null;
  };
  const op = atCL(CLreq), op0 = atCL(CLreq0);
  const cmac_c = macMm / 1000 / aero.cRef;
  const cmAboutCg = (pt, cgP) => pt.CM + pt.CL * (cgP / 100 - 0.25) * cmac_c;

  // Elevon effectiveness (thin-airfoil plain flap on the MAC strip, 0.8 empirical factor)
  const E = Math.min(0.6, Math.max(0.05, (cfg.flapChordPct || (cfg.control === 'elevator' ? 35 : 20)) / 100));
  const spanFrac = Math.min(1, Math.max(0.05, (cfg.flapSpanPct || 50) / 100));
  const th = Math.acos(2 * E - 1);
  const tau = 1 - (th - Math.sin(th)) / Math.PI;
  const dcm4 = -0.5 * Math.sin(th) * (1 - Math.cos(th));
  const trimAt = (pt, cgP) => {
    if (!pt) return null;
    const CMcg = cmAboutCg(pt, cgP);
    const CLa = pt.CLa > 0.5 ? pt.CLa : 2 * Math.PI * 0.7;
    const Cmd = cfg.control === 'elevator'
      // tail elevator: Cmδ = −a_t·τ·η·V_H (a_t for a tail of aspect ratio ≈ 4, η = 0.9)
      ? -((2 * Math.PI * 4) / 6) * tau * 0.9 * Math.max(0.05, cfg.tailVolume || 0.45)
      // elevons on the wing trailing edge: lift increment at c/4 plus the flap's own c/4 moment
      : spanFrac * 0.8 * (CLa / (2 * Math.PI)) * cmac_c * (2 * Math.PI * tau * (cgP / 100 - 0.25) + dcm4); // per rad
    const dRad = Math.abs(Cmd) > 1e-6 ? -CMcg / Cmd : NaN;
    const CDt = pt.CD;
    return { aoa: pt.aoa, CL: pt.CL, CD: CDt, CMcg, Cmd: Cmd * Math.PI / 180, deltaDeg: (dRad * 180) / Math.PI };
  };
  const trim = trimAt(op, cgPct), trim0 = trimAt(op0, cg0Pct);
  const LD = trim ? trim.CL / (trim.CD + dCD) : null;
  const LDclean = trim ? trim.CL / trim.CD : null;
  const LD0 = trim0 ? trim0.CL / trim0.CD : null;

  const warnings = [];
  if (SM < 0) warnings.push({ level: 'bad', text: `CG is ${(-SM).toFixed(1)}% MAC behind the neutral point: statically unstable in pitch.` });
  else if (SM < 5) warnings.push({ level: 'warn', text: `Static margin ${SM.toFixed(1)}% MAC is below the usual 5% minimum.` });
  else if (SM > 30) warnings.push({ level: 'warn', text: `Static margin ${SM.toFixed(1)}% MAC: very nose-heavy, expect large trim deflection and drag.` });
  if (!op) warnings.push({ level: 'bad', text: `Needs CL ${CLreq.toFixed(2)} for level flight at ${aero.velocity.toFixed(1)} m/s, above CLmax ${aero.CLmax.toFixed(2)}: fly faster than the stall speed ${Vstall.toFixed(1)} m/s.` });
  else if (op.aoa > (aero.aStallDeg || 14) - 3) warnings.push({ level: 'warn', text: `Level flight needs α ${op.aoa.toFixed(1)}°, within 3° of stall.` });
  if (trim && Number.isFinite(trim.deltaDeg) && Math.abs(trim.deltaDeg) > 15) warnings.push({ level: 'warn', text: `Trim needs ${Math.abs(trim.deltaDeg).toFixed(0)}° of elevon: beyond the linear range; move the CG or add reflex.` });
  items.forEach((it) => {
    if (it.xMm < 0 || it.xMm > lengthMm) warnings.push({ level: 'warn', text: `"${it.name}" is outside the airframe (x = ${it.xMm.toFixed(0)} mm, length ${lengthMm.toFixed(0)} mm).` });
  });

  return {
    M, m0, W, xcgMm, cgPct, cg0Pct, npPct, SM, SM0, macMm, xLEmacMm, lengthMm,
    xNpMm: xLEmacMm + (npPct / 100) * macMm,
    dCD, dCDcounts: dCD * 1e4, CLreq, CLreq0, Vstall, Vstall0,
    trim, trim0, LD, LDclean, LD0, flap: { E, spanFrac, tau, control: cfg.control === 'elevator' ? 'elevator' : 'elevon' }, warnings, items
  };
}

// ---------------------------------------------------------------------------
// 1M. SAMPLE AIRFRAMES — procedurally lofted, closed surfaces (CAD frame, mm:
//     X aft from the nose, Y span, Z up). Exported as binary STL.
// ---------------------------------------------------------------------------
function nacaSection(m, p, t, n) {
  // closed-trailing-edge NACA 4-digit ring: TE → upper → LE → lower → (TE)
  const yc = (u) => (m <= 0 ? 0 : u < p ? (m / (p * p)) * (2 * p * u - u * u) : (m / ((1 - p) ** 2)) * (1 - 2 * p + 2 * p * u - u * u));
  const yt = (u) => 5 * t * (0.2969 * Math.sqrt(u) - 0.126 * u - 0.3516 * u * u + 0.2843 * u ** 3 - 0.1036 * u ** 4);
  const ring = [];
  for (let j = n; j >= 0; j--) { const u = 0.5 * (1 - Math.cos((Math.PI * j) / n)); ring.push([u, yc(u) + yt(u)]); }
  for (let j = 1; j < n; j++) { const u = 0.5 * (1 - Math.cos((Math.PI * j) / n)); ring.push([u, yc(u) - yt(u)]); }
  return ring;
}

function _loftRings(out, rings, capStart = true, capEnd = true) {
  const n = rings[0].length;
  const tri = (a, b, c) => out.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
  for (let i = 0; i < rings.length - 1; i++) {
    const A = rings[i], B = rings[i + 1];
    for (let j = 0; j < n; j++) {
      const j1 = (j + 1) % n;
      tri(A[j], A[j1], B[j1]);
      tri(A[j], B[j1], B[j]);
    }
  }
  const cent = (R) => R.reduce((s, p) => [s[0] + p[0] / n, s[1] + p[1] / n, s[2] + p[2] / n], [0, 0, 0]);
  if (capStart) { const R = rings[0], c = cent(R); for (let j = 0; j < n; j++) tri(c, R[(j + 1) % n], R[j]); }
  if (capEnd) { const R = rings[rings.length - 1], c = cent(R); for (let j = 0; j < n; j++) tri(c, R[j], R[(j + 1) % n]); }
}

function _orientOutward(arr, start) {
  // flip a closed body if its signed volume is negative
  let v = 0;
  for (let i = start; i < arr.length; i += 9) {
    const [ax, ay, az, bx, by, bz, cx, cy, cz] = arr.slice(i, i + 9);
    v += ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx);
  }
  if (v < 0) {
    for (let i = start; i < arr.length; i += 9) {
      for (let k = 0; k < 3; k++) { const t = arr[i + 3 + k]; arr[i + 3 + k] = arr[i + 6 + k]; arr[i + 6 + k] = t; }
    }
  }
}

// Lifting surface. Horizontal: spans ±b/2 in Y. Vertical: spans 0..b in Z at lateral offset y0.
function _liftingSurface(out, o) {
  const start = out.length;
  const ring = nacaSection(o.m || 0, o.p || 0.4, o.t, o.nc || 24);
  const half = o.vertical ? o.b : o.b / 2;
  const ns = o.ns || 16;
  const tanS = Math.tan(((o.sweepDeg || 0) * Math.PI) / 180), tanD = Math.tan(((o.dihedralDeg || 0) * Math.PI) / 180);
  const params = o.vertical ? Array.from({ length: ns + 1 }, (_, i) => i / ns) : Array.from({ length: 2 * ns + 1 }, (_, i) => -1 + i / ns);
  const rings = params.map((s) => {
    const a = Math.abs(s);
    const c = o.cRoot + (o.cTip - o.cRoot) * a;
    const xle = o.xLE + a * half * tanS;
    const tw = (((o.incidenceDeg || 0) + (o.twistTipDeg || 0) * a) * Math.PI) / 180;
    const ct = Math.cos(tw), st = Math.sin(tw);
    return ring.map(([u, v]) => {
      let x = (u - 0.25) * c, z = v * c;
      if (!o.vertical) { const xr = x * ct + z * st, zr = z * ct - x * st; x = xr; z = zr; }
      x += xle + 0.25 * c;
      return o.vertical ? [x, (o.y0 || 0) + z, (o.z0 || 0) + s * half] : [x, s * half, (o.z0 || 0) + a * half * tanD + z];
    });
  });
  _loftRings(out, rings);
  _orientOutward(out, start);
}

function _bodyOfRevolution(out, o) {
  const start = out.length;
  const nr = o.nr || 24, nx = o.nx || 48;
  const rings = [];
  for (let i = 1; i < nx; i++) {
    const s = 0.5 * (1 - Math.cos((Math.PI * i) / nx));
    const x = o.x0 + s * o.L;
    const r = o.radius(s);
    rings.push(Array.from({ length: nr }, (_, k) => {
      const ph = (2 * Math.PI * k) / nr;
      return [x, (o.y0 || 0) + r * Math.cos(ph), (o.z0 || 0) + r * Math.sin(ph)];
    }));
  }
  _loftRings(out, rings, true, true);
  _orientOutward(out, start);
}

const SAMPLE_AIRFRAMES = [
  { id: 'conventional', fileName: 'Sample_Conventional_UAV_2m.stl', label: 'Conventional UAV', badge: '2.0 m span · tail' },
  { id: 'flyingwing', fileName: 'Sample_FlyingWing_1p5m.stl', label: 'Flying wing', badge: '1.5 m span · winglets' }
];

function buildSampleAirframe(id) {
  const out = [];
  if (id === 'flyingwing') {
    _bodyOfRevolution(out, { x0: 0, L: 560, z0: 10, radius: (s) => 58 * Math.pow(Math.sin(Math.PI * s), 0.55) });
    _liftingSurface(out, { xLE: 140, b: 1500, cRoot: 380, cTip: 150, sweepDeg: 26, dihedralDeg: 1.5, t: 0.11, m: 0.015, p: 0.35, incidenceDeg: 2, twistTipDeg: -5, z0: 8, ns: 20 });
    const tanS = Math.tan((26 * Math.PI) / 180);
    const xTip = 140 + 750 * tanS, zTip = 8 + 750 * Math.tan((1.5 * Math.PI) / 180);
    [-1, 1].forEach((side) => _liftingSurface(out, { vertical: true, xLE: xTip + 10, y0: side * 748, z0: zTip, b: 130, cRoot: 135, cTip: 80, sweepDeg: 38, t: 0.08, ns: 6, nc: 16 }));
  } else {
    _bodyOfRevolution(out, {
      x0: 0, L: 1300, radius: (s) => {
        if (s < 0.22) return 65 * Math.sqrt(1 - ((0.22 - s) / 0.22) ** 2);
        if (s < 0.55) return 65;
        return 65 - (65 - 16) * Math.pow((s - 0.55) / 0.45, 1.2);
      }
    });
    _liftingSurface(out, { xLE: 400, b: 2000, cRoot: 250, cTip: 170, sweepDeg: 2, dihedralDeg: 3, t: 0.12, m: 0.02, p: 0.4, incidenceDeg: 2, twistTipDeg: -2, z0: 28, ns: 22 });
    _liftingSurface(out, { xLE: 1110, b: 560, cRoot: 150, cTip: 105, sweepDeg: 10, t: 0.10, incidenceDeg: -0.3, z0: 6, ns: 10, nc: 18 });
    _liftingSurface(out, { vertical: true, xLE: 1080, y0: 0, z0: 12, b: 230, cRoot: 190, cTip: 110, sweepDeg: 32, t: 0.10, ns: 8, nc: 18 });
  }
  return new Float32Array(out);
}

function trianglesToBinarySTL(pos, header = 'AeroFlow sample airframe (mm)') {
  const n = pos.length / 9;
  const buf = new ArrayBuffer(84 + 50 * n);
  const dv = new DataView(buf);
  for (let i = 0; i < Math.min(80, header.length); i++) dv.setUint8(i, header.charCodeAt(i) & 0x7f);
  dv.setUint32(80, n, true);
  let o = 84;
  for (let t = 0; t < n; t++) {
    const b = t * 9;
    const ux = pos[b + 3] - pos[b], uy = pos[b + 4] - pos[b + 1], uz = pos[b + 5] - pos[b + 2];
    const vx = pos[b + 6] - pos[b], vy = pos[b + 7] - pos[b + 1], vz = pos[b + 8] - pos[b + 2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const l = Math.hypot(nx, ny, nz) || 1;
    nx /= l; ny /= l; nz /= l;
    [nx, ny, nz].forEach((v, k) => dv.setFloat32(o + 4 * k, v, true));
    for (let k = 0; k < 9; k++) dv.setFloat32(o + 12 + 4 * k, pos[b + k], true);
    o += 50;
  }
  return buf;
}

// ============================================================================
// 2. PYFLUENT + MODEL CONTEXT PROTOCOL (MCP) PYTHON SERVER CODE GENERATOR
// ============================================================================
function generatePyFluentMCPCode(state, aero, cadInfo) {
  // Emits the known-working aero_mcp_server.py verbatim; only the default
  // arguments of run_automated_external_aero_cfd() change with the app state.
  // Mesh-size defaults (prism_layers=5, iterations=50, cpu_cores=4) stay at the
  // student-licence-safe values of the working script.
  const pyFloat = (v, d = 4) => {
    const n = Number.isFinite(v) ? +v.toFixed(d) : 0;
    const s = String(n);
    return /[.eE]/.test(s) ? s : `${s}.0`;
  };
  const P = {
    cad: String(state.cadFileName || 'Drone100.stl').replace(/\\/g, '\\\\').replace(/"/g, '\\"'),
    mach: pyFloat(state.mach, 3),
    aoa: pyFloat(state.aoa, 2),
    beta: pyFloat(state.sideslip, 2),
    alt: pyFloat(state.altitude, 1),
    chord: pyFloat(aero.hasModel ? aero.cRef : 0.35, 4),
    area: pyFloat(aero.hasModel ? aero.Sref : 0.65, 4),
    yplus: pyFloat(state.targetYPlus, 2),
    turb: state.turbulence || 'k-omega-sst',
    // CAD axes -> tunnel axes (nose -X, up +Z, span +Y). Viewer body frame is (x aft, y up, z span),
    // so tunnel = [x_body, -z_body, y_body] = [R[0], -R[2], R[1]] applied to CAD coordinates.
    orient: (() => {
      const R = cadInfo?.R;
      const M = R ? [R[0], R[2].map((v) => -v), R[1]] : [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
      return `[${M.map((row) => `[${row.map((v) => pyFloat(v, 1)).join(', ')}]`).join(', ')}]`;
    })(),
    meshLevel: { coarse: 'coarse', medium: 'medium', fine: 'fine', ultra: 'fine' }[state.meshDensity] || 'medium',
    estimate: aero.hasModel
      ? `{"CL": ${pyFloat(aero.CL, 5)}, "CD": ${pyFloat(aero.CD, 6)}, "CM": ${pyFloat(aero.CM, 5)}, "L_over_D": ${pyFloat(aero.LD, 3)}, "lift_N": ${pyFloat(aero.liftN, 3)}, "drag_N": ${pyFloat(aero.dragN, 4)}}`
      : '{}'
  };
  return String.raw`#!/usr/bin/env python3
"""
AeroFlow MCP Server — Automated Headless Ansys Fluent External Aerodynamics
Generates a 100% 2-manifold aircraft surface ('wall_aircraft') inside a 3-zone
wind tunnel ('velocity_inlet', 'pressure_outlet', 'symmetry_tunnel') and returns
converged Ansys Fluent CL, CD, Lift (N), and Drag (N).
"""

import datetime
import json
import math
import os
import struct
import time
import numpy as np

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer

try:
    import ansys.fluent.core as pyfluent
    HAS_PYFLUENT = True
except ImportError:
    pyfluent = None
    HAS_PYFLUENT = False

mcp = MCPServer("AeroFlow-Ansys-CFD")

MT_TABLE = {
    1:  [((0, 1), (0, 2), (0, 3))],
    2:  [((1, 0), (1, 3), (1, 2))],
    3:  [((0, 3), (0, 2), (1, 2)), ((0, 3), (1, 2), (1, 3))],
    4:  [((2, 0), (2, 1), (2, 3))],
    5:  [((0, 1), (2, 1), (2, 3)), ((0, 1), (2, 3), (0, 3))],
    6:  [((1, 0), (1, 3), (2, 3)), ((1, 0), (2, 3), (2, 0))],
    7:  [((3, 0), (3, 2), (3, 1))],
    8:  [((3, 0), (3, 1), (3, 2))],
    9:  [((0, 1), (0, 2), (3, 2)), ((0, 1), (3, 2), (3, 1))],
    10: [((1, 0), (3, 0), (3, 2)), ((1, 0), (3, 2), (1, 2))],
    11: [((2, 0), (2, 3), (2, 1))],
    12: [((2, 0), (2, 1), (3, 1)), ((2, 0), (3, 1), (3, 0))],
    13: [((1, 0), (1, 2), (1, 3))],
    14: [((0, 1), (0, 3), (0, 2))],
}

CORNER_OFFSETS = np.array([
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]
], dtype=np.int64)

KUHN_TETS = [
    (0, 5, 1, 6),
    (0, 1, 2, 6),
    (0, 2, 3, 6),
    (0, 3, 7, 6),
    (0, 7, 4, 6),
    (0, 4, 5, 6),
]


def _taubin_smooth(verts: np.ndarray, faces: np.ndarray, iterations: int = 12) -> np.ndarray:
    """Volume-preserving Taubin (lambda/mu) surface smoothing."""
    v = verts.copy()
    n_v = len(v)
    edges = np.vstack([
        faces[:, [0, 1]], faces[:, [1, 0]],
        faces[:, [1, 2]], faces[:, [2, 1]],
        faces[:, [2, 0]], faces[:, [0, 2]]
    ])
    deg = np.bincount(edges[:, 0], minlength=n_v).astype(np.float64)
    deg = np.maximum(deg, 1.0)[:, None]

    for _ in range(iterations):
        for weight in (0.48, -0.50):
            neighbor_sum = np.zeros_like(v)
            np.add.at(neighbor_sum, edges[:, 0], v[edges[:, 1]])
            lap = (neighbor_sum / deg) - v
            v += weight * lap
    return v


def _build_wind_tunnel_zones(bx0, by0, bz0, bx1, by1, bz1, nx=10, ny=8, nz=8) -> dict:
    """
    Builds separate triangulated wind-tunnel zones:
    - 'velocity_inlet' at x = bx0
    - 'pressure_outlet' at x = bx1
    - 'symmetry_tunnel' on the 4 side/top/bottom walls
    """
    xs = np.linspace(bx0, bx1, nx + 1)
    ys = np.linspace(by0, by1, ny + 1)
    zs = np.linspace(bz0, bz1, nz + 1)

    def make_patch(u_arr, v_arr, fixed_val, axis, flip=False):
        tris = []
        for i in range(len(u_arr) - 1):
            for j in range(len(v_arr) - 1):
                u0, u1 = u_arr[i], u_arr[i + 1]
                v0, v1 = v_arr[j], v_arr[j + 1]
                if axis == 0:
                    p00, p10, p11, p01 = [fixed_val, u0, v0], [fixed_val, u1, v0], [fixed_val, u1, v1], [fixed_val, u0, v1]
                elif axis == 1:
                    p00, p10, p11, p01 = [u0, fixed_val, v0], [u1, fixed_val, v0], [u1, fixed_val, v1], [u0, fixed_val, v1]
                else:
                    p00, p10, p11, p01 = [u0, v0, fixed_val], [u1, v0, fixed_val], [u1, v1, fixed_val], [u0, v1, fixed_val]
                if flip:
                    tris.append([p00, p11, p10])
                    tris.append([p00, p01, p11])
                else:
                    tris.append([p00, p10, p11])
                    tris.append([p00, p11, p01])
        return np.array(tris, dtype=np.float64)

    inlet_tris = make_patch(ys, zs, bx0, axis=0, flip=True)
    outlet_tris = make_patch(ys, zs, bx1, axis=0, flip=False)
    sym_tris = np.vstack([
        make_patch(xs, zs, by0, axis=1, flip=False),
        make_patch(xs, zs, by1, axis=1, flip=True),
        make_patch(xs, ys, bz0, axis=2, flip=True),
        make_patch(xs, ys, bz1, axis=2, flip=False),
    ])
    return {
        "velocity_inlet": inlet_tris,
        "pressure_outlet": outlet_tris,
        "symmetry_tunnel": sym_tris
    }


def _write_multi_solid_ascii_stl(filepath: str, solids: dict):
    """Writes a multi-solid ASCII STL so Fluent creates separate named face zones."""
    fmt = ("  facet normal %.6e %.6e %.6e\n    outer loop\n"
           "      vertex %.6e %.6e %.6e\n      vertex %.6e %.6e %.6e\n      vertex %.6e %.6e %.6e\n"
           "    endloop\n  endfacet")
    with open(filepath, "w", encoding="ascii") as f:
        for solid_name, tris in solids.items():
            u = tris[:, 1] - tris[:, 0]
            v = tris[:, 2] - tris[:, 0]
            norms = np.cross(u, v)
            lens = np.linalg.norm(norms, axis=1, keepdims=True)
            valid = lens[:, 0] > 1e-12
            tris = tris[valid]
            norms = norms[valid] / lens[valid]
            f.write(f"solid {solid_name}\n")
            if len(tris):
                np.savetxt(f, np.hstack([norms, tris.reshape(-1, 9)]), fmt=fmt)
            f.write(f"endsolid {solid_name}\n")


def _rotation_matrix(axis, angle_rad):
    """Right-handed rotation about 'axis' by angle_rad (Rodrigues)."""
    a = np.asarray(axis, dtype=np.float64)
    x, y, z = a / np.linalg.norm(a)
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    C = 1.0 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C]
    ])


def _watertight_check(tris):
    """Returns (is_watertight, open_edges, nonmanifold_edges) after welding identical vertices."""
    v = tris.reshape(-1, 3)
    vmin = v.min(axis=0)
    scale = max(float(np.ptp(v, axis=0).max()), 1e-12)
    q = np.round((v - vmin) / (scale * 1e-6)).astype(np.int64)
    key = (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]
    _, inv = np.unique(key, return_inverse=True)
    f = np.asarray(inv).reshape(-1, 3).astype(np.int64)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    n_v = int(f.max()) + 1 if len(f) else 1
    _, counts = np.unique(e[:, 0] * n_v + e[:, 1], return_counts=True)
    n_open, n_nm = int(np.sum(counts == 1)), int(np.sum(counts > 2))
    return (n_open == 0 and n_nm == 0), n_open, n_nm


def _voxel_rebuild(tris_m: np.ndarray, grid_res: int, min_thickness_m: float = 0.0, close_gap_m: float = 0.0) -> np.ndarray:
    """
    Watertight 2-manifold surface from a fine voxel grid: dense surface sampling,
    flood-filled interior, marching tetrahedra, Taubin smoothing.
    min_thickness_m: every surface is offset outward by half of this, so thin parts (trailing
    edges, thin tails) are at least about this thick. It must be >= the surface cell size, otherwise
    Fluent's remeshed upper and lower skins cross ("edge intersects face").
    close_gap_m: gaps between parts narrower than this are bridged (morphological closing), for
    the same reason: two surfaces closer than ~1 cell cannot be meshed without intersecting.
    """
    verts_m = tris_m.reshape(-1, 3)
    bmin, bmax = verts_m.min(axis=0), verts_m.max(axis=0)
    bsize = bmax - bmin
    h = float(bsize.max()) / grid_res
    if min_thickness_m > 0:
        h = min(h, 0.8 * min_thickness_m)  # resolve the thin parts we are about to thicken
    extra = 0.5 * min_thickness_m / h       # outward offset in voxels
    pad = (4 + int(math.ceil(extra))) * h
    origin = bmin - pad
    nx, ny, nz = (np.ceil((bsize + 2 * pad) / h).astype(int) + 2).tolist()
    surf = np.zeros((nx, ny, nz), dtype=bool)

    def mark(pts):
        idx = np.floor((pts - origin) / h).astype(int)
        idx[:, 0] = np.clip(idx[:, 0], 1, nx - 2)
        idx[:, 1] = np.clip(idx[:, 1], 1, ny - 2)
        idx[:, 2] = np.clip(idx[:, 2], 1, nz - 2)
        surf[idx[:, 0], idx[:, 1], idx[:, 2]] = True

    v0, v1, v2 = tris_m[:, 0], tris_m[:, 1], tris_m[:, 2]
    edge = np.max(np.stack([np.linalg.norm(v1 - v0, axis=1), np.linalg.norm(v2 - v1, axis=1),
                            np.linalg.norm(v0 - v2, axis=1)]), axis=0)
    nsub = np.clip(np.ceil(edge / (0.45 * h)).astype(int), 1, 96)
    for k in np.unique(nsub):
        sel = nsub == k
        A, B, C = v0[sel], v1[sel], v2[sel]
        for i in range(k + 1):
            for j in range(k + 1 - i):
                a, b = i / k, j / k
                mark(A * (1.0 - a - b) + B * a + C * b)

    def dilate(m, k):
        for _ in range(k):
            g = m.copy()
            g[1:] |= m[:-1]; g[:-1] |= m[1:]
            g[:, 1:] |= m[:, :-1]; g[:, :-1] |= m[:, 1:]
            g[:, :, 1:] |= m[:, :, :-1]; g[:, :, :-1] |= m[:, :, 1:]
            m = g
        return m

    def erode(m, k):
        return ~dilate(~m, k)

    def flood_fill_solid(shell):
        try:
            from scipy import ndimage
            return ndimage.binary_fill_holes(shell)
        except ImportError:
            ext = np.zeros_like(shell)
            ext[0, :, :] = ext[-1, :, :] = True
            ext[:, 0, :] = ext[:, -1, :] = True
            ext[:, :, 0] = ext[:, :, -1] = True
            ext &= ~shell
            count = int(ext.sum())
            while True:
                ext = dilate(ext, 1) & ~shell
                new_count = int(ext.sum())
                if new_count == count:
                    break
                count = new_count
            return ~ext

    # Close small holes (open edges, tiny gaps) before filling; escalate if the interior still leaks.
    n_surf = int(surf.sum())
    for k in (0, 2, 4, 6):
        shell = dilate(surf, k) if k else surf
        solid = flood_fill_solid(shell)
        if k:
            solid = erode(solid, k) | surf
        if int(solid.sum()) - n_surf > 0.25 * n_surf:
            break

    k_gap = int(math.ceil(0.5 * close_gap_m / h + 0.25)) if close_gap_m > 0 else 0
    if k_gap:
        try:
            from scipy import ndimage
            cube = np.ones((3, 3, 3), dtype=bool)  # cube element also bridges thin parts that meet edge-on
            closed = ndimage.binary_closing(np.pad(solid, k_gap + 1), structure=cube, iterations=k_gap)
            solid = closed[k_gap + 1:-(k_gap + 1), k_gap + 1:-(k_gap + 1), k_gap + 1:-(k_gap + 1)] | solid
        except ImportError:
            def dilate_cube(m, k):
                for _ in range(k):
                    for ax in range(3):
                        g = m.copy()
                        sl_a = [slice(None)] * 3; sl_b = [slice(None)] * 3
                        sl_a[ax] = slice(1, None); sl_b[ax] = slice(None, -1)
                        g[tuple(sl_a)] |= m[tuple(sl_b)]
                        g[tuple(sl_b)] |= m[tuple(sl_a)]
                        m = g
                return m
            solid = ~dilate_cube(~dilate_cube(solid, k_gap), k_gap) | solid

    try:
        from scipy import ndimage
        d_out, near = ndimage.distance_transform_edt(~solid, return_indices=True)
        d_in = ndimage.distance_transform_edt(solid)
        sdf = np.where(solid, -(d_in - 0.5), d_out - 0.5)
        if extra > 0:
            # Selective thickening: only parts thinner than min_thickness are pushed outward.
            # Local half-thickness ~ max inside-distance within the target radius.
            r = max(1, int(math.ceil(extra)) + 1)
            half_t = ndimage.maximum_filter(d_in, size=2 * r + 1)
            half_t_at_surface = half_t[near[0], near[1], near[2]]  # carry to exterior voxels
            del near
            need = np.clip(extra + 0.5 - half_t_at_surface, 0.0, extra)
            need = ndimage.gaussian_filter(need, 1.0)
            extra = need  # per-voxel offset field instead of a uniform one
    except ImportError:
        occ = np.where(solid, -1.0, 1.0)
        for _ in range(2):
            occ[1:-1, 1:-1, 1:-1] = (
                occ[1:-1, 1:-1, 1:-1] * 2.0 +
                occ[2:, 1:-1, 1:-1] + occ[:-2, 1:-1, 1:-1] +
                occ[1:-1, 2:, 1:-1] + occ[1:-1, :-2, 1:-1] +
                occ[1:-1, 1:-1, 2:] + occ[1:-1, 1:-1, :-2]
            ) / 8.0
        sdf = np.where(solid, -0.5, 0.5) + 0.5 * occ
        # without scipy, thicken by whole-voxel dilation
        solid_t = dilate(solid, int(round(extra)))
        sdf = np.where(solid_t & ~solid, -0.25, sdf)
        extra = extra - round(extra)
    # zero level near the sampled surface (~1/8 voxel out), pushed outward by 'extra' voxels
    phi = (sdf - extra + 0.375).astype(np.float64)
    return _marching_tets(phi, origin, h, nx, ny, nz, taubin_iters=8)


def _marching_tets(phi, origin, h, nx, ny, nz, taubin_iters=8):
    phi = phi.copy()
    phi[0, :, :] = phi[-1, :, :] = 1.0
    phi[:, 0, :] = phi[:, -1, :] = 1.0
    phi[:, :, 0] = phi[:, :, -1] = 1.0
    phi = np.where(np.abs(phi) < 1e-6, 1e-6, phi)

    c = [
        phi[:-1, :-1, :-1], phi[1:, :-1, :-1], phi[1:, 1:, :-1], phi[:-1, 1:, :-1],
        phi[:-1, :-1, 1:],  phi[1:, :-1, 1:],  phi[1:, 1:, 1:],  phi[:-1, 1:, 1:]
    ]
    neg = c[0] < 0
    pos = c[0] > 0
    for ci in c[1:]:
        neg |= (ci < 0)
        pos |= (ci > 0)
    active_ijk = np.argwhere(neg & pos)

    stride_y = nx + 1
    stride_z = (nx + 1) * (ny + 1)
    n_grid_verts = np.int64((nx + 1) * (ny + 1) * (nz + 1))

    def grid_vid(ijk):
        return ijk[:, 0].astype(np.int64) + ijk[:, 1] * stride_y + ijk[:, 2].astype(np.int64) * stride_z

    edge_keys_list, edge_p0_list, edge_p1_list, edge_val0_list, edge_val1_list = [], [], [], [], []
    for tet in KUHN_TETS:
        tc = [CORNER_OFFSETS[k] for k in tet]
        tp = [phi[active_ijk[:, 0] + tc[k][0], active_ijk[:, 1] + tc[k][1], active_ijk[:, 2] + tc[k][2]] for k in range(4)]
        mask = (
            (tp[0] < 0).astype(int) |
            ((tp[1] < 0).astype(int) << 1) |
            ((tp[2] < 0).astype(int) << 2) |
            ((tp[3] < 0).astype(int) << 3)
        )
        for m_val, tri_specs in MT_TABLE.items():
            sel = np.nonzero(mask == m_val)[0]
            if len(sel) == 0:
                continue
            base_ijk = active_ijk[sel]
            for tri in tri_specs:
                for a_loc, b_loc in tri:
                    ijk_a = base_ijk + tc[a_loc]
                    ijk_b = base_ijk + tc[b_loc]
                    id_a = grid_vid(ijk_a)
                    id_b = grid_vid(ijk_b)
                    lo = np.minimum(id_a, id_b)
                    hi = np.maximum(id_a, id_b)
                    edge_keys_list.append(lo * n_grid_verts + hi)
                    edge_p0_list.append(origin + ijk_a * h)
                    edge_p1_list.append(origin + ijk_b * h)
                    edge_val0_list.append(tp[a_loc][sel])
                    edge_val1_list.append(tp[b_loc][sel])

    all_keys = np.concatenate(edge_keys_list)
    all_p0 = np.vstack(edge_p0_list)
    all_p1 = np.vstack(edge_p1_list)
    all_v0 = np.concatenate(edge_val0_list)
    all_v1 = np.concatenate(edge_val1_list)

    uniq_keys, first_idx, inv = np.unique(all_keys, return_index=True, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    t_interp = (all_v0[first_idx] / (all_v0[first_idx] - all_v1[first_idx]))[:, None]
    t_interp = np.clip(t_interp, 0.05, 0.95)
    mesh_verts = all_p0[first_idx] + t_interp * (all_p1[first_idx] - all_p0[first_idx])

    faces = []
    offset = 0
    for tet in KUHN_TETS:
        tc = [CORNER_OFFSETS[k] for k in tet]
        tp = [phi[active_ijk[:, 0] + tc[k][0], active_ijk[:, 1] + tc[k][1], active_ijk[:, 2] + tc[k][2]] for k in range(4)]
        mask = (
            (tp[0] < 0).astype(int) |
            ((tp[1] < 0).astype(int) << 1) |
            ((tp[2] < 0).astype(int) << 2) |
            ((tp[3] < 0).astype(int) << 3)
        )
        for m_val, tri_specs in MT_TABLE.items():
            n_sel = int(np.sum(mask == m_val))
            if n_sel == 0:
                continue
            for _ in tri_specs:
                v_idx0 = inv[offset:offset + n_sel]
                v_idx1 = inv[offset + n_sel:offset + 2 * n_sel]
                v_idx2 = inv[offset + 2 * n_sel:offset + 3 * n_sel]
                offset += 3 * n_sel
                faces.append(np.column_stack([v_idx0, v_idx1, v_idx2]))

    mesh_faces = np.vstack(faces)
    keep_f = (
        (mesh_faces[:, 0] != mesh_faces[:, 1]) &
        (mesh_faces[:, 1] != mesh_faces[:, 2]) &
        (mesh_faces[:, 2] != mesh_faces[:, 0])
    )
    mesh_faces = mesh_faces[keep_f]
    mesh_verts = _taubin_smooth(mesh_verts, mesh_faces, iterations=taubin_iters)
    return mesh_verts[mesh_faces]


def _legacy_rebuild(tris_m: np.ndarray, grid_res: int = 96) -> np.ndarray:
    """
    The original (known-to-mesh) reconstruction: coarse grid + one-voxel dilation. Every gap and
    thin edge is merged, so it always meshes, but the shape is inflated (drag reads high).
    """
    verts_m = tris_m.reshape(-1, 3)
    bmin, bmax = verts_m.min(axis=0), verts_m.max(axis=0)
    bsize = bmax - bmin
    max_dim_m = float(bsize.max())
    h = max_dim_m / grid_res
    pad = 4 * h
    origin = bmin - pad
    nx, ny, nz = (np.ceil((bsize + 2 * pad) / h).astype(int) + 2).tolist()
    surf = np.zeros((nx, ny, nz), dtype=bool)
    v0, v1, v2 = tris_m[:, 0], tris_m[:, 1], tris_m[:, 2]
    for a in (0.0, 0.25, 0.5, 0.75, 1.0):
        for b in np.linspace(0.0, 1.0 - a, max(1, int(round((1.0 - a) * 4)) + 1)):
            pts = v0 * (1.0 - a - b) + v1 * a + v2 * b
            idx = np.floor((pts - origin) / h).astype(int)
            idx[:, 0] = np.clip(idx[:, 0], 1, nx - 2)
            idx[:, 1] = np.clip(idx[:, 1], 1, ny - 2)
            idx[:, 2] = np.clip(idx[:, 2], 1, nz - 2)
            surf[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    thick = surf.copy()
    for dx, dy, dz in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]:
        thick[1:-1, 1:-1, 1:-1] |= surf[1 + dx:nx - 1 + dx, 1 + dy:ny - 1 + dy, 1 + dz:nz - 1 + dz]
    phi = np.where(thick, -1.0, 1.0).astype(np.float64)
    for _ in range(2):
        phi[1:-1, 1:-1, 1:-1] = (
            phi[1:-1, 1:-1, 1:-1] * 2.0 +
            phi[2:, 1:-1, 1:-1] + phi[:-2, 1:-1, 1:-1] +
            phi[1:-1, 2:, 1:-1] + phi[1:-1, :-2, 1:-1] +
            phi[1:-1, 1:-1, 2:] + phi[1:-1, 1:-1, :-2]
        ) / 8.0
    return _marching_tets(phi, origin, h, nx, ny, nz, taubin_iters=12)


def prepare_student_safe_external_stl(input_stl_path: str, grid_res: int = 256, geometry_mode: str = "auto",
                                      orientation=None, aoa_deg: float = 0.0, sideslip_deg: float = 0.0,
                                      min_thickness_m: float = 0.0, allow_original: bool = True,
                                      close_gap_m: float = 0.0):
    """
    Places the aircraft in the tunnel frame (nose -> -X, up -> +Z, span -> Y), pitches it
    nose-up by aoa_deg and yaws it by sideslip_deg, then writes 'wall_aircraft' plus the
    wind-tunnel zones ('velocity_inlet', 'pressure_outlet', 'symmetry_tunnel').

    geometry_mode: "original" = use your triangles as-is (best accuracy, needs a watertight STL)
                   "rebuild"  = watertight voxel reconstruction (robust, slightly smoothed)
                   "auto"     = original if watertight (and allow_original), otherwise rebuild
                   "legacy"   = the original coarse, inflated reconstruction (always meshes)
    """
    with open(input_stl_path, "rb") as f:
        header = f.read(84)
        n_tris = struct.unpack("<I", header[80:84])[0]
        raw = np.fromfile(f, dtype=np.dtype([
            ("normal", "<f4", (3,)),
            ("v", "<f4", (3, 3)),
            ("attr", "<u2")
        ]), count=n_tris)

    verts = raw["v"].reshape(-1, 3).astype(np.float64)
    vmin, vmax = verts.min(axis=0), verts.max(axis=0)
    extents = vmax - vmin
    max_dim_raw = float(extents.max())

    unit_scale = 0.001 if max_dim_raw > 300 else (0.01 if max_dim_raw > 90 else 1.0)
    detected_unit = "mm" if unit_scale == 0.001 else ("cm" if unit_scale == 0.01 else "m")

    center = 0.5 * (vmin + vmax)
    verts_m = (verts - center) * unit_scale

    M = np.asarray(orientation if orientation is not None else np.eye(3), dtype=np.float64)
    R = (_rotation_matrix([0.0, 0.0, 1.0], math.radians(sideslip_deg))
         @ _rotation_matrix([0.0, 1.0, 0.0], math.radians(aoa_deg)) @ M)
    verts_m = verts_m @ R.T
    tris_m = verts_m.reshape(-1, 3, 3)
    bmin, bmax = verts_m.min(axis=0), verts_m.max(axis=0)
    max_dim_m = float((bmax - bmin).max())

    watertight, n_open, n_nm = _watertight_check(tris_m)
    use_original = geometry_mode == "original" or (geometry_mode == "auto" and watertight and allow_original)
    if geometry_mode == "legacy":
        aircraft_tris = _legacy_rebuild(tris_m)
        mode_used = "legacy"
    elif use_original:
        area = np.linalg.norm(np.cross(tris_m[:, 1] - tris_m[:, 0], tris_m[:, 2] - tris_m[:, 0]), axis=1)
        aircraft_tris = tris_m[area > 1e-14]
        mode_used = "original"
    else:
        aircraft_tris = _voxel_rebuild(tris_m, grid_res, min_thickness_m, close_gap_m)
        mode_used = "rebuild"

    pad_box = max_dim_m * 2.5
    tunnel_zones = _build_wind_tunnel_zones(
        -pad_box, -pad_box * 0.8, -pad_box,
        pad_box * 2.0, pad_box * 0.8, pad_box
    )

    solids = {"wall_aircraft": aircraft_tris}
    solids.update(tunnel_zones)

    out_stl = os.path.splitext(os.path.abspath(input_stl_path))[0] + "_fluent_ready.stl"
    _write_multi_solid_ascii_stl(out_stl, solids)

    total_tris = sum(len(t) for t in solids.values())
    return {
        "out_stl": out_stl,
        "orig_triangles": int(n_tris),
        "ready_triangles": int(total_tris),
        "aircraft_triangles": int(len(aircraft_tris)),
        "orig_unit": detected_unit,
        "max_dim_m": round(max_dim_m, 4),
        "watertight": bool(watertight),
        "open_edges": n_open,
        "nonmanifold_edges": n_nm,
        "geometry_mode_used": mode_used,
        "min_thickness_m": round(min_thickness_m, 5) if mode_used == "rebuild" else 0.0,
        "close_gap_m": round(close_gap_m, 5) if mode_used == "rebuild" else 0.0,
        "_aircraft_tris": aircraft_tris
    }

# ===========================================================================
# RESULTS EXTRACTION + PDF REPORT
# Everything below is wrapped in try/except so a reporting problem can never
# stop the Fluent run itself. Needs matplotlib (pip install matplotlib).
# ===========================================================================
APP_ESTIMATE = ${P.estimate}  # AeroFlow quick estimate (VLM) at export time, for comparison


def _axis_vector(axis: str) -> np.ndarray:
    axis = (axis or "+z").strip().lower()
    v = np.zeros(3)
    letter = axis[-1] if axis and axis[-1] in "xyz" else "z"
    v["xyz".index(letter)] = -1.0 if axis.startswith("-") else 1.0
    return v


def _first_number(obj):
    if isinstance(obj, bool):
        return None
    if isinstance(obj, (int, float, np.floating, np.integer)):
        return float(obj)
    if isinstance(obj, dict):
        for v in obj.values():
            r = _first_number(v)
            if r is not None:
                return r
        return None
    if isinstance(obj, (list, tuple, np.ndarray)):
        for v in obj:
            r = _first_number(v)
            if r is not None:
                return r
        return None
    try:
        return float(obj)
    except Exception:
        return None


def _aircraft_wall_zones(solver):
    names = []
    try:
        names = list(solver.setup.boundary_conditions.wall.keys())
    except Exception:
        pass
    air = [n for n in names if "aircraft" in n.lower()]
    other = [n for n in names if "tunnel" not in n.lower() and "symmetry" not in n.lower()]
    return air or other or names or ["wall_aircraft"]


def _create_force_reports(solver, walls, up_vec, span_vec, notes):
    """Force along +X (drag), along 'up' (lift), along span (side) + pitching moment."""
    rd = solver.solution.report_definitions
    defs = {
        "aeroflow_fx": ("force", [1.0, 0.0, 0.0]),
        "aeroflow_fup": ("force", [float(c) for c in up_vec]),
        "aeroflow_fspan": ("force", [float(c) for c in span_vec]),
        "aeroflow_mpitch": ("moment", [float(c) for c in span_vec]),
    }
    created = []
    for name, (kind, vec) in defs.items():
        try:
            coll = getattr(rd, kind)
            try:
                coll[name] = {}
            except Exception:
                coll.create(name)
            obj = coll[name]
            try:
                obj.zones = walls
            except Exception:
                obj.thread_names = walls
            if kind == "force":
                obj.force_vector = vec
            else:
                obj.mom_axis = vec
                obj.mom_center = [0.0, 0.0, 0.0]
            created.append(name)
        except Exception as exc:
            notes.append(f"Could not create report definition '{name}': {exc}")
    return created


def _compute_reports(solver, names, notes):
    out = {}
    rd = solver.solution.report_definitions
    try:
        raw = rd.compute(report_defs=list(names))
        items = raw if isinstance(raw, (list, tuple)) else [raw]
        for item in items:
            if isinstance(item, dict):
                for k, v in item.items():
                    if k in names:
                        out[k] = _first_number(v)
    except Exception as exc:
        notes.append(f"Report compute (batch) failed: {exc}")
    for name in names:
        if out.get(name) is None:
            try:
                out[name] = _first_number(rd.compute(report_defs=[name]))
            except Exception:
                pass
    return {k: v for k, v in out.items() if v is not None}


def _residual_history(solver, notes):
    getters = [
        lambda: solver.monitors.get_monitor_set_data(monitor_set_name="residual"),
        lambda: solver.monitors_manager.get_monitor_set_data(monitor_set_name="residual"),
    ]
    for get in getters:
        try:
            data = get()
            if isinstance(data, (list, tuple)) and len(data) == 2 and isinstance(data[1], dict):
                its = np.asarray(data[0], dtype=float)
                series = {k: np.asarray(v, dtype=float) for k, v in data[1].items() if len(v) == len(its)}
                if len(its) and series:
                    return its, series
        except Exception as exc:
            notes.append(f"Residual history not available via this API: {exc}")
    return None


def _read_fluent_ascii(path):
    with open(path, "r", errors="ignore") as f:
        header = f.readline()
    names = [h.strip().lower() for h in header.replace("\t", ",").split(",") if h.strip()]
    if len(names) < 2:
        names = header.lower().split()
        data = np.genfromtxt(path, skip_header=1)
    else:
        data = np.genfromtxt(path, delimiter=",", skip_header=1)
    if data.ndim == 1:
        data = data[None, :]
    cols = {n: data[:, i] for i, n in enumerate(names) if i < data.shape[1]}
    return cols if len(cols.get(names[0], [])) else None


def _export_surface_data(solver, walls, path, notes):
    fields = ["pressure-coefficient", "skin-friction-coef"]
    attempts = [
        ("settings API", lambda: solver.file.export.ascii(
            file_name=path, surface_name_list=walls, delimiter="comma",
            cell_func_domain=fields, location="node")),
        ("TUI", lambda: solver.tui.file.export.ascii(path, *walls, "()", "yes", *fields, "()", "no")),
    ]
    for label, fn in attempts:
        try:
            if os.path.exists(path):
                os.remove(path)
            fn()
            if os.path.exists(path) and os.path.getsize(path) > 0:
                cols = _read_fluent_ascii(path)
                if cols:
                    return cols
        except Exception as exc:
            notes.append(f"Surface export via {label} failed: {exc}")
    return None


def _col(cols, key):
    for k, v in cols.items():
        if key in k:
            return v
    return None


def _load_stl_points(path, max_tris=120000):
    """Original STL triangle centroids in metres, centred the same way as the Fluent model."""
    with open(path, "rb") as f:
        header = f.read(84)
        n_tris = struct.unpack("<I", header[80:84])[0]
        raw = np.fromfile(f, dtype=np.dtype([
            ("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")
        ]), count=n_tris)
    verts = raw["v"].astype(np.float64)
    flat = verts.reshape(-1, 3)
    vmin, vmax = flat.min(axis=0), flat.max(axis=0)
    max_dim_raw = float((vmax - vmin).max())
    unit_scale = 0.001 if max_dim_raw > 300 else (0.01 if max_dim_raw > 90 else 1.0)
    cent = (verts.mean(axis=1) - 0.5 * (vmin + vmax)) * unit_scale
    if len(cent) > max_tris:
        cent = cent[np.random.default_rng(0).choice(len(cent), max_tris, replace=False)]
    return cent


def _final_coefficients(ctx):
    if not ctx["history"]:
        return {}
    vals = ctx["history"][-1][1]
    q = ctx["atmosphere"]["q_inf_Pa"]
    S = ctx["inputs"]["ref_area_m2"]
    c = ctx["inputs"]["ref_chord_m"]
    out = {}
    D, L = vals.get("aeroflow_fx"), vals.get("aeroflow_fup")
    Y, M = vals.get("aeroflow_fspan"), vals.get("aeroflow_mpitch")
    if L is not None:
        out["lift_N"], out["CL"] = round(L, 4), round(L / (q * S), 5)
    if D is not None:
        out["drag_N"], out["CD"] = round(D, 4), round(D / (q * S), 6)
    if Y is not None:
        out["side_force_N"], out["CY"] = round(Y, 4), round(Y / (q * S), 5)
    if M is not None:
        out["pitch_moment_Nm"], out["CM"] = round(M, 5), round(M / (q * S * c), 5)
    if L is not None and D:
        out["L_over_D"] = round(L / D, 3)
    return out


def _fmt(v, d=4):
    if v is None:
        return "n/a"
    if isinstance(v, (int, float, np.floating)):
        return f"{v:.{d}g}" if abs(v) >= 1e5 or (0 < abs(v) < 1e-3) else f"{v:.{d}f}".rstrip("0").rstrip(".")
    return str(v)


def _write_pdf_report(pdf_path, ctx):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    up = ctx["up_vec"]
    ui = int(np.argmax(np.abs(up)))
    usign = float(np.sign(up[ui])) or 1.0
    si = [i for i in (0, 1, 2) if i not in (0, ui)][0] if ui != 0 else 1
    ax_name = "XYZ"
    coef = ctx.get("coefficients", {})
    inp, atm = ctx["inputs"], ctx["atmosphere"]
    page_no = [0]

    def new_page(title):
        fig = plt.figure(figsize=(8.5, 11))
        page_no[0] += 1
        fig.text(0.06, 0.965, "AeroFlow CFD Report", fontsize=9, color="#0e7490", fontweight="bold")
        fig.text(0.94, 0.965, f"{os.path.basename(ctx['cad_file'])}  |  page {page_no[0]}", fontsize=8, color="#64748b", ha="right")
        fig.text(0.06, 0.935, title, fontsize=15, fontweight="bold", color="#0f172a")
        fig.add_artist(matplotlib.lines.Line2D([0.06, 0.94], [0.925, 0.925], color="#06b6d4", lw=1.5))
        return fig

    def table(fig, rect, rows, col_labels=None, title=None, fs=8.5):
        ax = fig.add_axes(rect)
        ax.axis("off")
        if title:
            ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color="#0f172a")
        widths = [0.42, 0.58] if len(rows[0]) == 2 else None
        t = ax.table(cellText=rows, colLabels=col_labels, loc="upper left", cellLoc="left", colLoc="left", colWidths=widths)
        t.auto_set_font_size(False)
        t.set_fontsize(fs)
        t.scale(1, 1.32)
        for (r, cidx), cell in t.get_celld().items():
            cell.set_edgecolor("#cbd5e1")
            if r == 0 and col_labels:
                cell.set_facecolor("#e0f2fe")
                cell.set_text_props(fontweight="bold")
            elif cidx == 0:
                cell.set_facecolor("#f8fafc")
        return ax

    def scatter_view(ax, pts, values, hx, hy, depth, title, cmap="turbo", label=None, vmin=None, vmax=None):
        order = np.argsort(depth)
        p = pts[order]
        if values is None:
            sc = ax.scatter(p[:, hx], p[:, hy], c=depth[order], cmap="Greys_r", s=0.6, linewidths=0, rasterized=True)
        else:
            sc = ax.scatter(p[:, hx], p[:, hy], c=values[order], cmap=cmap, s=0.8, linewidths=0, vmin=vmin, vmax=vmax, rasterized=True)
            if label:
                cb = plt.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)
                cb.set_label(label, fontsize=8)
                cb.ax.tick_params(labelsize=7)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.tick_params(labelsize=7)
        ax.set_xlabel(f"{ax_name[hx]} [m]", fontsize=8)
        ax.set_ylabel(f"{ax_name[hy]} [m]", fontsize=8)

    matplotlib.rcParams["savefig.dpi"] = 150
    with PdfPages(pdf_path) as pdf:
        # ---- Page 1: summary ------------------------------------------------
        fig = new_page("Summary")
        status = ctx["status"]
        color = {"CONVERGED": "#059669", "MAX_ITERATIONS_REACHED": "#d97706"}.get(status, "#dc2626")
        fig.text(0.06, 0.895, f"Status: {status}", fontsize=12, fontweight="bold", color=color)
        fig.text(0.06, 0.875, f"Generated {ctx['finished']}   |   wall time {ctx['wall_time_s']:.0f} s", fontsize=8.5, color="#475569")
        if ctx.get("error"):
            fig.text(0.06, 0.857, f"Stopped at: {str(ctx['error'])[:150]}", fontsize=8, color="#dc2626")

        kpis = [("CL", coef.get("CL"), "#0891b2"), ("CD", coef.get("CD"), "#d97706"),
                ("L/D", coef.get("L_over_D"), "#059669"), ("Lift [N]", coef.get("lift_N"), "#0891b2"),
                ("Drag [N]", coef.get("drag_N"), "#d97706")]
        for i, (k, v, col) in enumerate(kpis):
            x0 = 0.06 + i * 0.178
            fig.patches.append(matplotlib.patches.FancyBboxPatch((x0, 0.765), 0.165, 0.07, boxstyle="round,pad=0.004",
                               transform=fig.transFigure, facecolor="#f1f5f9", edgecolor="#cbd5e1"))
            fig.text(x0 + 0.01, 0.815, k, fontsize=8, color="#475569")
            fig.text(x0 + 0.01, 0.778, _fmt(v, 4), fontsize=15, fontweight="bold", color=col)

        rows = [
            ["Geometry file", os.path.basename(ctx["cad_file"])],
            ["Geometry sent to Fluent", (f"{ctx['prep'].get('geometry_mode_used')} (watertight: {ctx['prep'].get('watertight')}, "
                                         f"open edges: {ctx['prep'].get('open_edges')}, min thickness "
                                         f"{ctx['prep'].get('min_thickness_m', 0) * 1000:.1f} mm)") if ctx.get("prep") else "n/a"],
            ["Original / Fluent-ready triangles", f"{ctx['prep'].get('orig_triangles', 'n/a'):,} / {ctx['prep'].get('ready_triangles', 'n/a'):,}" if ctx.get("prep") else "n/a"],
            ["Detected unit / max dimension", f"{ctx['prep'].get('orig_unit', 'n/a')} / {ctx['prep'].get('max_dim_m', 'n/a')} m" if ctx.get("prep") else "n/a"],
            ["Mach / velocity", f"{inp['mach']} / {atm['U_inf_ms']:.2f} m/s"],
            ["Angle of attack / sideslip (applied)", f"{inp['aoa_deg']} deg / {inp['sideslip_deg']} deg (model rotated in tunnel)"],
            ["Altitude (ISA)", f"{inp['altitude_m']:.0f} m"],
            ["Static T / p / rho", f"{atm['T_inf_K']:.2f} K / {atm['p_inf_Pa']:.0f} Pa / {atm['rho_inf']:.4f} kg/m3"],
            ["Viscosity / Reynolds (c_ref)", f"{atm['mu_inf']:.4e} Pa s / {atm['Re_c']:.3e}"],
            ["Dynamic pressure q", f"{atm['q_inf_Pa']:.2f} Pa"],
            ["Reference area / chord", f"{inp['ref_area_m2']} m2 / {inp['ref_chord_m']} m"],
            ["Turbulence model / target y+", f"{inp['turbulence_model']} / {inp['target_y_plus']}"],
            ["Surface mesh (level / min / max)", f"{ctx['mesh'].get('level', 'n/a')} / {ctx['mesh'].get('min_surface_m', 'n/a')} m / {ctx['mesh'].get('max_surface_m', 'n/a')} m"],
            ["Cell budget (est. / limit), interior dead", f"{ctx['mesh'].get('estimated_cells', 'n/a'):,} / {ctx['mesh'].get('cell_limit', 'n/a'):,}, {ctx['mesh'].get('interior_dead', 'n/a')}" if ctx['mesh'].get('estimated_cells') else "n/a"],
            ["Prism layers", f"{ctx['mesh'].get('prism_layers', inp['prism_layers'])} layers, {ctx['mesh'].get('prism_mode', 'n/a')}"],
            ["Iterations run / max / converged", f"{ctx.get('result_dict', {}).get('iterations_completed', 'n/a')} / {inp['iterations']} / {ctx.get('result_dict', {}).get('converged', 'n/a')}"],
            ["Attempts", "; ".join(f"{a['geometry']}/{a['mesh_level']}: {a['status']}" for a in ctx.get("attempts", [])) or "n/a"],
            ["Aircraft wall zones", ", ".join(ctx.get("walls") or []) or "n/a"],
            ["Force axes", "drag +X (flow), lift +Z, side +Y, CM nose-up +"],
        ]
        table(fig, [0.06, 0.36, 0.88, 0.40], rows, ["Item", "Value"], "Case setup", fs=7.8)

        res_rows = [[k, _fmt(coef.get(key), 5)] for k, key in [
            ("Lift coefficient CL", "CL"), ("Drag coefficient CD", "CD"), ("Side-force coefficient CY", "CY"),
            ("Pitching moment coeff. CM", "CM"), ("Lift-to-drag L/D", "L_over_D"),
            ("Lift [N]", "lift_N"), ("Drag [N]", "drag_N"), ("Side force [N]", "side_force_N"),
            ("Pitching moment [N m]", "pitch_moment_Nm")]]
        if APP_ESTIMATE:
            res_rows = [r + [_fmt(APP_ESTIMATE.get(key), 5)] for r, key in zip(res_rows, ["CL", "CD", None, "CM", "L_over_D", "lift_N", "drag_N", None, None])]
            table(fig, [0.06, 0.05, 0.88, 0.27], res_rows, ["Result", "Fluent", "AeroFlow VLM estimate"], "Aerodynamic results")
        else:
            table(fig, [0.06, 0.05, 0.88, 0.27], res_rows, ["Result", "Fluent"], "Aerodynamic results")
        pdf.savefig(fig)
        plt.close(fig)

        # ---- Page 2: geometry -------------------------------------------------
        try:
            pts = ctx.get("aircraft_pts")
            if pts is None:
                pts = _load_stl_points(ctx["cad_file"])
            fig = new_page("Geometry as meshed in Fluent (oriented, pitched to alpha)")
            axes = [fig.add_axes([0.08, 0.56, 0.84, 0.33]), fig.add_axes([0.08, 0.31, 0.84, 0.2]), fig.add_axes([0.08, 0.05, 0.84, 0.2])]
            scatter_view(axes[0], pts, None, 0, si, usign * pts[:, ui], f"Top view (looking along -{ax_name[ui]}), flow -> +X")
            scatter_view(axes[1], pts, None, 0, ui, pts[:, si], "Side view, flow -> +X")
            scatter_view(axes[2], pts, None, si, ui, -pts[:, 0], "Front view (looking downstream)")
            pdf.savefig(fig)
            plt.close(fig)
        except Exception as exc:
            ctx["notes"].append(f"Geometry page skipped: {exc}")

        # ---- Page 3: convergence ------------------------------------------------
        fig = new_page("Convergence")
        ax1 = fig.add_axes([0.1, 0.55, 0.82, 0.33])
        res = ctx.get("residuals")
        if res:
            its, series = res
            for k, v in series.items():
                ax1.semilogy(its, np.maximum(v, 1e-12), lw=1.2, label=k)
            ax1.legend(fontsize=7, ncol=3)
        else:
            ax1.text(0.5, 0.5, "Residual history not available from this Fluent/PyFluent version", ha="center", va="center", fontsize=9, transform=ax1.transAxes)
        ax1.set_title("Scaled residuals", fontsize=10, loc="left")
        ax1.set_xlabel("Iteration", fontsize=8)
        ax1.grid(alpha=0.3)
        ax1.tick_params(labelsize=7)
        ax2 = fig.add_axes([0.1, 0.1, 0.82, 0.33])
        hist = ctx["history"]
        if hist:
            q, S = atm["q_inf_Pa"], inp["ref_area_m2"]
            it = [h[0] for h in hist]
            cl = [h[1].get("aeroflow_fup", np.nan) / (q * S) for h in hist]
            cd = [h[1].get("aeroflow_fx", np.nan) / (q * S) for h in hist]
            ax2.plot(it, cl, "o-", color="#0891b2", label="CL")
            ax2b = ax2.twinx()
            ax2b.plot(it, cd, "s-", color="#d97706", label="CD")
            ax2.set_ylabel("CL", color="#0891b2", fontsize=8)
            ax2b.set_ylabel("CD", color="#d97706", fontsize=8)
            ax2b.tick_params(labelsize=7)
        else:
            ax2.text(0.5, 0.5, "Force history not available (see notes)", ha="center", va="center", fontsize=9, transform=ax2.transAxes)
        ax2.set_title("Force-coefficient history", fontsize=10, loc="left")
        ax2.set_xlabel("Iteration", fontsize=8)
        ax2.grid(alpha=0.3)
        ax2.tick_params(labelsize=7)
        pdf.savefig(fig)
        plt.close(fig)

        # ---- Page 4: surface pressure & skin friction ------------------------------
        cols = ctx.get("surface")
        fig = new_page("Surface pressure (Cp) and skin friction (Cf)")
        if cols and _col(cols, "x-coord") is not None:
            P = np.column_stack([_col(cols, "x-coord"), _col(cols, "y-coord"), _col(cols, "z-coord")])
            cp, cf = _col(cols, "pressure-coef"), _col(cols, "skin-friction")
            ok = np.all(np.isfinite(P), axis=1)
            P = P[ok]
            cp = cp[ok] if cp is not None else None
            cf = cf[ok] if cf is not None else None
            lo, hi = (np.nanpercentile(cp, 2), np.nanpercentile(cp, 99.5)) if cp is not None else (None, None)
            a = fig.add_axes([0.08, 0.66, 0.84, 0.24])
            scatter_view(a, P, cp, 0, si, usign * P[:, ui], "Cp, upper surface", "turbo", "Cp", lo, hi)
            a = fig.add_axes([0.08, 0.37, 0.84, 0.24])
            scatter_view(a, P, cp, 0, si, -usign * P[:, ui], "Cp, lower surface", "turbo", "Cp", lo, hi)
            if cf is not None:
                a = fig.add_axes([0.08, 0.06, 0.84, 0.24])
                scatter_view(a, P, cf, 0, si, usign * P[:, ui], "Cf (skin friction), upper surface", "viridis", "Cf",
                             0, np.nanpercentile(cf, 99))
        else:
            fig.text(0.5, 0.6, "Surface Cp / Cf data could not be exported from Fluent.\nSee the notes page for the reason.",
                     ha="center", fontsize=10, color="#475569")
        pdf.savefig(fig)
        plt.close(fig)

        # ---- Page 5: notes & raw data ---------------------------------------------
        fig = new_page("Notes and raw results")
        notes = [
            "Freestream is along +X (velocity inlet at the -X face). The aircraft is rotated so its nose points to -X",
            "and up is +Z, then pitched nose-up by alpha and yawed by beta, so lift = +Z force, drag = +X force.",
            "Forces are integrated over the aircraft wall zones; CM is about the model centre, nose-up positive.",
            "Convergence: CL and CD changing < 0.5 % over the last 80 iterations (checked every 20, after 100).",
        ] + [f"- {n}" for n in ctx["notes"][:30]]
        y = 0.89
        for line in notes:
            fig.text(0.06, y, line[:120], fontsize=7.5, family="monospace", color="#334155")
            y -= 0.017
        raw = json.dumps({k: v for k, v in ctx.get("result_dict", {}).items()}, indent=1, default=str)
        y -= 0.02
        fig.text(0.06, y, "Returned result:", fontsize=9, fontweight="bold")
        y -= 0.02
        for line in raw.splitlines()[:40]:
            fig.text(0.06, y, line[:110], fontsize=7, family="monospace", color="#0f172a")
            y -= 0.0145
        pdf.savefig(fig)
        plt.close(fig)
        d = pdf.infodict()
        d["Title"] = f"AeroFlow CFD Report - {os.path.basename(ctx['cad_file'])}"
        d["Author"] = "AeroFlow MCP"


def _finish_report(ctx, result):
    """Builds the PDF; never raises. Returns the path or an error string."""
    try:
        ctx["finished"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ctx["wall_time_s"] = time.time() - ctx["t0"]
        ctx["result_dict"] = result
        pdf_path = os.path.splitext(ctx["cad_file"])[0] + "_AeroFlow_Report.pdf"
        _write_pdf_report(pdf_path, ctx)
        print(f"[AeroFlow MCP] PDF report written: {pdf_path}")
        return pdf_path
    except Exception as exc:
        print(f"[AeroFlow MCP] PDF report failed: {exc}")
        return f"PDF report failed: {exc}"


def _json_safe(o):
    if isinstance(o, dict):
        return {str(k): _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else None
    if o is None or isinstance(o, str):
        return o
    return str(o)


def _write_results_json(json_path, ctx, result):
    """Machine-readable results for the AeroFlow app's Validate tab. Never raises."""
    try:
        payload = {
            "schema": "aeroflow-cfd-result/1",
            "generator": "AeroFlow MCP aero_mcp_server.py",
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "cad_file": os.path.basename(ctx["cad_file"]),
            "wall_time_s": result.get("wall_time_s"),
            "conditions": result.get("conditions"),
            "moment_reference": "geometry bounding-box centre; nose-up positive about the span axis",
            "atmosphere": {k: ctx["atmosphere"].get(k) for k in ("T_inf_K", "p_inf_Pa", "rho_inf", "U_inf_ms", "q_inf_Pa", "Re_c")},
            "result": {k: v for k, v in result.items() if k not in ("conditions", "results_json")},
            "app_estimate": APP_ESTIMATE or None,
            "notes": list(ctx.get("notes") or []),
        }
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(_json_safe(payload), fh, indent=2)
        print(f"[AeroFlow MCP] Results JSON written: {json_path} (import it in the app's Validate tab)")
        return json_path
    except Exception as exc:
        print(f"[AeroFlow MCP] Results JSON failed: {exc}")
        return f"Results JSON failed: {exc}"


def _mark_aircraft_interior_dead(wtm, notes):
    """
    The aircraft surface encloses its own (hollow) volume, which Fluent would otherwise mesh as a
    second fluid region. Re-run 'Update Regions' with that region set to 'dead' (not meshed).
    """
    task = wtm.TaskObject["Update Regions"]
    try:
        state = task.Arguments.get_state() or {}
    except Exception:
        state = {}
    names = list(state.get("OldRegionNameList") or [])
    types = list(state.get("OldRegionTypeList") or [])
    guessed = False
    if not names or len(names) != len(types):
        names, types, guessed = ["origin-symmetry_tunnel", "origin-wall_aircraft"], ["fluid", "fluid"], True
    new_types = ["dead" if "aircraft" in n.lower() else t for n, t in zip(names, types)]
    if "dead" not in new_types:
        notes.append(f"No aircraft-interior region found among {names}; interior may be meshed.")
        return False
    try:
        task.Arguments.set_state({"OldRegionNameList": names, "OldRegionTypeList": types,
                                  "RegionNameList": names, "RegionTypeList": new_types})
        task.Execute()
        msg = f"Aircraft interior region set to 'dead' ({'guessed' if guessed else 'detected'} names: {names})."
        notes.append(msg)
        print(f"[AeroFlow MCP] {msg}")
        return True
    except Exception as exc:
        notes.append(f"Could not set aircraft interior to 'dead' ({exc}); interior will be meshed.")
        print(f"[AeroFlow MCP] Interior region not skipped ({' '.join(str(exc).split())[:120]}); continuing.")
        try:
            task.Arguments.set_state(state)
            task.Execute()
        except Exception:
            pass
        return False


def _tri_area(tris):
    return float(0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1).sum())


def _surface_size(area, mesh_level, p):
    """Surface cell size + target face count from a cell budget (student licence: ~1M cells)."""
    target_faces = {"coarse": 20000, "medium": 35000, "fine": 60000}.get(mesh_level, 35000)
    if p["max_cells"] > 2000000:
        target_faces = int(target_faces * min(4.0, p["max_cells"] / 1000000.0))
    budget = 0.85 * p["max_cells"]
    target_faces = int(min(target_faces, max(8000, (budget - 150000) / (p["prism_layers"] + 4))))
    h = math.sqrt(area / (0.433 * target_faces))
    return round(max(h, p["ref_chord_m"] / 150.0, 2e-4), 5), target_faces


def _stl_area_m2(path):
    with open(path, "rb") as f:
        header = f.read(84)
        n_tris = struct.unpack("<I", header[80:84])[0]
        raw = np.fromfile(f, dtype=np.dtype([("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")]), count=n_tris)
    v = raw["v"].astype(np.float64)
    ext = float((v.reshape(-1, 3).max(axis=0) - v.reshape(-1, 3).min(axis=0)).max())
    scale = 0.001 if ext > 300 else (0.01 if ext > 90 else 1.0)
    return _tri_area(v * scale)


def _mesh_budget(prep, mesh_level, p):
    min_surf, target_faces = _surface_size(_tri_area(prep["_aircraft_tris"]), mesh_level, p)
    core_cells = 150000
    budget = 0.85 * p["max_cells"]
    layers = p["prism_layers"]
    est = target_faces * (layers + 4) + core_cells
    if est > budget:
        layers = max(3, int((budget - core_cells) / target_faces) - 4)
        est = target_faces * (layers + 4) + core_cells
    return min_surf, layers, target_faces, est, None


def _run_fluent_case(prep, mesh_level, p, ctx):
    """One complete meshing + solve attempt. Never raises; returns a result dict."""
    max_dim_m = prep["max_dim_m"]
    notes = ctx["notes"]
    atm = ctx["atmosphere"]
    min_surf, layers, target_faces, est_cells, wet_area = _mesh_budget(prep, mesh_level, p)
    legacy = prep["geometry_mode_used"] == "legacy"
    if legacy:  # exactly the settings of the original working script
        min_surf, layers = round(max_dim_m * 0.025, 4), min(5, p["prism_layers"])
    elif prep.get("min_thickness_m", 0) > 0:
        # never mesh coarser than the guaranteed thickness of thin parts
        min_surf = round(min(min_surf, prep["min_thickness_m"]), 5)
    max_surf = round(max_dim_m * 0.35, 4)
    curv_angle = 18.0 if legacy else {"coarse": 24.0, "medium": 18.0, "fine": 14.0}.get(mesh_level, 18.0)
    ctx["mesh"] = {"level": mesh_level, "min_surface_m": min_surf, "max_surface_m": max_surf,
                   "curvature_angle_deg": curv_angle, "first_layer_m": atm["first_layer_m"],
                   "prism_layers": layers, "prism_mode": "n/a", "target_aircraft_faces": target_faces,
                   "estimated_cells": est_cells, "cell_limit": p["max_cells"], "interior_dead": False}
    if legacy:
        print(f"[AeroFlow MCP] Mesh: original working-script settings (min size {min_surf * 1000:.1f} mm, {layers} prism layers)")
    else:
        print(f"[AeroFlow MCP] Mesh budget: ~{target_faces:,} aircraft faces, {layers} prism layers, "
              f"~{est_cells:,} cells (limit {p['max_cells']:,}), min size {min_surf * 1000:.1f} mm")
    ctx["history"] = []
    ctx["walls"] = []
    ctx["residuals"] = None
    ctx["surface"] = None
    base = {
        "prepared_stl": prep["out_stl"],
        "original_triangles": prep["orig_triangles"],
        "student_safe_triangles": prep["ready_triangles"],
        "geometry_mode_used": prep["geometry_mode_used"],
        "mesh_level": mesh_level,
        "min_surface_size_m": min_surf,
        "first_layer_height_m": float(f"{atm['first_layer_m']:.4e}"),
        "estimated_cells": est_cells,
        "wingspan_m": max_dim_m
    }

    meshing, solver, stage = None, None, "launch"
    try:
        for launch_try in range(3):
            try:
                print(f"[AeroFlow MCP] Launching headless Ansys Fluent on {p['cpu_cores']} cores...")
                meshing = pyfluent.launch_fluent(
                    mode="meshing",
                    precision="double",
                    processor_count=p["cpu_cores"],
                    ui_mode="no_gui"
                )
                break
            except Exception as exc:
                if launch_try == 2:
                    raise
                print(f"[AeroFlow MCP] Fluent launch failed ({str(exc).splitlines()[0][:100]}); waiting 20 s and retrying...")
                time.sleep(20)
        stage = "meshing"
        wtm = meshing.workflow
        wtm.InitializeWorkflow(WorkflowType="Watertight Geometry")

        import_geom = wtm.TaskObject["Import Geometry"]
        import_geom.Arguments.set_state({
            "FileFormat": "Mesh",
            "ImportType": "Single File",
            "MeshFileName": prep["out_stl"],
            "LengthUnit": "m"
        })
        import_geom.Execute()

        wtm.TaskObject["Add Local Sizing"].Arguments.set_state({"AddChild": "no"})
        wtm.TaskObject["Add Local Sizing"].Execute()

        print(f"[AeroFlow MCP] Generating Surface Mesh ({mesh_level}: Min={min_surf} m, Max={max_surf} m)...")
        wtm.TaskObject["Generate the Surface Mesh"].Arguments.set_state({
            "CFDSurfaceMeshControls": {
                "MinSize": min_surf,
                "MaxSize": max_surf,
                "SizeFunctions": "Curvature",
                "CurvatureNormalAngle": curv_angle
            }
        })
        wtm.TaskObject["Generate the Surface Mesh"].Execute()

        wtm.TaskObject["Describe Geometry"].Arguments.set_state({
            "SetupType": "The geometry consists of only fluid regions with no voids"
        })
        wtm.TaskObject["Describe Geometry"].Execute()
        wtm.TaskObject["Update Boundaries"].Execute()
        wtm.TaskObject["Update Regions"].Execute()
        ctx["mesh"]["interior_dead"] = _mark_aircraft_interior_dead(wtm, notes)

        bl = wtm.TaskObject["Add Boundary Layers"]
        try:
            if legacy:
                raise RuntimeError("legacy mode uses the original smooth-transition prisms")
            bl.Arguments.set_state({
                "LocalPrismPreferences": {"Continuous": "Smooth Transition"},
                "NumberOfLayers": layers,
                "OffsetMethodType": "uniform",
                "FirstHeight": atm["first_layer_m"],
                "Rate": 1.25
            })
            bl.Execute()
            ctx["mesh"]["prism_mode"] = f"uniform, first height {atm['first_layer_m']:.3e} m, growth 1.25"
        except Exception as exc:
            notes.append(f"First-layer-height prisms not accepted ({exc}); used smooth-transition prisms.")
            bl.Arguments.set_state({
                "LocalPrismPreferences": {"Continuous": "Smooth Transition"},
                "NumberOfLayers": layers,
                "TransitionRatio": 0.272
            })
            bl.Execute()
            ctx["mesh"]["prism_mode"] = "smooth transition (ratio 0.272)"

        print("[AeroFlow MCP] Generating Poly-Hexcore Volume Mesh...")
        wtm.TaskObject["Generate the Volume Mesh"].Arguments.set_state({
            "VolumeFill": "poly-hexcore"
        })
        wtm.TaskObject["Generate the Volume Mesh"].Execute()

        print("[AeroFlow MCP] Switching to Fluent Solver Mode...")
        stage = "switch_to_solver"
        solver = meshing.switch_to_solver()
        stage = "solver_setup"

        try:
            visc = solver.setup.models.viscous
            tm = p["turbulence_model"].lower()
            if "spalart" in tm:
                visc.model = "spalart-allmaras"
            elif "epsilon" in tm:
                visc.model = "k-epsilon"
                visc.k_epsilon_model = "realizable"
            else:
                visc.model = "k-omega"
                visc.k_omega_model = "sst"
        except Exception as exc:
            notes.append(f"Turbulence model left at Fluent default ({exc}).")

        # Set air properties & Reference Values
        solver.setup.materials.fluid["air"].density.value = atm["rho_inf"]
        solver.setup.materials.fluid["air"].viscosity.value = atm["mu_inf"]
        solver.setup.reference_values.area = p["ref_area_m2"]
        solver.setup.reference_values.length = p["ref_chord_m"]
        solver.setup.reference_values.velocity = atm["U_inf_ms"]
        solver.setup.reference_values.density = atm["rho_inf"]
        solver.setup.reference_values.viscosity = atm["mu_inf"]

        # Freestream along +X on 'velocity_inlet' (the aircraft itself is pitched/yawed)
        inlet_names = list(solver.setup.boundary_conditions.velocity_inlet.keys())
        print(f"[AeroFlow MCP] Velocity inlets detected: {inlet_names}, setting V = {atm['U_inf_ms']:.2f} m/s...")
        for in_name in inlet_names:
            vin = solver.setup.boundary_conditions.velocity_inlet[in_name]
            vin.momentum.velocity_magnitude.value = atm["U_inf_ms"]

        stage = "solve"
        print(f"[AeroFlow MCP] Running Hybrid Initialization & up to {p['iterations']} iterations...")
        solver.solution.initialization.hybrid_initialize()

        force_defs = []
        try:
            ctx["walls"] = _aircraft_wall_zones(solver)
            force_defs = _create_force_reports(solver, ctx["walls"], ctx["up_vec"], ctx["span_vec"], notes)
        except Exception as exc:
            notes.append(f"Force reports not set up: {exc}")

        done, converged = 0, False
        if force_defs:
            q, S = atm["q_inf_Pa"], p["ref_area_m2"]
            chunk = 20
            while done < p["iterations"]:
                n_it = min(chunk, p["iterations"] - done)
                solver.solution.run_calculation.iterate(iter_count=n_it)
                done += n_it
                vals = _compute_reports(solver, force_defs, notes)
                if vals:
                    ctx["history"].append((done, vals))
                    print(f"[AeroFlow MCP] iter {done}: CL {vals.get('aeroflow_fup', float('nan')) / (q * S):.4f}, "
                          f"CD {vals.get('aeroflow_fx', float('nan')) / (q * S):.5f}")
                # converged when CL and CD vary < 0.5 % over the last 4 samples (after >= 100 iterations)
                if done >= 100 and len(ctx["history"]) >= 4:
                    last = ctx["history"][-4:]
                    L = [h[1].get("aeroflow_fup") for h in last]
                    D = [h[1].get("aeroflow_fx") for h in last]
                    if None not in L and None not in D:
                        okL = (max(L) - min(L)) < 0.005 * max(abs(L[-1]), 0.05 * q * S)
                        okD = (max(D) - min(D)) < 0.005 * max(abs(D[-1]), 0.005 * q * S)
                        if okL and okD:
                            converged = True
                            print(f"[AeroFlow MCP] Forces converged after {done} iterations.")
                            break
        else:
            solver.solution.run_calculation.iterate(iter_count=p["iterations"])
            done = p["iterations"]

        print("[AeroFlow MCP] Collecting results for the report...")
        ctx["residuals"] = _residual_history(solver, notes)
        if p["write_pdf_report"]:
            ctx["surface"] = _export_surface_data(
                solver, ctx["walls"] or ["wall_aircraft"],
                os.path.splitext(ctx["cad_file"])[0] + "_surface_cp_cf.csv", notes)

        solver.exit()
        status = "CONVERGED" if converged else ("MAX_ITERATIONS_REACHED" if force_defs else "COMPLETED_NO_FORCE_MONITOR")
        result = {"status": status}
        result.update(base)
        result.update({
            "freestream_velocity_ms": round(atm["U_inf_ms"], 2),
            "reynolds_number": round(atm["Re_c"], 1),
            "iterations_completed": done,
            "converged": converged
        })
        return result

    except Exception as exc:
        for session in (solver, meshing):
            try:
                if session is not None:
                    session.exit()
            except Exception:
                pass
        detail = f"[{stage}] " + " ".join(str(exc).split())[:300]
        if stage == "switch_to_solver":
            detail += " (usually the mesh exceeds the licence cell limit; retrying coarser)"
        result = {"status": "WORKFLOW_STOPPED", "detail": detail}
        result.update(base)
        return result


def run_automated_external_aero_cfd(
    cad_file_path: str = "${P.cad}",
    mach: float = ${P.mach},
    aoa_deg: float = ${P.aoa},
    sideslip_deg: float = ${P.beta},
    altitude_m: float = ${P.alt},
    ref_chord_m: float = ${P.chord},
    ref_area_m2: float = ${P.area},
    target_y_plus: float = ${P.yplus},
    prism_layers: int = 8,
    turbulence_model: str = "${P.turb}",
    iterations: int = 400,
    cpu_cores: int = 4,
    max_cells: int = 1000000,
    geometry_mode: str = "auto",
    mesh_level: str = "${P.meshLevel}",
    orientation: list = ${P.orient},
    write_pdf_report: bool = True
) -> dict:
    """
    Orients the aircraft (nose -X, up +Z), pitches it to aoa_deg and yaws it to sideslip_deg,
    wraps it in a wind tunnel, meshes (surface size from the chord, first-layer height from
    target_y_plus) and solves in headless Ansys Fluent until CL/CD settle (max 'iterations').
    Mesh size is chosen to fit max_cells (1,000,000 = Ansys Student limit; raise it on a full licence).
    Retries automatically with a coarser mesh / rebuilt geometry if meshing fails.
    Returns CL, CD, L/D, lift and drag in N, and writes a PDF report next to the STL.
    """
    abs_path = os.path.abspath(cad_file_path)
    if not os.path.exists(abs_path):
        return {"status": "FILE_NOT_FOUND", "error": f"File not found: {abs_path}"}

    T0, P0, L, R, g0 = 288.15, 101325.0, 0.0065, 287.058, 9.80665
    T_inf = T0 - L * min(altitude_m, 11000.0)
    p_inf = P0 * (T_inf / T0) ** (g0 / (L * R))
    if altitude_m > 11000.0:
        p_inf *= math.exp(-g0 * (altitude_m - 11000.0) / (R * T_inf))
    rho_inf = p_inf / (R * T_inf)
    a_inf = math.sqrt(1.4 * R * T_inf)
    U_inf = max(mach * a_inf, 1.0)
    mu_inf = (1.458e-6 * (T_inf ** 1.5)) / (T_inf + 110.4)
    Re_c = (rho_inf * U_inf * max(ref_chord_m, 0.05)) / mu_inf
    cf_bl = (2.0 * math.log10(max(Re_c, 5e4)) - 0.65) ** -2.3
    u_tau = U_inf * math.sqrt(cf_bl / 2.0)
    first_layer_m = target_y_plus * mu_inf / (rho_inf * u_tau)

    up_vec = np.array([0.0, 0.0, 1.0])
    span_vec = np.cross(up_vec, [1.0, 0.0, 0.0])
    report_ctx = {
        "t0": time.time(), "status": "RUNNING", "error": None, "cad_file": abs_path, "prep": None,
        "up_vec": up_vec, "span_vec": span_vec, "walls": [], "history": [], "notes": [],
        "residuals": None, "surface": None, "coefficients": {}, "attempts": [], "mesh": {},
        "aircraft_pts": None,
        "inputs": {
            "mach": mach, "aoa_deg": aoa_deg, "sideslip_deg": sideslip_deg, "altitude_m": altitude_m,
            "ref_chord_m": ref_chord_m, "ref_area_m2": ref_area_m2, "target_y_plus": target_y_plus,
            "prism_layers": prism_layers, "turbulence_model": turbulence_model, "iterations": iterations,
            "cpu_cores": cpu_cores, "geometry_mode": geometry_mode, "mesh_level": mesh_level
        },
        "atmosphere": {
            "T_inf_K": T_inf, "p_inf_Pa": p_inf, "rho_inf": rho_inf, "a_inf_ms": a_inf, "U_inf_ms": U_inf,
            "mu_inf": mu_inf, "Re_c": Re_c, "q_inf_Pa": 0.5 * rho_inf * U_inf ** 2, "first_layer_m": first_layer_m
        }
    }
    if mach > 0.3:
        report_ctx["notes"].append(f"Mach {mach} > 0.3 but the case uses constant density; expect compressibility error.")
    if target_y_plus < 5 and prism_layers < 15:
        report_ctx["notes"].append(f"y+ = {target_y_plus} usually needs ~20 prism layers; consider y+ = 30 with wall functions.")

    params = {"ref_chord_m": ref_chord_m, "ref_area_m2": ref_area_m2, "prism_layers": prism_layers,
              "turbulence_model": turbulence_model, "iterations": iterations, "cpu_cores": cpu_cores,
              "write_pdf_report": write_pdf_report, "max_cells": max_cells}

    levels = ["coarse", "medium", "fine"]
    lvl = mesh_level if mesh_level in levels else "medium"
    coarser = levels[max(0, levels.index(lvl) - 1)]
    plan = [(geometry_mode, lvl), (geometry_mode, coarser), ("rebuild", "coarse"), ("legacy", "legacy")]
    # On a student licence the cells are too coarse to resolve a sharp trailing edge, so 'auto'
    # uses the thickness-controlled rebuild; with a big cell budget a watertight STL is used as-is.
    allow_original = max_cells > 2000000
    area_est = _stl_area_m2(abs_path)

    preps, tried, result = {}, set(), None
    for geo, level in plan:
        min_surf_est, _ = _surface_size(area_est, level if level != "legacy" else "coarse", params)
        thickness = round(1.1 * min_surf_est, 5)
        gap = round(2.0 * min_surf_est + 1.6 * thickness, 5)  # gaps narrower than this would end up < ~2 cells after thickening
        cache_key = (geo, level)
        if cache_key in preps:
            prep = preps[cache_key]
        else:
            print(f"[AeroFlow MCP] Preparing {os.path.basename(abs_path)} (geometry mode '{geo}', "
                  f"alpha {aoa_deg} deg, beta {sideslip_deg} deg) + 3-zone wind tunnel...")
            prep = prepare_student_safe_external_stl(abs_path, geometry_mode=geo, orientation=orientation,
                                                     aoa_deg=aoa_deg, sideslip_deg=sideslip_deg,
                                                     min_thickness_m=thickness, allow_original=allow_original,
                                                     close_gap_m=gap)
            preps[cache_key] = prep
            print(f"[AeroFlow MCP] STL ready: {prep['ready_triangles']:,} tris, geometry '{prep['geometry_mode_used']}' "
                  f"(watertight: {prep['watertight']}, open edges: {prep['open_edges']}"
                  + (f", parts thinner than {prep['min_thickness_m'] * 1000:.1f} mm thickened, gaps < {prep['close_gap_m'] * 1000:.0f} mm bridged)"
                     if prep["min_thickness_m"] else ")"))
            if prep["geometry_mode_used"] == "legacy":
                print("[AeroFlow MCP] Using the original inflated reconstruction as a last resort: it meshes reliably, "
                      "but expect CD to read high.")
        key = (prep["geometry_mode_used"], level)
        if key in tried:
            continue
        if tried:
            time.sleep(15)  # let the previous Fluent session release its ports
        tried.add(key)
        report_ctx["prep"] = {k: v for k, v in prep.items() if not k.startswith("_")}
        tris = prep["_aircraft_tris"]
        cent = tris.mean(axis=1)
        if len(cent) > 120000:
            cent = cent[np.random.default_rng(0).choice(len(cent), 120000, replace=False)]
        report_ctx["aircraft_pts"] = cent
        result = _run_fluent_case(prep, level, params, report_ctx)
        if prep["geometry_mode_used"] == "legacy":
            report_ctx["notes"].append("Result uses the LEGACY inflated geometry (all gaps/thin edges merged): "
                                       "trust trends, not absolute CD.")
        report_ctx["attempts"].append({"geometry": prep["geometry_mode_used"], "mesh_level": level,
                                       "status": result["status"], "detail": result.get("detail", "")[:160]})
        if result["status"] != "WORKFLOW_STOPPED":
            break
        print(f"[AeroFlow MCP] Attempt failed ({result.get('detail', '')[:120]}); retrying...")

    report_ctx["coefficients"] = _final_coefficients(report_ctx)
    result.update(report_ctx["coefficients"])
    if len(report_ctx["attempts"]) > 1:
        result["attempts"] = report_ctx["attempts"]
    inp = report_ctx["inputs"]
    result["conditions"] = {k: inp[k] for k in ("mach", "aoa_deg", "sideslip_deg", "altitude_m", "ref_area_m2",
                                                "ref_chord_m", "turbulence_model", "target_y_plus")}
    result["wall_time_s"] = round(time.time() - report_ctx["t0"], 1)
    if write_pdf_report:
        report_ctx["status"] = result["status"]
        report_ctx["error"] = result.get("detail")
        result["pdf_report"] = _finish_report(report_ctx, result)
    result["results_json"] = _write_results_json(
        os.path.splitext(report_ctx["cad_file"])[0] + "_AeroFlow_Results.json", report_ctx, result)
    return result


mcp.tool()(run_automated_external_aero_cfd)

if __name__ == "__main__":
    mcp.run()
`;
}

const PIP_COMMAND = 'pip install ansys-fluent-core mcp numpy matplotlib';

// Terminal command that imports the generated server and runs one case
function buildRunCommand(cadFileName) {
  const f = String(cadFileName || 'Drone100.stl').replace(/'/g, "\\'").replace(/"/g, '\\"');
  return `python -c "import aero_mcp_server as s; print(s.run_automated_external_aero_cfd('${f}'))"`;
}

// ============================================================================
// 3. OFFSCREEN CANVAS CHART RENDERERS & PURE-JS MULTI-PAGE PDF 1.4 GENERATOR
// ============================================================================
function renderResidualChartToDataURL(residualHistory) {
  const canvas = document.createElement('canvas');
  canvas.width = 760;
  canvas.height = 340;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#090d16';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = '#1e293b';
  ctx.lineWidth = 2;
  ctx.strokeRect(1, 1, canvas.width - 2, canvas.height - 2);
  ctx.fillStyle = '#e2e8f0';
  ctx.font = 'bold 15px Consolas, monospace';
  ctx.fillText('SOLVER RESIDUAL PREVIEW (LOG10, SYNTHETIC)', 24, 30);
  const padL = 64, padR = 28, padT = 50, padB = 42;
  const w = canvas.width - padL - padR;
  const h = canvas.height - padT - padB;
  ctx.lineWidth = 1;
  for (let g = 0; g <= 5; g++) {
    const y = padT + (g / 5) * h;
    ctx.strokeStyle = '#1e293b';
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + w, y); ctx.stroke();
    ctx.fillStyle = '#64748b';
    ctx.font = '11px Consolas, monospace';
    ctx.fillText(`1e${(0 - (g / 5) * 6.5).toFixed(1)}`, 14, y + 4);
  }
  const series = [
    { key: 'Continuity', color: '#22d3ee' },
    { key: 'X-Velocity', color: '#10b981' },
    { key: 'Energy', color: '#f59e0b' },
    { key: 'k-omega', color: '#a855f7' }
  ];
  if (residualHistory.length > 1) {
    series.forEach((s, idx) => {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      residualHistory.forEach((pt, i) => {
        const x = padL + (i / (residualHistory.length - 1)) * w;
        const y = padT + (Math.abs(Math.max(-6.5, Math.min(0, pt[s.key] || 0))) / 6.5) * h;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.fillStyle = s.color;
      ctx.fillRect(padL + idx * 145, canvas.height - 20, 12, 4);
      ctx.fillStyle = '#cbd5e1';
      ctx.font = '11px Consolas, monospace';
      ctx.fillText(s.key, padL + idx * 145 + 18, canvas.height - 14);
    });
  }
  return canvas.toDataURL('image/jpeg', 0.92);
}

function renderPolarChartToDataURL(polarData, currentAoa) {
  const canvas = document.createElement('canvas');
  canvas.width = 760;
  canvas.height = 340;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#090d16';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = '#1e293b';
  ctx.lineWidth = 2;
  ctx.strokeRect(1, 1, canvas.width - 2, canvas.height - 2);
  ctx.fillStyle = '#e2e8f0';
  ctx.font = 'bold 15px Consolas, monospace';
  ctx.fillText('LIFT CURVE CL(α) & EFFICIENCY L/D(α)', 24, 30);
  const padL = 56, padR = 56, padT = 50, padB = 42;
  const w = canvas.width - padL - padR;
  const h = canvas.height - padT - padB;
  const cls = polarData.map((p) => p.CL), lds = polarData.map((p) => p.LD);
  const minCl = Math.min(-0.4, ...cls) - 0.1, maxCl = Math.max(1.0, ...cls) + 0.1;
  const minLd = Math.min(-10, ...lds), maxLd = Math.max(20, ...lds) + 2;
  ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {
    const y = padT + (g / 4) * h;
    ctx.strokeStyle = '#1e293b';
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + w, y); ctx.stroke();
    ctx.fillStyle = '#22d3ee';
    ctx.font = '11px Consolas, monospace';
    ctx.fillText(`CL ${(maxCl - (g / 4) * (maxCl - minCl)).toFixed(1)}`, 4, y + 4);
    ctx.fillStyle = '#10b981';
    ctx.fillText(`L/D ${Math.round(maxLd - (g / 4) * (maxLd - minLd))}`, padL + w + 6, y + 4);
  }
  const a0 = polarData[0].aoa, a1 = polarData[polarData.length - 1].aoa;
  const X = (a) => padL + ((a - a0) / (a1 - a0)) * w;
  const draw = (key, color, mn, mx) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    polarData.forEach((pt, i) => {
      const y = padT + ((mx - pt[key]) / (mx - mn)) * h;
      if (i === 0) ctx.moveTo(X(pt.aoa), y); else ctx.lineTo(X(pt.aoa), y);
    });
    ctx.stroke();
  };
  draw('CL', '#22d3ee', minCl, maxCl);
  draw('LD', '#10b981', minLd, maxLd);
  const curX = X(Math.max(a0, Math.min(a1, currentAoa)));
  ctx.strokeStyle = '#f59e0b';
  ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.moveTo(curX, padT); ctx.lineTo(curX, padT + h); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = '#f59e0b';
  ctx.fillText(`α = ${currentAoa}°`, Math.min(padL + w - 70, curX + 6), padT + 16);
  ctx.fillStyle = '#64748b';
  ctx.fillText(`${a0}°`, padL, padT + h + 18);
  ctx.fillText(`${a1}°`, padL + w - 24, padT + h + 18);
  return canvas.toDataURL('image/jpeg', 0.92);
}

function buildStandalonePDFBlob(pageDataUrls) {
  const pageWidth = 612;
  const pageHeight = 792;
  const images = pageDataUrls.map((dataUrl) => {
    const binStr = atob(dataUrl.split(',')[1]);
    const bytes = new Uint8Array(binStr.length);
    for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
    return bytes;
  });
  const chunks = [];
  let offset = 0;
  const xrefOffsets = [0];
  const pushStr = (str) => {
    const arr = new Uint8Array(str.length);
    for (let i = 0; i < str.length; i++) arr[i] = str.charCodeAt(i) & 0xff;
    chunks.push(arr);
    offset += arr.length;
  };
  const pushBytes = (u8) => { chunks.push(u8); offset += u8.length; };
  pushStr('%PDF-1.4\n%\xFF\xFF\xFF\xFF\n');
  xrefOffsets[1] = offset;
  pushStr('1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n');
  const pageObjIds = images.map((_, i) => 3 + i * 3);
  xrefOffsets[2] = offset;
  pushStr(`2 0 obj\n<< /Type /Pages /Kids [${pageObjIds.map((id) => `${id} 0 R`).join(' ')}] /Count ${images.length} >>\nendobj\n`);
  images.forEach((imgBytes, idx) => {
    const pageId = 3 + idx * 3, contentId = pageId + 1, imgId = pageId + 2, imgName = `/Im${idx + 1}`;
    xrefOffsets[pageId] = offset;
    pushStr(`${pageId} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${pageWidth} ${pageHeight}] /Resources << /XObject << ${imgName} ${imgId} 0 R >> >> /Contents ${contentId} 0 R >>\nendobj\n`);
    const contentStream = `q\n${pageWidth} 0 0 ${pageHeight} 0 0 cm\n${imgName} Do\nQ\n`;
    xrefOffsets[contentId] = offset;
    pushStr(`${contentId} 0 obj\n<< /Length ${contentStream.length} >>\nstream\n${contentStream}endstream\nendobj\n`);
    xrefOffsets[imgId] = offset;
    pushStr(`${imgId} 0 obj\n<< /Type /XObject /Subtype /Image /Width 1224 /Height 1584 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${imgBytes.length} >>\nstream\n`);
    pushBytes(imgBytes);
    pushStr('\nendstream\nendobj\n');
  });
  const xrefStart = offset;
  const totalObjs = xrefOffsets.length;
  pushStr(`xref\n0 ${totalObjs}\n0000000000 65535 f \n`);
  for (let i = 1; i < totalObjs; i++) pushStr(`${String(xrefOffsets[i]).padStart(10, '0')} 00000 n \n`);
  pushStr(`trailer\n<< /Size ${totalObjs} /Root 1 0 R >>\nstartxref\n${xrefStart}\n%%EOF`);
  return new Blob(chunks, { type: 'application/pdf' });
}

// ---------------------------------------------------------------------------
// 3B. ENVELOPE AUDIT PDF (2 pages: scorecard + sweep charts)
// ---------------------------------------------------------------------------
function drawAuditChart(ctx, x, y, w, h, o) {
  ctx.fillStyle = '#0b1120'; ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = '#1e293b'; ctx.lineWidth = 2; ctx.strokeRect(x, y, w, h);
  ctx.fillStyle = '#e2e8f0'; ctx.font = 'bold 15px Segoe UI, sans-serif'; ctx.fillText(o.title, x + 16, y + 26);
  const pl = x + 64, pr = x + w - 20, pt = y + 44, pb = y + h - 44;
  const all = o.series.flatMap((s) => s.ys.filter(Number.isFinite));
  let lo = Math.min(...all), hi = Math.max(...all);
  if (o.yMin !== undefined) lo = Math.min(lo, o.yMin);
  if (hi - lo < 1e-9) { hi += 1; lo -= 1; }
  const padY = 0.08 * (hi - lo); lo -= padY; hi += padY;
  const x0 = o.xs[0], x1 = o.xs[o.xs.length - 1];
  const X = (v) => pl + ((v - x0) / (x1 - x0)) * (pr - pl);
  const Y = (v) => pb - ((v - lo) / (hi - lo)) * (pb - pt);
  ctx.font = '12px Consolas, monospace'; ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {
    const v = lo + (g / 4) * (hi - lo), yy = Y(v);
    ctx.strokeStyle = '#1e293b'; ctx.beginPath(); ctx.moveTo(pl, yy); ctx.lineTo(pr, yy); ctx.stroke();
    ctx.fillStyle = '#64748b'; ctx.fillText(Math.abs(v) < 1 ? v.toFixed(3) : v.toFixed(1), x + 6, yy + 4);
  }
  ctx.fillStyle = '#64748b';
  ctx.fillText(`${x0}`, pl - 6, pb + 18); ctx.fillText(`${x1}`, pr - 24, pb + 18);
  ctx.fillText(o.xLabel, (pl + pr) / 2 - 20, pb + 34);
  if (lo < 0 && hi > 0) { ctx.strokeStyle = '#475569'; ctx.beginPath(); ctx.moveTo(pl, Y(0)); ctx.lineTo(pr, Y(0)); ctx.stroke(); }
  o.series.forEach((s, si) => {
    ctx.strokeStyle = s.color; ctx.lineWidth = 2.5; ctx.beginPath();
    let started = false;
    o.xs.forEach((xv, i) => { const yv = s.ys[i]; if (!Number.isFinite(yv)) return; if (!started) { ctx.moveTo(X(xv), Y(yv)); started = true; } else ctx.lineTo(X(xv), Y(yv)); });
    ctx.stroke();
    ctx.fillStyle = s.color; ctx.fillRect(pr - 150, pt + 6 + si * 18, 12, 4);
    ctx.fillStyle = '#cbd5e1'; ctx.fillText(s.label, pr - 132, pt + 12 + si * 18);
  });
  (o.markers || []).forEach((m, mi) => {
    if (!Number.isFinite(m.x) || m.x < x0 || m.x > x1) return;
    ctx.strokeStyle = m.color; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(X(m.x), pt); ctx.lineTo(X(m.x), pb); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = m.color; ctx.font = 'bold 12px Consolas, monospace';
    ctx.fillText(m.label, Math.min(pr - 140, X(m.x) + 6), pt + 14 + mi * 16);
    ctx.font = '12px Consolas, monospace';
  });
}

function wrapText(ctx, text, x, y, maxW, lineH) {
  const words = String(text).split(' ');
  let line = '', yy = y;
  words.forEach((w) => {
    const t = line ? `${line} ${w}` : w;
    if (ctx.measureText(t).width > maxW && line) { ctx.fillText(line, x, yy); line = w; yy += lineH; } else line = t;
  });
  if (line) ctx.fillText(line, x, yy);
  return yy + lineH;
}

function buildAuditPdf(audit, meta) {
  const W = 1224, H = 1584;
  const page = () => { const c = document.createElement('canvas'); c.width = W; c.height = H; const x = c.getContext('2d'); x.fillStyle = '#070b14'; x.fillRect(0, 0, W, H); return [c, x]; };
  const [p1, c1] = page();
  c1.fillStyle = '#0f172a'; c1.fillRect(0, 0, W, 118);
  c1.fillStyle = audit.overall ? '#10b981' : '#f43f5e'; c1.fillRect(0, 115, W, 4);
  c1.fillStyle = '#f8fafc'; c1.font = 'bold 30px Segoe UI, sans-serif';
  c1.fillText('AEROFLOW ENVELOPE AUDIT — SCORECARD', 48, 56);
  c1.fillStyle = '#38bdf8'; c1.font = '16px Consolas, monospace';
  c1.fillText(`Model: ${meta.fileName}  |  ${meta.generatedAt}`, 48, 90);

  c1.fillStyle = audit.overall ? 'rgba(16,185,129,0.15)' : 'rgba(244,63,94,0.15)'; c1.fillRect(48, 146, 1128, 92);
  c1.strokeStyle = audit.overall ? '#10b981' : '#f43f5e'; c1.lineWidth = 2; c1.strokeRect(48, 146, 1128, 92);
  c1.fillStyle = audit.overall ? '#34d399' : '#fb7185'; c1.font = 'bold 34px Segoe UI, sans-serif';
  c1.fillText(`${audit.overall ? 'ALL CHECKS PASSED' : 'ATTENTION REQUIRED'}  ·  ${audit.passed}/${audit.total}`, 72, 196);
  const cd = audit.condition;
  c1.fillStyle = '#cbd5e1'; c1.font = '15px Consolas, monospace';
  c1.fillText(`Operating point: M ${cd.mach.toFixed(2)} · α ${cd.aoa.toFixed(1)}° · ${Math.round(cd.altitude).toLocaleString()} m · V ${cd.V.toFixed(1)} m/s · CL ${cd.CL.toFixed(3)} · CG ${cd.cgPctMac.toFixed(1)}% MAC`, 72, 224);

  if (meta.snapshotImg) {
    const im = meta.snapshotImg, ar = im.width / im.height;
    let w = 1128, h = w / ar; if (h > 300) { h = 300; w = h * ar; }
    c1.fillStyle = '#1d2433'; c1.fillRect(48, 258, 1128, 300);
    c1.drawImage(im, 48 + (1128 - w) / 2, 258, w, h);
  }
  let y = meta.snapshotImg ? 584 : 270;
  audit.results.forEach((r, i) => {
    const boxH = 30 + 22 * (r.details.length + 2);
    c1.fillStyle = i % 2 ? '#0b1120' : '#0f172a'; c1.fillRect(48, y, 1128, boxH);
    c1.strokeStyle = '#1e293b'; c1.lineWidth = 1; c1.strokeRect(48, y, 1128, boxH);
    c1.fillStyle = r.pass ? '#10b981' : '#f43f5e'; c1.fillRect(48, y, 8, boxH);
    c1.fillStyle = r.pass ? '#34d399' : '#fb7185'; c1.font = 'bold 18px Consolas, monospace';
    c1.fillText(r.pass ? 'PASS' : 'FAIL', 1080, y + 30);
    c1.fillStyle = '#f8fafc'; c1.font = 'bold 18px Segoe UI, sans-serif';
    c1.fillText(`${i + 1}. ${r.title}`, 72, y + 30);
    c1.fillStyle = '#38bdf8'; c1.font = 'bold 15px Consolas, monospace'; c1.fillText(r.value, 72, y + 56);
    c1.fillStyle = '#94a3b8'; c1.font = '14px Consolas, monospace'; c1.fillText(`Criterion: ${r.criterion}`, 72, y + 78);
    c1.fillStyle = '#cbd5e1'; c1.font = '14px Segoe UI, sans-serif';
    r.details.forEach((d, k) => c1.fillText(`• ${d}`, 84, y + 100 + k * 22));
    y += boxH + 10;
  });
  c1.fillStyle = '#64748b'; c1.font = '13px Consolas, monospace';
  wrapText(c1, 'Preliminary design screening from the AeroFlow vortex-lattice + empirical model. Not a certification or airworthiness finding; confirm critical items with CFD, wind-tunnel or flight test.', 48, H - 52, 1128, 18);

  const [p2, c2] = page();
  c2.fillStyle = '#0f172a'; c2.fillRect(0, 0, W, 96);
  c2.fillStyle = '#06b6d4'; c2.fillRect(0, 93, W, 3);
  c2.fillStyle = '#f8fafc'; c2.font = 'bold 26px Segoe UI, sans-serif';
  c2.fillText('AUDIT SWEEPS', 48, 58);
  const sw = audit.sweep, A = sw.map((p) => +p.a.toFixed(2));
  const [r1, r2, r3, , r5] = audit.results;
  drawAuditChart(c2, 48, 120, 552, 340, { title: '1. L/D vs α', xs: A, xLabel: 'α [deg]', series: [{ ys: sw.map((p) => p.LD), color: '#10b981', label: 'L/D' }],
    markers: [{ x: r1.data.best.a, label: `max ${r1.data.best.LD.toFixed(1)}`, color: '#f59e0b' }, { x: cd.aoa, label: 'operating', color: '#38bdf8' }] });
  drawAuditChart(c2, 624, 120, 552, 340, { title: '2. CL vs α', xs: A, xLabel: 'α [deg]', series: [{ ys: sw.map((p) => p.CL), color: '#22d3ee', label: 'CL' }],
    markers: [{ x: r2.data.peak.a, label: `CLmax ${r2.data.peak.CL.toFixed(2)}`, color: '#f43f5e' }, { x: cd.aoa, label: 'operating', color: '#38bdf8' }] });
  const ms = r3.data.msweep;
  drawAuditChart(c2, 48, 484, 1128, 340, { title: '3. Wave drag vs Mach (at operating α)', xs: ms.map((p) => +p.M.toFixed(2)), xLabel: 'Mach', yMin: 0,
    series: [{ ys: ms.map((p) => p.CDw), color: '#f43f5e', label: 'CD wave' }, { ys: ms.map((p) => p.CD), color: '#fbbf24', label: 'CD total' }],
    markers: [{ x: r3.data.Mcr, label: 'M_cr', color: '#f59e0b' }, { x: r3.data.Mdd, label: 'M_dd', color: '#f43f5e' }, { x: cd.mach, label: 'operating', color: '#38bdf8' }] });
  const tp = r5.data.trimPts;
  drawAuditChart(c2, 48, 848, 1128, 340, { title: `5. Pitching moment about the CG (${cd.cgPctMac.toFixed(1)}% MAC) vs α`, xs: tp.map((p) => +p.a.toFixed(2)), xLabel: 'α [deg]',
    series: [{ ys: tp.map((p) => p.CMcg), color: '#c084fc', label: 'CM about CG' }],
    markers: r5.data.trim ? [{ x: r5.data.trim.a, label: 'trim', color: '#10b981' }] : [] });
  c2.fillStyle = '#e2e8f0'; c2.font = 'bold 18px Segoe UI, sans-serif'; c2.fillText('Criteria used', 48, 1230);
  c2.fillStyle = '#cbd5e1'; c2.font = '14px Consolas, monospace';
  audit.results.forEach((r, i) => c2.fillText(`${i + 1}. ${r.title}: ${r.criterion}`, 48, 1260 + i * 24));
  c2.fillStyle = '#64748b'; c2.font = '13px Consolas, monospace';
  c2.fillText('Negative CM slope (CM falling as α rises) = statically stable. Directional check (4) is a side-area heuristic.', 48, H - 52);
  return buildStandalonePDFBlob([p1.toDataURL('image/jpeg', 0.92), p2.toDataURL('image/jpeg', 0.92)]);
}

// ============================================================================
// 3C. VALIDATION REPORT PDF (printable, light theme — for grant / review appendices)
// ============================================================================
function downloadBlob(blob, fileName) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = fileName;
  document.body.appendChild(a); a.click(); document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

const SOURCE_COLORS = { 'Fluent RANS': '#dc2626', 'Other CFD': '#7c3aed', 'Wind tunnel': '#059669', 'Flight test': '#d97706' };
const GRADE_COLORS = { good: '#059669', fair: '#d97706', poor: '#dc2626' };

function drawXYChart(ctx, x, y, w, h, o) {
  ctx.fillStyle = '#ffffff'; ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = '#cbd5e1'; ctx.lineWidth = 1.5; ctx.strokeRect(x, y, w, h);
  ctx.fillStyle = '#0f172a'; ctx.font = 'bold 16px Segoe UI, sans-serif'; ctx.fillText(o.title, x + 16, y + 28);
  const pl = x + 70, pr = x + w - 18, pt = y + 46, pb = y + h - 50;
  const xs = [], ys = [];
  o.lines.forEach((l) => l.pts.forEach(([a, b]) => { if (Number.isFinite(a) && Number.isFinite(b)) { xs.push(a); ys.push(b); } }));
  o.points.forEach((p) => p.pts.forEach(([a, b]) => { if (Number.isFinite(a) && Number.isFinite(b)) { xs.push(a); ys.push(b); } }));
  if (!xs.length) { ctx.fillStyle = '#64748b'; ctx.font = '14px Segoe UI, sans-serif'; ctx.fillText('No data', x + w / 2 - 24, y + h / 2); return; }
  let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (o.xZero) x0 = Math.min(0, x0);
  if (x1 - x0 < 1e-9) { x0 -= 1; x1 += 1; }
  if (y1 - y0 < 1e-9) { y0 -= 0.1; y1 += 0.1; }
  const px = 0.04 * (x1 - x0), py = 0.08 * (y1 - y0);
  x0 -= px; x1 += px; y0 -= py; y1 += py;
  const X = (v) => pl + ((v - x0) / (x1 - x0)) * (pr - pl);
  const Y = (v) => pb - ((v - y0) / (y1 - y0)) * (pb - pt);
  const fmt = (v, span) => (span < 0.2 ? v.toFixed(3) : span < 2 ? v.toFixed(2) : span < 20 ? v.toFixed(1) : v.toFixed(0));
  ctx.font = '12px Consolas, monospace'; ctx.lineWidth = 1;
  for (let g = 0; g <= 5; g++) {
    const vy = y0 + (g / 5) * (y1 - y0), vx = x0 + (g / 5) * (x1 - x0);
    ctx.strokeStyle = '#e2e8f0';
    ctx.beginPath(); ctx.moveTo(pl, Y(vy)); ctx.lineTo(pr, Y(vy)); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(X(vx), pt); ctx.lineTo(X(vx), pb); ctx.stroke();
    ctx.fillStyle = '#64748b';
    ctx.fillText(fmt(vy, y1 - y0), x + 8, Y(vy) + 4);
    ctx.fillText(fmt(vx, x1 - x0), X(vx) - 14, pb + 18);
  }
  ctx.strokeStyle = '#94a3b8'; ctx.strokeRect(pl, pt, pr - pl, pb - pt);
  ctx.fillStyle = '#334155'; ctx.font = '13px Segoe UI, sans-serif';
  ctx.fillText(o.xLabel, (pl + pr) / 2 - ctx.measureText(o.xLabel).width / 2, pb + 38);
  ctx.save(); ctx.translate(x + 22, (pt + pb) / 2 + 20); ctx.rotate(-Math.PI / 2); ctx.fillText(o.yLabel, 0, 0); ctx.restore();
  ctx.save(); ctx.beginPath(); ctx.rect(pl, pt, pr - pl, pb - pt); ctx.clip();
  o.lines.forEach((l) => {
    ctx.strokeStyle = l.color; ctx.lineWidth = 2.4; ctx.setLineDash(l.dash || []);
    ctx.beginPath();
    l.pts.forEach(([a, b], i) => (i ? ctx.lineTo(X(a), Y(b)) : ctx.moveTo(X(a), Y(b))));
    ctx.stroke(); ctx.setLineDash([]);
  });
  o.points.forEach((p) => {
    p.pts.forEach(([a, b]) => {
      if (!Number.isFinite(a) || !Number.isFinite(b)) return;
      ctx.fillStyle = p.color; ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(X(a), Y(b), 6, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
    });
  });
  ctx.restore();
  const leg = [...o.lines.map((l) => ({ ...l, kind: 'line' })), ...o.points.map((p) => ({ ...p, kind: 'pt' }))];
  ctx.font = '12px Segoe UI, sans-serif';
  leg.forEach((l, i) => {
    const lx = pl + 10, ly = pt + 14 + i * 18;
    ctx.fillStyle = 'rgba(255,255,255,0.85)'; ctx.fillRect(lx - 4, ly - 11, ctx.measureText(l.label).width + 34, 17);
    if (l.kind === 'line') { ctx.strokeStyle = l.color; ctx.lineWidth = 2.4; ctx.setLineDash(l.dash || []); ctx.beginPath(); ctx.moveTo(lx, ly - 3); ctx.lineTo(lx + 20, ly - 3); ctx.stroke(); ctx.setLineDash([]); }
    else { ctx.fillStyle = l.color; ctx.beginPath(); ctx.arc(lx + 10, ly - 3, 5, 0, 2 * Math.PI); ctx.fill(); }
    ctx.fillStyle = '#0f172a'; ctx.fillText(l.label, lx + 26, ly + 1);
  });
}

function buildValidationPdf(v, meta) {
  const W = 1224, H = 1584, M = 56;
  const pages = [];
  const newPage = (title) => {
    const c = document.createElement('canvas'); c.width = W; c.height = H;
    const x = c.getContext('2d');
    x.fillStyle = '#ffffff'; x.fillRect(0, 0, W, H);
    x.fillStyle = '#0f172a'; x.font = 'bold 26px Segoe UI, sans-serif'; x.fillText(title, M, 62);
    x.fillStyle = '#475569'; x.font = '14px Consolas, monospace';
    x.fillText(`${meta.fileName}  ·  ${meta.generatedAt}  ·  ${meta.tool || 'AeroFlow MCP Studio'}`, M, 90);
    x.fillStyle = '#0284c7'; x.fillRect(M, 104, W - 2 * M, 3);
    pages.push(c);
    return x;
  };
  const f = (val, d) => (val === null || val === undefined || !Number.isFinite(val) ? '—' : val.toFixed(d));
  const sgn = (val, d) => (val === null || val === undefined || !Number.isFinite(val) ? '—' : `${val >= 0 ? '+' : ''}${val.toFixed(d)}`);
  const S = v.summary, R = v.runtime;

  // ---- page 1: summary, charts, slopes -------------------------------------
  let c = newPage('Validation Report — fast estimate vs reference data');
  const sources = [...new Set(v.rows.map((r) => r.c.source))];
  const kpis = [
    { k: 'Reference cases', val: `${v.rows.length}`, sub: sources.join(', ') },
    { k: 'CL error (mean |Δ|)', val: S.pCL ? `${S.pCL.mae.toFixed(1)}%` : '—', sub: S.pCL ? `bias ${sgn(S.pCL.bias, 1)}% · max ${S.pCL.max.toFixed(0)}%` : '', grade: S.pCL && gradeOf(S.pCL.mae, AGREEMENT_BANDS.CL) },
    { k: 'CD error (mean |Δ|)', val: S.pCD ? `${S.pCD.mae.toFixed(1)}%` : '—', sub: S.dCD ? `bias ${sgn(S.dCD.bias * 1e4, 0)} counts` : '', grade: S.pCD && gradeOf(S.pCD.mae, AGREEMENT_BANDS.CD) },
    { k: 'L/D error (mean |Δ|)', val: S.pLD ? `${S.pLD.mae.toFixed(1)}%` : '—', sub: S.pLD ? `bias ${sgn(S.pLD.bias, 1)}%` : '', grade: S.pLD && gradeOf(S.pLD.mae, AGREEMENT_BANDS.LD) },
    { k: 'Estimate runtime', val: R.perConditionMs !== null ? `${R.perConditionMs < 1 ? R.perConditionMs.toFixed(2) : R.perConditionMs.toFixed(0)} ms` : '—', sub: R.speedupIncludingSetup ? `${Math.round(R.speedupIncludingSetup).toLocaleString()}× faster incl. setup` : R.geometrySetupMs ? `+ ${R.geometrySetupMs} ms one-time setup` : '' }
  ];
  const bw = (W - 2 * M - 4 * 14) / 5;
  kpis.forEach((k, i) => {
    const bx = M + i * (bw + 14), by = 128;
    c.fillStyle = '#f8fafc'; c.fillRect(bx, by, bw, 108);
    c.strokeStyle = k.grade ? GRADE_COLORS[k.grade] : '#cbd5e1'; c.lineWidth = 2; c.strokeRect(bx, by, bw, 108);
    c.fillStyle = '#475569'; c.font = 'bold 13px Segoe UI, sans-serif'; c.fillText(k.k, bx + 14, by + 26);
    c.fillStyle = k.grade ? GRADE_COLORS[k.grade] : '#0f172a'; c.font = 'bold 32px Consolas, monospace'; c.fillText(k.val, bx + 14, by + 66);
    c.fillStyle = '#64748b'; c.font = '12px Segoe UI, sans-serif';
    wrapText(c, k.sub, bx + 14, by + 88, bw - 24, 15);
  });

  const bySource = sources.map((s) => ({ s, rows: v.rows.filter((r) => r.c.source === s) }));
  const estLines = v.curves.map((cv, i) => ({ label: `AeroFlow estimate · M ${cv.mach.toFixed(2)}${v.curves.length > 1 ? `, ${Math.round(cv.alt)} m` : ''}`, color: ['#0284c7', '#0ea5e9', '#7dd3fc'][i], dash: i ? [8, 5] : [], pts: cv.polar.map((p) => [p.aoa, p.CL]) }));
  drawXYChart(c, M, 262, 545, 430, {
    title: 'Lift curve: CL vs α', xLabel: 'α [deg]', yLabel: 'CL',
    lines: estLines,
    points: bySource.map(({ s, rows }) => ({ label: s, color: SOURCE_COLORS[s] || '#334155', pts: rows.filter((r) => r.c.CL !== null).map((r) => [r.c.aoa, r.c.CL]) }))
  });
  drawXYChart(c, M + 567, 262, 545, 430, {
    title: 'Drag polar: CL vs CD', xLabel: 'CD', yLabel: 'CL', xZero: true,
    lines: v.curves.map((cv, i) => { const pk = cv.polar.reduce((b, p) => (p.CL > b.CL ? p : b), cv.polar[0]); return { ...estLines[i], pts: cv.polar.filter((p) => p.aoa <= pk.aoa).map((p) => [p.CD, p.CL]) }; }),
    points: bySource.map(({ s, rows }) => ({ label: s, color: SOURCE_COLORS[s] || '#334155', pts: rows.filter((r) => r.c.CL !== null && r.c.CD !== null).map((r) => [r.c.CD, r.c.CL]) }))
  });

  let y = 728;
  c.fillStyle = '#0f172a'; c.font = 'bold 18px Segoe UI, sans-serif'; c.fillText('Stability & lift-curve derivatives', M, y);
  y += 14;
  if (v.slopes.length) {
    const cols = [['Source', 0], ['Mach', 170], ['α range', 250], ['CLα ref /deg', 370], ['CLα est /deg', 500], ['Δ', 630], ['α0 ref / est', 700], ['CMα ref / est /deg', 860]];
    c.fillStyle = '#e0f2fe'; c.fillRect(M, y, W - 2 * M, 30);
    c.fillStyle = '#075985'; c.font = 'bold 13px Segoe UI, sans-serif';
    cols.forEach(([t, dx]) => c.fillText(t, M + 10 + dx, y + 20));
    y += 30;
    v.slopes.slice(0, 5).forEach((s, i) => {
      c.fillStyle = i % 2 ? '#ffffff' : '#f8fafc'; c.fillRect(M, y, W - 2 * M, 30);
      c.fillStyle = '#0f172a'; c.font = '13px Consolas, monospace';
      const vals = [s.source, f(s.mach, 3), `${f(s.aRange[0], 1)}…${f(s.aRange[1], 1)}° (${s.n})`, f(s.CLa.ref, 4), f(s.CLa.est, 4), `${sgn(s.CLa.pct, 1)}%`,
        `${f(s.alpha0.ref, 2)} / ${f(s.alpha0.est, 2)}°`, s.CMa ? `${f(s.CMa.ref, 4)} / ${f(s.CMa.est, 4)}` : 'no CM data'];
      vals.forEach((t, k) => {
        if (k === 5) c.fillStyle = GRADE_COLORS[gradeOf(s.CLa.pct, AGREEMENT_BANDS.CL)];
        c.fillText(t, M + 10 + cols[k][1], y + 20);
        c.fillStyle = '#0f172a';
      });
      y += 30;
    });
  } else {
    c.fillStyle = '#64748b'; c.font = '14px Segoe UI, sans-serif';
    y = wrapText(c, 'Add two or more reference points from one source at the same Mach and different α to compare lift-curve slope (CLα), zero-lift angle and pitch stability (CMα). Slopes are usually a fairer test of a vortex-lattice method than single points.', M, y + 18, W - 2 * M, 19) - 18;
  }
  y += 14;
  const g = v.meta.geometry;
  const firstRow = v.rows[0];
  c.fillStyle = '#0f172a'; c.font = 'bold 18px Segoe UI, sans-serif'; c.fillText('Geometry & runtime', M, y + 18);
  y += 30;
  const info = [
    ['Span / MAC', `${f(g.spanM, 3)} m / ${f(g.macM, 3)} m`, 'Estimate per condition', R.perConditionMs !== null ? `${f(R.perConditionMs, 2)} ms (VLM + 31-point polar)` : '—'],
    ['S_ref (auto) / AR', `${f(g.sAutoM2, 4)} m² / ${f(g.AR, 2)}`, 'One-time geometry setup', R.geometrySetupMs !== null ? `${R.geometrySetupMs} ms (voxel SDF + lattice)` : '—'],
    ['Sweep c/4 / t/c', `${f(g.sweepDeg, 1)}° / ${f(g.tc * 100, 1)}%`, 'Reference wall time (median)', R.refWallS ? `${f(R.refWallS, 0)} s` : 'not in the imported data'],
    ['Wetted area / panels', `${f(g.wetAreaM2, 3)} m² / ${g.panels}`, 'Speed-up per condition', R.speedupPerCondition ? `${Math.round(R.speedupPerCondition).toLocaleString()}× (${Math.round(R.speedupIncludingSetup).toLocaleString()}× incl. setup)` : '—'],
    ['Neutral point (estimate)', `${f(g.xNpPctMac, 1)}% MAC`, 'S_ref / c_ref used', firstRow ? `${f(firstRow.vlm.Sref, 4)} m² / ${f(firstRow.vlm.cRef, 4)} m` : '—']
  ];
  info.forEach((r, i) => {
    c.fillStyle = i % 2 ? '#ffffff' : '#f8fafc'; c.fillRect(M, y, W - 2 * M, 30);
    c.font = '13px Segoe UI, sans-serif'; c.fillStyle = '#475569'; c.fillText(r[0], M + 10, y + 20); c.fillText(r[2], M + 560, y + 20);
    c.font = 'bold 13px Consolas, monospace'; c.fillStyle = '#0f172a'; c.fillText(r[1], M + 230, y + 20); c.fillText(r[3], M + 800, y + 20);
    y += 30;
  });
  c.fillStyle = '#64748b'; c.font = '12px Segoe UI, sans-serif';
  wrapText(c, `Agreement bands: CL good ≤ ${AGREEMENT_BANDS.CL.good}%, fair ≤ ${AGREEMENT_BANDS.CL.fair}%; CD and L/D good ≤ ${AGREEMENT_BANDS.CD.good}%, fair ≤ ${AGREEMENT_BANDS.CD.fair}% (typical conceptual-design accuracy of a vortex-lattice + empirical-drag method against RANS). Runtimes measured in this browser; reference wall time as reported by the reference run.`, M, H - 64, W - 2 * M, 16);

  // ---- case table pages ------------------------------------------------------
  const cols = [['#', 0], ['Source · label', 34], ['M', 300], ['α°', 368], ['CL ref', 424], ['CL est', 506], ['ΔCL', 588], ['CD ref', 664], ['CD est', 750], ['ΔCD', 836], ['L/D ref', 916], ['L/D est', 994], ['ΔL/D', 1070]];
  const perPage = 30;
  const allFlags = [];
  for (let p0 = 0; p0 < v.rows.length || p0 === 0; p0 += perPage) {
    c = newPage(`Case-by-case comparison${v.rows.length > perPage ? ` (${p0 / perPage + 1})` : ''}`);
    let yy = 132;
    c.fillStyle = '#e0f2fe'; c.fillRect(M, yy, W - 2 * M, 32);
    c.fillStyle = '#075985'; c.font = 'bold 13px Segoe UI, sans-serif';
    cols.forEach(([t, dx]) => c.fillText(t, M + 8 + dx, yy + 21));
    yy += 32;
    v.rows.slice(p0, p0 + perPage).forEach((r, i) => {
      const idx = p0 + i + 1;
      c.fillStyle = i % 2 ? '#ffffff' : '#f8fafc'; c.fillRect(M, yy, W - 2 * M, 32);
      c.fillStyle = SOURCE_COLORS[r.c.source] || '#334155'; c.fillRect(M, yy, 5, 32);
      c.font = '13px Consolas, monospace'; c.fillStyle = '#0f172a';
      const name = `${r.c.source}${r.c.label ? ' · ' + r.c.label : ''}`;
      const cells = [`${idx}${r.flags.length ? '*' : ''}`, name.length > 31 ? name.slice(0, 30) + '…' : name, f(r.c.mach, 3), f(r.c.aoa, 1),
        f(r.c.CL, 4), f(r.vlm.CL, 4), r.pCL === null ? '—' : `${sgn(r.pCL, 1)}%`, f(r.c.CD, 5), f(r.vlm.CD, 5), r.pCD === null ? '—' : `${sgn(r.pCD, 1)}%`,
        f(r.refLD, 2), f(r.vlm.LD, 2), r.pLD === null ? '—' : `${sgn(r.pLD, 1)}%`];
      const gradeCol = { 6: r.grade.CL, 9: r.grade.CD, 12: r.grade.LD };
      cells.forEach((t, k) => {
        c.fillStyle = gradeCol[k] ? GRADE_COLORS[gradeCol[k]] : '#0f172a';
        c.font = gradeCol[k] ? 'bold 13px Consolas, monospace' : '13px Consolas, monospace';
        c.fillText(t, M + 8 + cols[k][1], yy + 21);
      });
      r.flags.forEach((fl) => allFlags.push(`Case ${idx}: ${fl}`));
      yy += 32;
    });
    if (!v.rows.length) { c.fillStyle = '#64748b'; c.font = '14px Segoe UI, sans-serif'; c.fillText('No reference cases.', M, yy + 24); }
    if (p0 + perPage >= v.rows.length) {
      yy += 26;
      c.fillStyle = '#0f172a'; c.font = 'bold 17px Segoe UI, sans-serif'; c.fillText('Notes on individual cases', M, yy); yy += 10;
      c.fillStyle = '#334155'; c.font = '13px Segoe UI, sans-serif';
      if (!allFlags.length) { c.fillText('None.', M, yy + 18); yy += 24; }
      allFlags.slice(0, 14).forEach((t) => { yy = wrapText(c, `• ${t}`, M, yy + 18, W - 2 * M, 17) - 17; });
      if (allFlags.length > 14) { c.fillText(`… ${allFlags.length - 14} more in the CSV/JSON export.`, M, yy + 18); yy += 18; }
      yy += 34;
      c.fillStyle = '#0f172a'; c.font = 'bold 17px Segoe UI, sans-serif'; c.fillText('Method and limitations', M, yy); yy += 6;
      c.fillStyle = '#334155'; c.font = '13px Segoe UI, sans-serif';
      [
        'Estimate: vortex-lattice lift on the planform and camber extracted from the uploaded mesh (voxel signed-distance field), Trefftz-plane induced drag, turbulent flat-plate skin friction on the measured wetted area with a thickness form factor, Korn / Sears–Haack wave drag and an empirical CLmax / post-stall model. Each reference case is re-evaluated at its own Mach, α, β, altitude, S_ref and c_ref.',
        'CM is compared about the same point as the reference: Fluent results from the AeroFlow script are about the geometry bounding-box centre, so the estimate is transferred there; other sources are taken as about 25 % MAC.',
        'Expected behaviour: lift-curve slope and induced drag are usually the most reliable outputs; profile drag (skin friction, interference, laminar runs), CLmax and anything past stall are least reliable. A Fluent result on the rebuilt Student-licence geometry carries its own error (thickened trailing edges, coarse mesh) and is not ground truth.',
        'Δ = estimate − reference; percentages relative to |reference|. ΔCD counts = 10⁴·ΔCD.'
      ].forEach((t) => { yy = wrapText(c, t, M, yy + 22, W - 2 * M, 18); });
    }
    c.fillStyle = '#94a3b8'; c.font = '12px Consolas, monospace';
    c.fillText(`Page ${pages.length}`, W - M - 60, H - 30);
  }
  pages[0].getContext('2d').fillStyle = '#94a3b8';
  pages[0].getContext('2d').font = '12px Consolas, monospace';
  pages[0].getContext('2d').fillText('Page 1', W - M - 60, H - 30);
  return buildStandalonePDFBlob(pages.map((p) => p.toDataURL('image/jpeg', 0.93)));
}

// ============================================================================
// 4. GPU SHADERS — surface Cp / Cf / oil-flow on the full-resolution mesh,
//    animated streamlines. Everything is evaluated per-pixel on the GPU, so
//    multi-million-triangle uploads stay interactive.
// ============================================================================
const GLSL_COMMON = `
vec3 turbo(float x) {
  x = clamp(x, 0.0, 1.0);
  vec4 v4 = vec4(1.0, x, x * x, x * x * x);
  vec2 v2 = v4.zw * v4.z;
  return clamp(vec3(
    dot(v4, vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234)) + dot(v2, vec2(-152.94239396, 59.28637943)),
    dot(v4, vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333)) + dot(v2, vec2(4.27729857, 2.82956604)),
    dot(v4, vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771)) + dot(v2, vec2(-89.90310912, 27.34824973))
  ), 0.0, 1.0);
}
float hash12(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float vnoise(vec2 p) {
  vec2 i = floor(p); vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash12(i), hash12(i + vec2(1.0, 0.0)), f.x), mix(hash12(i + vec2(0.0, 1.0)), hash12(i + vec2(1.0, 1.0)), f.x), f.y);
}
`;

const AIRCRAFT_VERT = `
attribute vec3 bary;
varying vec3 vObj;
varying vec3 vNormObj;
varying vec3 vNormView;
varying vec3 vView;
varying vec3 vBary;
void main() {
  vObj = position;
  vNormObj = normal;
  vNormView = normalize(normalMatrix * normal);
  vBary = bary;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  vView = mv.xyz;
  gl_Position = projectionMatrix * mv;
}
`;

const AIRCRAFT_FRAG = `
uniform float uMode;      // 0 Cp, 1 Cf, 2 solid, 3 mesh
uniform vec3 uVinf;       // freestream direction in body frame
uniform float uSinA;
uniform float uCosA;
uniform float uLoad;      // compressibility × stall scale on the VLM loading
uniform sampler2D uLoadTex;
uniform vec4 uTexBox;
uniform vec2 uLoadScales;
uniform float uHasLoad;
uniform float uPG;
uniform float uCpVac;
uniform float uCpStag;
uniform float uCpMin;
uniform float uCpMax;
uniform float uStall;
uniform float uOil;
uniform float uReC;
uniform vec2 uXBody;      // (x_min, 1/length) for regions outside the planform map
varying vec3 vObj;
varying vec3 vNormObj;
varying vec3 vNormView;
varying vec3 vView;
varying vec3 vBary;
${GLSL_COMMON}
void main() {
  vec3 nO = normalize(vNormObj);
  vec3 nV = normalize(vNormView);
  vec3 viewDir = normalize(-vView);
  if (dot(nV, viewDir) < 0.0) { nV = -nV; nO = -nO; }

  vec2 uv = clamp(vec2((vObj.x - uTexBox.x) * uTexBox.z, (vObj.z - uTexBox.y) * uTexBox.w), 0.0, 1.0);
  vec4 tx = texture2D(uLoadTex, uv);
  float wl = tx.a * uHasLoad;                 // 1 = wing-like section, ~0.2 = fuselage-like, 0 = none
  float hasRun = step(0.5 / 255.0, wl);
  float xc = uHasLoad > 0.5 ? tx.b : clamp((vObj.x - uXBody.x) * uXBody.y, 0.0, 1.0);
  float tc = 0.12 * wl;
  float dCp = uHasLoad * uLoad * (uSinA * (tx.r * 2.0 - 1.0) * uLoadScales.x + uCosA * (tx.g * 2.0 - 1.0) * uLoadScales.y);

  float side = clamp(nO.y * 3.0, -1.0, 1.0);
  float sep = uStall * smoothstep(0.25, 0.65, xc) * step(0.0, side) * smoothstep(0.45, 0.8, wl);
  dCp *= (1.0 - 0.85 * sep);

  float vn = dot(uVinf, nO);
  vec3 Vt = uVinf - vn * nO;
  float vt = length(Vt);
  float du = 0.25 * dCp * side;
  float uth = 1.4 * tc * sqrt(max(0.0, 1.0 - xc)) * smoothstep(0.0, 0.12, xc) * (1.0 - abs(vn)) * hasRun;
  float q = max(vt + du + uth, 0.0);
  float cp = clamp((1.0 - q * q) * uPG, uCpVac, uCpStag);

  vec3 base;
  if (uMode < 0.5) {
    base = turbo((cp - uCpMin) / (uCpMax - uCpMin));
  } else if (uMode < 1.5) {
    float rex = uReC * max(xc, 0.02);
    float cf = 0.0592 * pow(rex, -0.2) * pow(max(q, 0.05), 1.8) * (1.0 - 0.92 * sep);
    float cfRef = 0.0592 * pow(max(uReC * 0.5, 1.0), -0.2);
    base = turbo(cf / (2.4 * cfRef));
  } else {
    base = vec3(0.70, 0.74, 0.80);
  }

  if (uOil > 0.001 && uMode < 1.5) {
    vec3 tdir = vt > 1e-4 ? Vt / vt : vec3(1.0, 0.0, 0.0);
    if (sep > 0.35) tdir = -tdir;
    vec3 bdir = normalize(cross(nO, tdir) + vec3(1e-6));
    float along = dot(vObj, tdir);
    float across = dot(vObj, bdir);
    float streak = 0.6 * vnoise(vec2(across * 95.0, along * 5.0)) + 0.4 * vnoise(vec2(across * 230.0, along * 12.0));
    base *= mix(1.0, 0.7 + 0.55 * streak, uOil);
  }

  vec3 L1 = normalize(vec3(0.35, 0.75, 0.6));
  vec3 L2 = normalize(vec3(-0.6, -0.25, 0.4));
  float d1 = max(dot(nV, L1), 0.0);
  float d2 = max(dot(nV, L2), 0.0);
  vec3 H = normalize(L1 + viewDir);
  vec3 col;
  if (uMode > 1.5) {
    float sp = pow(max(dot(nV, H), 0.0), 40.0);
    col = base * (0.26 + 0.62 * d1 + 0.22 * d2 + 0.12 * (0.5 + 0.5 * nV.y)) + vec3(0.5) * sp;
  } else {
    float sp = pow(max(dot(nV, H), 0.0), 60.0);
    col = base * (0.55 + 0.42 * d1 + 0.12 * d2) + vec3(0.22) * sp;
  }
  if (uMode > 2.5) {
    vec3 bw = fwidth(vBary);
    vec3 e3 = smoothstep(vec3(0.0), bw * 1.3, vBary);
    float edge = 1.0 - min(min(e3.x, e3.y), e3.z);
    // fade edges where triangles shrink below a few pixels so dense meshes stay readable
    float density = 1.0 - smoothstep(0.12, 0.45, max(bw.x, max(bw.y, bw.z)));
    col = mix(col * 0.72, vec3(0.13, 0.83, 0.93), edge * 0.85 * density);
  }
  gl_FragColor = vec4(col, 1.0);
}
`;

const STREAM_VERT = `
attribute float aSpeed;
attribute float aTime;
attribute float aSeed;
varying float vSpeed;
varying float vTime;
varying float vSeed;
void main() {
  vSpeed = aSpeed; vTime = aTime; vSeed = aSeed;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const STREAM_FRAG = `
uniform float uTime;
uniform vec2 uRange;   // x = slow-side span below V∞, y = fast-side span above V∞
uniform float uKind;
uniform float uOpacity;
uniform float uAnimate;
varying float vSpeed;
varying float vTime;
varying float vSeed;
${GLSL_COMMON}
void main() {
  // diverging palette centred on the freestream speed: blue = slower, pale = V∞, orange = faster
  float ds = vSpeed - 1.0;
  float t = clamp(0.5 + 0.5 * ds / max(ds < 0.0 ? uRange.x : uRange.y, 1e-3), 0.0, 1.0);
  vec3 slow = vec3(0.16, 0.38, 1.0), mid = vec3(0.6, 0.84, 0.95), fast = vec3(1.0, 0.45, 0.12);
  vec3 c = t < 0.5 ? mix(slow, mid, t * 2.0) : mix(mid, fast, (t - 0.5) * 2.0);
  if (uKind > 0.5) c = mix(vec3(0.2, 0.75, 1.0), vec3(0.95, 0.99, 1.0), smoothstep(0.3, 0.9, t));
  float ph = fract(vTime * 0.8 - uTime * 0.45 + vSeed * 7.0);
  float pulse = uAnimate * smoothstep(0.0, 0.06, ph) * (1.0 - smoothstep(0.06, 0.5, ph));
  float a = uOpacity * (0.42 + 0.75 * pulse);
  gl_FragColor = vec4(c * (0.8 + 0.55 * pulse), a);
}
`;

// ============================================================================
// 5. SMALL THREE.JS HELPERS
// ============================================================================
// Orthographic, painter-sorted, flat-shaded projection of the model on a 2D canvas.
// Used when WebGL is unavailable (viewport fallback and PDF snapshots).
function renderModelProjection(ctx, w, h, model, view, opts = {}) {
  const { bg = '#1b1e23', label = true, maxTris = 150000 } = opts;
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);
  if (!model) return;
  const P = model.positions;
  const n = P.length / 9;
  const norm = (v) => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const VIEWS = {
    side: { f: [0, 0, 1], up: [0, 1, 0], name: 'Side view' },
    top: { f: [0, 1, 0], up: [0, 0, -1], name: 'Top view' },
    front: { f: [-1, 0, 0], up: [0, 1, 0], name: 'Front view' },
    rear: { f: [1, 0.35, 0.25], up: [0, 1, 0], name: 'Rear view' },
    iso: { f: [-0.85, 0.75, 1.0], up: [0, 1, 0], name: 'Isometric view' }
  };
  const V = VIEWS[view] || VIEWS.iso;
  const f = norm(V.f);
  const r = norm(cross(V.up, f));
  const u = cross(f, r);
  const Lt = norm([f[0] + 0.5 * u[0] + 0.3 * r[0], f[1] + 0.5 * u[1] + 0.3 * r[1], f[2] + 0.5 * u[2] + 0.3 * r[2]]);
  const stride = Math.max(1, Math.ceil(n / maxTris));
  const m = Math.ceil(n / stride);
  const sx = new Float32Array(m * 3), sy = new Float32Array(m * 3), depth = new Float32Array(m), shade = new Float32Array(m);
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let k = 0, t = 0; t < n; t += stride, k++) {
    const b = t * 9;
    let d = 0;
    for (let j = 0; j < 3; j++) {
      const px = P[b + 3 * j], py = P[b + 3 * j + 1], pz = P[b + 3 * j + 2];
      const X = px * r[0] + py * r[1] + pz * r[2], Y = px * u[0] + py * u[1] + pz * u[2];
      sx[3 * k + j] = X; sy[3 * k + j] = Y;
      d += px * f[0] + py * f[1] + pz * f[2];
      if (X < x0) x0 = X; if (X > x1) x1 = X; if (Y < y0) y0 = Y; if (Y > y1) y1 = Y;
    }
    depth[k] = d;
    const nrm = norm(cross([P[b + 3] - P[b], P[b + 4] - P[b + 1], P[b + 5] - P[b + 2]], [P[b + 6] - P[b], P[b + 7] - P[b + 1], P[b + 8] - P[b + 2]]));
    shade[k] = 0.28 + 0.72 * Math.abs(nrm[0] * Lt[0] + nrm[1] * Lt[1] + nrm[2] * Lt[2]);
  }
  const pad = 0.08;
  const sc = Math.min((w * (1 - 2 * pad)) / Math.max(x1 - x0, 1e-6), (h * (1 - 2 * pad)) / Math.max(y1 - y0, 1e-6));
  const cx = w / 2 - sc * 0.5 * (x0 + x1), cy = h / 2 + sc * 0.5 * (y0 + y1);
  const order = new Uint32Array(m);
  for (let k = 0; k < m; k++) order[k] = k;
  order.sort((a, b) => depth[a] - depth[b]);
  ctx.lineWidth = 0.6;
  ctx.lineJoin = 'round';
  for (let i = 0; i < m; i++) {
    const k = order[i];
    const g = shade[k];
    const col = `rgb(${Math.round(70 + 120 * g)},${Math.round(82 + 128 * g)},${Math.round(96 + 140 * g)})`;
    ctx.fillStyle = col; ctx.strokeStyle = col;
    ctx.beginPath();
    ctx.moveTo(cx + sc * sx[3 * k], cy - sc * sy[3 * k]);
    ctx.lineTo(cx + sc * sx[3 * k + 1], cy - sc * sy[3 * k + 1]);
    ctx.lineTo(cx + sc * sx[3 * k + 2], cy - sc * sy[3 * k + 2]);
    ctx.closePath();
    ctx.fill(); ctx.stroke();
  }
  if (label) {
    ctx.fillStyle = '#a1a1aa';
    ctx.font = `${Math.max(11, Math.round(h / 45))}px Consolas, monospace`;
    ctx.fillText(`${V.name} · 2D projection${stride > 1 ? ` (every ${stride}th triangle)` : ''}`, 14, h - 14);
  }
}

function makeArrow(color, radius = 0.03) {
  const g = new THREE.Group();
  const mat = new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.45, roughness: 0.35, metalness: 0.1 });
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 1, 16), mat);
  const head = new THREE.Mesh(new THREE.ConeGeometry(1, 1, 22), mat);
  g.add(shaft, head);
  g.userData = { shaft, head, radius };
  return g;
}
const _UP = new THREE.Vector3(0, 1, 0);
function setArrow(arrow, origin, dir, length) {
  const { shaft, head, radius } = arrow.userData;
  const L = Math.max(length, 1e-3);
  const headLen = Math.min(L * 0.4, radius * 7);
  const shaftLen = Math.max(L - headLen, 1e-4);
  shaft.scale.set(radius, shaftLen, radius);
  shaft.position.set(0, shaftLen / 2, 0);
  head.scale.set(radius * 2.6, headLen, radius * 2.6);
  head.position.set(0, shaftLen + headLen / 2, 0);
  arrow.position.copy(origin);
  const d = dir.clone();
  if (d.lengthSq() < 1e-12) d.set(0, 1, 0);
  arrow.quaternion.setFromUnitVectors(_UP, d.normalize());
}

function disposeObject(obj) {
  if (!obj) return;
  obj.traverse((o) => {
    if (o.geometry) o.geometry.dispose();
    if (o.material) (Array.isArray(o.material) ? o.material : [o.material]).forEach((m) => m.dispose());
  });
}

// Per-station load anchor points (body frame) for the lift ribbon & drag arrows
function stationAnchors(an, aoaDeg) {
  const a = (aoaDeg * Math.PI) / 180;
  const sa = Math.sin(a), ca = Math.cos(a);
  return an.stations.map((st, k) => {
    const runs = an.runData[k];
    if (!runs.length) return { z: st.zc, has: false, xb: 0, top: 0, yMid: 0, xte: 0, c: 0 };
    let g = 0, xw = 0, best = null, bestG = -1;
    let xmin = Infinity, xmax = -Infinity;
    runs.forEach((r) => {
      const gi = sa * r.gA + ca * r.gC;
      g += gi;
      xw += sa * r.xbA + ca * r.xbC;
      if (Math.abs(gi) > bestG) { bestG = Math.abs(gi); best = r; }
      xmin = Math.min(xmin, r.xs); xmax = Math.max(xmax, r.xe);
    });
    let xb = Math.abs(g) > 1e-9 ? xw / g : best.xs + 0.25 * best.c;
    xb = Math.max(xmin, Math.min(xmax, xb));
    return { z: st.zc, has: true, xb, top: best.yMean + 0.5 * best.tmax, yMid: best.yMean, xte: best.xe, c: best.c };
  });
}

function percentileRange(arr, lo = 0.04, hi = 0.97) {
  if (!arr.length) return [0.6, 1.3];
  const step = Math.max(1, Math.floor(arr.length / 4000));
  const s = [];
  for (let i = 0; i < arr.length; i += step) s.push(arr[i]);
  s.sort((p, q) => p - q);
  const a = s[Math.floor(lo * (s.length - 1))], b = s[Math.floor(hi * (s.length - 1))];
  return b - a < 0.05 ? [a - 0.1, b + 0.1] : [a, b];
}

const SCROLLBAR_CSS = `
:root { color-scheme: dark; }
html, body { background: #15181c; }
html, body, .aeroflow-root, .aeroflow-root * { scrollbar-width: thin; scrollbar-color: #3a414a transparent; }
html::-webkit-scrollbar, body::-webkit-scrollbar, .aeroflow-root ::-webkit-scrollbar { width: 8px; height: 8px; }
html::-webkit-scrollbar-track, body::-webkit-scrollbar-track, .aeroflow-root ::-webkit-scrollbar-track { background: transparent; }
html::-webkit-scrollbar-thumb, body::-webkit-scrollbar-thumb, .aeroflow-root ::-webkit-scrollbar-thumb { background: #3a414a; border-radius: 8px; border: 2px solid #15181c; }
html::-webkit-scrollbar-thumb:hover, body::-webkit-scrollbar-thumb:hover, .aeroflow-root ::-webkit-scrollbar-thumb:hover { background: #4b525c; }
.aeroflow-root ::-webkit-scrollbar-corner { background: transparent; }
`;
const STREAM_CSS = 'linear-gradient(to right, rgb(41,97,255), rgb(153,214,242) 50%, rgb(255,115,31))';
const TURBO_CSS = `linear-gradient(to right, ${[0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1]
  .map((t) => { const c = turboColor(t); return `rgb(${Math.round(c[0] * 255)},${Math.round(c[1] * 255)},${Math.round(c[2] * 255)}) ${Math.round(t * 100)}%`; })
  .join(', ')})`;

// ============================================================================
// 6. FLIGHT REGIME PRESETS (conditions only — the geometry is always yours)
// ============================================================================
const FLIGHT_REGIME_PRESETS = [
  { id: 'transonic_cruise', label: 'Airliner Cruise', badge: 'M 0.82 · 35k ft', mach: 0.82, aoa: 3.5, sideslip: 0, altitude: 10668, yPlus: 1.0, turbulence: 'k-omega-sst', meshDensity: 'fine' },
  { id: 'high_aoa_climb', label: 'High-Alpha Climb', badge: 'M 0.28 · AoA 11.5°', mach: 0.28, aoa: 11.5, sideslip: 2, altitude: 1200, yPlus: 1.0, turbulence: 'k-omega-sst', meshDensity: 'fine' },
  { id: 'uav_loiter', label: 'Low-Speed UAV', badge: 'M 0.08 · 1,500m', mach: 0.08, aoa: 4.0, sideslip: 0, altitude: 1500, yPlus: 1.0, turbulence: 'k-omega-sst', meshDensity: 'medium' },
  { id: 'supersonic_dash', label: 'Supersonic Dash', badge: 'M 1.65 · 45k ft', mach: 1.65, aoa: 3.0, sideslip: 0, altitude: 13716, yPlus: 1.0, turbulence: 'spalart-allmaras', meshDensity: 'ultra' }
];

const tick = () => new Promise((r) => setTimeout(r, 16));

// "Request a pilot / design review" button: set this to the address that should receive
// requests (the button stays hidden while it is empty).
const PILOT_CONTACT_EMAIL = '';

const REF_CSV_TEMPLATE = [
  'source,label,mach,airspeed_ms,alpha_deg,sideslip_deg,altitude_m,CL,CD,CM',
  '# source: Wind tunnel | Flight test | Other CFD | Fluent RANS. Give mach OR airspeed_ms. CM about 25% MAC (optional). Delete this line.',
  'Wind tunnel,run 1,,20,4,0,0,,,'
].join('\n');

const storageGet = (k) => { try { return window.localStorage.getItem(k); } catch (e) { return null; } };
const storageSet = (k, v) => { try { window.localStorage.setItem(k, v); } catch (e) { /* storage unavailable */ } };

// ============================================================================
// 7. MAIN AEROFLOW MCP STUDIO COMPONENT
// ============================================================================
class AppErrorBoundary extends React.Component {
  constructor(props) { super(props); this.state = { error: null }; }
  static getDerivedStateFromError(error) { return { error }; }
  componentDidCatch(error, info) { console.error('AeroFlow crashed:', error, info); }
  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="min-h-screen bg-[#15181c] text-zinc-100 flex items-center justify-center p-6 font-sans">
        <div className="max-w-lg w-full bg-[#1c2026] border border-[#3a414a] rounded-2xl p-6 space-y-3">
          <div className="text-lg font-bold">AeroFlow <span className="text-sky-400">MCP</span> hit a problem</div>
          <p className="text-sm text-zinc-300">Something in this browser stopped the app from rendering. This usually means 3D graphics (WebGL) are disabled or the GPU driver reset. Reloading normally fixes it; otherwise try a current Chrome, Edge or Firefox with hardware acceleration turned on.</p>
          <pre className="text-[11px] font-mono text-rose-300 bg-[#16191d] border border-[#2c323a] rounded-lg p-2 whitespace-pre-wrap break-words">{String(this.state.error?.message || this.state.error)}</pre>
          <div className="flex gap-2">
            <button onClick={() => window.location.reload()} className="px-4 py-2 rounded-lg bg-sky-400 hover:bg-sky-300 text-zinc-950 font-bold text-sm cursor-pointer">Reload</button>
            <button onClick={() => this.setState({ error: null })} className="px-4 py-2 rounded-lg bg-[#2b3139] hover:bg-[#353c45] border border-[#3a414a] text-zinc-200 text-sm cursor-pointer">Try again</button>
          </div>
        </div>
      </div>
    );
  }
}

export default function App() {
  return (
    <AppErrorBoundary>
      <AeroFlowStudio />
    </AppErrorBoundary>
  );
}

function AeroFlowStudio() {
  // ---- model & conditions --------------------------------------------------
  const [model, setModel] = useState(null);
  const [webglError, setWebglError] = useState(null);
  const [fallbackView, setFallbackView] = useState('iso');
  const [loading, setLoading] = useState(null);
  const [loadError, setLoadError] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const [units, setUnits] = useState('auto');
  const [sRefInput, setSRefInput] = useState('');
  const [cRefInput, setCRefInput] = useState('');

  const [mach, setMach] = useState(0.2);
  const [aoa, setAoa] = useState(4.0);
  const [sideslip, setSideslip] = useState(0.0);
  const [altitude, setAltitude] = useState(1000);
  const [targetYPlus, setTargetYPlus] = useState(30.0);
  const [prismLayers] = useState(18);
  const [meshDensity, setMeshDensity] = useState('fine');
  const [turbulence, setTurbulence] = useState('k-omega-sst');
  const [iterations] = useState(250);

  // ---- viewport layers ------------------------------------------------------
  const [viewMode, setViewMode] = useState('cp');
  const [showStreamlines, setShowStreamlines] = useState(true);
  const [showVortices, setShowVortices] = useState(false);
  const [showForces, setShowForces] = useState(true);
  const [showLift, setShowLift] = useState(false);
  const [showDrag, setShowDrag] = useState(false);
  const [showOil, setShowOil] = useState(true);
  const [showGrid, setShowGrid] = useState(false);
  const [animateFlow, setAnimateFlow] = useState(true);
  const [flowStats, setFlowStats] = useState(null);

  // ---- panels ---------------------------------------------------------------
  const [rightTab, setRightTab] = useState('charts');
  const [isSimulating, setIsSimulating] = useState(false);
  const [progressIter, setProgressIter] = useState(0);
  const [copiedKey, setCopiedKey] = useState(null);
  const [reportModalOpen, setReportModalOpen] = useState(false);
  const [isGeneratingPdf, setIsGeneratingPdf] = useState(false);
  const [reportSnapshots, setReportSnapshots] = useState(null);
  const [chatInput, setChatInput] = useState('');
  const [agentMessages, setAgentMessages] = useState([
    { role: 'assistant', text: 'AeroFlow ready. Upload your aircraft (STL, OBJ or PLY), then describe a flight condition in plain English or use the sliders. Every visualization is computed from your mesh: surface Cp, streamlines, tip vortices and the lift/drag distribution. For a pass/fail check of the whole flight envelope, press Run Full Envelope Audit (above, or in the top bar) or just type "audit".', time: new Date().toLocaleTimeString() }
  ]);
  const [rpcHistory, setRpcHistory] = useState([]);
  const [auditCg, setAuditCg] = useState('15');
  const [auditState, setAuditState] = useState({ id: 0, step: 0, running: false });
  const [auditPdfBusy, setAuditPdfBusy] = useState(false);
  const auditTimers = useRef([]);
  const chatEndRef = useRef(null);

  // ---- validation benchmark -------------------------------------------------
  const [refCases, setRefCases] = useState([]);
  const [valMsg, setValMsg] = useState(null);
  const [pasteOpen, setPasteOpen] = useState(false);
  const [pasteText, setPasteText] = useState('');
  const [manualOpen, setManualOpen] = useState(false);
  const [manual, setManual] = useState({ source: 'Wind tunnel', label: '', mach: '', airspeed: '', aoa: '', alt: '', CL: '', CD: '', CM: '' });
  const [valPdfBusy, setValPdfBusy] = useState(false);
  const refFileRef = useRef(null);

  // ---- payload & CG ---------------------------------------------------------
  const [massCfg, setMassCfg] = useState({ emptyMassKg: '', emptyCgMm: '', control: 'auto', flapChordPct: '', flapSpanPct: '50', tailVolume: '0.45' });
  const [payload, setPayload] = useState([]);
  const [presetPick, setPresetPick] = useState(0);
  const [placingId, setPlacingId] = useState(null);

  // ---- pilot request --------------------------------------------------------
  const [pilotOpen, setPilotOpen] = useState(false);
  const [pilot, setPilot] = useState({ name: '', org: '', email: '', role: 'UAV / drone builder', message: '', includeModel: true });
  useEffect(() => () => auditTimers.current.forEach(clearTimeout), []);
  useEffect(() => { chatEndRef.current?.scrollIntoView({ block: 'end' }); }, [agentMessages, auditState.step]);

  const an = model?.an || null;
  const unitKey = units === 'auto' ? model?.guessedUnits || 'm' : units;
  const metersPerUnit = model ? (model.rawMaxDim * UNIT_SCALE[unitKey]) / DISPLAY_SIZE : 1;
  const sRefOverride = parseFloat(sRefInput) || 0;
  const cRefOverride = parseFloat(cRefInput) || 0;
  const cadFileName = model?.fileName || 'Drone100.stl';

  const aero = useMemo(
    () => computeFlightAero({ an, mach, aoa, sideslip, altitude, metersPerUnit, sRefOverride, cRefOverride, targetYPlus, prismLayers, meshDensity }),
    [an, mach, aoa, sideslip, altitude, metersPerUnit, sRefOverride, cRefOverride, targetYPlus, prismLayers, meshDensity]
  );

  const residualHistory = useMemo(() => {
    const count = isSimulating ? Math.max(10, progressIter) : iterations;
    const pts = [];
    for (let i = 1; i <= count; i += Math.max(1, Math.floor(iterations / 45))) {
      const t = i / iterations;
      const osc = mach > 0.82 && mach < 1.15 ? 0.22 * Math.sin(i * 0.35) : 0.05 * Math.sin(i * 0.5);
      pts.push({
        iter: i,
        Continuity: +(-0.4 - 4.1 * (1 - Math.exp(-3.8 * t)) + osc).toFixed(2),
        'X-Velocity': +(-0.8 - 4.8 * (1 - Math.exp(-4.2 * t)) + osc * 0.6).toFixed(2),
        Energy: +(-1.1 - 5.1 * (1 - Math.exp(-4.5 * t)) + osc * 0.5).toFixed(2),
        'k-omega': +(-0.6 - 4.3 * (1 - Math.exp(-3.5 * t)) + osc * 0.8).toFixed(2)
      });
    }
    return pts;
  }, [mach, iterations, isSimulating, progressIter]);

  const polarData = aero.hasModel ? aero.polar : [];
  const spanwiseData = aero.hasModel ? aero.span : [];

  // Chordwise ΔCp at three span stations (thin-airfoil shape fitted to VLM sectional cl)
  const chordwiseData = useMemo(() => {
    if (!an || !aero.hasModel) return [];
    const a = (aoa * Math.PI) / 180;
    const sa = Math.sin(a), ca = Math.cos(a);
    const halfB = 0.5 * an.ref.b;
    const pick = (eta) => {
      const z = an.ref.zMid + eta * halfB;
      const k = Math.max(0, Math.min(an.Ns - 1, Math.floor((z - an.zEdges[0]) / an.dz)));
      const runs = an.runData[k];
      if (!runs.length) return null;
      return runs.reduce((p, q) => (Math.abs(sa * q.gA + ca * q.gC) > Math.abs(sa * p.gA + ca * p.gC) ? q : p));
    };
    const rs = [pick(0.2), pick(0.55), pick(0.88)];
    const pts = [];
    for (let i = 0; i <= 30; i++) {
      const x = 0.015 + (0.985 * i) / 30;
      const row = { xc: +x.toFixed(3) };
      ['Root', 'Mid', 'Tip'].forEach((name, j) => {
        const r = rs[j];
        if (!r) return;
        const v = aero.loadScale * (((2 * sa * r.clA) / Math.PI) * Math.sqrt((1 - x) / x) + ((8 * ca * r.clC) / Math.PI) * Math.sqrt(x * (1 - x)));
        row[name] = +Math.max(-6, Math.min(6, v)).toFixed(3);
      });
      pts.push(row);
    }
    return pts;
  }, [an, aero, aoa]);

  const pyFluentScript = useMemo(
    () => generatePyFluentMCPCode({ cadFileName, mach, aoa, sideslip, altitude, targetYPlus, turbulence, meshDensity }, aero, { R: model?.R }),
    [cadFileName, mach, aoa, sideslip, altitude, targetYPlus, turbulence, meshDensity, aero, model]
  );
  const runCommand = useMemo(() => buildRunCommand(cadFileName), [cadFileName]);

  // ---- validation (each reference case re-evaluated at its own conditions) ----
  const validation = useMemo(() => {
    if (!an || !refCases.length) return null;
    return runValidation(an, { an, mach, aoa, sideslip, altitude, metersPerUnit, sRefOverride, cRefOverride, targetYPlus, prismLayers, meshDensity }, refCases,
      { model: cadFileName, tool: 'AeroFlow MCP Studio', triangles: model?.triangles });
  }, [an, refCases, metersPerUnit, sRefOverride, cRefOverride]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!model) { setRefCases([]); return; }
    const saved = storageGet(`aeroflow.refs.${model.fileName}`);
    let list = [];
    try { list = saved ? JSON.parse(saved) : []; } catch (e) { list = []; }
    setRefCases(Array.isArray(list) ? list : []);
    setValMsg(null);
  }, [model?.fileName]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (model) storageSet(`aeroflow.refs.${model.fileName}`, JSON.stringify(refCases)); }, [refCases]); // eslint-disable-line react-hooks/exhaustive-deps

  const refFallback = () => ({ mach, aoa, beta: sideslip, alt: altitude, Sref: aero.Sref, cRef: aero.cRef });
  const addRefCases = (cases, warnings, label) => {
    if (cases.length) setRefCases((prev) => [...prev, ...cases]);
    const assumed = cases.some((c) => c.assumed.length);
    setValMsg({
      kind: cases.length ? (warnings.length || assumed ? 'warn' : 'ok') : 'bad',
      text: [cases.length ? `Imported ${cases.length} reference case${cases.length > 1 ? 's' : ''}${label ? ` from ${label}` : ''}.` : `Nothing imported${label ? ` from ${label}` : ''}.`,
        assumed ? 'Some conditions were not in the data and were taken from the current sliders (marked *): check them.' : '', ...warnings].filter(Boolean).join(' ')
    });
  };
  const importRefFiles = async (files) => {
    for (const f of Array.from(files || [])) {
      const text = await f.text();
      const r = parseReferenceText(text, f.name, refFallback());
      addRefCases(r.cases, r.warnings, f.name);
    }
  };
  const importPasted = () => {
    const r = parseReferenceText(pasteText, 'pasted result', refFallback());
    addRefCases(r.cases, r.warnings, 'the pasted text');
    if (r.cases.length) { setPasteText(''); setPasteOpen(false); }
  };
  const addManualCase = () => {
    const n = (v) => (String(v).trim() === '' ? undefined : parseFloat(v));
    const o = { source: manual.source, label: manual.label, mach: n(manual.mach), airspeed_ms: n(manual.airspeed), aoa: n(manual.aoa), altitude: n(manual.alt) ?? altitude, CL: n(manual.CL), CD: n(manual.CD), CM: n(manual.CM) };
    const r = parseReferenceText(JSON.stringify([o]), 'manual entry', refFallback());
    addRefCases(r.cases, r.warnings, '');
    if (r.cases.length) setManual((m) => ({ ...m, label: '', aoa: '', CL: '', CD: '', CM: '' }));
  };
  const exportName = (ext) => `AeroFlow_Validation_${cadFileName.replace(/\.[^.]+$/, '').replace(/[^a-zA-Z0-9_-]/g, '_')}.${ext}`;
  const exportValidation = async (kind) => {
    if (!validation) return;
    if (kind === 'json') downloadBlob(new Blob([JSON.stringify(validationToJSON(validation), null, 2)], { type: 'application/json' }), exportName('json'));
    if (kind === 'csv') downloadBlob(new Blob([validationToCSV(validation)], { type: 'text/csv' }), exportName('csv'));
    if (kind === 'pdf') {
      setValPdfBusy(true);
      try {
        await tick();
        downloadBlob(buildValidationPdf(validation, { fileName: cadFileName, generatedAt: new Date().toLocaleString(), tool: 'AeroFlow MCP Studio' }), exportName('pdf'));
      } finally { setValPdfBusy(false); }
    }
  };

  // ---- payload & CG ------------------------------------------------------------
  const macMm = an ? an.ref.c * metersPerUnit * 1000 : 0;
  const xLEmacMm = an ? (an.ref.xLEmac - an.bbox.min[0]) * metersPerUnit * 1000 : 0;
  const lengthMm = an ? an.length * metersPerUnit * 1000 : 0;
  const defaultCgMm = xLEmacMm + ((parseFloat(auditCg) || 15) / 100) * macMm;
  const defaultMassKg = aero.hasModel ? Math.max(0.01, aero.liftN / 9.80665) : 1;
  const controlType = massCfg.control === 'auto' ? (model?.orientInfo?.hasFin ? 'elevator' : 'elevon') : massCfg.control;
  const massBalance = useMemo(() => {
    if (!an || !aero.hasModel) return null;
    const em = parseFloat(massCfg.emptyMassKg), ec = parseFloat(massCfg.emptyCgMm);
    return computeMassBalance(an, aero, metersPerUnit, {
      emptyMassKg: em > 0 ? em : defaultMassKg,
      emptyCgMm: Number.isFinite(ec) ? ec : defaultCgMm,
      items: payload.map((p) => ({ ...p, massKg: parseFloat(p.massKg) || 0, xMm: parseFloat(p.xMm), cdaCm2: parseFloat(p.cdaCm2) || 0 })),
      control: controlType,
      flapChordPct: parseFloat(massCfg.flapChordPct) || undefined,
      flapSpanPct: parseFloat(massCfg.flapSpanPct) || 50,
      tailVolume: parseFloat(massCfg.tailVolume) || 0.45
    });
  }, [an, aero, metersPerUnit, massCfg, payload, controlType, defaultMassKg, defaultCgMm]);

  const addPayloadItem = (preset) => {
    const id = `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;
    setPayload((prev) => [...prev, { id, name: preset.name, massKg: String(preset.massKg), xMm: String(Math.round(preset.xMm ?? 0.15 * lengthMm)), cdaCm2: String(preset.cdaCm2), on: true, pos: null }]);
    return id;
  };
  const updatePayload = (id, patch) => setPayload((prev) => prev.map((p) => (p.id === id ? { ...p, ...patch } : p)));
  const useCgInAudit = () => {
    if (!massBalance) return;
    setMassCfg((c) => ({ ...c, emptyCgMm: c.emptyCgMm === '' ? defaultCgMm.toFixed(0) : c.emptyCgMm, emptyMassKg: c.emptyMassKg === '' ? defaultMassKg.toFixed(2) : c.emptyMassKg }));
    setAuditCg(massBalance.cgPct.toFixed(1));
    setRightTab('mcp');
    setTimeout(() => runAuditRef.current?.(massBalance.cgPct), 50);
  };
  const runAuditRef = useRef(null);
  useEffect(() => {
    if (!placingId) return undefined;
    const onKey = (e) => { if (e.key === 'Escape') setPlacingId(null); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [placingId]);

  // Debounced JSON-RPC log (one entry per settled change, not per slider tick)
  useEffect(() => {
    const id = setTimeout(() => {
      setRpcHistory((prev) => [{
        timestamp: new Date().toLocaleTimeString(),
        method: 'ansys_fluent_mcp.run_external_aero',
        params: {
          cad_file: cadFileName, mach_number: mach, angle_of_attack_deg: aoa, sideslip_deg: sideslip, altitude_m: altitude,
          solver: aero.solverType, turbulence_closure: turbulence, target_y_plus: targetYPlus,
          computed_first_layer_um: +aero.firstLayerHeightUm.toFixed(2), ref_area_m2: +aero.Sref.toFixed(4), ref_chord_m: +aero.cRef.toFixed(4),
          estimated_poly_hexcore_cells: aero.totalCells
        }
      }, ...prev.slice(0, 5)]);
    }, 500);
    return () => clearTimeout(id);
  }, [cadFileName, mach, aoa, sideslip, altitude, targetYPlus, turbulence, aero.solverType, aero.firstLayerHeightUm, aero.totalCells, aero.Sref, aero.cRef]);

  // ==========================================================================
  // 8. THREE.JS VIEWPORT
  // ==========================================================================
  const mountRef = useRef(null);
  const T = useRef({});
  const liveRef = useRef({});
  const labelRefs = { lift: useRef(null), drag: useRef(null), res: useRef(null), wind: useRef(null), cg: useRef(null), np: useRef(null) };

  liveRef.current = { aero, showForces, aoa, sideslip, an, mach, metersPerUnit, animateFlow };

  // ---- 2D fallback view when WebGL is unavailable --------------------------------
  const fallbackCanvasRef = useRef(null);
  useEffect(() => {
    if (!webglError) return undefined;
    const cv = fallbackCanvasRef.current;
    if (!cv) return undefined;
    const draw = () => {
      const w = Math.max(cv.clientWidth, 1), h = Math.max(cv.clientHeight, 1);
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
      const ctx = cv.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      // keep the projection clear of the toolbar (top) and the HUD (bottom)
      ctx.fillStyle = '#1b1e23'; ctx.fillRect(0, 0, w, h);
      if (!model) return;
      const top = 150, bottom = 150;
      ctx.save();
      ctx.translate(0, top);
      renderModelProjection(ctx, w, Math.max(h - top - bottom, 80), model, fallbackView, { label: false });
      ctx.restore();
    };
    draw();
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(draw) : null;
    if (ro) ro.observe(cv);
    return () => { if (ro) ro.disconnect(); };
  }, [webglError, model, fallbackView]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return undefined;
    const t = T.current;

    // WebGL check first: without it the app keeps working with a 2D fallback view
    const glOk = (() => {
      try {
        const c = document.createElement('canvas');
        return !!(window.WebGLRenderingContext && (c.getContext('webgl2') || c.getContext('webgl') || c.getContext('experimental-webgl')));
      } catch (e) { return false; }
    })();
    if (!glOk) {
      setWebglError('WebGL is turned off or not supported in this browser.');
      return undefined;
    }
    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true });
    } catch (err) {
      setWebglError(`The 3D renderer could not start (${err?.message || err}).`);
      return undefined;
    }
    const onContextLost = (e) => { e.preventDefault(); setWebglError('The 3D graphics context was lost (GPU reset or too many 3D tabs open).'); };
    const onContextRestored = () => setWebglError(null);
    renderer.domElement.addEventListener('webglcontextlost', onContextLost);
    renderer.domElement.addEventListener('webglcontextrestored', onContextRestored);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x1b1e23);
    const camera = new THREE.PerspectiveCamera(38, 1, 0.02, 400);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.domElement.style.display = 'block';
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    renderer.domElement.style.touchAction = 'none';
    container.appendChild(renderer.domElement);

    scene.add(new THREE.HemisphereLight(0xe5e7eb, 0x1f2328, 0.9));
    const key = new THREE.DirectionalLight(0xffffff, 0.9);
    key.position.set(4, 8, 6);
    scene.add(key);

    const grid = new THREE.GridHelper(30, 60, 0x4b525c, 0x2a2f36);
    grid.visible = false;
    scene.add(grid);

    const bodyGroup = new THREE.Group();
    scene.add(bodyGroup);

    // Streamlines & tip vortices (geometry filled later)
    const mkLineMat = (kind) => new THREE.ShaderMaterial({
      vertexShader: STREAM_VERT,
      fragmentShader: STREAM_FRAG,
      uniforms: { uTime: { value: 0 }, uRange: { value: new THREE.Vector2(0.6, 1.3) }, uKind: { value: kind }, uOpacity: { value: kind ? 0.95 : 0.75 }, uAnimate: { value: 1 } },
      transparent: true,
      depthWrite: false
    });
    const streamLines = new THREE.LineSegments(new THREE.BufferGeometry(), mkLineMat(0));
    const vortexLines = new THREE.LineSegments(new THREE.BufferGeometry(), mkLineMat(1));
    streamLines.frustumCulled = false;
    vortexLines.frustumCulled = false;
    bodyGroup.add(streamLines, vortexLines);

    // Lift-distribution ribbon (body frame)
    const NS = 40;
    const ribbonGeom = new THREE.BufferGeometry();
    ribbonGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(NS * 2 * 3), 3));
    ribbonGeom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(NS * 2 * 3), 3));
    const ribbonIdx = [];
    for (let k = 0; k < NS - 1; k++) { const a = 2 * k; ribbonIdx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
    ribbonGeom.setIndex(ribbonIdx);
    const ribbon = new THREE.Mesh(ribbonGeom, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.42, side: THREE.DoubleSide, depthWrite: false }));
    const ribbonTop = new THREE.Line(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array(NS * 3), 3)), new THREE.LineBasicMaterial({ color: 0x34d399 }));
    const ellipse = new THREE.Line(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array(NS * 3), 3)), new THREE.LineDashedMaterial({ color: 0xe2e8f0, dashSize: 0.06, gapSize: 0.05, transparent: true, opacity: 0.8 }));
    const ribs = new THREE.LineSegments(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array(NS * 6), 3)), new THREE.LineBasicMaterial({ color: 0x10b981, transparent: true, opacity: 0.55 }));
    const liftGroup = new THREE.Group();
    [ribbon, ribbonTop, ellipse, ribs].forEach((o) => { o.frustumCulled = false; });
    liftGroup.add(ribbon, ribbonTop, ellipse, ribs);
    liftGroup.visible = false;
    bodyGroup.add(liftGroup);

    // Drag distribution: per-station drag arrows + Trefftz-plane downwash arrows
    const dragGroup = new THREE.Group();
    const dragArrows = [], downArrows = [];
    for (let k = 0; k < NS; k++) {
      const da = makeArrow(0xf59e0b, 0.008);
      const wa = makeArrow(0xf43f5e, 0.007);
      dragArrows.push(da); downArrows.push(wa);
      dragGroup.add(da, wa);
    }
    dragGroup.visible = false;
    bodyGroup.add(dragGroup);

    // Integrated force arrows (world frame: lift ⟂ wind, drag ∥ wind)
    const forceGroup = new THREE.Group();
    const liftArrow = makeArrow(0x10b981, 0.035);
    const dragArrow = makeArrow(0xf59e0b, 0.035);
    const resArrow = makeArrow(0x38bdf8, 0.022);
    const hub = new THREE.Mesh(new THREE.SphereGeometry(0.06, 20, 16), new THREE.MeshBasicMaterial({ color: 0xffffff }));
    forceGroup.add(liftArrow, dragArrow, resArrow, hub);
    forceGroup.visible = false;
    scene.add(forceGroup);

    // Freestream indicator
    const windArrow = makeArrow(0x94a3b8, 0.02);
    windArrow.visible = false; // unit-sized until a model sets it; hidden so nothing sits behind the drop zone
    scene.add(windArrow);

    // Payload / CG / NP markers (body frame, drawn through the skin)
    const massGroup = new THREE.Group();
    massGroup.visible = false;
    massGroup.renderOrder = 10;
    bodyGroup.add(massGroup);
    t.massGroup = massGroup;

    Object.assign(t, { scene, camera, renderer, grid, bodyGroup, streamLines, vortexLines, liftGroup, ribbon, ribbonTop, ellipse, ribs, dragGroup, dragArrows, downArrows, forceGroup, liftArrow, dragArrow, resArrow, hub, windArrow });

    // ---- orbit / pan / zoom controls ------------------------------------------
    const orbit = { target: new THREE.Vector3(0, 0, 0), radius: 8, theta: -0.9, phi: 1.05 };
    t.orbit = orbit;
    const applyCamera = () => {
      const { target, radius, theta, phi } = orbit;
      camera.position.set(
        target.x + radius * Math.sin(phi) * Math.cos(theta),
        target.y + radius * Math.cos(phi),
        target.z + radius * Math.sin(phi) * Math.sin(theta)
      );
      camera.near = Math.max(0.01, radius / 200);
      camera.far = radius * 60 + 50;
      camera.updateProjectionMatrix();
      camera.lookAt(target);
    };
    t.applyCamera = applyCamera;
    applyCamera();

    const dom = renderer.domElement;
    let drag = null;
    const raycaster = new THREE.Raycaster();
    let downAt = null;
    const onDown = (e) => {
      dom.setPointerCapture?.(e.pointerId);
      downAt = { x: e.clientX, y: e.clientY };
      drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey || e.button === 1 };
    };
    const onMove = (e) => {
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.x = e.clientX; drag.y = e.clientY;
      if (drag.pan) {
        const s = (orbit.radius * 2 * Math.tan((camera.fov * Math.PI) / 360)) / Math.max(dom.clientHeight, 1);
        const right = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 0);
        const up = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 1);
        orbit.target.addScaledVector(right, -dx * s).addScaledVector(up, dy * s);
      } else {
        orbit.theta += dx * 0.007;
        orbit.phi = Math.max(0.05, Math.min(Math.PI - 0.05, orbit.phi - dy * 0.007));
      }
      applyCamera();
    };
    const onUp = (e) => {
      drag = null;
      dom.releasePointerCapture?.(e.pointerId);
      // click (no drag) while placing a payload item: raycast onto the aircraft surface
      if (e.type === 'pointerup' && t.onPick && t.aircraft && downAt && Math.hypot(e.clientX - downAt.x, e.clientY - downAt.y) < 5) {
        const rect = dom.getBoundingClientRect();
        raycaster.setFromCamera(new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1), camera);
        const hit = raycaster.intersectObject(t.aircraft, false)[0];
        if (hit) t.onPick(t.bodyGroup.worldToLocal(hit.point.clone()));
      }
      downAt = null;
    };
    const onWheel = (e) => {
      e.preventDefault();
      orbit.radius = Math.max(0.6, Math.min(80, orbit.radius * Math.exp(e.deltaY * 0.0012)));
      applyCamera();
    };
    const onCtx = (e) => e.preventDefault();
    dom.addEventListener('pointerdown', onDown);
    dom.addEventListener('pointermove', onMove);
    dom.addEventListener('pointerup', onUp);
    dom.addEventListener('pointercancel', onUp);
    dom.addEventListener('wheel', onWheel, { passive: false });
    dom.addEventListener('contextmenu', onCtx);

    const resize = () => {
      const w = Math.max(container.clientWidth, 1), h = Math.max(container.clientHeight, 1);
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    };
    resize();
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(resize) : null;
    if (ro) ro.observe(container);
    window.addEventListener('resize', resize);

    // ---- render loop ------------------------------------------------------------
    const tmp = new THREE.Vector3();
    const placeLabel = (ref, worldPos, visible) => {
      const el = ref.current;
      if (!el) return;
      if (!visible) { el.style.display = 'none'; return; }
      tmp.copy(worldPos).project(camera);
      if (tmp.z > 1 || tmp.z < -1) { el.style.display = 'none'; return; }
      const x = (tmp.x * 0.5 + 0.5) * container.clientWidth, y = (-tmp.y * 0.5 + 0.5) * container.clientHeight;
      el.style.display = 'block';
      el.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) translate(-50%, -120%)`;
    };
    let raf;
    const clock0 = performance.now();
    const loop = () => {
      raf = requestAnimationFrame(loop);
      const L = liveRef.current;
      const time = (performance.now() - clock0) / 1000;
      streamLines.material.uniforms.uTime.value = time;
      vortexLines.material.uniforms.uTime.value = time;
      streamLines.material.uniforms.uAnimate.value = L.animateFlow ? 1 : 0;
      vortexLines.material.uniforms.uAnimate.value = L.animateFlow ? 1 : 0;
      renderer.render(scene, camera);
      const fv = forceGroup.visible && L.an;
      placeLabel(labelRefs.lift, t.liftTip || tmp.set(0, 0, 0), fv && t.liftTip);
      placeLabel(labelRefs.drag, t.dragTip || tmp.set(0, 0, 0), fv && t.dragTip);
      placeLabel(labelRefs.res, t.resTip || tmp.set(0, 0, 0), fv && t.resTip);
      placeLabel(labelRefs.wind, t.windTip || tmp.set(0, 0, 0), !!t.windTip && !!L.an);
      const mv = massGroup.visible && L.an;
      placeLabel(labelRefs.cg, t.cgTip ? bodyGroup.localToWorld(tmp.copy(t.cgTip)) : tmp.set(0, 0, 0), mv && !!t.cgTip);
      placeLabel(labelRefs.np, t.npTip ? bodyGroup.localToWorld(tmp.copy(t.npTip)) : tmp.set(0, 0, 0), mv && !!t.npTip);
    };
    loop();

    return () => {
      cancelAnimationFrame(raf);
      if (ro) ro.disconnect();
      window.removeEventListener('resize', resize);
      dom.removeEventListener('pointerdown', onDown);
      dom.removeEventListener('pointermove', onMove);
      dom.removeEventListener('pointerup', onUp);
      dom.removeEventListener('pointercancel', onUp);
      dom.removeEventListener('wheel', onWheel);
      dom.removeEventListener('contextmenu', onCtx);
      dom.removeEventListener('webglcontextlost', onContextLost);
      dom.removeEventListener('webglcontextrestored', onContextRestored);
      disposeObject(scene);
      if (t.loadTex) t.loadTex.dispose();
      renderer.dispose();
      if (dom.parentNode) dom.parentNode.removeChild(dom);
      T.current = {};
    };
  }, []);

  const fitCamera = useCallback((preset = 'iso') => {
    const t = T.current;
    setFallbackView(preset);
    if (!t.orbit) return;
    const bb = an?.bbox;
    const r = bb ? 0.5 * Math.hypot(bb.size[0], bb.size[1], bb.size[2]) : DISPLAY_SIZE * 0.6;
    const dist = (r / Math.sin(((t.camera.fov * Math.PI) / 180) / 2)) * 1.05;
    t.orbit.target.set(0, 0, 0);
    t.orbit.radius = dist;
    if (preset === 'iso') { t.orbit.theta = -2.25; t.orbit.phi = 1.05; }
    if (preset === 'side') { t.orbit.theta = Math.PI / 2; t.orbit.phi = Math.PI / 2; }
    if (preset === 'front') { t.orbit.theta = Math.PI; t.orbit.phi = Math.PI / 2 - 0.05; }
    if (preset === 'top') { t.orbit.theta = Math.PI / 2; t.orbit.phi = 0.02; }
    if (preset === 'rear') { t.orbit.theta = 0.0; t.orbit.phi = 1.25; }
    t.applyCamera();
  }, [an]);

  // ---- rebuild the aircraft mesh when a model is (re)loaded ---------------------
  useEffect(() => {
    const t = T.current;
    if (!t.bodyGroup) return;
    if (t.aircraft) {
      t.bodyGroup.remove(t.aircraft);
      disposeObject(t.aircraft);
      t.aircraft = null;
    }
    if (t.loadTex) { t.loadTex.dispose(); t.loadTex = null; }
    t.windArrow.visible = false;
    t.windTip = null;
    if (!model) return;
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(model.positions, 3));
    geom.setAttribute('normal', new THREE.BufferAttribute(model.normals, 3, true));
    geom.setAttribute('bary', new THREE.BufferAttribute(model.bary, 3, true));
    geom.computeBoundingSphere();

    const lt = model.loadTex;
    const tex = new THREE.DataTexture(lt.data, lt.res, lt.res, THREE.RGBAFormat);
    tex.magFilter = THREE.LinearFilter;
    tex.minFilter = THREE.LinearFilter;
    tex.needsUpdate = true;
    t.loadTex = tex;

    const mat = new THREE.ShaderMaterial({
      vertexShader: AIRCRAFT_VERT,
      fragmentShader: AIRCRAFT_FRAG,
      side: THREE.DoubleSide,
      extensions: { derivatives: true },
      uniforms: {
        uMode: { value: 0 }, uVinf: { value: new THREE.Vector3(1, 0, 0) }, uSinA: { value: 0 }, uCosA: { value: 1 }, uLoad: { value: 1 },
        uLoadTex: { value: tex }, uTexBox: { value: new THREE.Vector4(...lt.box) }, uLoadScales: { value: new THREE.Vector2(lt.scaleA, lt.scaleC) },
        uHasLoad: { value: 1 }, uPG: { value: 1 }, uCpVac: { value: -50 }, uCpStag: { value: 1 }, uCpMin: { value: -1.5 }, uCpMax: { value: 1 },
        uStall: { value: 0 }, uOil: { value: 0.6 }, uReC: { value: 1e6 },
        uXBody: { value: new THREE.Vector2(model.an.bbox.min[0], 1 / Math.max(model.an.length, 1e-6)) }
      }
    });
    const mesh = new THREE.Mesh(geom, mat);
    mesh.frustumCulled = false;
    t.bodyGroup.add(mesh);
    t.aircraft = mesh;

    const bb = model.an.bbox;
    t.grid.position.y = bb.min[1] - 0.35 * Math.max(...bb.size);
    const wl = 0.35 * DISPLAY_SIZE;
    const wOrigin = new THREE.Vector3(bb.min[0] - 0.35 * DISPLAY_SIZE - wl, bb.max[1] + 0.25 * DISPLAY_SIZE, 0);
    setArrow(t.windArrow, wOrigin, new THREE.Vector3(1, 0, 0), wl);
    t.windArrow.visible = true;
    t.windTip = wOrigin.clone().add(new THREE.Vector3(wl * 0.5, 0, 0));
    fitCamera('iso');
  }, [model]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---- live uniforms, attitude, lift/drag overlays ---------------------------------
  useEffect(() => {
    const t = T.current;
    if (!t.bodyGroup) return;
    const a = (aoa * Math.PI) / 180, b = (sideslip * Math.PI) / 180;
    t.bodyGroup.rotation.set(0, b, -a);
    t.bodyGroup.updateMatrixWorld(true);
    t.grid.visible = showGrid;
    const Vb = new THREE.Vector3(Math.cos(a) * Math.cos(b), Math.sin(a) * Math.cos(b), Math.sin(b));
    const liftB = new THREE.Vector3(-Math.sin(a), Math.cos(a), 0);

    if (t.aircraft) {
      const u = t.aircraft.material.uniforms;
      u.uMode.value = { cp: 0, cf: 1, cad: 2, mesh: 3 }[viewMode] ?? 0;
      u.uVinf.value.copy(Vb);
      u.uSinA.value = Math.sin(a);
      u.uCosA.value = Math.cos(a);
      u.uLoad.value = aero.loadScale || 1;
      const M = Math.max(mach, 0.02);
      u.uPG.value = 1 / Math.sqrt(Math.max(Math.abs(1 - M * M), 0.12));
      u.uCpVac.value = -2 / (1.4 * M * M);
      u.uCpStag.value = M > 0.05 ? (Math.pow(1 + 0.2 * M * M, 3.5) - 1) / (0.7 * M * M) : 1;
      u.uCpMax.value = u.uCpStag.value;
      u.uCpMin.value = -Math.min(4, Math.max(1.2, 0.9 + 1.4 * Math.abs(aero.CL || 0) * u.uPG.value));
      u.uStall.value = Math.min(1, aero.stallSigma || 0);
      u.uOil.value = showOil ? 0.65 : 0;
      u.uReC.value = aero.reynolds;
    }
    if (!an || !aero.hasModel) {
      t.forceGroup.visible = false;
      t.liftGroup.visible = false;
      t.dragGroup.visible = false;
      return;
    }

    const anchors = stationAnchors(an, aoa);
    const G = aero.stationG;
    const W = aero.stationW;
    const kfix = (0.6 * an.ref.b * an.ref.b) / an.ref.S; // ribbon height per unit circulation
    const halfB = 0.5 * an.ref.b;
    const G0 = (4 * G.reduce((s, g) => s + g, 0) * an.dz) / (Math.PI * an.ref.b);

    // Lift ribbon
    t.liftGroup.visible = showLift;
    if (showLift) {
      const pos = t.ribbon.geometry.attributes.position, col = t.ribbon.geometry.attributes.color;
      const top = t.ribbonTop.geometry.attributes.position, ell = t.ellipse.geometry.attributes.position, rib = t.ribs.geometry.attributes.position;
      const gMax = Math.max(1e-6, ...G.map(Math.abs));
      let last = anchors.find((p) => p.has) || anchors[0];
      for (let k = 0; k < an.Ns; k++) {
        const p = anchors[k].has ? anchors[k] : { ...last, z: anchors[k].z };
        if (anchors[k].has) last = anchors[k];
        const base = new THREE.Vector3(p.xb, p.top + 0.01, p.z);
        const tip = base.clone().addScaledVector(liftB, kfix * G[k]);
        pos.setXYZ(2 * k, base.x, base.y, base.z);
        pos.setXYZ(2 * k + 1, tip.x, tip.y, tip.z);
        const s = Math.abs(G[k]) / gMax;
        col.setXYZ(2 * k, 0.05, 0.25, 0.2);
        col.setXYZ(2 * k + 1, 0.2 + 0.4 * s, 0.75 + 0.25 * s, 0.45);
        top.setXYZ(k, tip.x, tip.y, tip.z);
        const eta = (p.z - an.ref.zMid) / halfB;
        const e = base.clone().addScaledVector(liftB, kfix * G0 * Math.sqrt(Math.max(0, 1 - eta * eta)));
        ell.setXYZ(k, e.x, e.y, e.z);
        rib.setXYZ(2 * k, base.x, base.y, base.z);
        rib.setXYZ(2 * k + 1, tip.x, tip.y, tip.z);
      }
      [pos, col, top, ell, rib].forEach((x) => { x.needsUpdate = true; });
      t.ribbon.geometry.computeBoundingSphere();
      t.ellipse.computeLineDistances();
    }

    // Drag distribution (×10) + downwash in the Trefftz plane
    t.dragGroup.visible = showDrag;
    if (showDrag) {
      const cd0Auto = aero.cdParasitic * (aero.Sref / aero.Sauto);
      const xW = an.bbox.max[0] + 0.25 * an.length;
      for (let k = 0; k < an.Ns; k++) {
        const p = anchors[k];
        const da = t.dragArrows[k], wa = t.downArrows[k];
        if (!p.has) { da.visible = false; wa.visible = false; continue; }
        da.visible = true; wa.visible = true;
        const dPrime = Math.max(0, G[k] * W[k]) + cd0Auto * p.c; // D'/q
        setArrow(da, new THREE.Vector3(p.xte + 0.01, p.yMid, p.z), Vb, Math.max(0.01, 0.5 * kfix * dPrime * 10));
        const wl = Math.abs(W[k]) * 2.2 * an.ref.b;
        setArrow(wa, new THREE.Vector3(xW, p.yMid + 0.5 * wl * Math.sign(W[k]), p.z), liftB.clone().multiplyScalar(-Math.sign(W[k]) || -1), Math.max(0.01, wl));
      }
    }

    // Integrated forces at the center of pressure (world frame)
    t.forceGroup.visible = showForces;
    if (showForces) {
      const k0 = Math.max(0, Math.min(an.Ns - 1, Math.floor((an.ref.zMid - an.zEdges[0]) / an.dz)));
      const c0 = anchors[k0].has ? anchors[k0] : anchors.find((p) => p.has);
      const cpBody = new THREE.Vector3(aero.xCpBody, (c0?.top || 0) + 0.02, an.ref.zMid);
      const cpWorld = t.bodyGroup.localToWorld(cpBody.clone());
      const scale = 1.7;
      const Llen = scale * Math.abs(aero.CL) + 0.02;
      const Dlen = scale * aero.CD * 10 + 0.02;
      const up = new THREE.Vector3(0, Math.sign(aero.CL) || 1, 0);
      setArrow(t.liftArrow, cpWorld, up, Llen);
      setArrow(t.dragArrow, cpWorld, new THREE.Vector3(1, 0, 0), Dlen);
      const resDir = new THREE.Vector3(aero.CD, aero.CL, 0);
      const Rlen = scale * resDir.length();
      setArrow(t.resArrow, cpWorld, resDir, Rlen);
      t.hub.position.copy(cpWorld);
      t.liftTip = cpWorld.clone().addScaledVector(up, Llen + 0.05);
      t.dragTip = cpWorld.clone().add(new THREE.Vector3(Dlen + 0.15, -0.08, 0));
      t.resTip = cpWorld.clone().add(resDir.normalize().multiplyScalar(Rlen * 0.6)).add(new THREE.Vector3(0.35, 0, 0));
    }
  }, [aero, an, aoa, sideslip, mach, viewMode, showOil, showGrid, showForces, showLift, showDrag]);

  // ---- payload, CG and neutral-point markers (Payload tab) ---------------------------
  useEffect(() => {
    const t = T.current;
    const g = t.massGroup;
    if (!g) return;
    while (g.children.length) { const o = g.children.pop(); disposeObject(o); }
    t.cgTip = null; t.npTip = null;
    if (!an || !massBalance || rightTab !== 'payload') { g.visible = false; return; }
    g.visible = true;
    const mpu = metersPerUnit;
    const xOf = (mm) => an.bbox.min[0] + mm / 1000 / mpu;
    const yMid = 0.5 * (an.bbox.min[1] + an.bbox.max[1]);
    const zMid = an.ref.zMid;
    const xray = (color, opacity = 0.95) => new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthTest: false, depthWrite: false });
    const r0 = 0.018 * DISPLAY_SIZE;
    payload.forEach((p) => {
      const m = parseFloat(p.massKg) || 0, x = parseFloat(p.xMm);
      if (!p.on || !(m > 0) || !Number.isFinite(x)) return;
      const sz = r0 * Math.max(0.6, Math.min(2.2, Math.cbrt(m / 0.25)));
      const box = new THREE.Mesh(new THREE.BoxGeometry(sz * 1.6, sz, sz * 1.6), xray(p.id === placingId ? 0xfbbf24 : 0x7dd3fc));
      box.position.set(xOf(x), p.pos ? p.pos[1] : yMid, p.pos ? p.pos[2] : zMid);
      box.renderOrder = 11;
      g.add(box);
    });
    const yTop = an.bbox.max[1] + 0.12 * DISPLAY_SIZE, yBot = an.bbox.min[1] - 0.04 * DISPLAY_SIZE;
    const vline = (x, color) => {
      const geo = new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array([x, yBot, zMid, x, yTop, zMid]), 3));
      const l = new THREE.Line(geo, new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.9, depthTest: false }));
      l.renderOrder = 11;
      g.add(l);
    };
    const xCg = xOf(massBalance.xcgMm), xNp = xOf(massBalance.xNpMm);
    const cg = new THREE.Mesh(new THREE.SphereGeometry(r0 * 1.1, 24, 16), xray(0xffffff, 1));
    cg.position.set(xCg, yMid, zMid);
    cg.renderOrder = 12;
    const np = new THREE.Mesh(new THREE.TorusGeometry(r0 * 1.3, r0 * 0.28, 10, 32), xray(0x38bdf8, 1));
    np.position.set(xNp, yMid, zMid);
    np.renderOrder = 12;
    g.add(cg, np);
    vline(xCg, 0xffffff);
    vline(xNp, 0x38bdf8);
    t.cgTip = new THREE.Vector3(xCg, yTop, zMid);
    t.npTip = new THREE.Vector3(xNp, yTop + 0.06 * DISPLAY_SIZE, zMid);
  }, [an, massBalance, rightTab, payload, placingId, metersPerUnit]);

  useEffect(() => {
    const t = T.current;
    t.onPick = placingId && an ? (p) => {
      updatePayload(placingId, { xMm: String(Math.round((p.x - an.bbox.min[0]) * metersPerUnit * 1000)), pos: [p.x, p.y, p.z] });
      setPlacingId(null);
    } : null;
    if (mountRef.current) mountRef.current.style.cursor = placingId ? 'crosshair' : '';
  }, [placingId, an, metersPerUnit]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---- streamlines & tip vortices (debounced; traced through the 3D field) ------------
  const flowKey = an && aero.hasModel ? `${aoa}|${sideslip}|${(aero.loadScale || 1).toFixed(3)}` : '';
  useEffect(() => {
    const t = T.current;
    if (!t.streamLines) return undefined;
    t.streamLines.visible = !!an && showStreamlines;
    t.vortexLines.visible = !!an && showVortices;
    if (!an || (!showStreamlines && !showVortices)) return undefined;
    const id = setTimeout(() => {
      const t0 = performance.now();
      const F = buildFlowField(an, aoa, sideslip, aero.loadScale || 1);
      const setLines = (obj, data) => {
        const g = new THREE.BufferGeometry();
        g.setAttribute('position', new THREE.BufferAttribute(data.position, 3));
        g.setAttribute('aSpeed', new THREE.BufferAttribute(data.speed, 1));
        g.setAttribute('aTime', new THREE.BufferAttribute(data.time, 1));
        g.setAttribute('aSeed', new THREE.BufferAttribute(data.seed, 1));
        obj.geometry.dispose();
        obj.geometry = g;
        const [lo, hi] = percentileRange(data.speed, 0.03, 0.99);
        obj.material.uniforms.uRange.value.set(Math.max(0.08, 1 - lo), Math.max(0.05, hi - 1));
      };
      let nLines = 0;
      if (showStreamlines) { const s = traceStreamlines(an, F, 1.15); setLines(t.streamLines, s); nLines += s.lineCount; }
      if (showVortices) { const v = traceTipVortices(an, F); setLines(t.vortexLines, v); nLines += v.lineCount; }
      setFlowStats({ lines: nLines, ms: Math.round(performance.now() - t0) });
    }, 160);
    return () => clearTimeout(id);
  }, [an, flowKey, showStreamlines, showVortices]); // eslint-disable-line react-hooks/exhaustive-deps

  // ==========================================================================
  // 9. MODEL UPLOAD / ORIENTATION
  // ==========================================================================
  const processBody = async (body, meta) => {
    setLoading({ stage: 'Building render buffers…' });
    await tick();
    const { normals, bary } = buildRenderAttributes(body);
    setLoading({ stage: 'Voxelizing, extracting planform & solving vortex lattice…' });
    await tick();
    const analysis = analyzeGeometry(body);
    const loadTex = buildLoadTexture(analysis);
    setModel({ ...meta, positions: body, normals, bary, an: analysis, loadTex });
    setLoading(null);
    return analysis;
  };

  const handleFile = async (file) => {
    if (!file) return null;
    setLoadError(null);
    try {
      setLoading({ stage: `Reading ${file.name} (${(file.size / 1e6).toFixed(1)} MB)…` });
      await tick();
      const buffer = await file.arrayBuffer();
      return await loadModelBuffer(file.name, buffer, file.size, {});
    } catch (err) {
      console.error(err);
      setLoadError(err.message || String(err));
      setLoading(null);
      return null;
    }
  };

  const loadModelBuffer = async (fileName, buffer, sizeBytes, extraMeta) => {
    const file = { name: fileName, size: sizeBytes };
      setLoading({ stage: 'Parsing triangles…' });
      await tick();
      const parsed = parseModelFile(file.name, buffer);
      const pos = sanitizeTriangles(parsed.positions);
      if (pos.length < 9) throw new Error('The file contains no valid triangles.');
      setLoading({ stage: 'Detecting nose, span and up axes…' });
      await tick();
      const bb = computeBBox(pos);
      const rawMaxDim = Math.max(...bb.size);
      const ori = detectOrientation(pos, bb);
      const body = toBodyFrame(pos, ori.R, ori.center, DISPLAY_SIZE / rawMaxDim);
      const meta = {
        fileName: file.name, format: parsed.format, triangles: pos.length / 9, fileMB: file.size / 1e6,
        rawMaxDim, guessedUnits: guessUnits(rawMaxDim), R: ori.R, orientInfo: ori.info, ...extraMeta
      };
      const analysis = await processBody(body, meta);
      setUnits('auto');
      setSRefInput('');
      setCRefInput('');
      setPayload([]);
      setPlacingId(null);
      setMassCfg((c) => ({ ...c, emptyMassKg: '', emptyCgMm: '' }));
      if (!extraMeta.sampleId) setAgentMessages((prev) => [...prev, {
        role: 'assistant',
        text: `Loaded "${file.name}" — ${meta.format}, ${(pos.length / 9).toLocaleString()} triangles, all rendered at full resolution. Auto-oriented (span = CAD ${ori.info.spanAxis}, up = CAD ${ori.info.upAxis}${ori.info.hasFin ? ', tail found from the fin' : ''}); use the Align buttons if the nose points the wrong way. Built a ${analysis.grid.nx}×${analysis.grid.ny}×${analysis.grid.nz} distance field and a ${analysis.nPanels}-panel vortex lattice in ${analysis.ms} ms.`,
        time: new Date().toLocaleTimeString()
      }]);
      return { analysis, meta };
  };

  // Built-in sample airframes (procedurally lofted; downloadable as STL for a Fluent run)
  const loadSample = async (id) => {
    const info = SAMPLE_AIRFRAMES.find((s) => s.id === id);
    if (!info) return;
    setLoadError(null);
    try {
      setLoading({ stage: `Lofting ${info.label}…` });
      await tick();
      const buf = trianglesToBinarySTL(buildSampleAirframe(id));
      const res = await loadModelBuffer(info.fileName, buf, buf.byteLength, { sampleId: id, sampleBuffer: buf });
      if (!res) return;
      const { analysis, meta } = res;
      // UAV cruise condition and a representative mass / CG / payload for the demo
      setMach(0.06); setAltitude(500); setAoa(4); setSideslip(0); setMeshDensity('medium');
      const mpu = (meta.rawMaxDim * UNIT_SCALE[meta.guessedUnits]) / DISPLAY_SIZE;
      const mac = analysis.ref.c * mpu * 1000, xle = (analysis.ref.xLEmac - analysis.bbox.min[0]) * mpu * 1000;
      const conv = id === 'conventional';
      setMassCfg((c) => ({ ...c, control: 'auto', emptyMassKg: conv ? '3.2' : '1.6', emptyCgMm: (xle + (conv ? 0.42 : 0.17) * mac).toFixed(0), flapChordPct: '', flapSpanPct: conv ? '50' : '45' }));
      const pid = `${Date.now().toString(36)}s`;
      setPayload([conv
        ? { id: pid, name: 'EO gimbal camera', massKg: '0.30', xMm: '150', cdaCm2: '25', on: true, pos: null }
        : { id: pid, name: 'Thermal camera', massKg: '0.18', xMm: '110', cdaCm2: '15', on: true, pos: null }]);
      setAuditCg(conv ? '29' : '15');
      setAgentMessages((prev) => [...prev, {
        role: 'assistant', time: new Date().toLocaleTimeString(),
        text: `Loaded the built-in sample "${info.label}" (${meta.triangles.toLocaleString()} triangles, ${(analysis.ref.b * mpu).toFixed(2)} m span) at a UAV cruise condition: Mach 0.06 (≈ 20 m/s), 500 m, α 4°. It has a ${conv ? '3.2 kg airframe with a 0.30 kg gimbal camera in the nose' : '1.6 kg airframe with a 0.18 kg thermal camera'}: see the Payload tab. Download its STL from the model card to run it in Fluent.`
      }]);
    } catch (err) {
      console.error(err);
      setLoadError(err.message || String(err));
      setLoading(null);
    }
  };
  // Open with a solved sample so first-time visitors see results without an STL.
  // ?sample=flyingwing picks the other sample; ?sample=none starts empty.
  const autoLoadedRef = useRef(false);
  useEffect(() => {
    if (autoLoadedRef.current) return;
    autoLoadedRef.current = true;
    let pick = 'conventional';
    try { pick = new URLSearchParams(window.location.search).get('sample') || 'conventional'; } catch (e) { /* no URL */ }
    if (pick === 'none') return;
    loadSample(SAMPLE_AIRFRAMES.some((sa) => sa.id === pick) ? pick : 'conventional');
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const downloadSampleStl = () => {
    if (!model?.sampleBuffer) return;
    downloadBlob(new Blob([model.sampleBuffer], { type: 'model/stl' }), model.fileName);
  };

  const reorient = async (axis, turns) => {
    if (!model) return;
    const body = rotateBody(model.positions, axis, turns);
    const q = ((turns % 4) + 4) % 4;
    const cs = [1, 0, -1, 0][q], sn = [0, 1, 0, -1][q];
    const Q = axis === 'x' ? [[1, 0, 0], [0, cs, -sn], [0, sn, cs]] : axis === 'y' ? [[cs, 0, sn], [0, 1, 0], [-sn, 0, cs]] : [[cs, -sn, 0], [sn, cs, 0], [0, 0, 1]];
    const R = Q.map((row) => [0, 1, 2].map((j) => row[0] * model.R[0][j] + row[1] * model.R[1][j] + row[2] * model.R[2][j]));
    const { positions, normals, bary, an: _an, loadTex, ...meta } = model;
    void positions; void normals; void bary; void _an; void loadTex;
    await processBody(body, { ...meta, R });
  };

  // ==========================================================================
  // 10. PIPELINE ANIMATION / PRESETS / AGENT
  // ==========================================================================
  const triggerAutomatedCFDRun = (reasonLabel = 'Manual Launch') => {
    if (isSimulating) return;
    setIsSimulating(true);
    setProgressIter(5);
    setRpcHistory((prev) => [{
      timestamp: new Date().toLocaleTimeString(),
      method: 'ansys_fluent_mcp.run_aero_cfd_pipeline',
      params: { trigger: reasonLabel, cad_file: cadFileName, mach, aoa_deg: aoa, altitude_m: altitude, y_plus_first_layer_um: +aero.firstLayerHeightUm.toFixed(2), solver: aero.solverType }
    }, ...prev.slice(0, 5)]);
    setTimeout(() => setProgressIter(45), 600);
    setTimeout(() => setProgressIter(140), 1300);
    setTimeout(() => { setProgressIter(iterations); setIsSimulating(false); }, 2100);
  };

  const applyRegimePreset = (p) => {
    setMach(p.mach); setAoa(p.aoa); setSideslip(p.sideslip); setAltitude(p.altitude);
    setTargetYPlus(p.yPlus); setTurbulence(p.turbulence); setMeshDensity(p.meshDensity);
  };

  // ==========================================================================
  // 10B. ENVELOPE AUDIT (5 deterministic checks, stepped visibly over ~3 s)
  // ==========================================================================
  const AUDIT_STEPS = [
    { id: 'loiter', label: 'Max-efficiency loiter sweep', tool: 'aeroflow_audit.max_ld_sweep' },
    { id: 'stall', label: 'Stall & high-alpha departure check', tool: 'aeroflow_audit.stall_departure' },
    { id: 'wave', label: 'Transonic wave-drag check', tool: 'aeroflow_audit.critical_mach' },
    { id: 'crosswind', label: 'Crosswind sideslip check (β = 8°)', tool: 'aeroflow_audit.crosswind_beta8' },
    { id: 'stability', label: 'Longitudinal static stability check', tool: 'aeroflow_audit.static_margin' }
  ];

  const runAudit = (cgOverride) => {
    if (!an || auditState.running) return;
    const cg = Math.max(-20, Math.min(80, typeof cgOverride === 'number' && Number.isFinite(cgOverride) ? +cgOverride.toFixed(1) : parseFloat(auditCg) || 15));
    const original = { aoa, mach, sideslip };
    const audit = runEnvelopeAudit(an, { an, mach, aoa, sideslip: 0, altitude, metersPerUnit, sRefOverride, cRefOverride, targetYPlus, prismLayers, meshDensity }, cg);
    const id = Date.now();
    const time = new Date().toLocaleTimeString();
    setRightTab('mcp');
    setAuditState({ id, step: 0, running: true });
    setAgentMessages((prev) => [...prev,
      { role: 'user', text: `Run full envelope audit (CG at ${cg}% MAC)`, time },
      { role: 'assistant', kind: 'auditProgress', id, audit, time }
    ]);
    auditTimers.current.forEach(clearTimeout);
    auditTimers.current = [];
    const r = audit.results;
    // Visible viewport states for each step (restored at the end)
    const views = [
      () => setAoa(+r[0].data.best.a.toFixed(2)),
      () => setAoa(+r[1].data.peak.a.toFixed(2)),
      () => { setAoa(original.aoa); if (Number.isFinite(r[2].data.Mdd)) setMach(+r[2].data.Mdd.toFixed(2)); },
      () => { setMach(original.mach); setSideslip(8); },
      () => { setSideslip(original.sideslip); if (r[4].data.trim && r[4].data.trim.CL > 0.05) setAoa(+r[4].data.trim.a.toFixed(2)); }
    ];
    AUDIT_STEPS.forEach((st, k) => {
      auditTimers.current.push(setTimeout(() => {
        views[k]();
        setRpcHistory((prev) => [{ timestamp: new Date().toLocaleTimeString(), method: st.tool, params: { cg_pct_mac: cg, result: r[k].pass ? 'PASS' : 'FAIL', value: r[k].value } }, ...prev.slice(0, 5)]);
        setAuditState({ id, step: k + 1, running: true });
      }, 600 * (k + 1)));
    });
    auditTimers.current.push(setTimeout(() => {
      setAoa(original.aoa); setMach(original.mach); setSideslip(original.sideslip);
      setAuditState({ id, step: AUDIT_STEPS.length, running: false });
      setAgentMessages((prev) => [...prev, { role: 'assistant', kind: 'scorecard', id, audit, cadFileName, time: new Date().toLocaleTimeString() }]);
    }, 600 * AUDIT_STEPS.length + 350));
  };

  runAuditRef.current = runAudit;

  const downloadAuditPdf = async (audit, fileName) => {
    setAuditPdfBusy(true);
    try {
      let snapshotImg = null;
      const t = T.current;
      if (t.renderer || model) {
        let url;
        if (t.renderer) {
          t.renderer.render(t.scene, t.camera);
          url = t.renderer.domElement.toDataURL('image/jpeg', 0.9);
        } else {
          const c = document.createElement('canvas');
          c.width = 1100; c.height = 620;
          renderModelProjection(c.getContext('2d'), c.width, c.height, model, 'iso');
          url = c.toDataURL('image/jpeg', 0.9);
        }
        snapshotImg = await new Promise((res) => { const im = new Image(); im.onload = () => res(im); im.onerror = () => res(null); im.src = url; });
      }
      const blob = buildAuditPdf(audit, { fileName, generatedAt: new Date().toLocaleString(), snapshotImg });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `AeroFlow_Envelope_Audit_${fileName.replace(/[^a-zA-Z0-9_-]/g, '_')}.pdf`;
      document.body.appendChild(a); a.click(); document.body.removeChild(a);
      setTimeout(() => URL.revokeObjectURL(url), 2000);
    } finally {
      setAuditPdfBusy(false);
    }
  };

  const handleSendPrompt = (customPrompt) => {
    const promptText = (customPrompt ?? chatInput).trim();
    if (!promptText) return;
    if (!customPrompt) setChatInput('');
    const lower = promptText.toLowerCase();
    if (/\b(audit|certif\w*|envelope|scorecard)\b/.test(lower)) {
      if (an) { runAudit(); return; }
      setAgentMessages((prev) => [...prev, { role: 'user', text: promptText, time: new Date().toLocaleTimeString() }, { role: 'assistant', text: 'Upload a model first: the audit runs on your geometry.', time: new Date().toLocaleTimeString() }]);
      return;
    }
    const say = (text) => setAgentMessages((prev) => [...prev, { role: 'user', text: promptText, time: new Date().toLocaleTimeString() }, { role: 'assistant', text, time: new Date().toLocaleTimeString() }]);
    if (/\b(validat\w*|benchmark\w*|verif\w*|compare)\b/.test(lower) && !/\b(mach|aoa|alpha)\b/.test(lower)) {
      setRightTab('validate');
      say(refCases.length
        ? `Opened the Validate tab: ${refCases.length} reference case${refCases.length > 1 ? 's' : ''} loaded. Export the comparison as a PDF, CSV or JSON there.`
        : 'Opened the Validate tab. Import the _AeroFlow_Results.json that the Fluent script writes next to your STL, paste the printed result, or add wind-tunnel / flight-test points.');
      return;
    }
    if (/\b(payload|cg|c\.g\.|cent(er|re) of gravity|ballast|camera|turret|gimbal|static margin)\b/.test(lower)) {
      setRightTab('payload');
      say(massBalance
        ? `Opened the Payload tab: ${massBalance.M.toFixed(2)} kg, CG ${massBalance.cgPct.toFixed(1)}% MAC, static margin ${massBalance.SM.toFixed(1)}% MAC. Add an item and click the airframe to place it.`
        : 'Opened the Payload tab. Upload a model (or load a sample) first.');
      return;
    }
    setAgentMessages((prev) => [...prev, { role: 'user', text: promptText, time: new Date().toLocaleTimeString() }]);
    let nM = mach, nA = aoa, nAlt = altitude, nB = sideslip, nT = turbulence;
    const mm = lower.match(/mach\s*([0-9]*\.?[0-9]+)/) || lower.match(/\bm\s*([0-9]*\.[0-9]+)/);
    if (mm) nM = Math.min(2.5, Math.max(0.05, parseFloat(mm[1])));
    else if (lower.includes('supersonic')) nM = 1.6;
    else if (lower.includes('transonic')) nM = 0.84;
    const am = lower.match(/(?:aoa|alpha|angle of attack)\s*(?:of|=|:)?\s*(-?[0-9]*\.?[0-9]+)/) || lower.match(/(-?[0-9]*\.?[0-9]+)\s*(?:deg|°)\s*(?:aoa|alpha)?/);
    if (am) nA = Math.min(22, Math.max(-6, parseFloat(am[1])));
    else if (lower.includes('stall')) nA = Math.min(22, Math.round((aero.aStallDeg || 14) + 2));
    const bm = lower.match(/(?:sideslip|beta|yaw)\s*(?:of|=|:)?\s*(-?[0-9]*\.?[0-9]+)/);
    if (bm) nB = Math.min(12, Math.max(-12, parseFloat(bm[1])));
    const km = lower.match(/([0-9]+(?:\.[0-9]+)?)\s*km\b/);
    const fm = lower.match(/([0-9][0-9,]*)\s*(?:ft|feet)\b/);
    const mtr = lower.match(/([0-9][0-9,]*)\s*(?:m|meters|metres)\b(?!\s*\/)/);
    if (km) nAlt = parseFloat(km[1]) * 1000;
    else if (fm) nAlt = parseFloat(fm[1].replace(/,/g, '')) * 0.3048;
    else if (mtr) nAlt = parseFloat(mtr[1].replace(/,/g, ''));
    nAlt = Math.min(20000, Math.max(0, Math.round(nAlt)));
    if (lower.includes('spalart')) nT = 'spalart-allmaras';
    else if (lower.includes('epsilon')) nT = 'k-epsilon-realizable';
    else if (lower.includes('sst') || lower.includes('omega')) nT = 'k-omega-sst';
    setMach(nM); setAoa(nA); setAltitude(nAlt); setSideslip(nB); setTurbulence(nT);

    const understood = mm || am || bm || km || fm || mtr || /supersonic|transonic|stall|spalart|epsilon|sst|omega/.test(lower);
    if (!understood) {
      setAgentMessages((prev) => [...prev, { role: 'assistant', time: new Date().toLocaleTimeString(),
        text: 'I can (1) set a flight condition, e.g. "Mach 0.3 at 2 km, AoA 6, sideslip 3", and give the quick estimate; (2) run the Envelope Audit: type "audit" or press the green Run Full Envelope Audit button above (also in the top bar); (3) prepare a real Fluent run: open the Run CFD tab, copy the script and run the command shown there on your machine; (4) "payload": place cameras or batteries and see CG, static margin and trim; (5) "validate": compare this estimate with your Fluent, wind-tunnel or flight-test results.' }]);
      return;
    }
    let reply;
    if (!an) {
      reply = `Set Mach ${nM.toFixed(2)}, α ${nA.toFixed(1)}°, β ${nB.toFixed(1)}°, altitude ${nAlt.toLocaleString()} m. Upload a model to get loads and flow visualization.`;
    } else {
      const est = computeFlightAero({ an, mach: nM, aoa: nA, sideslip: nB, altitude: nAlt, metersPerUnit, sRefOverride, cRefOverride, targetYPlus, prismLayers, meshDensity });
      reply = `${cadFileName} at Mach ${nM.toFixed(2)}, α ${nA.toFixed(1)}°, ${nAlt.toLocaleString()} m: CL ${est.CL.toFixed(3)}, CD ${est.CD.toFixed(4)}, L/D ${est.LD.toFixed(1)}, lift ${(est.liftN / 1000).toFixed(2)} kN, drag ${(est.dragN / 1000).toFixed(3)} kN (quick VLM estimate${est.stallSigma > 0.5 ? ' — beyond stall, separation model active' : ''}). Fluent setup: ${est.solverType}, Δy₁ = ${est.firstLayerHeightUm.toFixed(1)} µm for y⁺ = ${targetYPlus}.`;
    }
    setAgentMessages((prev) => [...prev, { role: 'assistant', text: reply, time: new Date().toLocaleTimeString() }]);
    setRpcHistory((prev) => [{
      timestamp: new Date().toLocaleTimeString(),
      method: 'aeroflow.estimate_flight_condition',
      params: { cad_file: cadFileName, mach: nM, aoa_deg: nA, sideslip_deg: nB, altitude_m: nAlt, turbulence: nT }
    }, ...prev.slice(0, 5)]);
  };

  const copyText = (text, key) => {
    const done = () => { setCopiedKey(key); setTimeout(() => setCopiedKey(null), 2000); };
    if (navigator.clipboard?.writeText) navigator.clipboard.writeText(text).then(done, done);
    else {
      const ta = document.createElement('textarea');
      ta.value = text; document.body.appendChild(ta); ta.select();
      try { document.execCommand('copy'); } catch (e) { /* ignore */ }
      document.body.removeChild(ta); done();
    }
  };
  const downloadPythonFile = () => {
    const url = URL.createObjectURL(new Blob([pyFluentScript], { type: 'text/x-python' }));
    const a = document.createElement('a');
    a.href = url; a.download = 'aero_mcp_server.py';
    document.body.appendChild(a); a.click(); document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  // ==========================================================================
  // 11. SNAPSHOTS & PDF REPORT
  // ==========================================================================
  const openAndGenerateReportPreview = () => {
    const t = T.current;
    if (!model) return;
    let shot;
    let saved = null;
    if (t.renderer) {
      saved = { ...t.orbit, target: t.orbit.target.clone() };
      shot = (preset) => {
        fitCamera(preset);
        t.renderer.render(t.scene, t.camera);
        return t.renderer.domElement.toDataURL('image/jpeg', 0.92);
      };
    } else {
      // no WebGL: 2D projections of the same model
      shot = (preset) => {
        const c = document.createElement('canvas');
        c.width = 1100; c.height = 620;
        renderModelProjection(c.getContext('2d'), c.width, c.height, model, preset);
        return c.toDataURL('image/jpeg', 0.92);
      };
    }
    const isoSnap = shot('iso');
    const sideSnap = shot('side');
    const topSnap = shot('top');
    const meshSnap = shot('front');
    if (saved) {
      Object.assign(t.orbit, saved);
      t.orbit.target.copy(saved.target);
      t.applyCamera();
      setFallbackView('iso');
    }
    setReportSnapshots({
      isoSnap, sideSnap, topSnap, meshSnap,
      resChartUrl: renderResidualChartToDataURL(residualHistory),
      polarChartUrl: renderPolarChartToDataURL(polarData, aoa),
      generatedAt: new Date().toLocaleString()
    });
    setReportModalOpen(true);
  };

  const downloadFullPDFReport = async () => {
    if (!reportSnapshots || !aero.hasModel) return;
    setIsGeneratingPdf(true);
    try {
      const loadImg = (src) => new Promise((resolve) => { const img = new Image(); img.onload = () => resolve(img); img.src = src; });
      const [isoImg, sideImg, topImg, frontImg, resImg, polarImg] = await Promise.all([
        loadImg(reportSnapshots.isoSnap), loadImg(reportSnapshots.sideSnap), loadImg(reportSnapshots.topSnap),
        loadImg(reportSnapshots.meshSnap), loadImg(reportSnapshots.resChartUrl), loadImg(reportSnapshots.polarChartUrl)
      ]);
      const p1 = document.createElement('canvas');
      p1.width = 1224; p1.height = 1584;
      const c1 = p1.getContext('2d');
      c1.fillStyle = '#070b14'; c1.fillRect(0, 0, 1224, 1584);
      c1.fillStyle = '#0f172a'; c1.fillRect(0, 0, 1224, 118);
      c1.fillStyle = '#06b6d4'; c1.fillRect(0, 115, 1224, 4);
      c1.fillStyle = '#f8fafc'; c1.font = 'bold 30px Segoe UI, sans-serif';
      c1.fillText('AEROFLOW — AERODYNAMIC ESTIMATE & CFD SETUP REPORT', 48, 56);
      c1.fillStyle = '#38bdf8'; c1.font = '16px Consolas, monospace';
      c1.fillText(`Model: ${cadFileName}  |  Generated: ${reportSnapshots.generatedAt}`, 48, 90);
      const kpis = [
        { label: 'LIFT COEFF (CL)', val: aero.CL.toFixed(4), sub: `Lift: ${(aero.liftN / 1000).toFixed(3)} kN`, color: '#22d3ee' },
        { label: 'DRAG COEFF (CD)', val: aero.CD.toFixed(5), sub: `Drag: ${(aero.dragN / 1000).toFixed(3)} kN`, color: '#fbbf24' },
        { label: 'EFFICIENCY (L/D)', val: aero.LD.toFixed(2), sub: aero.regimeLabel, color: '#34d399' },
        { label: 'PITCH (CM)', val: aero.CM.toFixed(4), sub: `Static margin ${(aero.staticMargin * 100).toFixed(1)}% MAC`, color: '#c084fc' }
      ];
      kpis.forEach((k, idx) => {
        const bx = 48 + idx * 288, by = 148;
        c1.fillStyle = '#0f172a'; c1.fillRect(bx, by, 264, 112);
        c1.strokeStyle = '#1e293b'; c1.lineWidth = 2; c1.strokeRect(bx, by, 264, 112);
        c1.fillStyle = '#94a3b8'; c1.font = 'bold 13px Consolas, monospace'; c1.fillText(k.label, bx + 18, by + 30);
        c1.fillStyle = k.color; c1.font = 'bold 34px Consolas, monospace'; c1.fillText(k.val, bx + 18, by + 72);
        c1.fillStyle = '#64748b'; c1.font = '13px Consolas, monospace'; c1.fillText(k.sub, bx + 18, by + 96);
      });
      c1.fillStyle = '#e2e8f0'; c1.font = 'bold 20px Segoe UI, sans-serif';
      c1.fillText('1. SURFACE PRESSURE, STREAMLINES & LOADS (4 VIEWS)', 48, 304);
      [
        { img: isoImg, title: 'Isometric' },
        { img: sideImg, title: `Side (α = ${aoa}°, M = ${mach.toFixed(2)})` },
        { img: topImg, title: 'Top planform' },
        { img: frontImg, title: 'Front' }
      ].forEach((v, idx) => {
        const vx = 48 + (idx % 2) * 576, vy = 324 + Math.floor(idx / 2) * 372;
        c1.fillStyle = '#090d16'; c1.fillRect(vx, vy, 552, 348);
        const ar = v.img.width / v.img.height;
        let w = 544, h = 544 / ar;
        if (h > 304) { h = 304; w = 304 * ar; }
        c1.drawImage(v.img, vx + 4 + (544 - w) / 2, vy + 4 + (304 - h) / 2, w, h);
        c1.strokeStyle = '#1e293b'; c1.strokeRect(vx, vy, 552, 348);
        c1.fillStyle = '#cbd5e1'; c1.font = 'bold 14px Consolas, monospace'; c1.fillText(v.title, vx + 14, vy + 332);
      });
      c1.fillStyle = '#e2e8f0'; c1.font = 'bold 20px Segoe UI, sans-serif';
      c1.fillText('2. GEOMETRY, ATMOSPHERE & MESH PARAMETERS', 48, 1104);
      const rows = [
        ['Mach / Regime', `${mach.toFixed(3)} (${aero.regimeLabel})`, 'Target wall y+', `${targetYPlus.toFixed(2)}`],
        ['Alpha / Beta', `${aoa.toFixed(2)} deg | ${sideslip.toFixed(2)} deg`, 'First layer dy1', `${aero.firstLayerHeightUm.toFixed(2)} um`],
        ['Altitude (ISA)', `${altitude.toLocaleString()} m`, 'Span / AR', `${(an.ref.b * metersPerUnit).toFixed(3)} m | ${aero.ARref.toFixed(2)}`],
        ['Velocity', `${aero.velocity.toFixed(2)} m/s (a = ${aero.speedOfSound.toFixed(1)})`, 'S_ref / c_ref', `${aero.Sref.toFixed(4)} m2 | ${aero.cRef.toFixed(4)} m`],
        ['Pressure / Temp', `${(aero.pressure / 1000).toFixed(2)} kPa | ${aero.temperature.toFixed(2)} K`, 'Wetted area', `${(an.wetArea * metersPerUnit ** 2).toFixed(3)} m2`],
        ['Density / Visc.', `${aero.density.toFixed(4)} | ${aero.mu.toExponential(3)}`, 'Sweep c/4 / t/c', `${an.ref.sweepDeg.toFixed(1)} deg | ${(an.ref.tc * 100).toFixed(1)}%`],
        ['Reynolds (c_ref)', aero.reynolds.toExponential(3), 'Span efficiency e', aero.oswald.toFixed(3)],
        ['Estimate method', aero.fidelity.tag, 'Fidelity', aero.fidelity.rough ? 'ROUGH ESTIMATE (verify in Fluent)' : 'within design range']
      ];
      rows.forEach((r, idx) => {
        const ry = 1124 + idx * 50;
        c1.fillStyle = idx % 2 === 0 ? '#0f172a' : '#0b1120'; c1.fillRect(48, ry, 1128, 46);
        c1.strokeStyle = '#1e293b'; c1.strokeRect(48, ry, 1128, 46);
        c1.fillStyle = '#94a3b8'; c1.font = '14px Consolas, monospace'; c1.fillText(r[0], 64, ry + 29);
        c1.fillStyle = '#f8fafc'; c1.font = 'bold 14px Consolas, monospace'; c1.fillText(r[1], 260, ry + 29);
        c1.fillStyle = '#94a3b8'; c1.font = '14px Consolas, monospace'; c1.fillText(r[2], 640, ry + 29);
        c1.fillStyle = String(r[3]).startsWith('ROUGH') ? '#f59e0b' : '#38bdf8'; c1.font = 'bold 14px Consolas, monospace'; c1.fillText(r[3], 860, ry + 29);
      });
      c1.fillStyle = '#64748b'; c1.font = '13px Consolas, monospace';
      c1.fillText('Page 1 of 2 — values are a vortex-lattice + empirical-drag estimate; run the generated PyFluent script for CFD.', 48, 1545);

      const p2 = document.createElement('canvas');
      p2.width = 1224; p2.height = 1584;
      const c2 = p2.getContext('2d');
      c2.fillStyle = '#070b14'; c2.fillRect(0, 0, 1224, 1584);
      c2.fillStyle = '#0f172a'; c2.fillRect(0, 0, 1224, 96);
      c2.fillStyle = '#10b981'; c2.fillRect(0, 93, 1224, 3);
      c2.fillStyle = '#f8fafc'; c2.font = 'bold 26px Segoe UI, sans-serif';
      c2.fillText('3. POLARS & SOLVER PREVIEW', 48, 58);
      c2.drawImage(polarImg, 48, 128, 1128, 460);
      c2.drawImage(resImg, 48, 616, 1128, 460);
      c2.fillStyle = '#e2e8f0'; c2.font = 'bold 18px Segoe UI, sans-serif';
      c2.fillText('4. ANGLE-OF-ATTACK POLAR TABLE', 48, 1118);
      const headers = ['AoA (deg)', 'CL', 'CD', 'L/D', 'Lift (kN)', 'Drag (kN)', 'Flow state'];
      c2.fillStyle = '#1e293b'; c2.fillRect(48, 1134, 1128, 38);
      headers.forEach((hh, i) => { c2.fillStyle = '#38bdf8'; c2.font = 'bold 13px Consolas, monospace'; c2.fillText(hh, 64 + i * 160, 1158); });
      polarData.filter((p) => [-3, 0, 3, 6, 9, 12, 15, 18].includes(p.aoa)).forEach((pt, idx) => {
        const ry = 1172 + idx * 42;
        c2.fillStyle = idx % 2 === 0 ? '#0f172a' : '#0b1120'; c2.fillRect(48, ry, 1128, 42);
        const vals = [`${pt.aoa}`, pt.CL.toFixed(3), pt.CD.toFixed(4), pt.LD.toFixed(2), ((aero.dynamicPressure * aero.Sref * pt.CL) / 1000).toFixed(3), ((aero.dynamicPressure * aero.Sref * pt.CD) / 1000).toFixed(3), pt.aoa > aero.aStallDeg ? 'Separated' : 'Attached'];
        vals.forEach((v, i) => { c2.fillStyle = i === 3 ? '#34d399' : '#e2e8f0'; c2.font = '13px Consolas, monospace'; c2.fillText(v, 64 + i * 160, ry + 26); });
      });
      c2.fillStyle = '#64748b'; c2.font = '13px Consolas, monospace';
      c2.fillText('Page 2 of 2 — residual plot is a solver preview, not a converged Fluent run.', 48, 1545);

      const pdfBlob = buildStandalonePDFBlob([p1.toDataURL('image/jpeg', 0.92), p2.toDataURL('image/jpeg', 0.92)]);
      const url = URL.createObjectURL(pdfBlob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `AeroFlow_Report_${cadFileName.replace(/[^a-zA-Z0-9_-]/g, '_')}.pdf`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(() => URL.revokeObjectURL(url), 2000);
    } finally {
      setIsGeneratingPdf(false);
    }
  };

  // ==========================================================================
  // 12. UI
  // ==========================================================================
  const fileInputRef = useRef(null);
  const onDrop = (e) => {
    e.preventDefault();
    setDragOver(false);
    const f = e.dataTransfer?.files?.[0];
    if (f) handleFile(f);
  };
  const dash = (v, d = 3) => (aero.hasModel && Number.isFinite(v) ? v.toFixed(d) : '—');
  const layerBtn = (on, set, label, onCls) => (
    <button
      onClick={() => set(!on)}
      className={`px-2 py-1 rounded text-[11px] font-mono cursor-pointer transition-all border ${on ? onCls : 'text-zinc-400 hover:text-zinc-200 border-transparent'}`}
    >
      {label}
    </button>
  );
  const cpMinLegend = aero.hasModel ? -Math.min(4, Math.max(1.2, 0.9 + 1.4 * Math.abs(aero.CL) / Math.sqrt(Math.max(Math.abs(1 - mach * mach), 0.12)))) : -1.5;
  const cpMaxLegend = mach > 0.05 ? (Math.pow(1 + 0.2 * mach * mach, 3.5) - 1) / (0.7 * mach * mach) : 1;
  const tooltipStyle = { backgroundColor: '#1c2026', borderColor: '#2c323a', fontSize: '11px', color: '#e4e4e7' };
  const geomStats = an ? [
    ['Span b', `${(an.ref.b * metersPerUnit).toFixed(3)} m`],
    ['Length', `${(an.length * metersPerUnit).toFixed(3)} m`],
    ['Height', `${(an.height * metersPerUnit).toFixed(3)} m`],
    ['S_ref (auto)', `${(an.ref.S * metersPerUnit ** 2).toFixed(4)} m²`],
    ['MAC (auto)', `${(an.ref.c * metersPerUnit).toFixed(4)} m`],
    ['Aspect ratio', aero.ARref.toFixed(2)],
    ['Sweep c/4', `${an.ref.sweepDeg.toFixed(1)}°`],
    ['t/c (outboard)', `${(an.ref.tc * 100).toFixed(1)}%`],
    ['Wetted area', `${(an.wetArea * metersPerUnit ** 2).toFixed(3)} m²`],
    ['Volume', `${(an.volume * metersPerUnit ** 3).toExponential(2)} m³`],
    ['Taper λ', an.ref.taper.toFixed(2)],
    ['VLM panels', an.nPanels]
  ] : [];

  return (
    <div className="aeroflow-root min-h-screen bg-[#15181c] text-zinc-100 flex flex-col font-sans selection:bg-sky-500/30">
      <style>{SCROLLBAR_CSS}</style>
      {/* HEADER */}
      <header className="border-b border-[#2c323a] bg-[#1a1d22] backdrop-blur-md px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 z-20">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-lg bg-sky-400 flex items-center justify-center ">
            <Wind className="w-5 h-5 text-zinc-950 stroke-[2.4]" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-base font-bold tracking-tight text-white">AeroFlow <span className="text-sky-400">MCP</span></h1>
              <span className="text-[10px] font-mono uppercase tracking-wider px-2 py-0.5 rounded-full bg-sky-500/15 text-sky-300 border border-sky-500/30">PyFluent · FastMCP</span>
            </div>
            <p className="text-xs text-zinc-400">Upload-driven external aerodynamics: live VLM estimate + automated Ansys Fluent setup <span className="ml-1 font-mono text-[10px] text-zinc-500">build 2026-12-15 · demo-ready</span></p>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="hidden md:flex items-center gap-2 px-3 py-1.5 rounded-lg bg-[#23282f]/90 border border-[#2c323a] text-xs font-mono">
            <span className={`w-2 h-2 rounded-full ${an ? 'bg-sky-400 animate-pulse' : 'bg-zinc-500'}`} />
            <span className="text-zinc-400">MODEL:</span>
            <span className={an ? 'text-sky-400 font-semibold' : 'text-zinc-400'}>{an ? `${model.triangles.toLocaleString()} tris` : 'none loaded'}</span>
          </div>
          <div className="hidden lg:flex items-center gap-2 px-3 py-1.5 rounded-lg bg-[#23282f]/90 border border-[#2c323a] text-xs font-mono">
            <Cpu className="w-3.5 h-3.5 text-sky-400" />
            <span className="text-zinc-400">SOLVER:</span>
            <span className="text-sky-300">{mach < 0.3 ? 'PRESSURE-COUPLED' : 'DENSITY-BASED'}</span>
          </div>
          <button onClick={() => { setRightTab('mcp'); runAudit(); }} disabled={!an || auditState.running} title={an ? 'Run the 5-check envelope audit' : 'Upload a model first'} className="flex items-center gap-2 px-3.5 py-2 rounded-lg font-semibold text-xs bg-sky-500/15 hover:bg-sky-500/25 text-sky-300 border border-sky-500/50 disabled:opacity-40 cursor-pointer">
            <Gauge className="w-3.5 h-3.5" /> {auditState.running ? `Auditing ${Math.min(auditState.step + 1, 5)}/5…` : 'Envelope Audit'}
          </button>
          {PILOT_CONTACT_EMAIL && (
            <button onClick={() => setPilotOpen(true)} className="flex items-center gap-2 px-3.5 py-2 rounded-lg font-semibold text-xs bg-[#2b3139]/90 hover:bg-[#353c45] text-zinc-200 border border-[#3a414a] cursor-pointer">
              <Mail className="w-3.5 h-3.5 text-sky-400" /> Request a Pilot
            </button>
          )}
          <button onClick={openAndGenerateReportPreview} disabled={!an} className="flex items-center gap-2 px-3.5 py-2 rounded-lg font-semibold text-xs bg-[#2b3139]/90 hover:bg-[#353c45] text-sky-300 border border-sky-500/40 disabled:opacity-40 cursor-pointer">
            <FileText className="w-3.5 h-3.5 text-sky-400" /> Export PDF Report
          </button>
          <button
            onClick={() => setRightTab('code')}
            disabled={isSimulating}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg font-semibold text-xs transition-all shadow-lg cursor-pointer ${isSimulating ? 'bg-amber-500/20 text-amber-300 border border-amber-500/40' : 'bg-sky-400 text-zinc-950 hover:bg-sky-300'}`}
          >
            <Play className="w-3.5 h-3.5 fill-current" /> Run CFD in Fluent
          </button>
        </div>
      </header>

      <div className="flex-1 grid grid-cols-1 lg:grid-cols-12 gap-3 p-3 overflow-hidden">
        {/* LEFT PANEL */}
        <aside className="lg:col-span-3 flex flex-col gap-3 overflow-y-auto pr-1 max-h-[calc(100vh-76px)]">
          {/* Card 1: Model */}
          <div className="bg-[#1c2026] border border-[#2c323a] rounded-xl p-3.5">
            <div className="flex items-center justify-between mb-2.5">
              <span className="text-xs font-bold uppercase tracking-wider text-sky-400 flex items-center gap-1.5"><Box className="w-3.5 h-3.5" /> 1. Your Aircraft</span>
              <button onClick={() => fileInputRef.current?.click()} className="text-[11px] font-mono text-sky-300 hover:text-sky-200 cursor-pointer flex items-center gap-1 bg-sky-500/10 px-2 py-1 rounded border border-sky-500/30">
                <Upload className="w-3 h-3" /> {model ? 'Replace' : 'Upload'}
              </button>
              <input ref={fileInputRef} type="file" accept=".stl,.obj,.ply,.step,.stp,.iges,.igs" className="hidden" onChange={(e) => { handleFile(e.target.files?.[0]); e.target.value = ''; }} />
            </div>

            {!model && (
              <div
                onClick={() => fileInputRef.current?.click()}
                onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
                onDragLeave={() => setDragOver(false)}
                onDrop={onDrop}
                className={`cursor-pointer rounded-lg border-2 border-dashed p-5 text-center transition-all ${dragOver ? 'border-sky-400 bg-sky-500/10' : 'border-[#3a414a] hover:border-sky-500/50 bg-[#16191d]/40'}`}
              >
                <Upload className="w-6 h-6 mx-auto text-sky-400 mb-2" />
                <div className="text-xs font-semibold text-zinc-200">Drop a model or click to browse</div>
                <div className="text-[10px] font-mono text-zinc-400 mt-1">STL (binary/ASCII) · OBJ · PLY — any size</div>
              </div>
            )}
            {!model && (
              <div className="mt-2.5">
                <div className="text-[10px] font-mono uppercase tracking-wider text-zinc-500 mb-1.5">No file handy? Try a sample airframe</div>
                <div className="grid grid-cols-2 gap-1.5">
                  {SAMPLE_AIRFRAMES.map((sa) => (
                    <button key={sa.id} onClick={() => loadSample(sa.id)} disabled={!!loading} className="text-left p-2 rounded-lg bg-[#23282f]/80 hover:bg-[#2b3139] border border-[#2c323a] hover:border-sky-500/40 cursor-pointer disabled:opacity-50">
                      <div className="text-xs font-semibold text-zinc-200 flex items-center gap-1.5"><Plane className="w-3.5 h-3.5 text-sky-400" /> {sa.label}</div>
                      <div className="text-[10px] font-mono text-sky-400/90">{sa.badge}</div>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {loadError && (
              <div className="mt-2 p-2 rounded-lg bg-rose-500/10 border border-rose-500/40 text-[11px] text-rose-200 flex gap-2">
                <AlertCircle className="w-4 h-4 shrink-0 text-rose-400" /> <span>{loadError}</span>
              </div>
            )}

            {model && (
              <div className="space-y-2.5">
                <div className="p-2.5 rounded-lg border bg-sky-500/10 border-sky-500/50">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-bold text-sky-300 truncate">{model.fileName}</span>
                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-sky-500/20 text-sky-300 shrink-0">FULL RES</span>
                  </div>
                  <div className="text-[10px] font-mono text-zinc-300 mt-1">{model.format} · {model.triangles.toLocaleString()} tris · {model.fileMB.toFixed(1)} MB</div>
                  {model.sampleBuffer && (
                    <div className="mt-1.5 flex items-center justify-between gap-2">
                      <span className="text-[10px] text-zinc-400">Built-in sample (mm). Run it in Fluent too:</span>
                      <button onClick={downloadSampleStl} className="shrink-0 text-[10px] font-mono text-sky-300 hover:text-sky-200 flex items-center gap-1 bg-sky-500/10 px-1.5 py-0.5 rounded border border-sky-500/30 cursor-pointer"><Download className="w-3 h-3" /> STL</button>
                    </div>
                  )}
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <label className="text-[10px] text-zinc-400">
                    File units
                    <select value={units} onChange={(e) => setUnits(e.target.value)} className="mt-1 w-full bg-[#23282f] border border-[#2c323a] rounded px-2 py-1 text-[11px] font-mono text-white">
                      <option value="auto">Auto ({UNIT_LABELS[model.guessedUnits]})</option>
                      {Object.keys(UNIT_SCALE).map((u) => <option key={u} value={u}>{UNIT_LABELS[u]}</option>)}
                    </select>
                  </label>
                  <div className="text-[10px] text-zinc-400">
                    Align (nose → wind)
                    <div className="mt-1 grid grid-cols-3 gap-1">
                      <button onClick={() => reorient('y', 2)} title="Flip nose/tail" className="px-1 py-1 rounded bg-[#23282f] hover:bg-[#2b3139] text-[10px] font-mono text-sky-300 border border-[#3a414a] cursor-pointer">Nose↔</button>
                      <button onClick={() => reorient('x', 2)} title="Flip upside-down" className="px-1 py-1 rounded bg-[#23282f] hover:bg-[#2b3139] text-[10px] font-mono text-sky-300 border border-[#3a414a] cursor-pointer">Up↕</button>
                      <button onClick={() => reorient('y', 1)} title="Rotate 90° about vertical" className="px-1 py-1 rounded bg-[#23282f] hover:bg-[#2b3139] text-[10px] font-mono text-sky-300 border border-[#3a414a] cursor-pointer">Yaw90</button>
                      <button onClick={() => reorient('x', 1)} title="Rotate 90° about length axis" className="px-1 py-1 rounded bg-[#23282f] hover:bg-[#2b3139] text-[10px] font-mono text-sky-300 border border-[#3a414a] cursor-pointer">Roll90</button>
                      <button onClick={() => reorient('z', 1)} title="Rotate 90° about span axis" className="px-1 py-1 rounded bg-[#23282f] hover:bg-[#2b3139] text-[10px] font-mono text-sky-300 border border-[#3a414a] cursor-pointer col-span-2">Pitch90</button>
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <label className="text-[10px] text-zinc-400">
                    S_ref (m²) <span className="text-zinc-500">blank = auto</span>
                    <input value={sRefInput} onChange={(e) => setSRefInput(e.target.value)} placeholder={(an.ref.S * metersPerUnit ** 2).toFixed(4)} className="mt-1 w-full bg-[#23282f] border border-[#2c323a] rounded px-2 py-1 text-[11px] font-mono text-white placeholder-zinc-500" />
                  </label>
                  <label className="text-[10px] text-zinc-400">
                    c_ref (m) <span className="text-zinc-500">blank = auto</span>
                    <input value={cRefInput} onChange={(e) => setCRefInput(e.target.value)} placeholder={(an.ref.c * metersPerUnit).toFixed(4)} className="mt-1 w-full bg-[#23282f] border border-[#2c323a] rounded px-2 py-1 text-[11px] font-mono text-white placeholder-zinc-500" />
                  </label>
                </div>

                <div className="grid grid-cols-2 gap-x-3 gap-y-1 bg-[#16191d]/70 border border-[#2c323a] rounded-lg p-2">
                  {geomStats.map(([k, v]) => (
                    <div key={k} className="flex justify-between text-[10px] font-mono">
                      <span className="text-zinc-500">{k}</span><span className="text-zinc-200">{v}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Card 2: Flight regimes */}
          <div className="bg-[#1c2026] border border-[#2c323a] rounded-xl p-3.5">
            <span className="text-xs font-bold uppercase tracking-wider text-sky-400 flex items-center gap-1.5 mb-2.5"><Compass className="w-3.5 h-3.5" /> 2. One-Click Flight Regimes</span>
            <div className="grid grid-cols-2 gap-1.5">
              {FLIGHT_REGIME_PRESETS.map((p) => (
                <button key={p.id} onClick={() => applyRegimePreset(p)} className="text-left p-2 rounded-lg bg-[#23282f]/80 hover:bg-[#2b3139]/90 border border-[#2c323a] hover:border-sky-500/40 transition-all cursor-pointer group">
                  <div className="text-xs font-semibold text-zinc-200 group-hover:text-sky-300">{p.label}</div>
                  <div className="text-[10px] font-mono text-sky-400/90">{p.badge}</div>
                  {methodFidelity(p.mach).rough && <div className="mt-1 inline-block text-[9px] font-mono px-1.5 py-px rounded bg-amber-500/10 border border-amber-500/40 text-amber-300">rough estimate</div>}
                </button>
              ))}
            </div>
          </div>

          {/* Card 3: Freestream */}
          <div className="bg-[#1c2026] border border-[#2c323a] rounded-xl p-3.5 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold uppercase tracking-wider text-sky-400 flex items-center gap-1.5"><Sliders className="w-3.5 h-3.5" /> 3. Freestream & ISA</span>
              <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-[#23282f] text-zinc-300 border border-[#2c323a]">V∞ = {aero.velocity.toFixed(1)} m/s</span>
            </div>
            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-zinc-300">Mach (M∞)</span>
                <span className="font-mono font-bold text-sky-400">M {mach.toFixed(2)} <span className={`text-[10px] ${aero.fidelity.rough ? 'text-amber-300' : 'text-zinc-400'}`}>({aero.fidelity.short})</span></span>
              </div>
              <input type="range" min="0.05" max="2.5" step="0.01" value={mach} onChange={(e) => setMach(parseFloat(e.target.value))} className="w-full accent-sky-400 h-1.5 bg-[#2b3139] rounded-lg cursor-pointer" />
              <div className={`mt-1.5 text-[10px] leading-snug rounded px-2 py-1 border ${aero.fidelity.rough ? 'bg-amber-500/10 border-amber-500/40 text-amber-200' : 'bg-[#16191d]/60 border-[#2c323a] text-zinc-400'}`}>
                <span className="font-semibold">{aero.fidelity.tag}.</span> {aero.fidelity.text}
              </div>
            </div>
            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-zinc-300">Angle of Attack (α)</span>
                <span className="font-mono font-bold text-sky-400">{aoa.toFixed(1)}°{aero.hasModel && aero.stallSigma > 0.5 && <span className="ml-1 text-[10px] text-rose-400">STALLED</span>}</span>
              </div>
              <input type="range" min="-6" max="22" step="0.5" value={aoa} onChange={(e) => setAoa(parseFloat(e.target.value))} className="w-full accent-sky-400 h-1.5 bg-[#2b3139] rounded-lg cursor-pointer" />
            </div>
            <div className="grid grid-cols-2 gap-2.5">
              <div>
                <div className="flex justify-between text-[11px] mb-1"><span className="text-zinc-400">Sideslip (β)</span><span className="font-mono text-zinc-200">{sideslip.toFixed(1)}°</span></div>
                <input type="range" min="-12" max="12" step="0.5" value={sideslip} onChange={(e) => setSideslip(parseFloat(e.target.value))} className="w-full accent-sky-400 h-1.5 bg-[#2b3139] rounded-lg cursor-pointer" />
              </div>
              <div>
                <div className="flex justify-between text-[11px] mb-1"><span className="text-zinc-400">Altitude</span><span className="font-mono text-zinc-200">{altitude.toLocaleString()} m</span></div>
                <input type="range" min="0" max="20000" step="250" value={altitude} onChange={(e) => setAltitude(parseFloat(e.target.value))} className="w-full accent-sky-400 h-1.5 bg-[#2b3139] rounded-lg cursor-pointer" />
              </div>
            </div>
            <div className="grid grid-cols-3 gap-1.5 pt-1">
              {[
                ['STATIC PRESS', `${(aero.pressure / 1000).toFixed(2)} kPa`],
                ['TEMP (ISA)', `${aero.temperature.toFixed(1)} K`],
                ['DENSITY ρ∞', `${aero.density.toFixed(3)} kg/m³`],
                ['SOUND SPEED', `${aero.speedOfSound.toFixed(1)} m/s`],
                ['DYN. PRESS q', `${(aero.dynamicPressure / 1000).toFixed(2)} kPa`],
                ['Re (c_ref)', aero.reynolds.toExponential(2)]
              ].map(([k, v], i) => (
                <div key={k} className={`bg-[#16191d]/80 border rounded-lg p-2 ${i === 5 ? 'border-sky-500/30' : 'border-[#2c323a]'}`}>
                  <div className={`text-[10px] ${i === 5 ? 'text-sky-400' : 'text-zinc-400'}`}>{k}</div>
                  <div className={`text-xs font-mono font-semibold ${i === 5 ? 'text-sky-300' : 'text-zinc-200'}`}>{v}</div>
                </div>
              ))}
            </div>
          </div>

          {/* Card 4: Mesh */}
          <div className="bg-[#1c2026] border border-[#2c323a] rounded-xl p-3.5 space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold uppercase tracking-wider text-sky-400 flex items-center gap-1.5"><Layers className="w-3.5 h-3.5" /> 4. Fluent Mesh & y⁺</span>
              <span className="text-[10px] font-mono text-sky-400 bg-sky-500/10 px-2 py-0.5 rounded border border-sky-500/30">~{aero.meshSpec.estMin} min</span>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="text-[11px] text-zinc-400 block mb-1">Target Wall y⁺</label>
                <select value={targetYPlus} onChange={(e) => setTargetYPlus(parseFloat(e.target.value))} className="w-full bg-[#23282f] border border-[#2c323a] rounded-lg px-2 py-1.5 text-xs font-mono text-white">
                  <option value={0.8}>y⁺ = 0.8</option>
                  <option value={1.0}>y⁺ = 1.0 (SST)</option>
                  <option value={5.0}>y⁺ = 5.0</option>
                  <option value={30.0}>y⁺ = 30 (wall fn, student-safe)</option>
                </select>
              </div>
              <div>
                <label className="text-[11px] text-zinc-400 block mb-1">Turbulence</label>
                <select value={turbulence} onChange={(e) => setTurbulence(e.target.value)} className="w-full bg-[#23282f] border border-[#2c323a] rounded-lg px-2 py-1.5 text-xs font-mono text-white">
                  <option value="k-omega-sst">k-ω SST</option>
                  <option value="spalart-allmaras">Spalart-Allmaras</option>
                  <option value="k-epsilon-realizable">Realizable k-ε</option>
                </select>
              </div>
            </div>
            <div className="grid grid-cols-4 gap-1">
              {['coarse', 'medium', 'fine', 'ultra'].map((d) => (
                <button key={d} onClick={() => setMeshDensity(d)} className={`py-1.5 rounded text-[11px] font-mono uppercase cursor-pointer border ${meshDensity === d ? 'bg-sky-500/20 border-sky-400 text-sky-300 font-bold' : 'bg-[#23282f] border-[#2c323a] text-zinc-400 hover:text-zinc-200'}`}>{d}</button>
              ))}
            </div>
            <div className="bg-[#16191d]/90 border border-[#2c323a] rounded-lg p-2.5 flex items-center justify-between">
              <div>
                <div className="text-[10px] text-zinc-400 uppercase">1st layer Δy₁</div>
                <div className="text-sm font-mono font-bold text-sky-300">{aero.firstLayerHeightUm.toFixed(2)} µm <span className="text-[11px] font-normal text-zinc-400">({prismLayers} layers · {aero.totalBLThicknessMm.toFixed(1)} mm)</span></div>
              </div>
              <div className="text-right">
                <div className="text-[10px] text-zinc-400 uppercase">Poly-Hexcore</div>
                <div className="text-xs font-mono font-semibold text-white">{(aero.totalCells / 1e6).toFixed(2)}M</div>
              </div>
            </div>
          </div>
        </aside>

        {/* CENTER: VIEWPORT */}
        <main className="lg:col-span-6 flex flex-col gap-3 max-h-[calc(100vh-76px)] min-h-0">
          <div
            className="relative flex-1 min-h-[440px] bg-[#1b1e23] border border-[#2c323a] rounded-xl overflow-hidden shadow-xl"
            onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
            onDragLeave={() => setDragOver(false)}
            onDrop={onDrop}
          >
            <div ref={mountRef} className="absolute inset-0 cursor-grab active:cursor-grabbing" />
            {webglError && (
              <div className="absolute inset-0 bg-[#1b1e23]">
                <canvas ref={fallbackCanvasRef} className="absolute inset-0 w-full h-full" />
              </div>
            )}


            {/* force labels */}
            <div ref={labelRefs.lift} className="absolute left-0 top-0 pointer-events-none text-[10px] font-mono px-1.5 py-0.5 rounded bg-emerald-950/80 border border-emerald-500/50 text-emerald-300 whitespace-nowrap" style={{ display: 'none' }}>
              LIFT CL {dash(aero.CL)} · {aero.hasModel ? (aero.liftN / 1000).toFixed(2) : '—'} kN
            </div>
            <div ref={labelRefs.drag} className="absolute left-0 top-0 pointer-events-none text-[10px] font-mono px-1.5 py-0.5 rounded bg-amber-950/80 border border-amber-500/50 text-amber-300 whitespace-nowrap" style={{ display: 'none' }}>
              DRAG ×10 · CD {dash(aero.CD, 4)} · {aero.hasModel ? (aero.dragN / 1000).toFixed(3) : '—'} kN
            </div>
            <div ref={labelRefs.res} className="absolute left-0 top-0 pointer-events-none text-[10px] font-mono px-1.5 py-0.5 rounded bg-sky-950/80 border border-sky-500/50 text-sky-300 whitespace-nowrap" style={{ display: 'none' }}>
              RESULTANT {aero.hasModel ? (aero.resultantForceN / 1000).toFixed(2) : '—'} kN
            </div>
            <div ref={labelRefs.cg} className="absolute left-0 top-0 pointer-events-none text-[10px] font-mono px-1.5 py-0.5 rounded bg-zinc-900/85 border border-zinc-300/60 text-white whitespace-nowrap" style={{ display: 'none' }}>
              CG {massBalance ? `${massBalance.cgPct.toFixed(1)}% MAC · ${massBalance.M.toFixed(2)} kg` : ''}
            </div>
            <div ref={labelRefs.np} className="absolute left-0 top-0 pointer-events-none text-[10px] font-mono px-1.5 py-0.5 rounded bg-sky-950/85 border border-sky-400/60 text-sky-300 whitespace-nowrap" style={{ display: 'none' }}>
              NP {massBalance ? `${massBalance.npPct.toFixed(1)}% MAC · SM ${massBalance.SM.toFixed(1)}%` : ''}
            </div>
            <div ref={labelRefs.wind} className="absolute left-0 top-0 pointer-events-none text-[10px] font-mono text-zinc-300 whitespace-nowrap" style={{ display: 'none' }}>
              V∞ {aero.velocity.toFixed(0)} m/s →
            </div>

            {/* toolbar */}
            <div className="absolute top-3 left-3 right-3 flex flex-wrap items-start justify-between gap-2 z-10 pointer-events-none">
              <div className="flex items-center gap-1 bg-[#16191d]/85 backdrop-blur-md border border-[#3a414a] rounded-lg p-1 pointer-events-auto shadow-lg">
                {[{ id: 'cp', label: 'Pressure Cp' }, { id: 'cf', label: 'Wall Shear Cf' }, { id: 'mesh', label: 'Mesh' }, { id: 'cad', label: 'Solid' }].map((m) => (
                  <button key={m.id} onClick={() => setViewMode(m.id)} className={`px-2.5 py-1 rounded text-xs font-medium cursor-pointer ${viewMode === m.id ? 'bg-sky-500 text-zinc-950 font-bold' : 'text-zinc-300 hover:text-white'}`}>{m.label}</button>
                ))}
              </div>
              <div className="flex flex-wrap items-center gap-1 bg-[#16191d]/85 backdrop-blur-md border border-[#3a414a] rounded-lg p-1 pointer-events-auto shadow-lg">
                {layerBtn(showStreamlines, setShowStreamlines, 'Streamlines', 'bg-sky-500/15 text-sky-300 border-sky-500/40')}
                {layerBtn(showVortices, setShowVortices, 'Tip Vortices', 'bg-sky-500/15 text-sky-300 border-sky-500/40')}
                {layerBtn(showForces, setShowForces, 'Lift/Drag Forces', 'bg-sky-500/15 text-sky-300 border-sky-500/40')}
                {layerBtn(showLift, setShowLift, 'Lift Distribution', 'bg-sky-500/15 text-sky-300 border-sky-500/40')}
                {layerBtn(showDrag, setShowDrag, 'Drag & Downwash', 'bg-sky-500/15 text-sky-300 border-sky-500/40')}
                {layerBtn(showOil, setShowOil, 'Oil Flow', 'bg-sky-500/15 text-sky-300 border-sky-500/40')}
                {layerBtn(animateFlow, setAnimateFlow, 'Animate', 'bg-sky-500/15 text-sky-300 border-sky-500/40')}
                {layerBtn(showGrid, setShowGrid, 'Grid', 'bg-sky-500/15 text-sky-300 border-sky-500/40')}
                <span className="text-zinc-700 px-0.5">|</span>
                {['iso', 'side', 'front', 'top'].map((p) => (
                  <button key={p} onClick={() => fitCamera(p)} className="px-1.5 py-1 rounded text-[11px] font-mono text-zinc-300 hover:text-sky-300 cursor-pointer capitalize">{p}</button>
                ))}
              </div>
              {webglError && (
                <div className="basis-full flex justify-center">
                  <div className="max-w-xl px-3 py-2 rounded-lg bg-[#16191d]/90 border border-amber-500/40 text-[11px] text-amber-100 flex items-start gap-2 pointer-events-auto">
                    <AlertCircle className="w-4 h-4 shrink-0 text-amber-300 mt-px" />
                    <div>
                      <span className="font-semibold">Interactive 3D is unavailable here. </span>
                      <span className="text-amber-200/80">{webglError} Showing a 2D projection of the model instead (Iso / Side / Front / Top). All numbers, charts, the audit and the reports still work. </span>
                      <button onClick={() => window.location.reload()} className="text-sky-300 hover:text-sky-200 underline cursor-pointer">Retry 3D</button>
                    </div>
                  </div>
                </div>
              )}
              {model && aero.fidelity.rough && !loading && (
                <div className="basis-full flex justify-center">
                  <div className="px-3 py-1 rounded-full bg-[#16191d]/90 border border-amber-500/50 text-[10px] font-mono text-amber-200 pointer-events-auto" title={aero.fidelity.text}>
                    M {mach.toFixed(2)} · {aero.fidelity.tag}: corrections applied, no shock modelling; verify in Fluent
                  </div>
                </div>
              )}
            </div>

            {/* empty / loading states */}
            {!model && !loading && (
              <div className={`absolute inset-0 flex items-center justify-center p-6 ${dragOver ? 'bg-sky-500/10' : ''}`}>
                <button onClick={() => fileInputRef.current?.click()} className="pointer-events-auto max-w-sm text-center rounded-2xl border-2 border-dashed border-[#454c56] hover:border-sky-400 bg-[#16191d]/60 px-8 py-10 cursor-pointer transition-all">
                  <Upload className="w-10 h-10 mx-auto text-sky-400 mb-3" />
                  <div className="text-sm font-bold text-white">Drop your aircraft here</div>
                  <div className="text-xs text-zinc-400 mt-1.5 leading-relaxed">STL, OBJ or PLY. The full mesh is rendered, auto-oriented into the wind, and analysed for pressure, streamlines, lift and drag.</div>
                  <div className="mt-4 pt-3 border-t border-[#2c323a] text-[11px] text-zinc-400">
                    or load a sample:
                    <div className="mt-2 flex justify-center gap-2">
                      {SAMPLE_AIRFRAMES.map((sa) => (
                        <span key={sa.id} role="button" tabIndex={0} onClick={(e) => { e.stopPropagation(); loadSample(sa.id); }} onKeyDown={(e) => { if (e.key === 'Enter') { e.stopPropagation(); loadSample(sa.id); } }} className="px-2.5 py-1.5 rounded-lg bg-sky-500/15 hover:bg-sky-500/25 border border-sky-500/40 text-sky-300 font-semibold cursor-pointer">{sa.label}</span>
                      ))}
                    </div>
                  </div>
                </button>
              </div>
            )}
            {placingId && (
              <div className="absolute top-14 left-1/2 -translate-x-1/2 z-20 px-3 py-1.5 rounded-lg bg-amber-500/15 border border-amber-500/50 text-[11px] text-amber-200 flex items-center gap-2">
                <Crosshair className="w-3.5 h-3.5" /> Click on the airframe to place "{payload.find((p) => p.id === placingId)?.name}" · Esc to cancel
                <button onClick={() => setPlacingId(null)} className="ml-1 text-amber-300 hover:text-white cursor-pointer"><X className="w-3.5 h-3.5" /></button>
              </div>
            )}
            {loading && (
              <div className="absolute inset-0 flex items-center justify-center bg-[#16191d]/60 backdrop-blur-sm z-20">
                <div className="flex items-center gap-3 px-4 py-3 rounded-xl bg-[#23282f] border border-sky-500/40 text-sm text-sky-200">
                  <Loader className="w-4 h-4 animate-spin" /> {loading.stage}
                </div>
              </div>
            )}

            {/* bottom HUD */}
            <div className="absolute bottom-3 left-3 right-3 flex flex-wrap items-end justify-between gap-2 pointer-events-none">
              <div className="bg-[#16191d]/85 backdrop-blur-md border border-[#3a414a] rounded-lg px-3 py-2 pointer-events-auto shadow-lg">
                <div className="text-[10px] font-mono text-zinc-300 mb-1">
                  {viewMode === 'cf' ? 'SKIN FRICTION Cf (relative) · separation in blue' : viewMode === 'cp' ? 'SURFACE PRESSURE COEFFICIENT Cp' : 'SURFACE (solid / mesh view)'}
                </div>
                <div className="w-60 h-2 rounded-full" style={{ background: TURBO_CSS }} />
                <div className="flex justify-between text-[10px] font-mono text-zinc-400 mt-1">
                  {viewMode === 'cp' ? (<><span>{cpMinLegend.toFixed(2)} suction</span><span>0</span><span>{cpMaxLegend.toFixed(2)} stag.</span></>) : viewMode === 'cf' ? (<><span>low</span><span>Re {aero.reynolds.toExponential(1)}</span><span>high</span></>) : (<><span>slow</span><span>V∞</span><span>fast</span></>)}
                </div>
                {flowStats && an && (showStreamlines || showVortices) && (
                  <div className="mt-1.5">
                    <div className="w-60 h-1.5 rounded-full" style={{ background: STREAM_CSS }} />
                    <div className="flex justify-between text-[9px] font-mono text-zinc-500 mt-0.5 w-60">
                      <span>slower</span><span>streamlines |V| vs V∞</span><span>faster</span>
                    </div>
                    <div className="text-[9px] font-mono text-zinc-600">{flowStats.lines} lines · {flowStats.ms} ms</div>
                  </div>
                )}
              </div>
              <div className="bg-[#16191d]/85 backdrop-blur-md border border-[#3a414a] rounded-lg px-3 py-2 text-[11px] font-mono text-zinc-300 pointer-events-auto min-w-[250px] shadow-lg">
                <div className="flex items-center justify-between text-[10px] text-zinc-400 mb-1">
                  <span className="text-sky-300 font-semibold">DRAG BREAKDOWN</span>
                  <span className="text-sky-300">x_cp {aero.hasModel ? (aero.xCpFraction * 100).toFixed(1) : '—'}% MAC</span>
                </div>
                <div className="w-full h-2 rounded-full bg-[#23282f] overflow-hidden flex border border-[#2c323a]">
                  <div style={{ width: `${aero.hasModel ? aero.skinFrictionPct : 0}%` }} className="bg-sky-400" />
                  <div style={{ width: `${aero.hasModel ? aero.inducedDragPct : 0}%` }} className="bg-amber-400" />
                  <div style={{ width: `${aero.hasModel ? aero.waveDragPct : 0}%` }} className="bg-rose-500" />
                </div>
                <div className="flex justify-between text-[9px] mt-1 text-zinc-400">
                  <span className="text-sky-300">Parasite {aero.hasModel ? aero.skinFrictionPct : 0}%</span>
                  <span className="text-amber-300">Induced {aero.hasModel ? aero.inducedDragPct : 0}%</span>
                  <span className="text-rose-400">Wave {aero.hasModel ? aero.waveDragPct : 0}%</span>
                </div>
              </div>
            </div>
          </div>

          {/* coefficient cards */}
          <div className="grid grid-cols-3 sm:grid-cols-6 gap-2">
            {[
              { k: 'LIFT CL', v: dash(aero.CL), sub: aero.hasModel ? `${(aero.liftN / 1000).toFixed(2)} kN` : 'upload a model', c: 'text-sky-400' },
              { k: 'DRAG CD', v: dash(aero.CD, 4), sub: aero.hasModel ? `${(aero.dragN / 1000).toFixed(3)} kN` : '—', c: 'text-amber-300' },
              { k: 'L/D', v: dash(aero.LD, 2), sub: aero.hasModel ? `e = ${aero.oswald.toFixed(2)}` : '—', c: 'text-sky-300' },
              { k: 'PITCH CM', v: dash(aero.CM), sub: aero.hasModel ? `SM ${(aero.staticMargin * 100).toFixed(0)}% MAC` : '—', c: 'text-zinc-200' },
              { k: 'INDUCED CDi', v: dash(aero.cdInduced, 4), sub: aero.hasModel ? `CD0 ${aero.cdParasitic.toFixed(4)}` : '—', c: 'text-sky-300' },
              { k: 'WAVE CDw', v: dash(aero.cdWave, 4), sub: aero.hasModel ? (mach > aero.geom.critMach ? 'shock active' : `Mcrit ${aero.geom.critMach.toFixed(2)}`) : '—', c: 'text-rose-400' }
            ].map((card) => (
              <div key={card.k} className="bg-[#1c2026] border border-[#2c323a] rounded-xl p-2.5">
                <div className="text-[10px] font-mono text-zinc-400">{card.k}</div>
                <div className={`text-lg font-mono font-bold mt-0.5 ${card.c}`}>{card.v}</div>
                <div className="text-[10px] font-mono text-zinc-500">{card.sub}</div>
              </div>
            ))}
          </div>
        </main>

        {/* RIGHT PANEL */}
        <section className="lg:col-span-3 bg-[#1c2026] border border-[#2c323a] rounded-xl flex flex-col overflow-hidden max-h-[calc(100vh-76px)] min-h-[500px]">
          <div className="grid grid-cols-5 border-b border-[#2c323a] bg-[#16191d]/60 p-1 gap-1">
            {[
              { id: 'charts', icon: Activity, label: 'Loads' },
              { id: 'mcp', icon: Sparkles, label: 'Agent' },
              { id: 'payload', icon: Scale, label: 'Payload' },
              { id: 'validate', icon: ClipboardCheck, label: 'Validate', badge: refCases.length || null },
              { id: 'code', icon: FileCode, label: 'Run CFD' }
            ].map((tb) => (
              <button key={tb.id} onClick={() => setRightTab(tb.id)} className={`relative flex flex-col items-center justify-center gap-0.5 py-1.5 rounded-lg text-[10px] font-semibold cursor-pointer border ${rightTab === tb.id ? 'bg-sky-500/15 text-sky-300 border-sky-500/40' : 'text-zinc-400 hover:text-zinc-200 border-transparent'}`}>
                <tb.icon className="w-3.5 h-3.5" /> {tb.label}
                {tb.badge && <span className="absolute top-0.5 right-1 text-[9px] font-mono px-1 rounded-full bg-sky-500 text-zinc-950">{tb.badge}</span>}
              </button>
            ))}
          </div>

          {rightTab === 'charts' && (
            <div className="flex-1 overflow-y-auto p-3 space-y-3">
              {!aero.hasModel && <div className="text-xs text-zinc-400 p-3 border border-dashed border-[#3a414a] rounded-lg">Upload a model to compute lift curves, drag polars and load distributions.</div>}
              {aero.hasModel && (<>
                <div className="bg-[#16191d]/70 border border-[#2c323a] rounded-xl p-3">
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-xs font-bold text-zinc-200 flex items-center gap-1.5"><Gauge className="w-3.5 h-3.5 text-sky-400" /> Lift curve & L/D vs α</span>
                    <span className="text-[10px] font-mono text-rose-300">stall ≈ {aero.aStallDeg.toFixed(1)}°</span>
                  </div>
                  <div className="h-44 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={polarData} margin={{ left: -18, right: -10, top: 4 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#2c323a" />
                        <XAxis dataKey="aoa" stroke="#71717a" fontSize={10} />
                        <YAxis yAxisId="cl" stroke="#38bdf8" fontSize={10} />
                        <YAxis yAxisId="ld" orientation="right" stroke="#7dd3fc" fontSize={10} />
                        <Tooltip contentStyle={tooltipStyle} />
                        <Legend wrapperStyle={{ fontSize: 10 }} />
                        <ReferenceLine yAxisId="cl" x={Math.round(aoa)} stroke="#a1a1aa" strokeDasharray="4 4" />
                        <Line yAxisId="cl" type="monotone" dataKey="CL" stroke="#38bdf8" dot={false} strokeWidth={2} />
                        <Line yAxisId="ld" type="monotone" dataKey="LD" name="L/D" stroke="#7dd3fc" dot={false} strokeWidth={1.8} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="bg-[#16191d]/70 border border-[#2c323a] rounded-xl p-3">
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-xs font-bold text-zinc-200 flex items-center gap-1.5"><Activity className="w-3.5 h-3.5 text-sky-400" /> Drag polar CL vs CD</span>
                    <span className="text-[10px] font-mono text-sky-300">max L/D {Math.max(...polarData.map((p) => p.LD)).toFixed(1)}</span>
                  </div>
                  <div className="h-40 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={polarData} margin={{ left: -18, right: 6, top: 4 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#2c323a" />
                        <XAxis dataKey="CD" type="number" domain={[0, 'auto']} stroke="#71717a" fontSize={10} tickFormatter={(v) => v.toFixed(2)} />
                        <YAxis dataKey="CL" stroke="#71717a" fontSize={10} />
                        <Tooltip contentStyle={tooltipStyle} />
                        <ReferenceLine y={+aero.CL.toFixed(3)} stroke="#a1a1aa" strokeDasharray="4 4" />
                        <Line type="monotone" dataKey="CL" stroke="#38bdf8" dot={false} strokeWidth={2} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="bg-[#16191d]/70 border border-[#2c323a] rounded-xl p-3">
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-xs font-bold text-zinc-200 flex items-center gap-1.5"><Wind className="w-3.5 h-3.5 text-sky-400" /> Spanwise lift c·cl/c̄ & drag</span>
                    <span className="text-[10px] font-mono text-sky-400">e = {aero.oswald.toFixed(2)}</span>
                  </div>
                  <div className="h-40 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={spanwiseData} margin={{ left: -18, right: 6, top: 4 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#2c323a" />
                        <XAxis dataKey="eta" type="number" domain={[-1, 1]} stroke="#71717a" fontSize={10} />
                        <YAxis stroke="#71717a" fontSize={10} />
                        <Tooltip contentStyle={tooltipStyle} />
                        <Legend wrapperStyle={{ fontSize: 10 }} />
                        <Line type="monotone" dataKey="LocalCL" name="Your model" stroke="#38bdf8" dot={false} strokeWidth={2.2} />
                        <Line type="monotone" dataKey="EllipticalCL" name="Elliptic" stroke="#93c5fd" strokeDasharray="4 4" dot={false} strokeWidth={1.5} />
                        <Line type="monotone" dataKey="LocalCD" name="10× induced cd·c" stroke="#a1a1aa" dot={false} strokeWidth={1.6} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="bg-[#16191d]/70 border border-[#2c323a] rounded-xl p-3">
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-xs font-bold text-zinc-200 flex items-center gap-1.5"><Layers className="w-3.5 h-3.5 text-sky-400" /> Chordwise loading ΔCp(x/c)</span>
                    <span className="text-[10px] font-mono text-sky-300">η = 0.2 / 0.55 / 0.88</span>
                  </div>
                  <div className="h-40 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={chordwiseData} margin={{ left: -18, right: 6, top: 4 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#2c323a" />
                        <XAxis dataKey="xc" type="number" domain={[0, 1]} stroke="#71717a" fontSize={10} />
                        <YAxis stroke="#71717a" fontSize={10} />
                        <Tooltip contentStyle={tooltipStyle} />
                        <Legend wrapperStyle={{ fontSize: 10 }} />
                        <Line type="monotone" dataKey="Root" stroke="#bae6fd" dot={false} strokeWidth={2} />
                        <Line type="monotone" dataKey="Mid" stroke="#38bdf8" dot={false} strokeWidth={2} />
                        <Line type="monotone" dataKey="Tip" stroke="#0284c7" dot={false} strokeWidth={2} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="bg-[#16191d]/70 border border-[#2c323a] rounded-xl p-3">
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-xs font-bold text-zinc-200 flex items-center gap-1.5"><Terminal className="w-3.5 h-3.5 text-zinc-400" /> Fluent residual preview</span>
                    <span className="text-[10px] font-mono text-zinc-500">synthetic</span>
                  </div>
                  <div className="h-32 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={residualHistory} margin={{ left: -18, right: 6, top: 4 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#2c323a" />
                        <XAxis dataKey="iter" stroke="#71717a" fontSize={10} />
                        <YAxis domain={[-6.5, 0]} stroke="#71717a" fontSize={10} />
                        <ReferenceLine y={-4} stroke="#52525b" strokeDasharray="4 4" />
                        <Line type="monotone" dataKey="Continuity" stroke="#38bdf8" dot={false} strokeWidth={1.5} isAnimationActive={false} />
                        <Line type="monotone" dataKey="X-Velocity" stroke="#7dd3fc" dot={false} strokeWidth={1.5} isAnimationActive={false} />
                        <Line type="monotone" dataKey="Energy" stroke="#a1a1aa" dot={false} strokeWidth={1.5} isAnimationActive={false} />
                        <Line type="monotone" dataKey="k-omega" stroke="#0284c7" dot={false} strokeWidth={1.5} isAnimationActive={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </>)}
            </div>
          )}

          {rightTab === 'mcp' && (
            <div className="flex-1 flex flex-col overflow-hidden p-3 gap-3">
              <div className="rounded-xl border border-sky-500/30 bg-sky-500/5 p-3 space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-bold text-sky-300 flex items-center gap-1.5"><Gauge className="w-3.5 h-3.5" /> Envelope Audit</div>
                    <div className="text-[10px] text-zinc-400">5 automated checks → pass/fail scorecard + PDF</div>
                  </div>
                  <label className="text-[10px] text-zinc-400 text-right">
                    CG (% MAC)
                    <input value={auditCg} onChange={(e) => setAuditCg(e.target.value)} className="mt-0.5 w-16 block bg-[#16191d] border border-[#3a414a] rounded px-1.5 py-1 text-[11px] font-mono text-white text-right" />
                  </label>
                </div>
                <button onClick={runAudit} disabled={!an || auditState.running} className={`w-full flex items-center justify-center gap-2 py-2.5 rounded-lg font-bold text-xs cursor-pointer transition-all ${auditState.running ? 'bg-sky-500/20 text-sky-300 border border-sky-500/40' : 'bg-sky-400 text-zinc-950 hover:bg-sky-300 disabled:opacity-40 disabled:cursor-not-allowed'}`}>
                  {auditState.running ? (<><RefreshCw className="w-3.5 h-3.5 animate-spin" /> Auditing… step {Math.min(auditState.step + 1, 5)}/5</>) : (<><Play className="w-3.5 h-3.5 fill-current" /> Run Full Envelope Audit</>)}
                </button>
                <div className="text-[10px] text-zinc-500 leading-snug">
                  {an ? <>Set your real CG first: stability and crosswind results depend on it{an.ref ? ` (MAC ${(an.ref.c * metersPerUnit * 1000).toFixed(0)} mm, its LE ${((an.ref.xLEmac - an.bbox.min[0]) * metersPerUnit * 1000).toFixed(0)} mm behind the nose)` : ''}. Preliminary screening on the fast estimate, not a certification.</> : 'Upload a model to enable the audit.'}
                </div>
              </div>
              <div className="space-y-1.5">
                <div className="text-[10px] font-mono uppercase tracking-wider text-zinc-400">Quick prompts</div>
                <div className="flex flex-wrap gap-1.5">
                  {['Cruise at Mach 0.78, 11 km, AoA 2.5 deg', 'Takeoff at Mach 0.2, sea level, AoA 8 deg', 'Crosswind check: sideslip 6, Mach 0.3', 'Run an envelope audit', 'Validate against my Fluent results', 'Add a camera payload'].map((s) => (
                    <button key={s} onClick={() => handleSendPrompt(s)} className="text-[11px] bg-[#23282f] hover:bg-[#2b3139] text-sky-300 border border-[#2c323a] hover:border-sky-500/40 rounded-full px-2.5 py-1 cursor-pointer truncate max-w-full">"{s}"</button>
                  ))}
                </div>
              </div>
              <div className="flex-1 overflow-y-auto space-y-2.5 pr-1 bg-[#16191d]/60 border border-[#2c323a] rounded-lg p-3">
                {agentMessages.map((msg, idx) => (
                  <div key={idx} className={`p-2.5 rounded-lg text-xs leading-relaxed ${msg.role === 'user' ? 'bg-sky-500/15 border border-sky-500/30 text-sky-100 ml-6' : msg.kind === 'scorecard' ? (msg.audit.overall ? 'bg-emerald-950/40 border border-emerald-500/40 text-zinc-200' : 'bg-rose-950/30 border border-rose-500/40 text-zinc-200') : 'bg-[#23282f]/90 border border-[#2c323a] text-zinc-200 mr-4'}`}>
                    <div className="flex items-center justify-between text-[10px] font-mono text-zinc-400 mb-1">
                      <span className="font-bold uppercase text-sky-400">{msg.role === 'user' ? 'Engineer' : 'AeroFlow Agent'}</span>
                      <span>{msg.time}</span>
                    </div>
                    {msg.kind === 'auditProgress' ? (
                      <div className="space-y-1.5">
                        <div className="text-[11px] text-zinc-300">Running the envelope audit on <span className="font-mono text-sky-300">{cadFileName}</span> at M {msg.audit.condition.mach.toFixed(2)}, α {msg.audit.condition.aoa.toFixed(1)}°, CG {msg.audit.condition.cgPctMac}% MAC…</div>
                        {AUDIT_STEPS.map((st, k) => {
                          const step = msg.id === auditState.id ? auditState.step : AUDIT_STEPS.length;
                          const done = k < step, active = k === step && msg.id === auditState.id && auditState.running;
                          const res = msg.audit.results[k];
                          return (
                            <div key={st.id} className={`flex items-start gap-2 rounded-md px-2 py-1.5 border ${done ? (res.pass ? 'border-emerald-500/30 bg-emerald-500/5' : 'border-rose-500/30 bg-rose-500/5') : active ? 'border-amber-500/40 bg-amber-500/5' : 'border-[#2c323a]'}`}>
                              <span className="mt-0.5 shrink-0">
                                {done ? (res.pass ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <X className="w-3.5 h-3.5 text-rose-400" />) : active ? <Loader className="w-3.5 h-3.5 text-sky-300 animate-spin" /> : <span className="block w-3.5 h-3.5 rounded-full border border-[#454c56]" />}
                              </span>
                              <div className="min-w-0">
                                <div className={`text-[11px] font-semibold ${done ? 'text-zinc-100' : 'text-zinc-400'}`}>{k + 1}. {st.label}</div>
                                {done && <div className="text-[10px] font-mono text-sky-300">{res.value}</div>}
                                {active && <div className="text-[10px] font-mono text-sky-300">calling {st.tool}…</div>}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    ) : msg.kind === 'scorecard' ? (
                      <div className="space-y-2">
                        <div className="flex items-center justify-between">
                          <span className={`text-sm font-bold ${msg.audit.overall ? 'text-emerald-300' : 'text-rose-300'}`}>
                            {msg.audit.overall ? 'ALL CHECKS PASSED' : 'ATTENTION REQUIRED'}
                          </span>
                          <span className="text-[11px] font-mono text-zinc-300">{msg.audit.passed}/{msg.audit.total} PASS</span>
                        </div>
                        <div className="text-[10px] font-mono text-zinc-400">Engineering Scorecard · {msg.cadFileName} · M {msg.audit.condition.mach.toFixed(2)} · α {msg.audit.condition.aoa.toFixed(1)}° · {Math.round(msg.audit.condition.altitude).toLocaleString()} m · CG {msg.audit.condition.cgPctMac}% MAC</div>
                        <div className="rounded-md border border-[#2c323a] overflow-hidden">
                          {msg.audit.results.map((r, k) => (
                            <div key={r.id} className={`px-2 py-1.5 ${k ? 'border-t border-[#2c323a]' : ''}`}>
                              <div className="flex items-center justify-between gap-2">
                                <span className="text-[11px] font-semibold text-zinc-100">{k + 1}. {r.title}</span>
                                <span className={`shrink-0 text-[10px] font-mono font-bold px-1.5 py-0.5 rounded ${r.pass ? 'bg-emerald-500/20 text-emerald-300' : 'bg-rose-500/20 text-rose-300'}`}>{r.pass ? 'PASS' : 'FAIL'}</span>
                              </div>
                              <div className="text-[10px] font-mono text-sky-300">{r.value}</div>
                              <div className="text-[10px] text-zinc-500">Criterion: {r.criterion}</div>
                              {!r.pass && <div className="text-[10px] text-rose-200">→ {r.details[0]}</div>}
                              {r.pass && r.id === 'stability' && <div className="text-[10px] text-zinc-400">→ {r.details[1]}</div>}
                            </div>
                          ))}
                        </div>
                        <button onClick={() => downloadAuditPdf(msg.audit, msg.cadFileName)} disabled={auditPdfBusy} className="w-full flex items-center justify-center gap-2 py-2 rounded-lg bg-sky-500 hover:bg-sky-400 text-zinc-950 font-bold text-xs cursor-pointer disabled:opacity-50">
                          <Download className="w-3.5 h-3.5" /> {auditPdfBusy ? 'Building PDF…' : 'Download Audit PDF'}
                        </button>
                        <div className="text-[10px] text-zinc-500">Preliminary design screening from the vortex-lattice + empirical model, not a certification. Verify failed or marginal items in Fluent (Run CFD tab).</div>
                      </div>
                    ) : (
                      <div>{msg.text}</div>
                    )}
                  </div>
                ))}
                <div ref={chatEndRef} />
              </div>
              <form onSubmit={(e) => { e.preventDefault(); handleSendPrompt(); }} className="flex gap-2">
                <input type="text" value={chatInput} onChange={(e) => setChatInput(e.target.value)} placeholder="e.g. 'Mach 0.85 at 11 km, AoA 4'" className="flex-1 bg-[#16191d] border border-[#2c323a] rounded-lg px-3 py-2 text-xs text-white placeholder-zinc-500 focus:border-sky-400 outline-none" />
                <button type="submit" className="px-3.5 py-2 rounded-lg bg-sky-500 hover:bg-sky-400 text-zinc-950 font-semibold text-xs flex items-center gap-1.5 cursor-pointer"><Send className="w-3.5 h-3.5" /> Send</button>
              </form>
              <div className="h-40 bg-[#141619] border border-[#2c323a] rounded-lg p-2.5 flex flex-col overflow-hidden">
                <div className="flex items-center justify-between text-[10px] font-mono text-zinc-400 pb-1.5 border-b border-[#2c323a]">
                  <span className="flex items-center gap-1.5 text-sky-400"><Terminal className="w-3 h-3" /> MCP JSON-RPC 2.0 TOOL CALLS</span>
                  <span className="text-sky-400">ansys-fluent-mcp</span>
                </div>
                <div className="flex-1 overflow-y-auto font-mono text-[11px] text-zinc-300 pt-1.5 space-y-2">
                  {rpcHistory.map((item, i) => (
                    <div key={i} className="border-l-2 border-sky-500/60 pl-2">
                      <div className="text-[10px] text-sky-400">[{item.timestamp}] → {item.method}</div>
                      <pre className="text-[10px] text-zinc-400 overflow-x-auto">{JSON.stringify(item.params, null, 2)}</pre>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}

          {rightTab === 'payload' && (
            <div className="flex-1 overflow-y-auto p-3 space-y-3">
              <div className="rounded-xl border border-sky-500/30 bg-sky-500/5 p-3">
                <div className="text-xs font-bold text-sky-300 flex items-center gap-1.5"><Scale className="w-3.5 h-3.5" /> Payload & CG simulator</div>
                <div className="text-[10px] text-zinc-400 mt-0.5 leading-snug">Place cameras, turrets or batteries on the airframe and see the CG, static margin, payload drag and trim update live. Markers show in the 3D view: white = CG, blue ring = neutral point.</div>
              </div>
              {!massBalance ? (
                <div className="text-xs text-zinc-400 p-3 border border-dashed border-[#3a414a] rounded-lg">Upload a model (or load a sample) to use the payload simulator.</div>
              ) : (<>
                <div className="bg-[#16191d]/70 border border-[#2c323a] rounded-xl p-3 space-y-2">
                  <div className="text-[11px] font-bold text-zinc-200">Airframe without payload</div>
                  <div className="grid grid-cols-2 gap-2">
                    <label className="text-[10px] text-zinc-400">Mass (kg)
                      <input value={massCfg.emptyMassKg} onChange={(e) => setMassCfg({ ...massCfg, emptyMassKg: e.target.value })} placeholder={defaultMassKg.toFixed(2)} className="mt-1 w-full bg-[#23282f] border border-[#2c323a] rounded px-2 py-1 text-[11px] font-mono text-white placeholder-zinc-500" />
                    </label>
                    <label className="text-[10px] text-zinc-400">CG (mm behind nose)
                      <input value={massCfg.emptyCgMm} onChange={(e) => setMassCfg({ ...massCfg, emptyCgMm: e.target.value })} placeholder={defaultCgMm.toFixed(0)} className="mt-1 w-full bg-[#23282f] border border-[#2c323a] rounded px-2 py-1 text-[11px] font-mono text-white placeholder-zinc-500" />
                    </label>
                  </div>
                  <div className="text-[10px] text-zinc-500 leading-snug">
                    {massCfg.emptyMassKg === '' && <>Blank mass = the weight the current lift supports ({defaultMassKg.toFixed(2)} kg). </>}
                    {massCfg.emptyCgMm === '' && <>Blank CG = the audit CG ({parseFloat(auditCg) || 15}% MAC). </>}
                    MAC {macMm.toFixed(0)} mm, its leading edge {xLEmacMm.toFixed(0)} mm behind the nose; airframe length {lengthMm.toFixed(0)} mm.
                  </div>
                </div>

                <div className="bg-[#16191d]/70 border border-[#2c323a] rounded-xl p-3 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-bold text-zinc-200">Payload items</span>
                    <span className="text-[10px] font-mono text-zinc-500">x = mm behind nose · CdA = drag area</span>
                  </div>
                  {payload.length === 0 && <div className="text-[10px] text-zinc-500">No payload yet. Add one below, then click its crosshair and click on the airframe to place it.</div>}
                  {payload.map((p) => (
                    <div key={p.id} className={`rounded-lg border p-2 space-y-1.5 ${placingId === p.id ? 'border-amber-500/60 bg-amber-500/5' : 'border-[#2c323a] bg-[#1c2026]'}`}>
                      <div className="flex items-center gap-1.5">
                        <input type="checkbox" checked={p.on} onChange={(e) => updatePayload(p.id, { on: e.target.checked })} className="accent-sky-400 cursor-pointer" />
                        <input value={p.name} onChange={(e) => updatePayload(p.id, { name: e.target.value })} className="flex-1 min-w-0 bg-transparent border-b border-[#2c323a] text-[11px] text-zinc-100 px-1 py-0.5 outline-none focus:border-sky-400" />
                        <button onClick={() => setPlacingId(placingId === p.id ? null : p.id)} title="Place on the airframe (click the model)" className={`p-1 rounded border cursor-pointer ${placingId === p.id ? 'bg-amber-500/20 border-amber-500/50 text-amber-300' : 'bg-[#23282f] border-[#3a414a] text-sky-300 hover:text-sky-200'}`}><Crosshair className="w-3.5 h-3.5" /></button>
                        <button onClick={() => { setPayload((prev) => prev.filter((q) => q.id !== p.id)); if (placingId === p.id) setPlacingId(null); }} title="Remove" className="p-1 rounded bg-[#23282f] border border-[#3a414a] text-zinc-400 hover:text-rose-300 cursor-pointer"><Trash2 className="w-3.5 h-3.5" /></button>
                      </div>
                      <div className="grid grid-cols-3 gap-1.5">
                        {[['massKg', 'kg'], ['xMm', 'x mm'], ['cdaCm2', 'CdA cm²']].map(([k, lbl]) => (
                          <label key={k} className="text-[9px] text-zinc-500">{lbl}
                            <input value={p[k]} onChange={(e) => updatePayload(p.id, { [k]: e.target.value, ...(k === 'xMm' ? { pos: null } : {}) })} className="mt-0.5 w-full bg-[#23282f] border border-[#2c323a] rounded px-1.5 py-1 text-[11px] font-mono text-white" />
                          </label>
                        ))}
                      </div>
                    </div>
                  ))}
                  <div className="flex gap-1.5">
                    <select value={presetPick} onChange={(e) => setPresetPick(parseInt(e.target.value, 10))} className="flex-1 bg-[#23282f] border border-[#2c323a] rounded px-2 py-1.5 text-[11px] text-white">
                      {PAYLOAD_PRESETS.map((pr, i) => <option key={pr.name} value={i}>{pr.name} · {pr.massKg} kg · {pr.cdaCm2} cm²</option>)}
                    </select>
                    <button onClick={() => { const id = addPayloadItem(PAYLOAD_PRESETS[presetPick]); setPlacingId(id); }} className="px-2.5 py-1.5 rounded bg-sky-500/15 hover:bg-sky-500/25 border border-sky-500/40 text-sky-300 text-[11px] font-semibold flex items-center gap-1 cursor-pointer"><Plus className="w-3.5 h-3.5" /> Add & place</button>
                  </div>
                  <div className="text-[9px] text-zinc-500">Preset masses and drag areas are typical values; replace them with your hardware's.</div>
                </div>

                {(() => {
                  const mb = massBalance;
                  const smCls = mb.SM < 0 ? 'text-rose-400' : mb.SM < 5 || mb.SM > 30 ? 'text-amber-300' : 'text-emerald-400';
                  const lo = Math.min(-10, Math.floor(mb.cgPct / 10) * 10, Math.floor(mb.cg0Pct / 10) * 10), hi = Math.max(70, Math.ceil(mb.npPct / 10) * 10 + 10);
                  const at = (v) => `${Math.max(0, Math.min(100, ((v - lo) / (hi - lo)) * 100))}%`;
                  const tr = mb.trim;
                  const dir = tr && Number.isFinite(tr.deltaDeg) ? (tr.deltaDeg < 0 ? 'up (trailing edge up)' : 'down (trailing edge down)') : '';
                  return (
                    <div className="bg-[#16191d]/70 border border-[#2c323a] rounded-xl p-3 space-y-2.5">
                      <div className="flex items-center justify-between">
                        <span className="text-[11px] font-bold text-zinc-200">Balance at M {mach.toFixed(2)} · {aero.velocity.toFixed(1)} m/s · {altitude.toLocaleString()} m</span>
                      </div>
                      <div>
                        <div className="relative h-7 rounded bg-[#23282f] border border-[#2c323a] overflow-hidden">
                          <div className="absolute top-0 bottom-0 bg-emerald-500/15 border-x border-emerald-500/30" style={{ left: at(mb.npPct - 30), width: `calc(${at(mb.npPct - 5)} - ${at(mb.npPct - 30)})` }} />
                          <div className="absolute top-0 bottom-0 bg-zinc-500/20" style={{ left: at(0), width: `calc(${at(100)} - ${at(0)})` }} />
                          <div className="absolute top-0 bottom-0 w-px bg-zinc-500" style={{ left: at(mb.cg0Pct) }} title="CG without payload" />
                          <div className="absolute top-0 bottom-0 w-0.5 bg-white" style={{ left: at(mb.cgPct) }} />
                          <div className="absolute top-0 bottom-0 w-0.5 bg-sky-400" style={{ left: at(mb.npPct) }} />
                        </div>
                        <div className="flex justify-between text-[9px] font-mono text-zinc-500 mt-0.5"><span>{lo}% MAC</span><span className="text-zinc-400">gray = MAC 0–100% · green = 5–30% margin band</span><span>{hi}%</span></div>
                      </div>
                      <div className="grid grid-cols-2 gap-1.5">
                        {[
                          ['Total mass', `${mb.M.toFixed(2)} kg`, `payload ${(mb.M - mb.m0).toFixed(2)} kg`],
                          ['CG', `${mb.cgPct.toFixed(1)}% MAC`, `${mb.xcgMm.toFixed(0)} mm · ${mb.cgPct - mb.cg0Pct >= 0 ? '+' : ''}${(mb.cgPct - mb.cg0Pct).toFixed(1)}% from payload`],
                          ['Static margin', `${mb.SM.toFixed(1)}% MAC`, `NP ${mb.npPct.toFixed(1)}% MAC (${mb.xNpMm.toFixed(0)} mm) · was ${mb.SM0.toFixed(1)}%`, smCls],
                          ['Payload drag', `+${mb.dCDcounts.toFixed(1)} counts`, `ΔCD ${mb.dCD.toFixed(5)} on S_ref ${aero.Sref.toFixed(3)} m²`],
                          ['Level flight', tr ? `α ${tr.aoa.toFixed(1)}° · CL ${mb.CLreq.toFixed(3)}` : `CL ${mb.CLreq.toFixed(2)} needed`, `stall ${mb.Vstall.toFixed(1)} m/s (was ${mb.Vstall0.toFixed(1)})`, tr ? '' : 'text-rose-400'],
                          ['L/D at this weight', mb.LD ? mb.LD.toFixed(1) : '—', mb.LD && mb.LD0 ? `${mb.LDclean.toFixed(1)} without payload drag · ${mb.LD0.toFixed(1)} empty` : ''],
                          ['ΔCm to trim', tr ? `${tr.CMcg >= 0 ? '+' : ''}${tr.CMcg.toFixed(4)}` : '—', tr ? (tr.CMcg >= 0 ? 'nose-up moment to cancel' : 'nose-down moment to cancel') : ''],
                          [mb.flap.control === 'elevator' ? 'Elevator to trim' : 'Elevons to trim', tr && Number.isFinite(tr.deltaDeg) ? `${Math.abs(tr.deltaDeg).toFixed(1)}° ${tr.deltaDeg < 0 ? 'up' : 'down'}` : '—', tr ? `${dir}; Cmδ ${tr.Cmd.toFixed(4)}/deg` : '', tr && Math.abs(tr.deltaDeg) > 15 ? 'text-amber-300' : '']
                        ].map(([k, v, sub, cls]) => (
                          <div key={k} className="bg-[#1c2026] border border-[#2c323a] rounded-lg p-2">
                            <div className="text-[10px] text-zinc-400">{k}</div>
                            <div className={`text-[13px] font-mono font-bold ${cls || 'text-sky-300'}`}>{v}</div>
                            <div className="text-[9px] text-zinc-500 leading-snug">{sub}</div>
                          </div>
                        ))}
                      </div>
                      {mb.warnings.map((w, i) => (
                        <div key={i} className={`text-[10px] rounded p-1.5 flex gap-1.5 border ${w.level === 'bad' ? 'bg-rose-500/10 border-rose-500/40 text-rose-200' : 'bg-amber-500/10 border-amber-500/40 text-amber-200'}`}>
                          <AlertCircle className="w-3.5 h-3.5 shrink-0" /> {w.text}
                        </div>
                      ))}
                      <div className="grid grid-cols-3 gap-1.5 pt-1 border-t border-[#2c323a]">
                        <label className="text-[9px] text-zinc-500">Control surface
                          <select value={massCfg.control} onChange={(e) => setMassCfg({ ...massCfg, control: e.target.value })} className="mt-0.5 w-full bg-[#23282f] border border-[#2c323a] rounded px-1 py-1 text-[10px] text-white">
                            <option value="auto">Auto ({controlType === 'elevator' ? 'elevator' : 'elevons'})</option>
                            <option value="elevon">Elevons (tailless)</option>
                            <option value="elevator">Elevator (tail)</option>
                          </select>
                        </label>
                        <label className="text-[9px] text-zinc-500">Chord % of {controlType === 'elevator' ? 'tail' : 'wing'}
                          <input value={massCfg.flapChordPct} onChange={(e) => setMassCfg({ ...massCfg, flapChordPct: e.target.value })} placeholder={controlType === 'elevator' ? '35' : '20'} className="mt-0.5 w-full bg-[#23282f] border border-[#2c323a] rounded px-1.5 py-1 text-[11px] font-mono text-white placeholder-zinc-500" />
                        </label>
                        {controlType === 'elevator' ? (
                          <label className="text-[9px] text-zinc-500">Tail volume V_H
                            <input value={massCfg.tailVolume} onChange={(e) => setMassCfg({ ...massCfg, tailVolume: e.target.value })} className="mt-0.5 w-full bg-[#23282f] border border-[#2c323a] rounded px-1.5 py-1 text-[11px] font-mono text-white" />
                          </label>
                        ) : (
                          <label className="text-[9px] text-zinc-500">Span % with elevons
                            <input value={massCfg.flapSpanPct} onChange={(e) => setMassCfg({ ...massCfg, flapSpanPct: e.target.value })} className="mt-0.5 w-full bg-[#23282f] border border-[#2c323a] rounded px-1.5 py-1 text-[11px] font-mono text-white" />
                          </label>
                        )}
                      </div>
                      <button onClick={useCgInAudit} disabled={auditState.running} className="w-full flex items-center justify-center gap-2 py-2 rounded-lg bg-sky-400 hover:bg-sky-300 text-zinc-950 font-bold text-xs cursor-pointer disabled:opacity-50">
                        <Gauge className="w-3.5 h-3.5" /> Run the Envelope Audit at this CG ({mb.cgPct.toFixed(1)}% MAC)
                      </button>
                      <div className="text-[9px] text-zinc-500 leading-snug">Longitudinal balance only (CG along the length). Trim deflection uses thin-airfoil flap theory: {controlType === 'elevator' ? 'Cmδ = −a_t·τ·η·V_H for a tail elevator' : 'elevons on the MAC strip; outboard elevons on a swept wing have more arm, so the real deflection is usually smaller'}. Payload drag = Σ CdA / S_ref. Weight changes the lift needed, so α and drag follow the current speed.</div>
                    </div>
                  );
                })()}
              </>)}
            </div>
          )}

          {rightTab === 'validate' && (
            <div className="flex-1 overflow-y-auto p-3 space-y-3">
              <div className="rounded-xl border border-sky-500/30 bg-sky-500/5 p-3 space-y-2">
                <div className="text-xs font-bold text-sky-300 flex items-center gap-1.5"><ClipboardCheck className="w-3.5 h-3.5" /> Validate against RANS, wind tunnel or flight test</div>
                <div className="text-[10px] text-zinc-400 leading-snug">Each reference point is re-run through this app's estimate at its own Mach, α, altitude and reference area, then compared. Export the comparison as JSON, CSV or a PDF report.</div>
                <div className="grid grid-cols-3 gap-1.5">
                  <button onClick={() => refFileRef.current?.click()} disabled={!an} className="flex items-center justify-center gap-1 py-1.5 rounded-lg bg-sky-400 hover:bg-sky-300 text-zinc-950 font-bold text-[11px] cursor-pointer disabled:opacity-40"><Upload className="w-3.5 h-3.5" /> Import file</button>
                  <button onClick={() => { setPasteOpen(!pasteOpen); setManualOpen(false); }} disabled={!an} className={`py-1.5 rounded-lg text-[11px] font-semibold border cursor-pointer disabled:opacity-40 ${pasteOpen ? 'bg-sky-500/20 border-sky-400 text-sky-200' : 'bg-[#23282f] border-[#3a414a] text-sky-300 hover:bg-[#2b3139]'}`}>Paste result</button>
                  <button onClick={() => { setManualOpen(!manualOpen); setPasteOpen(false); }} disabled={!an} className={`py-1.5 rounded-lg text-[11px] font-semibold border cursor-pointer disabled:opacity-40 ${manualOpen ? 'bg-sky-500/20 border-sky-400 text-sky-200' : 'bg-[#23282f] border-[#3a414a] text-sky-300 hover:bg-[#2b3139]'}`}>Add point</button>
                </div>
                <input ref={refFileRef} type="file" multiple accept=".json,.csv,.tsv,.txt" className="hidden" onChange={(e) => { importRefFiles(e.target.files); e.target.value = ''; }} />
                {!an && <div className="text-[10px] text-zinc-500">Upload the same model the reference data was produced for.</div>}
              </div>

              {pasteOpen && (
                <div className="bg-[#16191d]/70 border border-[#2c323a] rounded-xl p-3 space-y-2">
                  <div className="text-[10px] text-zinc-400">Paste the dictionary the script printed in the terminal ({'{'}'status': 'CONVERGED', 'CL': …{'}'}), a results JSON, or CSV rows with a header.</div>
                  <textarea value={pasteText} onChange={(e) => setPasteText(e.target.value)} rows={5} placeholder="{'status': 'CONVERGED', ... 'CL': 0.29, 'CD': 0.021, ...}" className="w-full bg-[#141619] border border-[#2c323a] rounded-lg p-2 text-[10px] font-mono text-zinc-200 placeholder-zinc-600 outline-none focus:border-sky-400" />
                  <button onClick={importPasted} disabled={!pasteText.trim()} className="w-full py-1.5 rounded-lg bg-sky-500 hover:bg-sky-400 text-zinc-950 font-bold text-[11px] cursor-pointer disabled:opacity-40">Import</button>
                </div>
              )}

              {manualOpen && (
                <div className="bg-[#16191d]/70 border border-[#2c323a] rounded-xl p-3 space-y-2">
                  <div className="grid grid-cols-2 gap-1.5">
                    <label className="text-[9px] text-zinc-500">Source
                      <select value={manual.source} onChange={(e) => setManual({ ...manual, source: e.target.value })} className="mt-0.5 w-full bg-[#23282f] border border-[#2c323a] rounded px-1.5 py-1 text-[11px] text-white">
                        {REF_SOURCES.map((s) => <option key={s} value={s}>{s}</option>)}
                      </select>
                    </label>
                    <label className="text-[9px] text-zinc-500">Label
                      <input value={manual.label} onChange={(e) => setManual({ ...manual, label: e.target.value })} placeholder="run 12" className="mt-0.5 w-full bg-[#23282f] border border-[#2c323a] rounded px-1.5 py-1 text-[11px] text-white placeholder-zinc-600" />
                    </label>
                  </div>
                  <div className="grid grid-cols-4 gap-1.5">
                    {[['mach', 'Mach'], ['airspeed', 'or V m/s'], ['aoa', 'α °'], ['alt', 'Alt m'], ['CL', 'CL'], ['CD', 'CD'], ['CM', 'CM (¼ MAC)']].map(([k, lbl]) => (
                      <label key={k} className="text-[9px] text-zinc-500">{lbl}
                        <input value={manual[k]} onChange={(e) => setManual({ ...manual, [k]: e.target.value })} placeholder={k === 'alt' ? String(altitude) : k === 'mach' ? mach.toFixed(2) : ''} className="mt-0.5 w-full bg-[#23282f] border border-[#2c323a] rounded px-1.5 py-1 text-[11px] font-mono text-white placeholder-zinc-600" />
                      </label>
                    ))}
                    <button onClick={addManualCase} className="self-end py-1 rounded bg-sky-500 hover:bg-sky-400 text-zinc-950 font-bold text-[11px] cursor-pointer flex items-center justify-center gap-1"><Plus className="w-3.5 h-3.5" /> Add</button>
                  </div>
                </div>
              )}

              {valMsg && (
                <div className={`text-[10px] rounded-lg p-2 flex gap-1.5 border ${valMsg.kind === 'ok' ? 'bg-emerald-500/10 border-emerald-500/40 text-emerald-200' : valMsg.kind === 'warn' ? 'bg-amber-500/10 border-amber-500/40 text-amber-200' : 'bg-rose-500/10 border-rose-500/40 text-rose-200'}`}>
                  <AlertCircle className="w-3.5 h-3.5 shrink-0" /> <span>{valMsg.text}</span>
                  <button onClick={() => setValMsg(null)} className="ml-auto shrink-0 cursor-pointer opacity-70 hover:opacity-100"><X className="w-3 h-3" /></button>
                </div>
              )}

              {!validation && an && (
                <div className="bg-[#16191d]/70 border border-dashed border-[#3a414a] rounded-xl p-3 text-[10px] text-zinc-400 space-y-1.5 leading-snug">
                  <div className="text-[11px] font-semibold text-zinc-200">Three ways to add reference data</div>
                  <div><span className="text-sky-300 font-semibold">Fluent:</span> the Run CFD script writes <span className="font-mono text-sky-300">{cadFileName.replace(/\.[^.]+$/, '')}_AeroFlow_Results.json</span> next to your STL. Import it (several at once for an α sweep). Older runs: paste the printed dictionary.</div>
                  <div><span className="text-sky-300 font-semibold">Wind tunnel / flight test:</span> a CSV with columns source, label, mach or airspeed_ms, alpha_deg, altitude_m, CL, CD, CM. <button onClick={() => downloadBlob(new Blob([REF_CSV_TEMPLATE], { type: 'text/csv' }), 'AeroFlow_reference_template.csv')} className="text-sky-300 underline cursor-pointer">Download a template</button>.</div>
                  <div><span className="text-sky-300 font-semibold">Single point:</span> Add point.</div>
                  <div className="text-zinc-500">Tip: three or more α at one Mach also compares the lift-curve slope and pitch stability, which is a fairer test than one point.</div>
                </div>
              )}

              {validation && (() => {
                const v = validation, S = v.summary, R = v.runtime;
                const gcls = { good: 'text-emerald-400', fair: 'text-amber-300', poor: 'text-rose-400' };
                const gradeMae = (st, band) => (st ? gcls[st.mae <= band.good ? 'good' : st.mae <= band.fair ? 'fair' : 'poor'] : 'text-zinc-400');
                const srcColor = { 'Fluent RANS': '#f87171', 'Other CFD': '#a78bfa', 'Wind tunnel': '#34d399', 'Flight test': '#fbbf24' };
                const sources = [...new Set(v.rows.map((r) => r.c.source))];
                const curve = v.curves[0];
                const pc = (x) => (x === null ? '—' : `${x >= 0 ? '+' : ''}${x.toFixed(1)}%`);
                return (<>
                  <div className="grid grid-cols-2 gap-1.5">
                    {[
                      ['CL error', S.pCL ? `${S.pCL.mae.toFixed(1)}%` : '—', S.pCL ? `mean |Δ| · bias ${pc(S.pCL.bias)}` : '', gradeMae(S.pCL, AGREEMENT_BANDS.CL)],
                      ['CD error', S.pCD ? `${S.pCD.mae.toFixed(1)}%` : '—', S.dCD ? `bias ${(S.dCD.bias * 1e4 >= 0 ? '+' : '')}${(S.dCD.bias * 1e4).toFixed(0)} counts` : '', gradeMae(S.pCD, AGREEMENT_BANDS.CD)],
                      ['L/D error', S.pLD ? `${S.pLD.mae.toFixed(1)}%` : '—', S.pLD ? `bias ${pc(S.pLD.bias)}` : '', gradeMae(S.pLD, AGREEMENT_BANDS.LD)],
                      ['Runtime', R.perConditionMs !== null ? `${R.perConditionMs.toFixed(R.perConditionMs < 1 ? 2 : 0)} ms` : '—', R.speedupIncludingSetup ? `${Math.round(R.speedupIncludingSetup).toLocaleString()}× faster than the reference, incl. ${R.geometrySetupMs} ms setup` : `+ ${R.geometrySetupMs} ms one-time setup; no reference wall time`, 'text-sky-300']
                    ].map(([k, val, sub, cls]) => (
                      <div key={k} className="bg-[#16191d]/70 border border-[#2c323a] rounded-lg p-2">
                        <div className="text-[10px] text-zinc-400">{k}</div>
                        <div className={`text-base font-mono font-bold ${cls}`}>{val}</div>
                        <div className="text-[9px] text-zinc-500 leading-snug">{sub}</div>
                      </div>
                    ))}
                  </div>

                  {curve && (
                    <div className="bg-[#16191d]/70 border border-[#2c323a] rounded-xl p-3">
                      <div className="flex items-center justify-between mb-2">
                        <span className="text-xs font-bold text-zinc-200">CL vs α: estimate vs reference</span>
                        <span className="text-[10px] font-mono text-zinc-500">line = estimate at M {curve.mach.toFixed(2)}</span>
                      </div>
                      <div className="h-44 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                          <ComposedChart data={curve.polar} margin={{ left: -18, right: 6, top: 4 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#2c323a" />
                            <XAxis dataKey="aoa" type="number" domain={['dataMin', 'dataMax']} stroke="#71717a" fontSize={10} />
                            <YAxis stroke="#71717a" fontSize={10} />
                            <Tooltip contentStyle={tooltipStyle} />
                            <Legend wrapperStyle={{ fontSize: 10 }} />
                            <Line dataKey="CL" name="Estimate" stroke="#38bdf8" dot={false} strokeWidth={2} isAnimationActive={false} />
                            {sources.map((src) => (
                              <Scatter key={src} name={src} data={v.rows.filter((r) => r.c.source === src && r.c.CL !== null).map((r) => ({ aoa: r.c.aoa, CL: r.c.CL }))} dataKey="CL" fill={srcColor[src] || '#e4e4e7'} isAnimationActive={false} />
                            ))}
                          </ComposedChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  )}

                  {v.slopes.length > 0 && (
                    <div className="bg-[#16191d]/70 border border-[#2c323a] rounded-xl p-3 space-y-1">
                      <div className="text-xs font-bold text-zinc-200">Slopes & stability</div>
                      {v.slopes.map((sl, i) => (
                        <div key={i} className="text-[10px] font-mono text-zinc-300">
                          {sl.source} · M {sl.mach.toFixed(2)} · {sl.n} pts: CLα {sl.CLa.ref.toFixed(4)} ref / {sl.CLa.est.toFixed(4)} est per deg
                          <span className={gcls[gradeOf(sl.CLa.pct, AGREEMENT_BANDS.CL)]}> ({pc(sl.CLa.pct)})</span>
                          {sl.CMa && <> · CMα {sl.CMa.ref.toFixed(4)} / {sl.CMa.est.toFixed(4)}</>}
                        </div>
                      ))}
                    </div>
                  )}

                  <div className="bg-[#16191d]/70 border border-[#2c323a] rounded-xl overflow-hidden">
                    <div className="grid grid-cols-[1fr_auto_auto_auto] gap-x-2 px-2 py-1.5 text-[9px] font-mono uppercase text-zinc-500 border-b border-[#2c323a]">
                      <span>Case</span><span className="text-right">CL ref → est</span><span className="text-right">CD ref → est</span><span />
                    </div>
                    {v.rows.map((r) => (
                      <div key={r.c.id} className="grid grid-cols-[1fr_auto_auto_auto] gap-x-2 items-center px-2 py-1.5 border-b border-[#2c323a] last:border-0">
                        <div className="min-w-0">
                          <div className="text-[10px] text-zinc-200 truncate flex items-center gap-1">
                            <span className="w-2 h-2 rounded-full shrink-0" style={{ background: srcColor[r.c.source] || '#e4e4e7' }} />
                            {r.c.source}{r.c.label ? ` · ${r.c.label}` : ''}{r.flags.length ? <span className="text-amber-300" title={r.flags.join('\n')}> *</span> : null}
                          </div>
                          <div className="text-[9px] font-mono text-zinc-500">M {r.c.mach.toFixed(3)} · α {r.c.aoa.toFixed(1)}° · {Math.round(r.c.alt)} m</div>
                        </div>
                        <div className="text-right text-[10px] font-mono">
                          <div className="text-zinc-300">{r.c.CL === null ? '—' : r.c.CL.toFixed(3)} → {r.vlm.CL.toFixed(3)}</div>
                          <div className={r.grade.CL ? gcls[r.grade.CL] : 'text-zinc-500'}>{pc(r.pCL)}</div>
                        </div>
                        <div className="text-right text-[10px] font-mono">
                          <div className="text-zinc-300">{r.c.CD === null ? '—' : r.c.CD.toFixed(4)} → {r.vlm.CD.toFixed(4)}</div>
                          <div className={r.grade.CD ? gcls[r.grade.CD] : 'text-zinc-500'}>{pc(r.pCD)}</div>
                        </div>
                        <button onClick={() => setRefCases((prev) => prev.filter((c) => c.id !== r.c.id))} title="Remove" className="p-1 text-zinc-500 hover:text-rose-300 cursor-pointer"><Trash2 className="w-3 h-3" /></button>
                      </div>
                    ))}
                  </div>
                  {v.rows.some((r) => r.flags.length) && (
                    <div className="text-[10px] text-amber-200/90 space-y-0.5">
                      {v.rows.map((r, i) => r.flags.map((fl, k) => <div key={`${i}-${k}`}>* Case {i + 1}: {fl}</div>))}
                    </div>
                  )}

                  <div className="grid grid-cols-3 gap-1.5">
                    <button onClick={() => exportValidation('pdf')} disabled={valPdfBusy} className="flex items-center justify-center gap-1 py-2 rounded-lg bg-sky-400 hover:bg-sky-300 text-zinc-950 font-bold text-[11px] cursor-pointer disabled:opacity-50"><FileText className="w-3.5 h-3.5" /> {valPdfBusy ? 'Building…' : 'PDF report'}</button>
                    <button onClick={() => exportValidation('csv')} className="flex items-center justify-center gap-1 py-2 rounded-lg bg-[#2b3139] hover:bg-[#353c45] border border-[#3a414a] text-zinc-200 text-[11px] font-mono cursor-pointer"><Download className="w-3.5 h-3.5" /> CSV</button>
                    <button onClick={() => exportValidation('json')} className="flex items-center justify-center gap-1 py-2 rounded-lg bg-[#2b3139] hover:bg-[#353c45] border border-[#3a414a] text-zinc-200 text-[11px] font-mono cursor-pointer"><Download className="w-3.5 h-3.5" /> JSON</button>
                  </div>
                  <div className="flex items-center justify-between text-[9px] text-zinc-500">
                    <span>Bands: CL ±{AGREEMENT_BANDS.CL.good}/{AGREEMENT_BANDS.CL.fair}%, CD & L/D ±{AGREEMENT_BANDS.CD.good}/{AGREEMENT_BANDS.CD.fair}% (good/fair). Fluent CM compared about the bounding-box centre.</span>
                    <button onClick={() => { setRefCases([]); setValMsg(null); }} className="shrink-0 ml-2 text-zinc-400 hover:text-rose-300 underline cursor-pointer">Clear all</button>
                  </div>
                </>);
              })()}
            </div>
          )}

          {rightTab === 'code' && (
            <div className="flex-1 flex flex-col overflow-hidden p-3 gap-2.5">
              {/* RUN IT: step-by-step terminal instructions */}
              <div className="bg-sky-500/5 border border-sky-500/30 rounded-xl p-3 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-sky-300 flex items-center gap-1.5"><Terminal className="w-3.5 h-3.5" /> Run it on your machine</span>
                  <span className="text-[10px] font-mono text-zinc-400">needs Ansys Fluent installed</span>
                </div>
                <ol className="text-[11px] text-zinc-300 space-y-1.5 list-decimal list-inside">
                  <li>Save the script below as <span className="font-mono text-sky-300">aero_mcp_server.py</span> in the same folder as <span className="font-mono text-sky-300">{cadFileName}</span>.</li>
                  <li>Install the Python packages once:</li>
                </ol>
                <div className="flex items-center gap-2 bg-[#141619] border border-[#2c323a] rounded-lg px-2.5 py-1.5">
                  <code className="flex-1 text-[11px] font-mono text-zinc-200 overflow-x-auto whitespace-nowrap">{PIP_COMMAND}</code>
                  <button onClick={() => copyText(PIP_COMMAND, 'pip')} className="shrink-0 text-[10px] font-mono text-sky-300 hover:text-sky-200 cursor-pointer flex items-center gap-1">
                    {copiedKey === 'pip' ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                  </button>
                </div>
                <ol start={3} className="text-[11px] text-zinc-300 list-decimal list-inside">
                  <li>Open a terminal in that folder and run:</li>
                </ol>
                <div className="flex items-center gap-2 bg-[#141619] border border-sky-500/40 rounded-lg px-2.5 py-2">
                  <code className="flex-1 text-[11px] font-mono text-sky-200 overflow-x-auto whitespace-nowrap">{runCommand}</code>
                  <button onClick={() => copyText(runCommand, 'cmd')} className="shrink-0 px-2 py-1 rounded bg-sky-500/15 border border-sky-500/40 text-[10px] font-mono text-sky-300 hover:bg-sky-500/25 cursor-pointer flex items-center gap-1">
                    {copiedKey === 'cmd' ? (<><Check className="w-3 h-3" /> Copied</>) : (<><Copy className="w-3 h-3" /> Copy</>)}
                  </button>
                </div>
                <div className="text-[10px] text-zinc-400 leading-relaxed">
                  It wraps your mesh in a wind tunnel, meshes and solves in Fluent, iterates until CL and CD stop changing (up to 400 iterations), prints a result dictionary (CL, CD, L/D, lift and drag in N), and writes a full PDF report next to your STL: <span className="font-mono text-sky-300">{cadFileName.replace(/\.[^.]+$/, '')}_AeroFlow_Report.pdf</span> (setup, results vs. this app's estimate, geometry views, convergence, surface Cp/Cf), plus <span className="font-mono text-sky-300">{cadFileName.replace(/\.[^.]+$/, '')}_AeroFlow_Results.json</span>: import it in the <button onClick={() => setRightTab('validate')} className="text-sky-300 underline cursor-pointer">Validate</button> tab to benchmark the estimate against the RANS result. To use it as an MCP server instead, run <span className="font-mono text-zinc-300">python aero_mcp_server.py</span>.
                </div>
                <div className="text-[10px] text-zinc-300 bg-[#23282f]/70 border border-[#3a414a] rounded p-1.5 leading-relaxed">
                  {model
                    ? <>The script rotates your model into the tunnel using the orientation shown in the viewer (nose → −X, up → +Z), then pitches it to α = {aoa}° and yaws it to β = {sideslip}°. If the viewer shows the nose the wrong way, fix it with the Align buttons before copying the script.</>
                    : <>No model loaded: the script assumes the STL nose already points to −X with +Z up. Upload the model here so the orientation is detected for you.</>}
                  {' '}On the Student licence the surface is rebuilt watertight: only parts thinner than one surface cell (trailing edges) are thickened and gaps narrower than about two cells are bridged; the rest of the shape is kept, so Fluent's coarse mesh can't cross itself (drag reads somewhat high). If every improved attempt fails, the last retry uses the original inflated geometry, which always meshes. With max_cells above 2,000,000 a watertight STL goes to Fluent unchanged. The mesh is sized to fit the 1M-cell Ansys Student limit (add max_cells=5000000 to the command on a full licence), the aircraft's hollow interior is not meshed, and if a step fails it waits, then retries on a coarser mesh and finally with the rebuilt geometry.
                </div>
                {model && model.format !== 'Binary STL' && (
                  <div className="text-[10px] text-amber-200 bg-amber-500/10 border border-amber-500/40 rounded p-1.5 flex gap-1.5">
                    <AlertCircle className="w-3.5 h-3.5 shrink-0 text-amber-400" /> The script reads binary STL only. Re-export {cadFileName} as a binary STL and use that file name in the command.
                  </div>
                )}
              </div>

              <div className="flex items-center justify-between">
                <div>
                  <div className="text-xs font-bold text-zinc-200">aero_mcp_server.py</div>
                  <div className="text-[11px] text-zinc-400">Defaults follow the current Mach, α, β, altitude, y⁺, mesh level, orientation and reference values</div>
                </div>
                <div className="flex gap-1.5">
                  <button onClick={downloadPythonFile} className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#2b3139] hover:bg-[#353c45] text-zinc-200 border border-[#3a414a] text-xs font-mono cursor-pointer">
                    <Download className="w-3.5 h-3.5" /> .py
                  </button>
                  <button onClick={() => copyText(pyFluentScript, 'py')} className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-sky-500/15 hover:bg-sky-500/25 text-sky-300 border border-sky-500/30 text-xs font-mono cursor-pointer">
                    {copiedKey === 'py' ? (<><Check className="w-3.5 h-3.5 text-emerald-400" /> Copied</>) : (<><Copy className="w-3.5 h-3.5" /> Copy</>)}
                  </button>
                </div>
              </div>
              <pre className="flex-1 min-h-[200px] overflow-auto bg-[#141619] border border-[#2c323a] rounded-xl p-3 text-[11px] font-mono text-sky-100/90 leading-relaxed">{pyFluentScript}</pre>
            </div>
          )}
        </section>
      </div>

      {/* REPORT MODAL */}
      {reportModalOpen && reportSnapshots && (
        <div className="fixed inset-0 z-50 bg-[#16191d]/80 backdrop-blur-md flex items-center justify-center p-4 overflow-y-auto">
          <div className="bg-[#1c2026] border border-[#3a414a] rounded-2xl max-w-5xl w-full max-h-[90vh] flex flex-col shadow-2xl overflow-hidden">
            <div className="px-5 py-3.5 border-b border-[#2c323a] flex items-center justify-between bg-[#16191d]/80">
              <div>
                <h2 className="text-sm font-bold text-white flex items-center gap-2"><FileText className="w-4 h-4 text-sky-400" /> Report Preview (2-page PDF)</h2>
                <p className="text-xs text-zinc-400 font-mono">{cadFileName} · Mach {mach.toFixed(2)} · α {aoa.toFixed(1)}° · L/D {dash(aero.LD, 2)}</p>
              </div>
              <div className="flex items-center gap-2">
                <button onClick={downloadFullPDFReport} disabled={isGeneratingPdf} className="flex items-center gap-2 px-4 py-2 rounded-lg bg-sky-400 text-zinc-950 hover:bg-sky-300 font-bold text-xs cursor-pointer">
                  <Download className="w-4 h-4" /> {isGeneratingPdf ? 'Compiling…' : 'Download PDF'}
                </button>
                <button onClick={() => setReportModalOpen(false)} className="p-2 rounded-lg bg-[#23282f] hover:bg-[#2b3139] text-zinc-400 hover:text-white border border-[#2c323a] cursor-pointer"><X className="w-4 h-4" /></button>
              </div>
            </div>
            <div className="p-5 overflow-y-auto space-y-5 text-xs">
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {[
                  { src: reportSnapshots.isoSnap, label: 'Isometric' },
                  { src: reportSnapshots.sideSnap, label: `Side (α = ${aoa}°)` },
                  { src: reportSnapshots.topSnap, label: 'Top planform' },
                  { src: reportSnapshots.meshSnap, label: 'Front' }
                ].map((s) => (
                  <div key={s.label} className="bg-[#16191d] border border-[#2c323a] rounded-xl overflow-hidden">
                    <img src={s.src} alt={s.label} className="w-full h-48 object-contain bg-[#1b1e23]" />
                    <div className="px-3 py-2 text-[11px] font-mono text-zinc-300 border-t border-[#2c323a]">{s.label}</div>
                  </div>
                ))}
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                <img src={reportSnapshots.polarChartUrl} alt="Polar" className="w-full rounded border border-[#2c323a]" />
                <img src={reportSnapshots.resChartUrl} alt="Residuals" className="w-full rounded border border-[#2c323a]" />
              </div>
            </div>
          </div>
        </div>
      )}

      {/* PILOT / DESIGN-REVIEW REQUEST */}
      {pilotOpen && PILOT_CONTACT_EMAIL && (() => {
        const summary = model && pilot.includeModel ? [
          '', '--- Model summary (from AeroFlow) ---',
          `File: ${cadFileName} (${model.triangles.toLocaleString()} triangles)`,
          an ? `Span ${(an.ref.b * metersPerUnit).toFixed(3)} m, MAC ${(an.ref.c * metersPerUnit).toFixed(3)} m, S_ref ${aero.Sref.toFixed(4)} m2` : '',
          aero.hasModel ? `Condition: Mach ${mach.toFixed(2)}, alpha ${aoa.toFixed(1)} deg, ${altitude} m -> CL ${aero.CL.toFixed(3)}, CD ${aero.CD.toFixed(4)}, L/D ${aero.LD.toFixed(1)}` : '',
          massBalance ? `Mass ${massBalance.M.toFixed(2)} kg, CG ${massBalance.cgPct.toFixed(1)}% MAC, static margin ${massBalance.SM.toFixed(1)}% MAC` : '',
          validation ? `Validation: ${validation.rows.length} reference cases, CL error ${validation.summary.pCL ? validation.summary.pCL.mae.toFixed(1) + '%' : 'n/a'}, CD error ${validation.summary.pCD ? validation.summary.pCD.mae.toFixed(1) + '%' : 'n/a'}` : ''
        ].filter((l, i) => i < 2 || l).join('\n') : '';
        const body = [`Name: ${pilot.name}`, `Organization: ${pilot.org}`, `Email: ${pilot.email}`, `I am a: ${pilot.role}`, '', pilot.message, summary].join('\n');
        const href = `mailto:${PILOT_CONTACT_EMAIL}?subject=${encodeURIComponent(`AeroFlow pilot / design review request${pilot.org ? ' - ' + pilot.org : ''}`)}&body=${encodeURIComponent(body)}`;
        const field = 'mt-1 w-full bg-[#23282f] border border-[#2c323a] rounded px-2 py-1.5 text-xs text-white placeholder-zinc-500 outline-none focus:border-sky-400';
        return (
          <div className="fixed inset-0 z-50 bg-[#16191d]/80 backdrop-blur-md flex items-center justify-center p-4" onClick={() => setPilotOpen(false)}>
            <div className="bg-[#1c2026] border border-[#3a414a] rounded-2xl max-w-md w-full p-5 space-y-3 shadow-2xl" onClick={(e) => e.stopPropagation()}>
              <div className="flex items-start justify-between gap-3">
                <div>
                  <h2 className="text-sm font-bold text-white flex items-center gap-2"><Mail className="w-4 h-4 text-sky-400" /> Request a pilot or design review</h2>
                  <p className="text-[11px] text-zinc-400 mt-1">Tell us about your airframe and mission. This opens your email app with the request filled in; nothing is sent until you press Send there.</p>
                </div>
                <button onClick={() => setPilotOpen(false)} className="p-1.5 rounded-lg bg-[#23282f] hover:bg-[#2b3139] text-zinc-400 hover:text-white border border-[#2c323a] cursor-pointer"><X className="w-4 h-4" /></button>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <label className="text-[10px] text-zinc-400">Name<input value={pilot.name} onChange={(e) => setPilot({ ...pilot, name: e.target.value })} className={field} /></label>
                <label className="text-[10px] text-zinc-400">Organization<input value={pilot.org} onChange={(e) => setPilot({ ...pilot, org: e.target.value })} className={field} /></label>
                <label className="text-[10px] text-zinc-400">Email<input value={pilot.email} onChange={(e) => setPilot({ ...pilot, email: e.target.value })} className={field} /></label>
                <label className="text-[10px] text-zinc-400">I am a
                  <select value={pilot.role} onChange={(e) => setPilot({ ...pilot, role: e.target.value })} className={field}>
                    {['UAV / drone builder', 'Wildfire / SAR team', 'Engineering team / manager', 'University / research', 'Investor / program manager', 'Other'].map((r) => <option key={r}>{r}</option>)}
                  </select>
                </label>
              </div>
              <label className="block text-[10px] text-zinc-400">What would you like to analyse or validate?
                <textarea rows={4} value={pilot.message} onChange={(e) => setPilot({ ...pilot, message: e.target.value })} placeholder="Airframe, payload, mission profile, timeline…" className={field} />
              </label>
              {model && (
                <label className="flex items-center gap-2 text-[11px] text-zinc-300 cursor-pointer">
                  <input type="checkbox" checked={pilot.includeModel} onChange={(e) => setPilot({ ...pilot, includeModel: e.target.checked })} className="accent-sky-400" />
                  Include a summary of the loaded model ({cadFileName}); the file itself is not attached
                </label>
              )}
              <a href={href} onClick={() => setTimeout(() => setPilotOpen(false), 300)} className="w-full flex items-center justify-center gap-2 py-2.5 rounded-lg bg-sky-400 hover:bg-sky-300 text-zinc-950 font-bold text-xs cursor-pointer">
                <Send className="w-3.5 h-3.5" /> Open email to {PILOT_CONTACT_EMAIL}
              </a>
            </div>
          </div>
        );
      })()}
    </div>
  );
}
