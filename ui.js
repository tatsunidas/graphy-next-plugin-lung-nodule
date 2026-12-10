/// <reference path="./graphy-plugin.d.ts" />
// @ts-check
/*
 * CT 肺結節（研究版）— GRAPHY-Next の公式プラグイン。
 * 設計: GRAPHY-Next の fw/lung-nodule-design.md。
 *
 * 流れ（「実行」1 回・同意 1 回）:
 *   1. 本体が匿名化した npz を外部の計算機（Colab の GPU など・H59）へ送る
 *   2. 計算機の上で TotalSegmentator の lung_nodules（結節）と total の肺葉 5 つを走らせ、
 *      結節の前景を 26 近傍の連結成分に分けて 1 個ずつ番号を付ける
 *   3. 本体の H66（体積・CT 値）と H33（3D の径）で測る（計測はプラグインで書かない）
 *   4. 一覧から結節のスライスへ移動（goTo）。ROI マネージャに読み込み（H65）、SEG・SR・CSV で保存
 *
 * 研究用。良悪性・Lung-RADS・Fleischner の分類や推奨は出さない。アキシャル面の長径・短径（RECIST の測り方）も出さない。
 */

/** 計算機に入れる TotalSegmentator の版（vis-ct-quant と同じ 2.18.0 に固定）。 */
export const TOTALSEG_VERSION = "2.18.0";

/** 肺葉（TotalSegmentator total の名前 → 表示名）。ラベルの volume では 1000 + 並び順で入る。 */
export const LOBES = [
  ["lung_upper_lobe_left", "左上葉"],
  ["lung_lower_lobe_left", "左下葉"],
  ["lung_upper_lobe_right", "右上葉"],
  ["lung_middle_lobe_right", "右中葉"],
  ["lung_lower_lobe_right", "右下葉"],
];
export const LOBE_BASE = 1000;

// ---------------------------------------------------------------------------
// 計算機の上で走る Python。先頭に GRAPHY（version・lobes）が足される。
// ---------------------------------------------------------------------------
export const PY = String.raw`
import json, os, subprocess, sys, time
from importlib import metadata as _md

VER = GRAPHY['version']
LOBES = GRAPHY['lobes']
BASE = GRAPHY['lobeBase']
T0 = time.time()
STAGES = {}


def stage(name, p):
    STAGES[name] = round(time.time() - T0, 1)
    print('__progress__', p, name, flush=True)


def importable(mod):
    import importlib.util
    try:
        return importlib.util.find_spec(mod) is not None
    except ModuleNotFoundError:
        return False


COLAB = bool(os.environ.get('COLAB_RELEASE_TAG')) or importable('google.colab')


def installed(dist):
    try:
        return _md.version(dist)
    except _md.PackageNotFoundError:
        return None


stage('setup', 0.02)
if installed('TotalSegmentator') != VER:
    if not COLAB:
        raise RuntimeError('missing-packages: この計算機に TotalSegmentator==' + VER + ' を入れてください')
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', 'TotalSegmentator==' + VER])
import numpy as np
import nibabel as nib
from scipy import ndimage
stage('packages', 0.15)

z = np.load('inputs/0.npz')
series_meta = json.loads(bytes(z['meta.json'])) if 'meta.json' in z.files else {}
if str(series_meta.get('modality') or '').upper() != 'CT':
    raise RuntimeError('not-applicable: CT のシリーズだけに使えます（このシリーズは %s）' % (series_meta.get('modality') or '不明'))
vol, sp, org, dr = z['volume'], z['spacing'], z['origin'], z['direction']
if not (np.all(np.isfinite(sp)) and np.all(np.isfinite(org)) and np.all(np.isfinite(dr))):
    raise RuntimeError('no-geometry: このシリーズには患者座標（間隔・位置・向き）がありません')
nz, ny, nx = vol.shape
lps = np.eye(4)
lps[:3, 0] = dr[0] * sp[2]
lps[:3, 1] = dr[1] * sp[1]
lps[:3, 2] = dr[2] * sp[0]
lps[:3, 3] = org
ras = np.diag([-1.0, -1.0, 1.0, 1.0]) @ lps   # NIfTI は RAS
work = os.path.abspath('work')
os.makedirs(work, exist_ok=True)
img = nib.Nifti1Image(np.ascontiguousarray(vol.transpose(2, 1, 0)), ras)
img.set_qform(ras, 1)
img.set_sform(ras, 1)
img.header.set_xyzt_units('mm')
image_path = os.path.join(work, 'image.nii.gz')
nod_path = os.path.join(work, 'nodules.nii.gz')
lob_path = os.path.join(work, 'lobes.nii.gz')
nib.save(img, image_path)
stage('prepared', 0.2)

RUNNER = '''
import json, sys
import torch
if not torch.cuda.is_available():
    raise SystemExit('no-gpu: この計算機には GPU がありません')
torch.cuda.reset_peak_memory_stats()
import totalsegmentator.python_api as api
api.send_usage_stats = lambda *a, **k: None   # 利用統計を外へ送らない
totalsegmentator = api.totalsegmentator
from totalsegmentator.map_to_binary import class_map
a = json.load(open(sys.argv[1], encoding='utf-8'))
totalsegmentator(a['input'], a['nodules'], ml=True, task='lung_nodules', quiet=True)
totalsegmentator(a['input'], a['lobes'], ml=True, task='total', roi_subset=a['lobeNames'], quiet=True)
json.dump({'peakMiB': round(torch.cuda.max_memory_allocated() / 1048576),
           'gpu': torch.cuda.get_device_name(0),
           'noduleMap': {str(k): v for k, v in class_map['lung_nodules'].items()},
           'totalMap': {str(k): v for k, v in class_map['total'].items()}}, open(sys.argv[2], 'w'))
'''
args_path = os.path.join(work, 'run-args.json')
info_path = os.path.join(work, 'run-info.json')
json.dump({'input': image_path, 'nodules': nod_path, 'lobes': lob_path, 'lobeNames': LOBES}, open(args_path, 'w', encoding='utf-8'))
proc = subprocess.run([sys.executable, '-c', RUNNER, args_path, info_path], capture_output=True, encoding='utf-8', errors='replace',
                      env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
if proc.stdout:
    print(proc.stdout[-4000:], flush=True)
if proc.returncode != 0:
    tail = (proc.stderr or '').strip().splitlines()[-30:]
    print('\n'.join(tail), file=sys.stderr, flush=True)
    last = next((l for l in reversed(tail) if l.strip()), 'unknown error')
    raise RuntimeError('totalseg-failed: ' + last[:500])
info = json.load(open(info_path))
stage('inferred', 0.8)


def to_input_grid(path):
    """出力の格子 → 入力の格子（同じなら写すだけ。違えば最近傍で取り直す）。戻りは [x, y, z]。"""
    o = nib.load(path)
    lab = np.rint(np.asanyarray(o.dataobj)).astype(np.int32)
    m = np.linalg.inv(o.affine) @ ras
    if lab.shape == (nx, ny, nz) and np.allclose(m, np.eye(4), atol=1e-3):
        return lab, False
    res = np.zeros((nx, ny, nz), np.int32)
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij')
    for k in range(nz):
        p = m @ np.stack([ii.ravel(), jj.ravel(), np.full(ii.size, k), np.ones(ii.size)])
        q = np.rint(p[:3]).astype(np.int64)
        inside = np.all((q >= 0) & (q < np.array(lab.shape)[:, None]), axis=0)
        v = np.zeros(ii.size, np.int32)
        v[inside] = lab[q[0, inside], q[1, inside], q[2, inside]]
        res[:, :, k] = v.reshape(nx, ny)
    return res, True


nod, r1 = to_input_grid(nod_path)
lob, r2 = to_input_grid(lob_path)
nod_id = {v: int(k) for k, v in info['noduleMap'].items()}['lung_nodules']
total_id = {v: int(k) for k, v in info['totalMap'].items()}
# 26 近傍（斜めにつながったボクセルも 1 個の結節）。大きさで捨てる閾値は置かない
comps, n = ndimage.label(nod == nod_id, structure=np.ones((3, 3, 3), bool))
if n >= BASE:
    raise RuntimeError('too-many-components: 結節の候補が %d 個あります（%d 個まで）' % (n, BASE - 1))
lobe_idx = np.zeros(lob.shape, np.int64)
for i, name in enumerate(LOBES, 1):
    lobe_idx[lob == total_id[name]] = i
out = np.zeros(lob.shape, np.uint16)
out[lobe_idx > 0] = (BASE + lobe_idx[lobe_idx > 0]).astype(np.uint16)
out[comps > 0] = comps[comps > 0].astype(np.uint16)
fg = comps > 0
voxels = np.bincount(comps[fg].ravel(), minlength=n + 1)
pairs = np.bincount((comps[fg].astype(np.int64) * (len(LOBES) + 1) + lobe_idx[fg]).ravel(),
                    minlength=(n + 1) * (len(LOBES) + 1)).reshape(n + 1, len(LOBES) + 1)
nodules = []
for c in range(1, n + 1):
    over = pairs[c, 1:]
    nodules.append({'id': c, 'voxels': int(voxels[c]), 'lobe': (LOBES[int(np.argmax(over))] if over.sum() > 0 else None)})
zyx = np.ascontiguousarray(out.transpose(2, 1, 0))
np.save('outputs/labels.npy', zyx)
stage('done', 1.0)
json.dump({
    'model': 'TotalSegmentator',
    'tasks': ['lung_nodules', 'total(lobes)'],
    'version': installed('TotalSegmentator'),
    'nodules': nodules,
    'lobeBase': BASE,
    'lobes': LOBES,
    'shape': [int(nz), int(ny), int(nx)],
    'geometry': {'spacing': sp.tolist(), 'origin': org.tolist(), 'direction': dr.tolist()},
    'resampled': bool(r1 or r2),
    'stages': STAGES,
    'gpu': {'name': info['gpu'], 'peakMiB': info['peakMiB']},
}, open('outputs/labels.json', 'w', encoding='utf-8'), ensure_ascii=False)
`;

/** 計算機へ送るコード。設定は JSON 文字列として埋め込む。 */
export function buildScript() {
  const cfg = JSON.stringify({ version: TOTALSEG_VERSION, lobes: LOBES.map(([n]) => n), lobeBase: LOBE_BASE });
  return `GRAPHY = __import__('json').loads(${JSON.stringify(cfg)})\n` + PY;
}

/** 本体がデータを作らなかった理由（よく出るものだけ）。 */
const REFUSALS = {
  "npz-duplicate-positions": "同じ位置のスライスが 2 枚以上あります（撮影が 2 回ぶん混ざったシリーズなど）。1 回ぶんだけのシリーズで試してください",
  "npz-uneven-spacing": "スライスの間隔が揃っていません（欠けたスライスがある）",
  "npz-mixed-geometry": "向きや大きさの違う画像が混ざっています",
  "npz-too-large": "シリーズが大きすぎます",
  "permission-denied": "このプラグインに外部の計算機を使う許可がありません",
  "no-endpoint": "環境設定 ＞ 外部の計算機 で計算機を登録してください",
  "colab-signin-required": "環境設定 ＞ 外部の計算機 で Google にログインしてください（ログインすると Colab の GPU T4 が自動で登録されます）",
  "t4-not-available": "いまのプランでは Colab の GPU T4 が使えません。環境設定 ＞ 外部の計算機 で別の種類を登録してください",
  "colab-not-configured": "このアプリには Colab に接続するための設定が入っていません。Jupyter Server を登録してください",
};
export const explain = (code) => (code && REFUSALS[code] ? `${REFUSALS[code]}（${code}）` : String(code));

// ---------------------------------------------------------------------------
// 純関数（node --test で試す）。parseNpy・mapSlices・reorderLabels・colorFor は vis-ct-quant と同じ
// ---------------------------------------------------------------------------

/** @param {Uint8Array} bytes */
export function parseNpy(bytes) {
  const magic = [0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59];
  if (bytes.length < 10 || magic.some((b, i) => bytes[i] !== b)) throw new Error("npy-magic");
  const major = bytes[6];
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const hlen = major === 1 ? dv.getUint16(8, true) : dv.getUint32(8, true);
  const hstart = major === 1 ? 10 : 12;
  const header = new TextDecoder("latin1").decode(bytes.subarray(hstart, hstart + hlen));
  const descr = /'descr':\s*'([^']+)'/.exec(header)?.[1];
  const fortran = /'fortran_order':\s*True/.test(header);
  const shape = (/'shape':\s*\(([^)]*)\)/.exec(header)?.[1] ?? "")
    .split(",").map((s) => s.trim()).filter(Boolean).map(Number);
  if (fortran) throw new Error("npy-fortran-order");
  const n = shape.reduce((a, b) => a * b, 1);
  const body = bytes.slice(hstart + hlen);
  /** @type {Record<string, (b: ArrayBuffer) => ArrayLike<number>>} */
  const make = {
    "|u1": (b) => new Uint8Array(b, 0, n),
    "<u1": (b) => new Uint8Array(b, 0, n),
    "<u2": (b) => new Uint16Array(b, 0, n),
    "<i4": (b) => new Int32Array(b, 0, n),
    "<f4": (b) => new Float32Array(b, 0, n),
  };
  if (!descr || !make[descr]) throw new Error("npy-dtype " + descr);
  return { dtype: descr, shape, data: make[descr](body.buffer) };
}

/**
 * @param {{ spacing: number[], origin: number[], direction: number[][] }} g
 * @param {[number, number, number]} shapeZyx
 * @param {{ dims: [number, number, number], worldToIndex: number[] }} vol
 * @returns {{ ok: true, kMap: Int32Array } | { ok: false, error: string }}
 */
export function mapSlices(g, shapeZyx, vol) {
  const [nz, ny, nx] = shapeZyx;
  const [vx, vy, vz] = vol.dims;
  if (nx !== vx || ny !== vy || nz !== vz) return { ok: false, error: `grid-mismatch: ${nx}x${ny}x${nz} vs ${vx}x${vy}x${vz}` };
  const [dz, dy, dx] = g.spacing;
  const w2i = vol.worldToIndex;
  const toIndex = (p) => [0, 1, 2].map((r) => w2i[r * 4] * p[0] + w2i[r * 4 + 1] * p[1] + w2i[r * 4 + 2] * p[2] + w2i[r * 4 + 3]);
  const world = (i, j, k) => [0, 1, 2].map((a) =>
    g.origin[a] + i * dx * g.direction[0][a] + j * dy * g.direction[1][a] + k * dz * g.direction[2][a]);
  const kMap = new Int32Array(nz);
  const seen = new Uint8Array(nz);
  for (let k = 0; k < nz; k++) {
    const c0 = toIndex(world(0, 0, k));
    const ci = toIndex(world(nx - 1, 0, k));
    const cj = toIndex(world(0, ny - 1, k));
    const kk = Math.round(c0[2]);
    const tol = 0.25;
    const okPlane = Math.abs(c0[0]) < tol && Math.abs(c0[1]) < tol &&
      Math.abs(ci[0] - (nx - 1)) < tol && Math.abs(ci[1]) < tol &&
      Math.abs(cj[0]) < tol && Math.abs(cj[1] - (ny - 1)) < tol;
    if (!okPlane || Math.abs(c0[2] - kk) > tol || kk < 0 || kk >= nz || seen[kk]) {
      return { ok: false, error: `grid-mismatch at slice ${k}` };
    }
    seen[kk] = 1;
    kMap[k] = kk;
  }
  return { ok: true, kMap };
}

/**
 * @param {Uint8Array | Uint16Array} labels [z, y, x]
 * @param {Int32Array} kMap
 * @param {number} nxy
 */
export function reorderLabels(labels, kMap, nxy) {
  const out = new /** @type {any} */ (labels.constructor)(labels.length);
  for (let k = 0; k < kMap.length; k++) out.set(labels.subarray(k * nxy, (k + 1) * nxy), kMap[k] * nxy);
  return out;
}

export function colorFor(value) {
  const h = (value * 137.508) % 360;
  const s = 0.75, l = 0.55;
  const f = (n) => {
    const k = (n + h / 30) % 12;
    return Math.round(255 * (l - s * Math.min(l, 1 - l) * Math.max(-1, Math.min(k - 3, 9 - k, 1))));
  };
  return /** @type {[number, number, number]} */ ([f(0), f(8), f(4)]);
}

/**
 * 結節（ラベル 1..n）ごとの外接直方体 [i0, i1, j0, j1, k0, k1]（両端を含む）。肺葉（LOBE_BASE 以上）は見ない。
 * @param {Uint8Array | Uint16Array} labels z-major
 * @param {[number, number, number]} dims
 * @param {number} n
 */
export function noduleBoxes(labels, dims, n) {
  const [nx, ny, nz] = dims;
  const box = Array.from({ length: n + 1 }, () => [Infinity, -Infinity, Infinity, -Infinity, Infinity, -Infinity]);
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const v = labels[i + nx * (j + ny * k)];
    if (v === 0 || v > n) continue;
    const b = box[v];
    if (i < b[0]) b[0] = i; if (i > b[1]) b[1] = i;
    if (j < b[2]) b[2] = j; if (j > b[3]) b[3] = j;
    if (k < b[4]) b[4] = k; if (k > b[5]) b[5] = k;
  }
  return box;
}

/**
 * 1 個の結節だけを切り出したマスク（H33 に渡す形）。外接直方体の外側に 1 ボクセルの余白を付ける
 * （メッシュが境界で閉じるように）。indexToWorld は切り出した先頭へずらす。
 * @param {Uint8Array | Uint16Array} labels
 * @param {[number, number, number]} dims
 * @param {number[]} indexToWorld
 * @param {number} id
 * @param {number[]} b noduleBoxes の 1 件
 */
export function cropNodule(labels, dims, indexToWorld, id, b) {
  const [nx, ny, nz] = dims;
  const i0 = Math.max(0, b[0] - 1), i1 = Math.min(nx - 1, b[1] + 1);
  const j0 = Math.max(0, b[2] - 1), j1 = Math.min(ny - 1, b[3] + 1);
  const k0 = Math.max(0, b[4] - 1), k1 = Math.min(nz - 1, b[5] + 1);
  const cx = i1 - i0 + 1, cy = j1 - j0 + 1, cz = k1 - k0 + 1;
  const data = new Uint8Array(cx * cy * cz);
  for (let k = k0; k <= k1; k++) for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
    if (labels[i + nx * (j + ny * k)] === id) data[(i - i0) + cx * ((j - j0) + cy * (k - k0))] = 1;
  }
  const m = indexToWorld;
  const shifted = m.slice();
  for (let r = 0; r < 3; r++) shifted[r * 4 + 3] = m[r * 4] * i0 + m[r * 4 + 1] * j0 + m[r * 4 + 2] * k0 + m[r * 4 + 3];
  return { data, dims: /** @type {[number, number, number]} */ ([cx, cy, cz]), indexToWorld: shifted };
}

/** 同じ体積の球の直径（mm）。体積は mL。 */
export function equivalentDiameterMm(volumeMl) {
  return Math.cbrt((6 * volumeMl * 1000) / Math.PI);
}

/**
 * 一覧の行（体積の大きい順）。番号は大きい順に振り直す（計算機の成分番号は保存用に残す）。
 * @param {any[]} h66 H66 の結果（結節のラベルだけ）
 * @param {Map<number, any>} mesh 成分番号 → H33 の結果
 * @param {Array<{ id: number, voxels: number, lobe: string | null }>} nodules 計算機の結果
 */
export function noduleRows(h66, mesh, nodules) {
  const lobeOf = new Map(nodules.map((x) => [x.id, x.lobe]));
  const lobeName = new Map(LOBES);
  return h66
    .map((m) => {
      const me = mesh.get(m.label);
      const lobe = lobeOf.get(m.label) ?? null;
      return {
        id: m.label,
        lobe: lobe ? lobeName.get(lobe) ?? lobe : "不明",
        lobeKey: lobe,
        voxelCount: m.voxelCount,
        volumeMl: m.volumeMl,
        equivalentDiameterMm: equivalentDiameterMm(m.volumeMl),
        diameters3dMm: me ? me.diameters : null,
        meanHu: m.stats?.mean ?? NaN,
        sdHu: m.stats?.sd ?? NaN,
        centroidLps: m.centroidLps,
        kRange: m.kRange,
      };
    })
    .sort((a, b) => b.volumeMl - a.volumeMl || a.id - b.id)
    .map((r, i) => ({ ...r, no: i + 1 }));
}

/**
 * 表示中のスタックと H10 の k の向きを、スタックの先頭スライスの画素で決める。
 * 先頭が k=0 と一致すれば "forward"、k=nz−1 と一致すれば "reverse"、どちらでもなければ null（移動はしない）。
 * @param {{ rows: number, cols: number, data: Float32Array } | null} first スタックの先頭（H3）
 * @param {number} stackCount スタックの枚数
 * @param {{ dims: [number, number, number], data: Float32Array }} vol
 */
export function stackOrientation(first, stackCount, vol) {
  const [nx, ny, nz] = vol.dims;
  if (!first || first.cols !== nx || first.rows !== ny || stackCount !== nz) return null;
  const nxy = nx * ny;
  const same = (k) => {
    const base = k * nxy;
    for (let p = 0; p < nxy; p++) {
      const a = first.data[p], b = vol.data[base + p];
      if (Math.abs(a - b) > 1e-3 * Math.max(1, Math.abs(b))) return false;
    }
    return true;
  };
  if (same(0)) return "forward";
  if (nz > 1 && same(nz - 1)) return "reverse";
  return null;
}

/** H10 の k を、表示中スタックのスライス番号に直す。 */
export const stackIndexOf = (k, orient, nz) => (orient === "reverse" ? nz - 1 - k : k);

/** 重心（LPS mm）を H10 の k に直す。 */
export function centroidK(centroidLps, worldToIndex) {
  const w = worldToIndex;
  const [x, y, z] = centroidLps;
  return Math.round(w[8] * x + w[9] * y + w[10] * z + w[11]);
}

const fmt = (v, d = 1) => (Number.isFinite(v) ? v.toFixed(d) : "");

/**
 * CSV（UTF-8・BOM 付き）。
 * @param {ReturnType<typeof noduleRows>} rows
 * @param {{ version: string, seriesLabel: string }} meta
 */
export function toCsv(rows, meta) {
  const lines = [
    `# TotalSegmentator ${meta.version} lung_nodules / ${meta.seriesLabel} / research use only`,
    "no,lobe,volume_mL,equivalent_diameter_mm,diameter3d_long_mm,diameter3d_mid_mm,diameter3d_short_mm,mean_HU,sd_HU,voxels,centroid_L_mm,centroid_P_mm,centroid_S_mm",
    ...rows.map((r) => [r.no, `"${r.lobe}"`, fmt(r.volumeMl, 4), fmt(r.equivalentDiameterMm), fmt(r.diameters3dMm?.[0]), fmt(r.diameters3dMm?.[1]), fmt(r.diameters3dMm?.[2]),
      fmt(r.meanHu), fmt(r.sdHu), r.voxelCount, fmt(r.centroidLps[0]), fmt(r.centroidLps[1]), fmt(r.centroidLps[2])].join(",")),
  ];
  return "﻿" + lines.join("\r\n") + "\r\n";
}

/**
 * SR の計測グループ（結節ごと）。径は 3D の PCA の量なので、標準の長径・短径（RECIST の意味）には入れず所見の文に書く。
 * @param {ReturnType<typeof noduleRows>} rows
 * @param {{ seriesUid: string }} target
 */
export function srGroups(rows, target) {
  return rows.map((r) => {
    const measurements = [{ type: "volume", value: r.volumeMl, unit: "mL" }];
    if (Number.isFinite(r.meanHu)) measurements.push({ type: "meanValue", value: r.meanHu, unit: "[hnsf'U]" });
    const d = r.diameters3dMm ? ` 3D extents (PCA) ${r.diameters3dMm.map((x) => x.toFixed(1)).join(" / ")} mm.` : "";
    return {
      trackingId: `nodule ${r.no}`,
      findingText: `Lung nodule candidate ${r.no} (${r.lobeKey ?? "lobe unknown"}). Volume-equivalent diameter ${r.equivalentDiameterMm.toFixed(1)} mm.${d}`,
      seriesInstanceUid: target.seriesUid,
      measurements,
    };
  });
}

// ---------------------------------------------------------------------------
// 画面
// ---------------------------------------------------------------------------

/** @param {any} host */
export async function activate(host) {
  const target = (host.getTargets?.() ?? []).find((t) => t.kind === "image");
  if (!target) { host.notify("CT 肺結節: 画像のタイルを選んでから開いてください"); return; }
  if (typeof host.measureLabels !== "function") { host.notify("CT 肺結節: この GRAPHY-Next では使えません（本体を新しい版に更新してください）"); return; }
  const win = host.openWindow({ title: "CT 肺結節（研究用）", width: 780, height: 760 });
  const root = win.container;
  root.style.cssText = "font: 13px system-ui, sans-serif; padding: 12px; overflow: auto; display: flex; flex-direction: column; gap: 8px;";
  /** @type {Record<string, any>} */
  const state = (/** @type {any} */ (window).__lungNoduleState = { phase: "idle" });
  const el = (tag, props = {}, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
      if (k === "testid") e.dataset.testid = v;
      else if (k === "style") e.style.cssText = v;
      else e[k] = v;
    }
    for (const c of kids) e.append(c);
    return e;
  };
  const isCt = String(target.modality).toUpperCase() === "CT";
  const runBtn = el("button", { textContent: "実行", testid: "lnd-run", disabled: !isCt });
  const status = el("div", { testid: "lnd-status", style: "color: #52606d; min-height: 1.2em" });
  const listBox = el("div", { testid: "lnd-list" });
  const saveRow = el("div", { style: "display: none; gap: 6px; flex-wrap: wrap" });
  const result = el("div", { testid: "lnd-result" });
  root.append(
    el("div", {
      testid: "lnd-research-only",
      textContent: "研究用です。診断には使わないでください。候補は見逃し・偽陽性を含みます。良悪性や経過観察の判断はしていません。必ず画像で確かめてください。",
      style: "font-size: 12px; color: #8a4b00; background: #fdf0e3; border: 1px solid #e0b884; border-radius: 4px; padding: 4px 8px",
    }),
    el("div", {}, `対象: ${target.seriesLabel}（${target.modality}・${target.sliceCount} 枚）${isCt ? "" : " — CT のシリーズだけに使えます"}`),
    el("div", {}, runBtn),
    el("div", { style: "font-size: 11px; color: #52606d" },
      `「実行」で、匿名化したこのシリーズを外部の計算機へ送り、TotalSegmentator ${TOTALSEG_VERSION} の lung_nodules（Apache-2.0）で結節を、total で肺葉を分けます。` +
      "体積・CT 値・径は本体が測ります（H66・H33）。径は 3D の主軸方向の広がりで、アキシャル面の長径・短径（RECIST の測り方）とは別の量です。"),
    status, listBox, saveRow, result,
  );
  const setStatus = (t) => { status.textContent = t; };
  const onProgress = (p, m) => setStatus(`${Math.round(p * 100)}% ${m ?? ""}`);
  const busy = (b) => {
    state.phase = b ? "running" : "idle";
    runBtn.disabled = b || !isCt;
    saveRow.querySelectorAll("button").forEach((x) => { /** @type {HTMLButtonElement} */ (x).disabled = b; });
  };
  win.setCloseGuard?.(() => (state.phase === "running" ? "計算の途中です。閉じると結果を受け取れません。" : null));
  win.onClose(async () => {
    if (!state.usedCompute || !host.compute.status) return;
    for (const e of await host.compute.status()) {
      if (e.kind === "colab" && e.runtime?.allocated) state.release = await host.compute.releaseRuntime(e.id, { ask: true });
    }
  });

  runBtn.addEventListener("click", async () => {
    Object.assign(state, { summary: null, labels: null, rows: null, error: undefined, orient: undefined });
    listBox.replaceChildren(); saveRow.style.display = "none"; result.replaceChildren();
    busy(true);
    state.usedCompute = true;
    setStatus("送っています…");
    const r = await host.compute.runJob({
      inputs: [{ studyUid: target.studyUid, seriesUid: target.seriesUid, format: "npz" }],
      script: buildScript(),
      timeoutSec: 3600,
    }, { onProgress });
    if (!r.ok) { state.error = r.error; setStatus(r.cancelled ? "取り消しました" : `失敗: ${explain(r.error)}`); busy(false); return; }
    if (r.status !== "ok") {
      state.error = `${r.errorName}: ${r.errorValue}`; state.traceback = r.traceback; state.stderr = r.stderr;
      setStatus(`失敗: ${r.errorName}: ${r.errorValue}`); busy(false); return;
    }
    const [lj, ln] = await Promise.all([r.readFile("labels.json"), r.readFile("labels.npy")]);
    if (!lj || !ln) { setStatus("失敗: 結果が返りませんでした"); busy(false); return; }
    const summary = JSON.parse(new TextDecoder().decode(lj));
    const npy = parseNpy(ln);
    setStatus("ボリュームを読み込んでいます…");
    const vol = await host.loadVolume({ studyUid: target.studyUid, seriesUid: target.seriesUid });
    if (!vol) { setStatus("失敗: ボリュームを読めませんでした"); busy(false); return; }
    const mapped = mapSlices(summary.geometry, /** @type {any} */ (npy.shape), vol);
    if (!mapped.ok) { state.error = mapped.error; setStatus(`失敗: ${mapped.error}`); busy(false); return; }
    state.summary = summary;
    const data = reorderLabels(/** @type {any} */ (npy.data), mapped.kMap, vol.dims[0] * vol.dims[1]);
    state.labels = { data, vol };
    const n = summary.nodules.length;

    setStatus("測っています…");
    const ids = summary.nodules.map((x) => x.id);
    const h66 = n > 0 ? host.measureLabels({ data, dims: vol.dims, indexToWorld: vol.indexToWorld }, vol, { labels: ids }) : [];
    state.h66 = h66;
    const boxes = noduleBoxes(data, vol.dims, n);
    const mesh = new Map();
    for (const id of ids) {
      const [m] = host.measureMask(cropNodule(data, vol.dims, vol.indexToWorld, id, boxes[id]), { segments: [1] });
      if (m) mesh.set(id, m);
    }
    state.mesh = [...mesh.entries()].map(([id, m]) => ({ id, voxelCount: m.voxelCount, diameters: m.diameters }));
    state.rows = noduleRows(h66, mesh, summary.nodules);

    // 表示中のスタックと k の向き（goTo のため）。先頭スライスの画素で決める
    const first = await host.getPixelData?.(target.tileId, { sliceIndex: 0 });
    state.orient = stackOrientation(first, target.sliceCount, vol);
    renderList();
    renderSaveRow();

    if (host.showLabelVolume && n > 0) {
      state.shown = await host.showLabelVolume(target.tileId, {
        grid: { dims: vol.dims, ipp: vol.ipp, sliceStep: vol.sliceStep },
        data,
        table: state.rows.map((x) => ({ value: x.id, label: `nodule ${x.no} (${x.lobeKey ?? "?"})`, color: colorFor(x.no) })),
        label: `Lung nodules (TotalSegmentator ${summary.version})`,
      });
      result.textContent = state.shown.ok ? `ROI マネージャに読み込みました（${state.shown.segmentCount} 個）。` : `ROI マネージャに読み込めませんでした: ${state.shown.error}`;
    }
    setStatus(`できました（候補 ${n} 個・${summary.stages?.done ?? "?"} 秒・${summary.gpu?.name ?? "?"}・最大 ${summary.gpu?.peakMiB ?? "?"} MiB）`);
    busy(false);
  });

  function renderList() {
    const rows = state.rows;
    if (rows.length === 0) { listBox.replaceChildren(el("div", { testid: "lnd-none", textContent: "結節の候補は見つかりませんでした（見逃しがありえます）。" })); return; }
    const cell = "padding: 2px 8px; border-bottom: 1px solid #e6eaee";
    const head = ["#", "肺葉", "体積 mL", "体積から出した径 mm", "3D の径 mm（長・中・短）", "平均 HU", "ボクセル"];
    const nz = state.labels.vol.dims[2];
    listBox.replaceChildren(
      el("div", { style: "font-size: 11px; color: #52606d", textContent: state.orient ? "行を押すと、その結節の重心のスライスへ移動します。" : "表示中のスライスの並びを確かめられなかったので、移動はできません（画像の並べ替えを既定に戻すと移動できます）。" }),
      el("table", { style: "border-collapse: collapse; font-size: 12px" },
        el("tr", {}, ...head.map((h) => el("th", { textContent: h, style: cell + "; text-align: left; color: #334e68" }))),
        ...rows.map((r) => {
          const tr = el("tr", { testid: `lnd-row-${r.no}`, style: state.orient ? "cursor: pointer" : "" },
            ...[String(r.no), r.lobe, fmt(r.volumeMl, 3), fmt(r.equivalentDiameterMm), r.diameters3dMm ? r.diameters3dMm.map((x) => x.toFixed(1)).join(" / ") : "", fmt(r.meanHu), String(r.voxelCount)]
              .map((v, i) => el("td", { textContent: v, style: cell + (i > 1 ? "; text-align: right" : "") })));
          if (state.orient) {
            tr.addEventListener("click", () => {
              const k = centroidK(r.centroidLps, state.labels.vol.worldToIndex);
              state.lastGoTo = { no: r.no, k, sliceIndex: stackIndexOf(k, state.orient, nz) };
              host.goTo(target.tileId, { sliceIndex: state.lastGoTo.sliceIndex });
              // 移動した先（表示中のスライス番号）を残す。画面の表示と食い違えば気付けるように
              setTimeout(() => { state.lastGoTo.shown = (host.getTargets?.() ?? []).find((t) => t.tileId === target.tileId)?.sliceIndex; }, 300);
            });
          }
          return tr;
        })));
  }

  const modelText = () => `TotalSegmentator ${state.summary.version} lung_nodules`;

  function renderSaveRow() {
    if (state.rows.length === 0) return;
    const seg = el("button", { textContent: "SEG で保存", testid: "lnd-save-seg" });
    const sr = el("button", { textContent: "SR で保存", testid: "lnd-save-sr" });
    const csv = el("button", { textContent: "CSV で保存", testid: "lnd-save-csv" });
    saveRow.replaceChildren(seg, sr, csv);
    saveRow.style.display = "flex";
    seg.addEventListener("click", async () => {
      const { data, vol } = state.labels;
      busy(true);
      // 表に入れた値（結節）だけがセグメントになる。肺葉は保存しない
      const res = await host.saveSegmentation({
        reference: { studyUid: target.studyUid, seriesUid: target.seriesUid },
        grid: { dims: vol.dims, spacing: vol.spacing, ipp: vol.ipp, iop: vol.iop, sliceStep: vol.sliceStep },
        seriesDescription: modelText(),
        labels: { data, table: state.rows.map((x) => ({ value: x.id, label: `nodule ${x.no}`, color: colorFor(x.no), description: `${modelText()} / ${x.lobeKey ?? "lobe unknown"}` })) },
      });
      state.savedSeg = res;
      result.textContent = res.ok ? `SEG を保存しました（${res.seriesInstanceUid}）。` : res.cancelled ? "保存を取り消しました" : `SEG の保存に失敗しました: ${res.error}`;
      busy(false);
    });
    sr.addEventListener("click", async () => {
      busy(true);
      const res = await host.saveStructuredReport(target.tileId, {
        seriesDescription: "Lung nodule candidates (research)",
        documentTitle: `Lung nodule candidates — ${modelText()} (research use only)`,
        groups: srGroups(state.rows, target),
        findings: [{ label: "Note", text: `Candidates by ${modelText()}; measured by GRAPHY-Next (H66, H33). Research use only; not for diagnosis. No malignancy or follow-up assessment.` }],
      });
      state.savedSr = res;
      result.textContent = res.ok ? `SR を保存しました（${res.seriesInstanceUid}）。` : res.cancelled ? "保存を取り消しました" : `SR の保存に失敗しました: ${res.error}`;
      busy(false);
    });
    csv.addEventListener("click", async () => {
      const res = await host.file.saveAs({ defaultName: "lung-nodules.csv", bytes: new TextEncoder().encode(toCsv(state.rows, { version: state.summary.version, seriesLabel: target.seriesLabel })), filters: [{ name: "CSV", extensions: ["csv"] }] });
      state.savedCsv = res;
      if (res.ok) result.textContent = `CSV を保存しました（${res.filePath}）。`;
      else if (!res.canceled) result.textContent = `CSV の保存に失敗しました: ${res.error ?? "不明"}`;
    });
  }
}
