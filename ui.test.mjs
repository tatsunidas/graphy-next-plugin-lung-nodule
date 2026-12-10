// node --test
//
// 計算機の上のコード（PY）も試すときは、numpy・scipy・nibabel のある Python を渡す:
//   GRAPHY_TEST_PYTHON=C:\Users\...\python.exe [GRAPHY_TEST_PYTHONPATH=<nibabel の場所>] node --test
// TotalSegmentator と torch は偽物に差し替える（入力の値で結節と肺葉を作る）。
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";

import {
  LOBE_BASE, TOTALSEG_VERSION, buildScript, centroidK, cropNodule, equivalentDiameterMm, mapSlices, noduleBoxes,
  noduleRows, parseNpy, reorderLabels, srGroups, stackIndexOf, stackOrientation, toCsv,
} from "./ui.js";

test("equivalentDiameterMm is the diameter of the sphere with the same volume", () => {
  const r = 5; // mm
  const ml = (4 / 3) * Math.PI * r ** 3 / 1000;
  assert.ok(Math.abs(equivalentDiameterMm(ml) - 10) < 1e-12);
});

test("noduleBoxes finds each nodule's bounds and ignores lobes", () => {
  const dims = /** @type {[number, number, number]} */ ([4, 3, 2]);
  const lab = new Uint16Array(24);
  lab[1 + 4 * (0 + 3 * 0)] = 1;
  lab[2 + 4 * (2 + 3 * 1)] = 1;
  lab[3 + 4 * (1 + 3 * 1)] = 2;
  lab[0] = LOBE_BASE + 1;
  const b = noduleBoxes(lab, dims, 2);
  assert.deepEqual(b[1], [1, 2, 0, 2, 0, 1]);
  assert.deepEqual(b[2], [3, 3, 1, 1, 1, 1]);
});

test("cropNodule keeps only that nodule, pads by one voxel and shifts indexToWorld", () => {
  const dims = /** @type {[number, number, number]} */ ([6, 5, 4]);
  const lab = new Uint16Array(120);
  const at = (i, j, k) => i + 6 * (j + 5 * k);
  lab[at(3, 2, 2)] = 7;
  lab[at(4, 2, 2)] = 7;
  lab[at(1, 1, 1)] = 8;
  const m = [0.5, 0, 0, 10, 0, 0.6, 0, 20, 0, 0, 2, 30, 0, 0, 0, 1];
  const c = cropNodule(lab, dims, m, 7, noduleBoxes(lab, dims, 8)[7]);
  assert.deepEqual(c.dims, [4, 3, 3]);           // i 2..5, j 1..3, k 1..3
  assert.equal(c.data.reduce((a, v) => a + v, 0), 2);
  assert.equal(c.data[1 + 4 * (1 + 3 * 1)], 1);  // (3,2,2) → (1,1,1)
  assert.deepEqual([c.indexToWorld[3], c.indexToWorld[7], c.indexToWorld[11]], [10 + 2 * 0.5, 20 + 1 * 0.6, 30 + 1 * 2]);
});

test("noduleRows sorts by volume, renumbers and names the lobe", () => {
  const h = (label, voxelCount, volumeMl, mean) => ({ label, voxelCount, volumeMl, stats: { mean, sd: 3 }, centroidLps: [0, 0, 0], kRange: [1, 2] });
  const rows = noduleRows([h(1, 10, 0.01, -600), h(2, 100, 0.1, 20)], new Map([[2, { diameters: [8, 6, 5] }]]),
    [{ id: 1, voxels: 10, lobe: null }, { id: 2, voxels: 100, lobe: "lung_middle_lobe_right" }]);
  assert.deepEqual(rows.map((r) => [r.no, r.id, r.lobe]), [[1, 2, "右中葉"], [2, 1, "不明"]]);
  assert.deepEqual(rows[0].diameters3dMm, [8, 6, 5]);
  assert.equal(rows[1].diameters3dMm, null);
});

test("stackOrientation compares the first stack slice with both ends of the volume", () => {
  const vol = { dims: /** @type {[number, number, number]} */ ([2, 1, 3]), data: Float32Array.from([1, 2, 3, 4, 5, 6]) };
  assert.equal(stackOrientation({ rows: 1, cols: 2, data: Float32Array.from([1, 2]) }, 3, vol), "forward");
  assert.equal(stackOrientation({ rows: 1, cols: 2, data: Float32Array.from([5, 6]) }, 3, vol), "reverse");
  assert.equal(stackOrientation({ rows: 1, cols: 2, data: Float32Array.from([3, 4]) }, 3, vol), null);
  assert.equal(stackOrientation({ rows: 1, cols: 2, data: Float32Array.from([1, 2]) }, 2, vol), null, "枚数が違えば移動しない");
  assert.equal(stackOrientation(null, 3, vol), null);
  assert.equal(stackIndexOf(0, "reverse", 3), 2);
  assert.equal(stackIndexOf(1, "forward", 3), 1);
});

test("centroidK uses the third row of worldToIndex", () => {
  assert.equal(centroidK([5, 6, 7.4], [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0.5, -1, 0, 0, 0, 1]), 3);
});

test("CSV and SR keep 3D extents out of the standard long/short axis", () => {
  const rows = noduleRows([{ label: 1, voxelCount: 100, volumeMl: 0.5236, stats: { mean: -20, sd: 5 }, centroidLps: [1, 2, 3], kRange: [0, 1] }],
    new Map([[1, { diameters: [10, 9, 8] }]]), [{ id: 1, voxels: 100, lobe: "lung_upper_lobe_left" }]);
  const csv = toCsv(rows, { version: "2.18.0", seriesLabel: "CHEST" });
  assert.equal(csv.charCodeAt(0), 0xfeff);
  assert.match(csv, /^1,"左上葉",0\.5236,10\.0,10\.0,9\.0,8\.0,-20\.0,5\.0,100,1\.0,2\.0,3\.0$/m);
  const g = srGroups(rows, { seriesUid: "1.2" });
  assert.deepEqual(g[0].measurements.map((x) => x.type), ["volume", "meanValue"]);
  assert.ok(!g[0].measurements.some((x) => x.type === "longAxis" || x.type === "shortAxis"));
  assert.match(g[0].findingText, /3D extents \(PCA\) 10\.0 \/ 9\.0 \/ 8\.0 mm/);
});

test("buildScript pins the version and passes the code inspector limits", () => {
  const code = buildScript();
  assert.ok(code.length < 64 * 1024);
  assert.equal(/[A-Za-z0-9+/=_-]{200,}/.test(code), false);
  assert.equal(/[0-9.,\s-]{400,}/.test(code), false);
  const cfg = JSON.parse(JSON.parse(/loads\((".*")\)$/.exec(code.split("\n")[0])[1]));
  assert.equal(cfg.version, TOTALSEG_VERSION);
  assert.equal(cfg.lobes.length, 5);
});

// ---------------------------------------------------------------------------
// PY の往復（偽の TotalSegmentator で）
// ---------------------------------------------------------------------------
const PYTHON = process.env.GRAPHY_TEST_PYTHON;

const FAKE = {
  "torch/__init__.py": `
class _Cuda:
    def is_available(self): return True
    def reset_peak_memory_stats(self): pass
    def max_memory_allocated(self): return 5 * 1048576
    def get_device_name(self, i): return 'Fake T4'
cuda = _Cuda()
`,
  "totalsegmentator/__init__.py": "",
  "totalsegmentator/map_to_binary.py": `class_map = {
    'lung_nodules': {1: 'lung', 2: 'lung_nodules'},
    'total': {10: 'lung_upper_lobe_left', 11: 'lung_lower_lobe_left', 12: 'lung_upper_lobe_right', 13: 'lung_middle_lobe_right', 14: 'lung_lower_lobe_right'},
}
`,
  "totalsegmentator/python_api.py": `
import numpy as np
import nibabel as nib


def send_usage_stats(config, params):
    raise AssertionError('利用統計を送ろうとした')


def totalsegmentator(input, output, ml=False, task='total', roi_subset=None, quiet=False, **kw):
    send_usage_stats(None, {'task': task})   # 本物と同じく、モジュールの名前を実行時に引く
    assert ml, 'ml'
    img = nib.load(input)
    a = np.asanyarray(img.dataobj)
    if task == 'lung_nodules':
        lab = np.where(a == 100, 2, np.where(a == -800, 1, 0)).astype(np.uint8)   # 結節 = 100、肺 = −800
    else:
        assert task == 'total' and len(roi_subset) == 5, (task, roi_subset)
        lab = np.zeros(a.shape, np.uint8)
        lung = (a == -800) | (a == 100)
        x = np.arange(a.shape[0])[:, None, None]
        lab[lung & (x < a.shape[0] // 2)] = 12   # NIfTI の x が小さい側 = RAS の右（変換前は LPS の x が小さい側）
        lab[lung & (x >= a.shape[0] // 2)] = 10
    nib.save(nib.Nifti1Image(lab, img.affine), output)
`,
  "TotalSegmentator-2.18.0.dist-info/METADATA": "Metadata-Version: 2.1\nName: TotalSegmentator\nVersion: 2.18.0\n",
};

// [z, y, x] = 8 × 10 × 12。結節: A = 2×2×2 の塊、B と C = 斜めにだけ接する 2 ボクセル（26 近傍で 1 個）、D = 1 ボクセル
const MAKE_INPUT = `
import json, os, zipfile, numpy as np
vol = np.full((8, 10, 12), -1000.0, np.float32)
vol[1:7, 1:9, 1:11] = -800
vol[2:4, 2:4, 2:4] = 100            # A（8 ボクセル）
vol[5, 6, 8] = 100; vol[6, 7, 9] = 100   # B+C（斜め）
vol[2, 7, 9] = 100                  # D（1 ボクセル）
os.makedirs('inputs', exist_ok=True); os.makedirs('outputs', exist_ok=True)
np.savez('inputs/0.npz', volume=vol, spacing=np.array([2.0, 0.8, 0.7]), origin=np.array([-10.0, -20.0, 30.0]),
         direction=np.eye(3))
with zipfile.ZipFile('inputs/0.npz', 'a') as zf:
    zf.writestr('meta.json', json.dumps({'format': 'graphy-npz/1', 'modality': 'CT'}))
`;

test("PY splits nodules into 26-connected components and assigns lobes", { skip: !PYTHON && "GRAPHY_TEST_PYTHON is not set" }, () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "graphy-lnd-"));
  try {
    const lib = path.join(dir, "lib");
    for (const [p, body] of Object.entries(FAKE)) {
      fs.mkdirSync(path.dirname(path.join(lib, p)), { recursive: true });
      fs.writeFileSync(path.join(lib, p), body);
    }
    const run = path.join(dir, "run");
    fs.mkdirSync(run);
    const env = { ...process.env, PYTHONPATH: [lib, process.env.GRAPHY_TEST_PYTHONPATH].filter(Boolean).join(path.delimiter),
      HOME: dir, USERPROFILE: dir, PIP_NO_INDEX: "1", PYTHONIOENCODING: "utf-8" };
    delete env.COLAB_RELEASE_TAG;
    const py = (code) => spawnSync(PYTHON, ["-c", code], { cwd: run, env, encoding: "utf8" });
    assert.equal(py(MAKE_INPUT).status, 0);
    const r = py(buildScript());
    assert.equal(r.status, 0, r.stderr);
    const summary = JSON.parse(fs.readFileSync(path.join(run, "outputs", "labels.json"), "utf8"));
    const lab = parseNpy(new Uint8Array(fs.readFileSync(path.join(run, "outputs", "labels.npy"))));
    assert.deepEqual(lab.shape, [8, 10, 12]);
    assert.equal(lab.dtype, "<u2");
    assert.equal(summary.nodules.length, 3, "A・（B+C）・D の 3 個");
    assert.deepEqual(summary.nodules.map((x) => x.voxels).sort((a, b) => a - b), [1, 2, 8]);
    const count = (v) => [...lab.data].filter((x) => x === v).length;
    for (const nd of summary.nodules) assert.equal(count(nd.id), nd.voxels, "JSON の数とラベルの数が一致");
    // A は x 2..3（LPS の x が小さい側＝患者の右）→ 右上葉、B+C・D は x 8..9 → 左上葉
    const byVox = new Map(summary.nodules.map((x) => [x.voxels, x.lobe]));
    assert.equal(byVox.get(8), "lung_upper_lobe_right");
    assert.equal(byVox.get(2), "lung_upper_lobe_left");
    assert.ok(count(LOBE_BASE + 3) > 0 && count(LOBE_BASE + 1) > 0, "肺葉は 1000 番台で入る");
    assert.equal(summary.resampled, false);
    // 本体の格子へ写せる
    const g = summary.geometry;
    const mapped = mapSlices(g, /** @type {any} */ (lab.shape), { dims: [12, 10, 8], worldToIndex: [1 / 0.7, 0, 0, 10 / 0.7, 0, 1 / 0.8, 0, 20 / 0.8, 0, 0, 0.5, -15, 0, 0, 0, 1] });
    assert.equal(mapped.ok, true);
    assert.equal(reorderLabels(/** @type {any} */ (lab.data), mapped.kMap, 120).length, 960);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
