# CT 肺結節 (remote GPU) — GRAPHY-Next 公式プラグイン

> **研究用です。診断には使わないでください。** 医療機器ではありません。候補には見逃し・偽陽性が含まれます。
> 良悪性・Lung-RADS・Fleischner の分類や経過観察の推奨は出しません。

GRAPHY-Next の 2D ビューアから、CT のシリーズの肺結節の候補を [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) の
`lung_nodules` タスクで探し、1 個ずつ体積・CT 値・径を測ります。セグメンテーションは外部の GPU（Google Colab など）で行い、
**数値は GRAPHY-Next 本体が測ります**（host API H66 `measureLabels`・H33 `measureMask`）。

## 使い方

1. 環境設定 ＞ 外部の計算機 で Google にログインする（Colab の GPU T4 が自動で登録されます）。
2. 2D ビューアで CT のシリーズを開き、「解析」メニュー ＞ **AI** ＞ **CT 肺結節**。
3. 「実行」。送る前に同意画面が出ます（送るのは匿名化したこのシリーズだけ）。
4. 候補の一覧（体積の大きい順）: 肺葉・体積・体積から出した径（同じ体積の球の直径）・3D の径（主軸方向の広がり）・平均 CT 値。
   行を押すと、その結節の重心のスライスへ移動します。
5. ROI マネージャに「nodule 1 (lung_lower_lobe_left)」のような名前で読み込まれます。「SEG で保存」「SR で保存」「CSV で保存」。

## 測り方の注意

- 結節は `lung_nodules` の前景を 26 近傍でつないだ塊 1 つ = 1 個です。大きさで捨てる閾値はありません（1 ボクセルの塊も出ます）。
- **径は 3D の主軸方向の広がりで、アキシャル面の長径・短径（RECIST・Fleischner の測り方）とは別の量です。** SR でも標準の長径・短径のコードには入れていません。
- 肺葉は、結節と重なるボクセルがいちばん多い肺葉（TotalSegmentator `total` の肺葉 5 つ）。重ならなければ「不明」。

## モデルとライセンス

| | ライセンス |
|---|---|
| このプラグインのコード | MIT |
| TotalSegmentator のコード | Apache-2.0 |
| `lung_nodules`・`total` の重み | Apache-2.0（TotalSegmentator v2.18.0 の README の「Openly available for any usage」。`lung_nodules` は BLUEMIND AI 提供・1353 例で学習・一部 LIDC-IDRI） |

計算機には TotalSegmentator **2.18.0** を入れます（版を固定）。

## 必要なもの

GRAPHY-Next 0.4.0 より後の版（H66 と SR の平均値が要ります）。設計は GRAPHY-Next の `fw/lung-nodule-design.md`。

## 開発

```
npm test                                   # 純関数
GRAPHY_TEST_PYTHON=<python> npm test       # 計算機の上のコードの往復（numpy・scipy・nibabel が要る。TotalSegmentator と torch は偽物）
```

本体の実機スパイクは GRAPHY-Next の `automator/src/spike/computeLungNoduleCheck.ts`。
