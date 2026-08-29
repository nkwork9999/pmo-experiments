---
title: "MolLIBRA-GをAqSolDBへ移す — 高得点と多様性を同時に安定させるまで"
emoji: "🧪"
type: "tech"
topics: ["machinelearning", "chemistry", "bayesianoptimization", "rdkit", "aqsoldb"]
published: true
---

# 先に結論

MolLIBRA-GをAqSolDB由来の溶解度オラクルへ適用したところ、単に高いスコアを探すだけでは、seedによって最終候補がほぼ同じ骨格へ集中した。5 seedsのTop-10 AUCは `0.7974 ± 0.0434` と悪くない一方、Top-10多様性は `0.4049 ± 0.1979`、seed別には `0.0986〜0.6109` と大きく揺れた。

そこで、過去の高得点分子から作る多様性archive、探索後半ほど強くなる多様性係数、6個のGaussian processの重み下限を追加した。安定化版のseed 0は、公式Top-10 AUC `0.7607`、多様性 `0.4602`、別出力の安定archiveは平均スコア `0.8138`、多様性 `0.6145` だった。GPの1 criticへの崩壊も起きなかった。

ただし、これは「改善完了」ではない。元のseed 0よりAUCが `0.0730` 下がっているうえ、安定化版はまだ1 seedだけである。今回の成果は、失敗の原因を切り分け、次の5-seed検証へ進める状態を作ったことにある。

![全体像](diagrams/mollibra-aqsoldb/figure-01-overview.png)

# なぜAqSolDBで分子最適化を試したのか

PMOのJNK3やGSK3Bは、既に用意された0〜1のactivity oracleを最適化する。一方、AqSolDBでは約1万分子の測定値から溶解度予測器を作り、その予測器を新しいblack-box oracleとして探索器へ渡した。

この設定は実務に近い。手元に測定データがあり、次に測る候補を限られた回数で選びたい、という状況を模擬できる。ただし予測器の外側へ探索が飛ぶと、化学ではなくモデルの誤差を最適化してしまう。そのため、学習分子との類似度や記述子範囲から適用範囲を判定し、全手法へ同じゲートを適用した。

![依存関係](diagrams/mollibra-aqsoldb/figure-02-dependencies.png)

# 最初の実験で分かった問題

最初はAqSolDBのraw logSをそのままPMO式AUCへ入れた。しかしAqSolDBの値の89.4%は負で、仮想的な0点から積分するPMO式とは尺度が合わない。そこで全手法共通で学習範囲を0〜1へ写し、同じ条件でGraph GA、SP-GA、MolLIBRA-Gを比較し直した。

診断では、次の4点が見つかった。

1. CLAMPと溶解度スコアのSpearman相関中央値は `-0.0168` で、後半の候補選択信号としてほぼ機能していなかった。
2. 6個のGPのうちAvalonへ重みが99.9%以上集中し、その後ほぼ回復しなかった。
3. MolLIBRA-Gは探索初期には強いが、critic崩壊後に改善が止まった。
4. 取得値へ固定の多様性項を入れると平均値は改善したが、最終Top-10の多様性を直接保証できなかった。

![診断](diagrams/mollibra-aqsoldb/figure-03-diagnosis.png)

# 5 seedsで見えた「平均だけでは分からない」失敗

CLAMPを外し、取得値へ多様性係数 `0.15` を加えた版をseeds 0〜4、各1,000 oracle callsで実行した。

| Seed | Top-10 AUC | Top-10平均 | 多様性 | 最大RSS |
|---:|---:|---:|---:|---:|
| 0 | 0.8337 | 0.8983 | 0.0986 | 1.02 GiB |
| 1 | 0.7977 | 0.8711 | 0.5414 | 0.96 GiB |
| 2 | 0.8432 | 0.8952 | 0.6109 | 1.02 GiB |
| 3 | 0.7752 | 0.8199 | 0.3633 | 0.77 GiB |
| 4 | 0.7371 | 0.7982 | 0.4103 | 1.04 GiB |

seed 0はAUCだけ見れば良い。しかしTop-10多様性は `0.0986` で、似た分子へ極端に集中している。逆にseed 2はAUC `0.8432` と多様性 `0.6109` を両立した。平均値だけで手法を選ぶと、この出力品質の不安定さを見落とす。

![5 seeds](diagrams/mollibra-aqsoldb/figure-05-seeds.png)

# 安定化版で変えた3点

## 1. 高得点かつ離れた分子を残すarchive

評価済み分子の上位100件から、Tanimoto距離 `0.35` を優先する20分子のarchiveを作る。次候補の新規性は、候補pool内の孤立度25%、現在選択済み候補との距離25%、archiveとの距離50%で計算する。

## 2. 後半ほど多様性を強くする

探索序盤はスコア改善を優先し、後半の集中が起きやすい時期に多様性係数を `0.10` から `0.35` へ二次関数的に増やす。

## 3. GP criticに回復経路を残す

6 criticの重みへtemperature `1.5` と各critic `0.025` の下限を適用する。1 criticが優勢になっても、残りへ合計15%以上の選択確率が残る。

重要なのは、公式Top-10とAUCを変更していないことである。多様性archiveはアプリケーション用の追加出力であり、ベンチマーク値を後から良く見せる仕組みではない。

![安定化アルゴリズム](diagrams/mollibra-aqsoldb/figure-04-algorithm.png)

# seed 0の結果

| 出力 | AUC | 平均スコア | 多様性 |
|---|---:|---:|---:|
| 公式score-ranked Top-10 | 0.7607 | 0.8151 | 0.4602 |
| 安定archive Top-10 | — | 0.8138 | 0.6145 |

最終GP最大重みは `0.2135` で、持続的なcritic崩壊は検出されなかった。archiveは公式Top-10とほぼ同じ平均スコアを保ちつつ、多様性を `0.1543` 高めた。一方、以前の多様性版seed 0と比べると公式AUCは `0.8337` から `0.7607` へ下がった。

したがって、現時点の正しい読み方は「安定化機構は狙った故障を抑えたが、品質との交換条件が大きい可能性がある」である。残り4 seedsを実行し、対応差と信頼区間を出すまでは採用を決めない。

![安定化計画と判定ゲート](diagrams/mollibra-aqsoldb/figure-07-stability.png)

# 再現物

- 編集可能な全7ページ図: [`mollibra_aqsoldb_results.drawio`](diagrams/mollibra-aqsoldb/mollibra_aqsoldb_results.drawio)
- 全ページPDF: [`mollibra_aqsoldb_results.pdf`](diagrams/mollibra-aqsoldb/mollibra_aqsoldb_results.pdf)
- 5-seed集計: [`summary_seeds_0_4.json`](../supplementary/aqsoldb-stability/summary_seeds_0_4.json)
- 安定化seed 0集計: [`summary_seed0.json`](../supplementary/aqsoldb-stability/summary_seed0.json)
- 凍結した判定計画: [`STABILITY_PLAN.md`](../supplementary/aqsoldb-stability/STABILITY_PLAN.md)

完全な生ログにはローカル絶対pathと大きなcheckpointが含まれるため、公開物には機械可読集計、初期条件、hash、図版を収録した。公式PMO 3課題×5 seedsの再現コードと集計は別記事に分離している。

# 次に検証すること

1. 安定化版をseeds 1〜4へ広げ、全seedで公式Top-10多様性 `0.35` 以上を満たすか確認する。
2. AUC低下がarchive、lambda schedule、GP weight floorのどれに由来するか1要因ずつ外す。
3. AqSolDB独自オラクルだけで結論を出さず、公開Leaderboardと明確な提出経路を持つ外部ベンチへ移植する。

3点目について、2026年8月時点の候補監査は [`benchmark-selection-2026.md`](../docs/benchmark-selection-2026.md) にまとめた。
