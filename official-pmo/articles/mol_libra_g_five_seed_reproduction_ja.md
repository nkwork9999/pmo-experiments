---
title: "MolLIBRA-GをM1 Macで再現する — 3課題・5 seeds・30,000 oracle callsの記録"
emoji: "🧬"
type: "tech"
topics: ["machinelearning", "chemistry", "bayesianoptimization", "rdkit", "tdc"]
published: true
---

# 先に結論

分子最適化手法 MolLIBRA-G を、著者コードなしで論文の Algorithm 3〜5から独立実装した。JNK3、GSK3B、Celecoxib rediscoveryの3課題について、同じ初期分子を使うPaired Graph GAと比較し、各5 seeds、各1,000 oracle callsを実行した。

今回の判定基準は単純である。ローカル5-seed平均が、論文Table 1のMolLIBRA-G平均±1標準偏差に入るかを見る。これは「著者実装を完全再現した」という判定ではない。論文に書かれていない設定が残るため、数値の整合性を調べる実務的な基準である。

| 課題 | Paired Graph GA | MolLIBRA-G | 論文 MolLIBRA-G | 判定 |
|---|---:|---:|---:|:---:|
| JNK3 | 0.2323 ± 0.1280 | 0.4725 ± 0.1871 | 0.376 ± 0.156 | 範囲内 |
| GSK3B | 0.4080 ± 0.0470 | 0.6198 ± 0.0925 | 0.520 ± 0.056 | 範囲外 |
| Celecoxib rediscovery | 0.3513 ± 0.0081 | 0.4288 ± 0.0508 | 0.418 ± 0.029 | 範囲内 |

# 何を試したのか

分子最適化では、候補分子を評価するoracleが高価だと仮定する。実験や高価な計算を1回行うたびに料金がかかる、と考えるとよい。PMO-1Kは、その評価を1,000回だけ使って良い分子をどこまで早く見つけられるかを測る。

評価指標はTop-10 AUCである。探索途中の各時点で上位10分子の平均スコアを記録し、その曲線の面積を取る。最後に1個だけ良い分子を見つけるより、早い段階から良い候補を継続して出す手法が高くなる。

```mermaid
flowchart LR
    INIT["ZINCから初期10分子"] --> GA["Graph GAで<br/>交叉・変異"]
    GA --> POOL["候補プール"]
    POOL --> CRITIC["6種類のGP + CLAMPで<br/>oracle前に順位付け"]
    CRITIC --> ONE["上位1分子だけ<br/>oracle評価"]
    ONE --> DATA["評価済み集合へ追加"]
    DATA --> GA
```

通常のGraph GAは生成した子を直接oracleに渡す。MolLIBRA-Gはその前に「批評役」を置く。ECFP、FCFP、Avalon、Pharmacophore、MAP、BoCという6種類の分子表現ごとにGaussian processを作り、Expected Improvementで候補を順位付けする。さらに、課題文と分子を同じ空間へ写す事前学習モデルCLAMPを、探索初期の補助信号として使う。

# なぜ独立実装なのか

参照した論文は [MolLIBRA: Genetic Molecular Optimization with Multi-Fingerprint Surrogates and Text-Molecule Aligned Critic](https://arxiv.org/abs/2602.07002) である。実装時点で著者のMolLIBRAコードは公開されていなかった。そのため、次の区別を崩さないようにした。

- 言えること: 「Algorithm 3〜5に忠実な独立実装」「論文記載の6 fingerprintsと公式CLAMPを使用」「PMO-1Kの記載ハイパーパラメータを使用」
- 言えないこと: 「著者実装のbitwise再現」「著者と同じseed」「差が出たので論文が誤り」

論文が明示する値は、初期10分子、elite 30、10 parent pairs、各5 siblings、oracle batch 1、候補プール300である。一方、fingerprintの半径・長さ・chirality、GPの事前分布や最適化回数、Graph GAのmutation rateなどは明示されない。今回の具体値はすべて `REPRODUCIBILITY.md` に固定した。

# 公平比較の設計

seedごとにZINCから10個の一意なcanonical SMILESを1回だけ選び、両手法が同じmanifestを読むようにした。したがってpaired差は、出発点の違いではなく探索方法の違いを反映しやすい。

ただしPaired Graph GAは論文Table 1の歴史的Graph GAを完全再現したものではない。MolLIBRA-Gと同じ初期10分子、同じ10 pairs × 5 siblings生成器を使い、surrogateなしで子を直接評価する公平比較用controlである。論文のGraph GA列との比較は参考値に留める。

# 実装で見つかった2つの落とし穴

## Oracleの共有buffer

上流PMOのOracleはmutableな空dictionaryを既定引数に持っていた。同じPython processでGraph GAからMolLIBRA-Gへ続けると、前の1,000件が次のrunへ混入しうる。launcherは各unitの開始時にbufferを新しいdictionaryへ交換し、空でなければfail closedするようにした。

## LRU cache上限を越えるbatch

fingerprint cacheを5,000件に制限したところ、1回の変換要求自体が上限を越えた場合、返却前の値がLRUから追い出されてKeyErrorになった。要求中の値を一時mappingへ保持し、永続LRUとは分けて返すよう修正した。修正後は上限到達後も同じfingerprint値を返し、全14テストが通った。

# 5 seedsの結果

MolLIBRA-GとPaired Graph GAのseedごとの差をまとめる。

| 課題 | MolLIBRA-G − Graph GA | MolLIBRA-G勝利seed数 |
|---|---:|---:|
| JNK3 | +0.2401 ± 0.0888 | 5/5 |
| GSK3B | +0.2118 ± 0.0702 | 5/5 |
| Celecoxib rediscovery | +0.0776 ± 0.0519 | 5/5 |

ここで重要なのは、1 seedの値ではなく分布を見ることだ。分子探索は初期10分子と確率的な交叉・変異に強く依存する。seed 0だけでGSK3Bが高い、Celecoxibが低いと判断すると、探索のばらつきと手法差を取り違える。

# 論文値との正式判定

- **JNK3**: ローカル平均 0.4725。論文の1標準偏差区間は [0.220, 0.532]。判定は **範囲内**。
- **GSK3B**: ローカル平均 0.6198。論文の1標準偏差区間は [0.464, 0.576]。判定は **範囲外**。
- **Celecoxib rediscovery**: ローカル平均 0.4288。論文の1標準偏差区間は [0.389, 0.447]。判定は **範囲内**。

「範囲内」は同一実装の証明ではない。反対に「範囲外」も直ちに反証ではない。著者コードにない設定、初期seed、ライブラリ版、候補生成の細部が違うためである。今回の判定は、独立実装が論文報告と同程度の領域へ到達したかを見る再現性チェックである。

# 時間とメモリ

| 手法 | 課題 | 平均時間/seed (h) | 合計時間 (h) | 最大RSS (GiB) |
|---|---|---:|---:|---:|
| Paired Graph GA | JNK3 | 0.02 | 0.11 | 1.35 |
| Paired Graph GA | GSK3B | 0.02 | 0.08 | 1.43 |
| Paired Graph GA | Celecoxib rediscovery | 0.01 | 0.05 | 1.34 |
| MolLIBRA-G | JNK3 | 2.47 | 12.37 | 2.38 |
| MolLIBRA-G | GSK3B | 2.45 | 12.23 | 2.28 |
| MolLIBRA-G | Celecoxib rediscovery | 1.77 | 8.85 | 2.19 |

実行機はMacBook Air M1、16GB unified memoryで、すべてCPU、1 processずつである。6つのGPを並列ではなく順番に学習し、fingerprintとCLAMP出力をcacheした。論文はH200上のMolLIBRA-Gについて、別課題で平均3.32時間/seedを報告している。

中断したrunでは `resources.json` が最後のsegmentだけを表すため、append-onlyな `progress.jsonl` のwall timeが小さくなった点で区切り、segment最大値を合算した。この値はlog間で中断した時間を含まない下限推定である。ピークRSSは全segmentの最大値を使った。

# 再現手順

```bash
uv sync --frozen
uv run pytest -q
uv run python run_mollibra_repro.py \
  --upstream ../sub1-baseline/external/mol_opt \
  --experiment-root experiments-v2 \
  --clamp-repo ../shared/external/clamp \
  --clamp-checkpoint ../shared/models/clamp_clip \
  --methods graph_ga_paired mol_libra_g \
  --oracles jnk3 gsk3b celecoxib_rediscovery \
  --seeds 0 1 2 3 4 \
  --budget 1000

uv run python summarize_mollibra_repro.py \
  --experiment-root experiments-v2
```

完了済みunitは `resources.json` を見て自動skipされる。MolLIBRA-Gは10 callsごとに、評価済みSMILES、スコア、候補pool、GP weights、Python・NumPy・Torchの乱数状態をatomic checkpointへ保存する。

# 今回わかったこと

1. 小規模なMacでも、6 fingerprintsのGPと公式CLAMPを使う探索は16GB内で動かせる。
2. 単一seedは結論を大きく誤らせる。3課題とも5 seedsをpairedで揃える必要があった。
3. 再現研究では、最適化手法そのものだけでなく、buffer、cache、再開、callの一意性を監査する必要がある。
4. 著者コードがない論文では、未記載設定を隠さずledger化することが、スコアを近づけることと同じくらい重要である。

# 限界と次の一手

今回扱ったのは22課題中3課題だけである。全PMO-1Kの総合性能は主張できない。また、GPの設定とfingerprint詳細は著者設定が公開されれば差し替える必要がある。

次の研究候補は3つある。第一に22課題全体へ広げる。第二にcriticごとの寄与とweight推移をseed横断で可視化する。第三に2D fingerprint中心のMolLIBRA-Gと、回転不変・同変な3D表現を同じ1,000-call条件で比較する。ここで初めて、最初に抱いた問い――小規模な分子最適化で幾何学的事前知識が強い2D探索を越えるか――へ戻れる。

# 参照

- [MolLIBRA paper, arXiv:2602.07002](https://arxiv.org/abs/2602.07002)
- [Practical Molecular Optimization benchmark](https://github.com/wenhao-gao/mol_opt)
- [Official CLAMP repository](https://github.com/ml-jku/clamp)
- 実装上の仮定とhash: `REPRODUCIBILITY.md`
- 機械可読集計: [`results/mol-libra-g-3tasks-5seeds/five_seed_summary.json`](../results/mol-libra-g-3tasks-5seeds/five_seed_summary.json)
