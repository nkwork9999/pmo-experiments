---
title: "分子最適化を測る - 250回のPMO実験と自作ADMEオラクル"
emoji: "🧪"
type: "tech"
topics: ["machinelearning", "chemistry", "drugdiscovery", "rdkit", "tdc"]
published: false
---

# アイデア

分子を少しずつ変え、薬らしさや標的活性のスコアを上げていく。

文章にすると単純だが、分子最適化の手法を公平に比べるのは難しい。ある手法は同じ分子を何度も評価し、別の手法は無効な分子を大量に作る。初期分子が違えば、アルゴリズムの差より出発点の差を測ってしまう。最後に見つけた1分子だけを比べれば、早く良い分子へ到達したかも分からない。

さらに、自作の物性予測器を目的関数にすると別の問題が加わる。最適化器は化学を改善するだけでなく、予測器が間違える領域を探すからである。

今回はこの問題を2つの成果物に分けた。

1. 5種類の最適化手法を、同じ初期集団、同じオラクル、同じ1000-call予算で比較する
2. TDCの実用規模ADMEデータから溶解度オラクルを作り、適用範囲の外を明示的に扱う

```mermaid
flowchart LR
    Q["分子最適化をどう測るか"] --> B["成果物1<br/>厳密なPMOベンチマーク"]
    Q --> O["成果物2<br/>実データ由来の自作オラクル"]
    B --> B1["5手法 × 5目的 × 10 seeds"]
    B1 --> B2["250 runs<br/>各1000 unique calls"]
    O --> O1["AqSolDB 9,982分子"]
    O1 --> O2["scaffold CV + 適用範囲ゲート"]
    classDef k fill:#f3f8ff,stroke:#69c,color:#333;
    class B,O k;
```

この記事では、最高スコアだけではなく、予算、ばらつき、壁時間、予測器の外挿まで含めて結果を読む。

# PMOで測っているもの

PMOは Practical Molecular Optimization の略である。ここでは、分子を入力すると1つのスコアを返す関数を**オラクル**と呼ぶ。

```text
SMILES → オラクル → スコア
```

オラクルはQEDのような計算式でも、学習済み活性予測器でもよい。最適化器の仕事は、限られた呼び出し回数の中で高得点の分子を見つけることである。

今回扱った目的は5つである。

| オラクル | 何を表すか | 読み方 |
|---|---|---|
| QED | drug-likenessの合成指標 | 高いほどよい |
| DRD2 | ドーパミンD2受容体の予測活性 | 高いほどよい |
| GSK3B | GSK3βの予測活性 | 高いほどよい |
| JNK3 | JNK3の予測活性 | 高いほどよい |
| Celecoxib rediscovery | celecoxibとの類似性 | 高いほど既知分子に近い |

大事なのは、1000回の評価を「1000回ループした」と定義しなかったことだ。正準化後に初めて現れた有効なSMILESだけを1 callと数えた。

```mermaid
flowchart TD
    S["候補SMILES"] --> V{"RDKitで有効?"}
    V -->|いいえ| R0["0点・予算を消費しない"]
    V -->|はい| C["canonical SMILESへ変換"]
    C --> D{"評価済み?"}
    D -->|はい| CACHE["キャッシュ値を返す<br/>予算を消費しない"]
    D -->|いいえ| CALL["オラクルを1回呼ぶ"]
    CALL --> TRACE["call_idx, smiles, scoreを保存"]
    classDef bad fill:#fff3f3,stroke:#d66,color:#333;
    classDef good fill:#f2fbf4,stroke:#69a875,color:#333;
    class R0 bad;
    class TRACE good;
```

これで、無効分子を大量生成する手法や同じ分子を何度も提案する手法が、見かけ上だけ多く探索することを防げる。

# 最後の1分子ではなく探索曲線を測る

評価指標は AUC Top-10 とした。呼び出し回数 (t) までに見つかった上位10件の平均を (m_t) とすると、離散的には次の量に相当する。

$$
\mathrm{AUC}_{10}=\frac{1}{B}\sum_{t=1}^{B}m_t
$$

(B) は予算で、今回は1000である。

この指標は、最終スコアだけでなく**どれだけ早く良い候補へ到達したか**を含む。最終的に同じ分子を見つけても、100 callで見つけた手法は900 callで見つけた手法より高くなる。

```mermaid
flowchart LR
    A["早く良い分子を発見"] --> AH["その後の曲線も高い"] --> AA["AUCが大きい"]
    B["最後だけ良い分子を発見"] --> BL["曲線の大半は低い"] --> BA["AUCは小さい"]
    classDef good fill:#f2fbf4,stroke:#69a875,color:#333;
    classDef bad fill:#fff3f3,stroke:#d66,color:#333;
    class AA good;
    class BA bad;
```

# 比較した5つの手法

全手法はseedごとに同じZINC初期集団100分子から開始した。これにより、同じseedどうしを対応のある実験として比較できる。

| 手法 | 探索の仕方 | 新しい分子を生成するか | 実装上の位置づけ |
|---|---|---:|---|
| Screening | ZINCをseed固定のランダム順で評価 | しない | 最小ベースライン |
| Graph GA | 分子グラフ上で交叉・変異 | する | `mol_opt`の公式演算子を接続 |
| SMILES GA | 文脈自由文法の遺伝子を変異 | する | `mol_opt`の公式文法変異を接続 |
| GPBO | Morgan fingerprint上のGP-UCBでZINC候補を選択 | しない | scikit-learnによるCPU fallback |
| SP-GA | Graph GAの候補をRandom Forestで事前選別 | する | 共通ハーネスへの自作移植 |

GPBOは公式実装そのものではない。公式コードが古いPython、GPyTorch、BoTorchを前提としていたため、共有Python 3.11環境では、固定ZINCライブラリをMorgan fingerprintとGaussian Processで順位付けするCPU版に置き換えた。したがって、ここでの「GPBO」は公式手法の完全再現ではなく、ベイズ最適化の比較用fallbackである。

SP-GAは、Graph GAより多くの子候補を作るが、すべてを高価なオラクルへ渡さない。

```mermaid
flowchart LR
    P["現在の集団"] --> G["Graph GA演算子で<br/>必要数の4倍を生成"]
    G --> RF["Random Forest surrogate"]
    RF --> ACQ["平均予測<br/>+ 0.35 × 不確実性<br/>+ 0.15 × 新規性"]
    ACQ --> TOP["上位32候補だけ選択"]
    TOP --> O["本物のオラクルで評価"]
    O --> P
    classDef k fill:#f3f8ff,stroke:#69c,color:#333;
    class RF,ACQ k;
```

surrogateの予測値は最終スコアには使わない。trace、集団のfitness、評価指標に入るのは本物のオラクル値だけである。

# 実験条件

実験は次の直積で行った。

```text
5 methods × 5 oracles × 10 seeds = 250 runs
```

- 予算: 各run 1000 unique valid oracle calls
- seeds: 0〜9
- 初期集団: seedごとに共通のZINC 100分子
- Python: 3.11.12
- PyTDC: 1.1.15
- RDKit: 2023.9.6
- scikit-learn: 1.2.2
- 実行環境: ローカルCPU

scikit-learnを1.2.2へ固定したのには理由がある。新しい版との組み合わせではGSK3BとJNK3オラクルが黙って0.0を返すケースがあったためである。起動時にQED、DRD2、GSK3B、JNK3が非ゼロ値を返すsanity testも追加した。

長時間実験は1 runごとに別プロセスで保存し、`summary.json` が存在するrunを再開時にスキップした。途中停止を何度挟んでも、完了済みrunをやり直さない。

```bash
./scripts/run_grid.sh 1000 \
  "0 1 2 3 4 5 6 7 8 9" \
  "screening graph_ga smiles_ga gpbo sp_ga"
```

最終検査は250件、重複なし、`n_calls != 1000` が0件、失敗0件だった。

# 結果

AUC Top-10の平均±標準偏差を示す。太字は各オラクル内の最高平均である。

| 手法 | Celecoxib | DRD2 | GSK3B | JNK3 | QED |
|---|---:|---:|---:|---:|---:|
| GPBO | 0.3757±0.0078 | 0.6518±0.0260 | **0.4943±0.0322** | 0.2281±0.0155 | **0.9294±0.0027** |
| Graph GA | 0.3357±0.0225 | 0.7196±0.0790 | 0.3860±0.0762 | 0.1977±0.0696 | 0.9207±0.0049 |
| Screening | 0.2851±0.0079 | 0.1871±0.0633 | 0.2264±0.0259 | 0.1295±0.0147 | 0.9252±0.0041 |
| SMILES GA | 0.2811±0.0172 | 0.7089±0.1007 | 0.3888±0.0579 | 0.1675±0.0406 | 0.9239±0.0057 |
| SP-GA | **0.3764±0.0350** | **0.7634±0.1065** | 0.4747±0.0398 | **0.2327±0.0948** | 0.9211±0.0038 |

![5手法×5オラクルの平均AUC](../sub1-baseline/figures/heatmap.png)

平均順位だけを見ると、手法の性格が見える。

- QEDはどの手法も早い段階で0.9付近へ達し、差がほとんどない
- DRD2ではGraph GA、SMILES GA、SP-GAがScreeningを大きく上回る
- GSK3BではGPBOが最高で、SP-GAが続く
- JNK3は全体に難しく、seed間のばらつきも大きい
- CelecoxibではSP-GAとGPBOがほぼ同じ平均AUCだが、最終Top-1はSP-GAが高い

曲線を見ると、同じ平均値だけでは分からない違いが見える。

![Celecoxib rediscoveryの探索曲線](../sub1-baseline/figures/curve_celecoxib_rediscovery.png)

CelecoxibではGPBOが序盤に急上昇してから停滞する。一方SP-GAは中盤以降も改善し、最後は上回る。固定ライブラリから選ぶ方法と、新しい分子を生成する方法の違いがそのまま曲線へ出た。

![DRD2の探索曲線](../sub1-baseline/figures/curve_drd2.png)

DRD2ではSP-GAの立ち上がりが速い。ただしIQR帯が広く、seed依存性も大きい。平均だけで「常に強い」とは言えない。

![GSK3Bの探索曲線](../sub1-baseline/figures/curve_gsk3b.png)

GSK3BではGPBOとSP-GAが序盤から優位である。Graph GAにsurrogate選別を加える価値が最もはっきり出た目的でもある。

# 平均差を「勝ち」と呼ぶ前に

同じseedのGraph GAとSP-GAは同じ初期集団から始まる。そこで、各seedのAUC差

$$
d_s=\mathrm{AUC}_{\mathrm{SP-GA},s}-\mathrm{AUC}_{\mathrm{Graph\ GA},s}
$$

を作り、10個の対応差にbootstrapを適用した。

| オラクル | 平均差 | 95% CI | bootstrap p |
|---|---:|---:|---:|
| Celecoxib | +0.0407 | [0.0210, 0.0593] | 0.000 |
| DRD2 | +0.0438 | [-0.0056, 0.0951] | 0.094 |
| GSK3B | +0.0887 | [0.0537, 0.1245] | 0.000 |
| JNK3 | +0.0350 | [-0.0077, 0.0734] | 0.089 |
| QED | +0.0004 | [-0.0014, 0.0025] | 0.669 |

この結果から言えるのは、**予算1000・今回の10 seedsでは、SP-GAがGraph GAよりCelecoxibとGSK3Bで高いAUCを示した**ことまでである。

DRD2とJNK3は平均ではSP-GAが上だが、95%区間が0をまたぐ。QEDには実質的な差がない。さらに、このp値は探索的なbootstrap値で、多重比較補正をしていない。5目的すべてに一般化した勝利とは読まない。

# 性能と計算時間は別の軸である

オラクル呼び出し回数を揃えても、最適化器自身の計算量は揃わない。1 runの平均壁時間は目的によって次の範囲だった。

| 手法 | 平均壁時間の範囲 | 主な計算 |
|---|---:|---|
| Screening | 1.8〜27.0秒 | 候補の順番を決めるだけ |
| Graph GA | 46.2〜184.1秒 | グラフ交叉・変異 |
| SMILES GA | 51.7〜215.5秒 | 文法encode/decode・変異 |
| SP-GA | 143.2〜204.8秒 | 大量候補生成＋Random Forest再学習 |
| GPBO | 219.2〜588.9秒 | Gaussian Process再学習＋2000候補予測 |

今回のオラクルは比較的軽いので、surrogateを使うSP-GAは時間短縮になっていない。SP-GAの価値は**同じオラクル予算からより良い候補を選ぶこと**であり、ローカルCPUの壁時間を短くすることではなかった。

高価な実験・量子化学計算・外部APIがオラクルなら、1 call節約の価値は大きくなる。そのとき初めて、surrogateに費やす数分が割に合う可能性がある。

# 第2の成果物: 実データからオラクルを作る

ベンチマーク用オラクルだけでなく、自分の物性予測器を同じ予算管理へ接続した。

最初の試作は42分子しかなく、ランダムCVの (R^2) は0.031だった。この規模では「予測器を最適化した」と主張できない。そこでTDCの `Solubility_AqSolDB` へ差し替えた。

```mermaid
flowchart LR
    D["TDC Solubility_AqSolDB<br/>9,982分子"] --> C["canonicalize・重複排除"]
    C --> FP["Morgan fingerprint<br/>radius 2 / 1024 bit"]
    FP --> CV["Murcko scaffold<br/>5-fold CV"]
    CV --> M["ExtraTrees<br/>300 trees"]
    M --> O["CustomPropertyOracle"]
    O --> GA["Naive GA<br/>1000 calls × 3 seeds"]
    classDef k fill:#f3f8ff,stroke:#69c,color:#333;
    class CV,O k;
```

ランダム分割ではなくscaffold分割を使った。似た骨格が訓練側と検証側へ分かれて入ると、未知骨格への性能を過大評価するためである。

## 予測器のscaffold CV

| 指標 | 平均 | 標準偏差 |
|---|---:|---:|
| MAE | 1.299 | 0.136 |
| R² | 0.426 | 0.324 |

(R^2) の平均は最低ゲートとして置いた0.4を超えた。しかし標準偏差0.324は大きい。骨格によって当たりやすさがかなり違い、強い万能オラクルが完成したとは言えない。

## 3 seedsの最適化

| seed | AUC Top-10 | Top-1 | 最終Top-10平均 | calls | 壁時間 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.1313 | 0.7218 | 0.5232 | 1000 | 79.5秒 |
| 1 | 0.2730 | 0.7218 | 0.5756 | 1000 | 62.7秒 |
| 2 | 0.2384 | 0.7218 | 0.4720 | 1000 | 56.2秒 |
| 平均±標準偏差 | 0.2142±0.0739 | 0.7218±0.0000 | 0.5236±0.0518 | 1000 | 66.1±12.0秒 |

Top-1が全seedで同じことは、探索が安定した証拠とは限らない。初期集団に訓練分子を含むため、同じ既知高スコア分子を再発見した可能性がある。新規分子設計の評価には、訓練分子を初期集団から外し、scaffold非重複の外部候補で検証する必要がある。

# 最適化器は予測器の穴を探す

予測器を最大化すると、訓練分布から遠い分子へ進んで不自然な高得点を得ることがある。これは物性改善ではなく、外挿誤差の最適化である。

そこで、予測値とは別に適用範囲係数 (p(x)) を実装した。

$$
p(x)=
\begin{cases}
0 & \text{invalid, MW超過, またはLogP超過}\\
1 & s(x)\ge s_{\min}\\
s(x)/s_{\min} & s(x)<s_{\min}
\end{cases}
$$

(s(x)) は訓練集合への最大Morgan/Tanimoto類似度である。テストで使った既定例は、最小類似度0.3、最大分子量600、最大LogP 6だった。

```mermaid
flowchart TD
    X["候補分子"] --> VALID{"有効・MW≤600・LogP≤6?"}
    VALID -->|いいえ| ZERO["penalty = 0"]
    VALID -->|はい| SIM["訓練集合への最大Tanimoto"]
    SIM --> HIGH{"similarity ≥ 0.3?"}
    HIGH -->|はい| ONE["penalty = 1"]
    HIGH -->|いいえ| SOFT["penalty = similarity / 0.3"]
    classDef bad fill:#fff3f3,stroke:#d66,color:#333;
    classDef good fill:#f2fbf4,stroke:#69a875,color:#333;
    class ZERO bad;
    class ONE good;
```

今回の新しいAqSolDB実験で得た上位30件は、最大訓練類似度が0.429〜1.000、分子量47.1〜420.3、LogP -4.10〜0.22だった。少なくともこの単純な閾値では全件が範囲内で、42分子版で見られた巨大・高疎水性分子への暴走は再現しなかった。

ただし、適用範囲ゲートはユーティリティとして実装・テストした段階で、上の3-seed実験スコアにはまだ掛けていない。制約なし結果と制約あり結果を同じものとして報告しないためである。次は別オラクル名で保存し、同一seedで比較する。

# 2D、3D、そして今回分かったこと

今回のベンチマークは主に2D表現である。

- Graph GAは結合グラフを編集する
- SMILES GAは文字列文法を編集する
- GPBOとSP-GAのsurrogateはMorgan fingerprintを見る
- 自作溶解度オラクルもMorgan fingerprintを入力とする

3D幾何学的事前知識はまだ入っていない。ここで、いきなり3D同変モデルへ進む前に強い2Dベースラインを作る意味が出る。3Dモデルが良くても、比較対象の2D実装や予算管理が弱ければ、幾何学の寄与を分離できないからである。

```mermaid
flowchart LR
    A["厳密な予算管理"] --> B["強い2D探索・予測ベースライン"]
    B --> C["CheMeleonなど事前学習表現"]
    C --> D["複数conformer + 3D記述子"]
    D --> E["SchNet / PaiNN / EGNN"]
    E --> F["2D vs 3D vs 融合を<br/>同じsplit・seedで比較"]
    classDef k fill:#f3f8ff,stroke:#69c,color:#333;
    class A,B k;
```

3Dへ進むときの研究課題は次の形になる。

> 小規模な物性データにおいて、回転不変・同変な3D表現は、強い2D表現を超える情報をどの条件で提供するか。

「3Dモデルのスコアが高かった」で終わらせず、conformer数、回転augmentation、2D融合、計算時間、seed間分散を同じ枠組みで測る必要がある。

# 限界

今回の結果には明確な限界がある。

- 予算は1000 callsであり、TDC PMOのより大きい標準予算を完全再現した結果ではない
- GPBOは公式実装ではなく、固定ライブラリ上のCPU fallbackである
- 5オラクルはPMO全体の一部で、他の目的へそのまま一般化できない
- bootstrapは10 pairsの探索的解析で、多重比較補正をしていない
- AUCが高くても、合成可能性、毒性、選択性、新規性を保証しない
- AqSolDBオラクルのscaffold CVは分散が大きく、外部データ検証も未実施である
- 適用範囲ゲートは実装済みだが、制約付き最適化比較は未実施である
- 3D情報、複数conformer、回転不変・同変モデルは今回の実験対象外である

とくに、オラクル最適化の高得点を実験的な物性改善と同一視してはいけない。オラクルは測定装置ではなくモデルであり、モデルには適用範囲がある。

# 再現方法

ベンチマーク側は次で再現できる。

```bash
cd sub1-baseline
uv sync --python 3.11
.venv/bin/pytest -q
./scripts/run_grid.sh 1000 \
  "0 1 2 3 4 5 6 7 8 9" \
  "screening graph_ga smiles_ga gpbo sp_ga"
.venv/bin/python -m pmo_benchmark.plot
```

完了済みの単位runはスキップされる。結果は `results/{method}/{oracle}/seed{n}/budget1000/` に保存され、`trace.csv` と `summary.json` を持つ。

自作オラクル側は次で再現できる。

```bash
cd sub2-custom-oracle
uv sync --python 3.11
.venv/bin/pytest -q
.venv/bin/python -m scripts.run_experiment \
  --dataset Solubility_AqSolDB \
  --budget 1000 \
  --seeds 0 1 2
```

# まとめ

```mermaid
flowchart TD
    R["今回確定したこと"] --> R1["250/250 runs完走<br/>予算違反0・失敗0"]
    R --> R2["SP-GAはGraph GA比で<br/>CelecoxibとGSK3Bを改善"]
    R --> R3["DRD2・JNK3・QEDは<br/>有意差を確定できない"]
    R --> R4["AqSolDB 9,982分子へ拡張<br/>scaffold CV R² 0.426"]
    R --> R5["適用範囲ゲートを実装"]
    N["次に必要なこと"] --> N1["制約あり/なしの同一seed比較"]
    N --> N2["外部検証と訓練分子を除いた探索"]
    N --> N3["強い2D表現の後に3D比較"]
    classDef good fill:#f2fbf4,stroke:#69a875,color:#333;
    class R1,R2,R4,R5 good;
```

一番大きな学びは、分子最適化では「高い数字を出す」前に、何を1 callと数え、どの出発点から始め、どの時点までの曲線を比べ、予測器のどこまでを信じるかを固定しなければならない、ということだった。

surrogateは万能ではない。GSK3BとCelecoxibではGraph GAを改善したが、QEDでは意味のある差がなく、計算時間も増えた。自作オラクルも、42件から9,982件へ増やせば終わりではなく、scaffold分割、外挿検知、外部検証が必要だった。

この土台ができて初めて、CheMeleonや3D同変モデルを追加したときに、改善が表現学習によるものか、評価条件の違いによるものかを切り分けられる。

# 参考

- Therapeutics Data Commons: https://tdcommons.ai/
- TDC source: https://github.com/mims-harvard/TDC
- Practical Molecular Optimization benchmark implementations: https://github.com/wenhao-gao/mol_opt
- RDKit: https://www.rdkit.org/
- dmol-book: https://dmol.pub/
- dmol-book Chapter 9, Input Data & Equivariances: https://dmol.pub/dl/data.html
- AqSolDB: https://doi.org/10.1038/s41597-019-0151-1
