# 三比特 14-CNOT 线路模板分类体系（Taxonomy）

本文档梳理三比特任意酉矩阵（$\mathrm{U}(8)$ / $\mathrm{PU}(8)$，允许任意单比特门、无辅助比特）在最优最坏情况计数 **14 个 CNOT** 下，全部 $3^{14} = 4{,}782{,}969$ 种 CNOT 作用顺序（arrangement / list）的完整包含关系与理论判定状态，对应稿件 [`manuscript/main.tex`](./manuscript/main.tex) 第三节（Section III）及证书代码 [`certificate/`](./certificate/)。

**基本约定**
- 三根量子线记为 $a, b, c$（对应 qubit `0, 1, 2`），三对量子比特编码为：`x = (a,b)`、`y = (b,c)`、`z = (a,c)`。
- 因为每个 CNOT 前后允许任意单比特门（含 Hadamard），单个 CNOT 的控制/目标方向不影响通用性，因此每个长度为 14 的模板由 `{x, y, z}^14` 中的字符串唯一标识。
- **等价类**：在 6 种量子比特重标号（$S_3$）与 2 种时间顺序反演（$C_2$）构成对称群 $S_3 \times C_2$（阶为 12）作用下的轨道。

---

## 1. 分类体系示意图（Mermaid）

```mermaid
flowchart TD
    ALL["全部 14-CNOT 序列 | 3^14 = 4,782,969 条 (399,310 类)"]

    TRIPLE["含同边三连 (如 xxx) | 3,255,993 条 / 68.07% (271,674 类) | 严格证明: 不通用 (有效参数 ≤ 62)"]
    TF["不含同边三连 (必要条件) | 1,526,976 条 / 31.93% (127,636 类)"]

    NONREP["无连续同边两连 (Theorem 3, 充分条件) | 24,576 条 / 0.51% (2,080 类) | 100% 严格证明通用 (nonrepeating14.py)"]
    DOUBLE["含至少一处同边两连、无三连 | 1,502,400 条 / 31.41% (125,556 类)"]

    DF["Dong & Fan [3] 两个模板 | 12 条 (2 类: 交替 xy... / 循环 xyz...) | Theorem 2 重证 (verify14.py, 55 行)"]
    THM3_NEW["Theorem 3 新增无重复模板 | 24,564 条 (2,078 类)"]

    PROV_DBL["严格证明通用 (Sec. III.E, lists14.py) | 522,648 条 / 10.93% (43,629 类) | 含 408 条 (36 类) 线性近邻新模板"]
    LOWRANK["随机点导数秩低于 54 (list_ranks.py) | 22,656 条 / 0.47% | 数值表明不通用"]
    OPEN["导数满秩但 mod-2 上同调配对全为 0 | 957,096 条 / 20.01% | 悬而未决 (Open)"]

    ALL --> TRIPLE
    ALL --> TF

    TF --> NONREP
    TF --> DOUBLE

    NONREP --> DF
    NONREP --> THM3_NEW

    DOUBLE --> PROV_DBL
    DOUBLE --> LOWRANK
    DOUBLE --> OPEN

    classDef proved fill:#e6f4ea,stroke:#1e8e3e,stroke-width:1.5px,color:#134e2a;
    classDef ref fill:#e8f0fe,stroke:#1a73e8,stroke-width:1.5px,color:#174ea6;
    classDef nonuniv fill:#fce8e6,stroke:#d93025,stroke-width:1.5px,color:#8c1d18;
    classDef open fill:#fef7e0,stroke:#f9ab00,stroke-width:1.5px,color:#7a4f01;
    classDef neutral fill:#f1f3f4,stroke:#5f6368,stroke-width:1.5px,color:#202124;

    class ALL,TF,DOUBLE neutral;
    class NONREP,THM3_NEW,PROV_DBL proved;
    class DF ref;
    class TRIPLE,LOWRANK nonuniv;
    class OPEN open;
```

> **合计已严格证明通用的 14-CNOT 模板** = `Theorem 3 (24,576 条 / 2,080 类)` + `含两连已证集合 (522,648 条 / 43,629 类)` = **`547,224 条`（`45,709 类`，占全部序列的 11.44%，占无三连序列的 35.84%）**，全部代表收录于 [`results/lists14.txt`](./results/lists14.txt)。

---

## 2. 纯文本层级树示意图（终端/文档直读版）

```text
全部 14-CNOT 序列: 3^14 = 4,782,969 条 [100.00%] (399,310 等价类)
│
├── 含同边三连 (如 xxx): 3,255,993 条 [68.07%] (271,674 类)
│     └── [严格否定] 一定不通用 (3 个连续同边 CNOT 坍缩为一般 2Q 门，剩余有效参数 <= 62 < 63)
│
└── 不含同边三连 [必要条件]: 1,526,976 条 [31.93%] (127,636 类)
      │
      ├── 无连续同边两连 [Theorem 3, 充分条件]: 24,576 条 [0.51% / 无三连中 1.61%] (2,080 类)
      │     ├── [100% 严格证明通用] 由 nonrepeating14.py 在 ~15 s 内完成验证
      │     ├── ├─ Dong & Fan [3]: 12 条 (2 类)
      │     │   │    ├─ 线性交替 (bc,ab)^7      [xyxyxyxyxyxyxy]: 6 条 (1 类) -> Theorem 2 (verify14.py, 55 行)
      │     │   │    └─ 三边循环 (ab,bc,ac)^4abbc [xyzxyzxyzxyzxy]: 6 条 (1 类)
      │     │   └─ 本文 Theorem 3 新增无重复模板: 24,564 条 (2,078 类)
      │
      └── 含同边两连、无三连: 1,502,400 条 [31.41% / 无三连中 98.39%] (125,556 类)
            │
            ├── [严格证明通用] mod-2 二次上同调配对非零 (lists14.py):
            │     522,648 条 [10.93% / 无三连中 34.23%] (43,629 类)
            │     └─ 其中纯线性近邻 (仅 2 条边): 408 条 (36 类，如 xxyyxyxyxyxyxy)
            │
            ├── [数值表明不通用] 随机角度处导数秩 < 54 (list_ranks.py):
            │     22,656 条 [0.47% / 无三连中 1.48%]
            │
            └── [悬而未决 Open] 导数满秩 (54)，但全部 406 个 z_m z_n 配对均为 0:
                  957,096 条 [20.01% / 无三连中 62.68%]
                  (注: 后两类合计 979,752 条，对应 81,927 个等价类)
```

---

## 3. 完整分类统计总表

| 层级与类别 | 组合条件 | 序列数 | 占全部 ($3^{14}$) | 占无三连 | 等价类数 ($S_3\times C_2$) | 通用性结论 | 依据 / 验证脚本 | 代表序列 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| **全部 14-CNOT 序列** | 任意长度 14 序列 | 4,782,969 | 100.00% | — | 399,310 | 混合 | $3^{14}$ 枚举 | — |
| ├─ **含同边三连** | 存在连续 3 个同边 CNOT | 3,255,993 | 68.07% | — | 271,674 | **严格不通用** | 参数计数（$\le 62 < 63$） | `xxxyxyxyxyxyxy` |
| └─ **不含同边三连** | 任意连续 3 个不全相同 | 1,526,976 | 31.93% | 100.00% | 127,636 | 必要条件（混合） | Sec. III.E | — |
| &emsp;├─ **无连续两连（Theorem 3）** | 任意相邻 2 个不同边 | **24,576** | 0.51% | 1.61% | **2,080** | **100% 严格通用** | [`nonrepeating14.py`](./certificate/nonrepeating14.py) | `xyxzxyzyxzyxyz` |
| &emsp;│&emsp;├─ *子集：Dong & Fan 模板 1* | 仅 2 边交替 `(bc,ab)^7` | *6* | *0.00%* | *0.00%* | *1* | **严格通用** | Dong & Fan [3] / **Thm 2** ([`verify14.py`](./certificate/verify14.py)) | `xyxyxyxyxyxyxy` |
| &emsp;│&emsp;├─ *子集：Dong & Fan 模板 2* | 3 边循环 `(ab,bc,ac)^4 ab bc` | *6* | *0.00%* | *0.00%* | *1* | **严格通用** | Dong & Fan [3] / **Thm 3** | `xyzxyzxyzxyzxy` |
| &emsp;│&emsp;└─ *子集：Thm 3 新增无重复* | 其余无连续重复序列 | *24,564* | *0.51%* | *1.61%* | *2,078* | **严格通用** | **Thm 3** ([`nonrepeating14.py`](./certificate/nonrepeating14.py)) | `xyxyxyxyxyzxyz` |
| &emsp;└─ **含同边两连、无三连** | 至少一处 `xx`/`yy`/`zz`，无三连 | 1,502,400 | 31.41% | 98.39% | 125,556 | 混合（分以下三类） | [`lists14.py`](./certificate/lists14.py), [`list_ranks.py`](./scripts/list_ranks.py) | — |
| &emsp;&emsp;├─ **已证通用（含两连）** | 406 个 $z_mz_n$ 中至少一个为 1 | **522,648** | 10.93% | 34.23% | **43,629** | **严格通用** | Sec. III.E ([`lists14.py`](./certificate/lists14.py)) | `xxyyxyxyxyxyxy` |
| &emsp;&emsp;├─ **导数低秩** | 随机点 $\operatorname{rank}(df_{\mathcal L}) < 54$ | 22,656 | 0.47% | 1.48% | *(两类共* | **数值表明不通用** | Sec. III.E ([`list_ranks.py`](./scripts/list_ranks.py)) | *(双精度检验)* |
| &emsp;&emsp;└─ **悬而未决（Open）** | 导数满秩 54 且 $f_{\mathcal L}^*u_{\mathcal Q}=0$ | 957,096 | 20.01% | 62.68% | *81,927 类)* | **Open**（mod-2 不可判） | Sec. III.E / Discussion | *(如部分两连序列)* |
| **合计：本文已严格证明通用** | Theorem 3 $\cup$ 含两连已证 | **547,224** | **11.44%** | **35.84%** | **45,709** | **严格通用** | [`results/lists14.txt`](./results/lists14.txt) | 见上 |

---

## 4. 专题视图：线性近邻拓扑（仅用 2 条边 $a\text{--}b\text{--}c$）

如果硬件只允许三比特一维链式近邻连接（即序列仅包含 `x` 和 `y`，不含 `z`），不含同边三连的序列共有 **3,660 条（322 个等价类）**：

| 线性近邻子类 | 序列数 | 等价类数 | 通用性状态 | 说明与代表 |
| :--- | ---: | ---: | :--- | :--- |
| 严格交替（无两连） | 6 | 1 | **严格通用** | Dong & Fan 模板 1 / **Theorem 2** (`xyxyxyxyxyxyxy`) |
| 含同边两连、已证通用 | 408 | 36 | **严格通用** | 本文 Sec. III.E 新增（如 `xxyxyxyxyxyxyx`、`xxyyxyxyxyxyxy`） |
| **线性近邻已证通用合计** | **414** | **37** | **严格通用** | 即使在一维链拓扑下，也不必严格一步一交替 |
| 其余无三连线性序列 | 3,246 | 285 | 未证明（含低秩与 Open） | 如 `xxyxxyxxyxxyxx` 等 |

---

## 5. 逻辑包含链（为什么含两连模板不与 Theorem 3 矛盾）

各个集合满足如下严格的嵌套包含关系：

$$
\underbrace{\text{Dong \& Fan [3]}}_{12\text{ 条}}
\subsetneq
\underbrace{\text{Theorem 3（无连续两连）}}_{24{,}576\text{ 条，充分条件}}
\subsetneq
\underbrace{\text{本文已证通用（\texttt{lists14.py}）}}_{547{,}224\text{ 条}}
\subseteq
\text{真实通用集合}
\subseteq
\underbrace{\text{导数满秩集合}}_{1{,}504{,}320\text{ 条}}
\subsetneq
\underbrace{\text{无同边三连}}_{1{,}526{,}976\text{ 条，必要条件}}
\subsetneq
\underbrace{\text{全部序列}}_{4{,}782{,}969\text{ 条}}
$$

- **充分条件（Theorem 3）**：“无同边两连 $\implies$ 通用”，规则极简洁、无例外，覆盖 24,576 条序列。
- **必要条件**：“通用 $\implies$ 无同边三连”，因为一旦出现 3 个连续同边 CNOT（如 `xxx`），该段连同其间单比特门最多形成一个通用两比特门（15 维），总有效参数降至 $\le 62 < 63$，必然不通用。
- **过渡带（含同边两连、无三连）**：既有大量严格通用的模板（如 `xxyyxyxyxyxyxy`，本文已证 522,648 条），也有不通用（至少 22,656 条导数不满秩）以及 mod-2 上同调判据失效的 957,096 条 Open 序列。其中两连之所以可以不抵消，是因为两个同边 CNOT 之间夹着任意单比特门，构成有效的两-CNOT 纠缠模块。
