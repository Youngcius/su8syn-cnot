# 三比特 CNOT 综合稿件的 arXiv 发布前审阅

**建议完成一次有针对性的实质修订再发布。** 最有辨识度的结果是让奇异分块释放一个可用的相位，以及把两个已知的最优布局推广到所有至多有一次相邻同边重复的布局。两项结果都值得进入标题或摘要。当前风险集中于算法保证的量词、附录 D 的维数论证和数值证据的解释。无需等到解决 15 门存在性或剩余布局的通用性再发布。

## 审阅范围

审阅对象为当前工作区的[英文主稿](../manuscript/main.tex)，正文、附录 A 至 E、图表、程序、CSV、README 和复现路径。以下行号针对审阅快照，主稿 SHA-256 为 `f0ecedc099f6c943b4eb40f8c99066e4fb65489abe6893ee72b7094645baa037`。本地 HEAD 不能代表这些未提交变动。复核时新增的 [docs/main.tex](../docs/main.tex) 与审阅入口逐字节相同，中文分类说明已移到 docs/。未审校中文译稿。三份模拟审稿各自在独立上下文中根据同一份快照完成，未互相交换意见。综合意见另含外部资料核对、全量复算和两个新增的验证实验。没有改动待审原稿、原程序或实验数据。

| 分报告 | 阅读重点 |
|---|---|
| [Reviewer 1](R1.md) | 配对谱、三次式、路径提升、退化输入和 8 门核心 |
| [Reviewer 2](R2.md) | 双覆盖、模二度、分类及附录 D 的核方向 |
| [Reviewer 3](R3.md) | 逐例认证、比较实验、换种子和去掉末步修正的对照 |

## 综合意见

### 五个维度

| 问题 | 判断及依据 |
|---|---|
| Self-contained | 定理 1 的整体框架和交替模式的度数推导基本独立可读。第 323 至 346 行的实六维表示、第 400 至 404 行的规范不变性、第 811 至 816 行的全量计算仍让读者自行补关键步骤。附录 B 给了递推表，没有给全量分类的实现说明。 |
| Complete | 主体贡献已经齐全。明确算法边界、补足附录 D、把两类数值断言限定到观测到的事件即可。开放问题本身不减损完整性。 |
| Accurate | 关键正向证明未发现推翻结论的错误，分类数字通过复算。全输入求解、严格逐例认证、精确不可解集的统计上界超出目前证据。 |
| Professional | 电路图、原始记录、独立有限域检查达到了较好的可核查程度。公开仓库与稿件有版本差，摘要对先行结果的定位仍需修订。 |
| Elegant | “释放一个相位，数三次式的根”和“保留一个相位比特，计算模二度”各有很好的数学动机。最有效的改写是先区分求解和覆盖两个问题，让读者始终知道当前在回答哪一个。 |

### S1　优先改写主结论的量词

**共同阻断项，R1-M1、R3-M1。** 第 73 至 81、110 至 118、467 至 497、983 至 988、1006 至 1008 行需要一起改。第 152 至 156 行的定理 1 本身可以保留。建议在引言直接给出下表的英文版。

| 命题 | 证据范围 | 可承诺的结果 |
|---|---|---|
| 定理 1 | 每个 $U$、每个 pivot | 存在一个 $A$ 奇异的精确 16 门分解 |
| 命题 2 | 几乎所有 $U$、初始选择和坐标，理想路径提升 | 可找到含解的路径，并通过区间缩小逼近解。补充已解起点、合并点和收敛细节 |
| 算法 1 | 有限预算、浮点实现 | 返回经误差检查的电路或报告失败。记录中 15,619 次均成功，最大误差 $1.7724\times10^{-12}$ |

**稿内就有解释这个差别的例子。** 表 2 的循环移位把 $|a,b,c\rangle$ 送到 $|b,c,a\rangle$。对首比特枢轴，$A|b,c\rangle=y_b|c,x\rangle$，故 $A$ 恒为秩 2，$B$ 也一样。循环对称性给出其余两个枢轴的结论。三个切分的算符 Schmidt 秩却均为 4。于是四个离散起点不存在，$\mathcal A^\circ$ 为空，且低秩捷径不适用。程序在此例数值成功，恰好说明程序能处理一些命题 2 没有覆盖的输入。这个例子不反驳定理 1。

**具体补法，R1-M2、R1-m5。** 将 $N$ 定义在非解集，先检测单位圆根和恒零多项式。给出参考相位换成 $w$ 时多项式按 $\pm w^{-3/2}\mathcal P(wz)$ 改变的式子，并说明取收敛的 CSD 子列足以证明局部常值。附录 A.2 将配对曲面上穿孔和分歧纤维的非零坏值与非零临界值一起排除，解释一般坐标的极点选择。把两条提升在合并点首尾相接，合并点作为第一次中点直接验解。若中点无解，保留两端指数不同的一半。由局部常值性，嵌套区间的公共极限一定是解。明确这个理想过程与代码里的近邻跟踪、300 步上限、52 次二分、60 次轮换尝试的关系。算法框补上低秩分支的残差验收、最佳备选和失败出口。

### S2　14 门的正向结论强，负向证明需要一次局部重写

**共同主要问题，R1-M4、R2-M1。** 第 1313 至 1356 行的核方向在含局部冗余的坐标里构造。仅说每个方向作用于不同双门，既不能解释同一星号的三个方向，也没有排除已计入 65 维约化的局域冗余。这关系到额外 22,656 个排除项和未决类的确切总数。三连排除的 3,255,993 个布局已占 68.07%，不受此处影响。

[数学补充第 2 节](technical_notes.md) 给出一条简洁的修补路线。把选中的 $d$ 个双门放宽为任意 $\mathrm{SU}(4)$ 门，在输出端放局部层。参数总数 $65+7d$，局部核方向 $6d$，额外核方向 $d+3$。按最早受影响的双门逐项检查左生成元，得到秩上界 62。这样也绕开了 $\operatorname{Im}\tau=0$ 的奇异层。建议作者逐式核对再纳入附录。

**审后获得的新证据，R2-M3、R3-M5。** 原稿只有一次双精度秩检查。另写的[模素数程序](rank_witness.cpp)用同一组有理正弦、余弦，在全部 80,019 个未决代表上得到模 8191 秩 63，覆盖 957,096 个布局。所有 45,709 个已证通用代表同样通过。可用[计算说明与证明](technical_notes.md)将这项数值观察提升为精确的局部满秩结论。它与附录 D 的维数上界合起来会给出更清晰的结构结论。**局部满秩仍不能判断全局满射。** 第 1010 行应只写本映射的模二顶维点类拉回无法区分这些布局，其他模二方法仍有可能。

### S3　收紧数值证明及统计结论

**共同主要问题，R2-M2、R3-M2。** 第 744 至 750、1226 至 1233、1269 至 1295 行。收缩判据有说服力。建议保留为条件定理，并明确 $|\cdot|$ 为欧氏范数、最后一步无下标的矩阵范数为算子范数。补一行由 Pauli Parseval 得每个混合偏导向量的欧氏范数不超过 $1/4$，再用两次 Cauchy–Schwarz 得 $63/4$。单位圆上实部为正且虚部相同意味着特征值相同，最后利用最近的非平凡八次单位根距 1 大于 $1/2$。

程序用 55 位工作精度计算，200 个 Haar 样本两式左端最大值为 $1.35\times10^{-7}$ 和 $4.21\times10^{-11}$，最大报告半径 $1.051\times10^{-11}$。余量很大。若要用“proved”或“certified”，应指定原始二进制矩阵的精确酉投影及行列式根分支，严格包络投影、三角函数、矩阵运算、修正和半径的舍入误差，保存角度中心和选中的变量。现状更适合写成 “The sufficient inequalities were satisfied numerically at 55-digit working precision for all 200 Haar targets.” 同步调整附录名、讨论和 README。

**共同主要问题，R1-M3、R3-M4。** 第 1002 至 1006、1387 至 1401 行。15 门流程中 10,861 项走三条件求解，4,758 项走低秩捷径，不能说三方程在 15,619 项上全部求解。零失败的单侧上界 $1-0.05^{1/2000}=0.14967\%$ 算得对。只有在协议固定且试验独立同分布时，它才可解释为该容差和预算下的失败概率上界。精确不可解的点也可以离像集极近。建议删去最后的测度推断。说明尝试中切换 pivot，另在附录 E 明写 $Q\mapsto QD_s$、$L_0\mapsto L_0D_s$、$R_1\mapsto D_sR_1$，$D_s^2=I$ 为对角符号阵。这解释了为何 CSD 不变但两道谱条件会改变。

**S3 的另一处可精简证明。** 第 1263 至 1267 行若只主张任意正容差下几乎必然成功，可以删掉对整个阻尼迭代的收敛依赖。正确的相位分支有正概率，连续性保证零点在采样立方体内的相对邻域已满足目标容差。每次独立重启时先验收初始点，即有固定正概率 $p$ 成功，$k$ 次皆失败概率至多 $(1-p)^k$。这不提供可用的时间界，也不能证明浮点程序必停。若要声称局部迭代本身收敛，则保留并补全阻尼下界和接受准则。

### S4　补一个真正有解释力的数值对照

**R3-M3、R1-m4。** 第 969 至 974 行使用的 [exceptional.py](../scripts/exceptional.py) 关闭了随机框架 Newton 和重启，仍调用奇异向量 Newton 修正。我固定相同起点、相同二分结果，分别直接组装和修正后组装，完整重跑了 7,500 次。成功条件均为相位对齐后的最大逐项误差小于 $10^{-10}$。

| 试验 | 直接组装 | 修正后 |
|---|---:|---:|
| Haar | 3,000/3,000 | 3,000/3,000 |
| 近 Toffoli，$10^{-7}$ | 18/300 | 300/300 |
| 近 Toffoli，$10^{-9}$ | 2/300 | 300/300 |
| 近 Fredkin，$10^{-7}$ | 35/300 | 300/300 |
| 近 Fredkin，$10^{-9}$ | 6/300 | 296/300 |
| 全部组，含未列的扰动档位及近单位门 | 6,324/7,500 | 7,493/7,500 |

[重放脚本](probe_bisection.py)与[全量分组结果](bisection_counts.txt)可直接复查。脚本还根据正交内积逐点配对，7,500 次的四点均满足互补关系。原脚本只比对排序后的多重集。七次未达标中三次近单位门没有返回点，四次近 Fredkin 返回电路但误差超限。关于舍入的单一归因缺少对照。建议将本节命名为 “Single-draw bisection and the effect of singular-vector refinement”。

**R3-M5 的另一项发现。** 第 749 至 750、1292 至 1295 行的 18/19 是种子 0 下所返回解的数值秩。只换求解种子，固定同一个目标，随机实正交门从 52 变到 63，随机置换 1 从 51 变到 63，见 [R3](R3.md)。建议按角度原像报告秩，写清阈值。不能据此断言这些目标没有可认证的满秩原像。

### S5　文献定位、行文与发布

**优先权和可检索性。** 这部分是综合审阅的外核。第 73 至 76、96 至 108、110 至 118 行的叙事跳过了关键的一步。

- [Dong 与 Fan，Zenodo V1](https://doi.org/10.5281/zenodo.25332391) 的[存档元数据与摘要](https://api.datacite.org/dois/10.5281/zenodo.25332391)确实声明了交替、循环两种固定布局及各 63 角的模二度证明。当前 Theorem 2 的署名合适。未取得该版全文，未逐式确认其最大状态数。把 $6^3=216$ 描述为相对于未约化表示的理论状态数比，避免暗示实测速比。
- [Yu 与 Qian 的原始说明](https://github.com/OpenRSI-Foundation/physics-commons/issues/3670)及[固定版本证明 §2、式 (8a) 与 §§3、4、6、7](https://github.com/hmyuuu/OP/blob/346ab61caf141deacd4c04be4ad96c7b925935ab/problems/PC-090405-three-qubit-16-cnot-synthesis/proof.md)已经给出固定 16 门模板的普适存在性和分块对角门的 8 门界。引言应在第一次谈 16 时说明这些成果。他们通过两条行列式曲线的绕数矛盾证明同时可解。这里把解定位到 $\det A=0$，并在一般位置上给出一维寻找方法，这是更准确、有力的比较。
- [Tahir 的固定版实现](https://github.com/heyitsshoz/Qcircuits/blob/ac6c4fb6e9/paper1_synthesis/compilers.py)区分 `PureD_16` 与 `Exact_17_zopt`。前者还需对角修正，后者是稿件中比较的 17 门模式。§2.2 可将自己的引理定位为已有三反射构造的自足推导，并说明不同之处。不要用 “constructive methods still require at least 17”，它很像构造性下界。可写 “The non-fitting compiler we use as a baseline produces exact circuits with 17 CNOTs.” [Kang 与 Oh，v2](https://arxiv.org/pdf/2611.37362v2) 的 17 门和 19 门区分符合引言。
- 第 126 至 128 行引用的 [Madden 与 Simonetto，定义 2、3 和猜想 2](https://arxiv.org/pdf/2106.05649) 将参数映射写到 $\mathrm{SU}(2^n)$。本文明定忽略全局相位，建议精确写成 “the three-qubit, 14-CNOT case of Conjecture 2, up to global phase”。说明三线的 sequ 与 spin 分别落入循环与交替类。第 813 行的无三连计数可在 [Gomathi 与 Meiburg，附录 D](https://arxiv.org/pdf/2601.03123) 核实。若附录 D 完成补证，新增 22,656 个排除项是对该必要条件的有意义加强。
- 软件可用性声明（第 135 行）目前不可按原文复现。检查到的[公开提交 239c202](https://github.com/Youngcius/su8syn-cnot/tree/239c2027b14a9bdf17770e1c8da0b71e64c1116a)使用 `su8syn/`，不含当前 `su8cx/adaptive.py`、`su8cx/two_qubit.py`、`scripts/benchmark_adaptive.py`、`scripts/taxonomy.py`、`results/adaptive.csv` 及两份 taxonomy TeX。发稿时引用与 PDF 同步的不可变版本。README 末尾声称附录 B 直接印出程序，当前英文稿只印出表 5。中文 [taxonomy_14cnot.md](../docs/taxonomy_14cnot.md) 把三种链合计的 414 写成固定链结果，固定链实为 138。另在 `su8cx/two_qubit.py` 的来源说明基础上补 CartanQ 的可追溯版本与引用。

**共同次要修订及个别重点。**

| 原文位置 | 建议 |
|---|---|
| 137 至 139，R1-m5 | 恢复张量顺序、矩阵右乘先作用、线路从左向右、$p$ 与 $a$ 的关系，并把 pattern 定义移到引言。 |
| 323 至 346，R1-m2 | 用几行说明外平方实形式上局部门分别旋转两组三轴，$D(t)$ 在两条第三轴间旋转 $2t$，进而生成全部跨组平面旋转。指出双覆盖的核。图 2(c) 补 $z=Z(-\varphi/2)$，忽略全局相位。 |
| 363 至 365、986 至 988、1086 至 1118，R1-m1 | 命题 5 是指定谱型上的障碍。在附近可说可逆解不得一致远离奇异集，否则紧致极限反驳命题 5。指定 Fredkin 的控制枢轴。局部等价一般不保持谱，最后一句改写为直接列举三个相对块或说明是共轭。 |
| 507 至 514、879、1125 至 1133，R1-m3、R3-m2 | 按代码 $e^{-i(\alpha XX+\beta YY+\gamma ZZ)}$ 约定，$\operatorname{Im}\tau=-4\sin2\alpha\sin2\beta\sin2\gamma$，正负号影响数值等式，零点不变。三个角均取 $\pi/8$ 即得 $-\sqrt2$。最小扰动限定为线性化加权最小二乘。误差写成 Frobenius 最优相位对齐后的最大逐项误差。 |
| 778 至 785、811 至 816、1207 至 1224，R2-m1、R2-m2 | 补 7+7 拆分、448×1,344 个半词组合、跨界三连过滤、迹配对和五个独立检查，解释每次累加最多 80,640 个 0 或 1，单精度仍精确。说明计算次序从输出到输入。高斯整数矩阵用于判断相位，有限域用于权重，二者分句。 |
| 877 至 964，R3-m1 | 表 1 对齐前 200 个目标后中位时长比约 66.5。65 倍比较只适用于自编搜索器。固定 14 门拟合在另一批 200 个目标上中位耗时 0.02185 s，额外检查 1.1021 s。两者若同表应分列，勿与搜索布局的时间混读。表 4 目前一个计时包含重建验收，另一个在转换验收前停表，应统一边界或注明。 |
| 1247、1252、1292，R2-m3、R3-m2、R3-m3 | 去掉 “Minimal 65-angle”，说明冗余的两个自由度。规范化写成 $V=\zeta U/(\det U)^{1/8}$，$\zeta^8=1$。数值秩阈值和验收阈值分开。 |

**排版和结构。** 29 页单栏的阅读顺序基本顺畅。图 1 的三阶段电路、图 3 的根模与整数阶梯、图 6 的嵌套集合最有效，值得保留。图 3 实际有三次跳变，图注可明确 $1\to2\to1\to2$，由此解释无需单调性。图 6 中虚线集合在开放区域的位置未知，图注已有说明。表 6 在第 28 页字号偏小，删去与图 6 重复的 Share 一列可把空间留给代表词与理由。第 19、20 页表 3、4 已漂入 Discussion，建议移动表源或在节末控制浮动。第 21 页参考文献 [17] 的裸长地址造成多行稀疏，可用带短提交号的链接文字代替。

**两条主线可以共存。** 第一个问题是已有一个足够短的固定布局时，如何为给定目标找到门。第二个问题是到了最优门数时，有多少布局能对所有目标工作。各自的答案都与三比特编译直接相关。第一部分让矩阵分解读者看到奇异性如何提供自由度，第二部分让拓扑读者看到用一个相位比特保住全局信息。当前证据尚不支持更大系统或实际硬件中的性能收益。建议把“几乎总能算”和“永远存在”这条贯穿全文的区别写到摘要第一段。

### 一版可直接比较的标题与摘要

以下版本保留两条主线，优先展示读者可使用的结构规律。它以补全理想路径的解释为前提，未依赖 22,656 项的额外排除证明，也未把新增秩验证当成稿件已有结果。

**Three-Qubit Unitary Synthesis with CNOTs: A 16-Gate Construction and Universal 14-Gate Patterns**

> Fourteen CNOTs suffice to implement any three-qubit unitary up to global phase, with arbitrary single-qubit gates and no ancillas. We study how to find a circuit for a given target and which fixed patterns remain universal at the optimal count. Building on the 16-CNOT decomposition of Yu and Qian, we prove that the input and output bases of a chosen qubit can always be selected to make one block of the target singular while satisfying both spectral conditions. The singular block frees a phase that turns the two conditions into a single unit-circle root test for a cubic polynomial. For almost every target, this yields a one-dimensional search without fitting circuit angles. Our implementation returned circuits with at most 16 CNOTs on all 15,619 test cases. At 14 CNOTs, we extend the two universal patterns of Dong and Fan by computing mod-two cohomology pairings after factoring out local input gates. Every pattern with at most one occurrence of consecutive CNOTs on the same qubit pair is universal. In total, our calculation establishes universality for 547,224 patterns, including 138 on a fixed three-qubit line.

### 复算记录及风险边界

- 从英文源码、图表与 `references.bib` 在干净副本用 TeX Live 和 latexmk 编译成功。重生成的 BBL 与归档一致，PDF 提取文字一致，无未定义引用或 overfull box。存在 caption 类识别提示和若干 underfull box。检查了全稿页面缩略图并放大检查了第 3、15、28 页。未在 arXiv 服务器实际试编。建议按 [arXiv 的 TeX 指引](https://info.arxiv.org/help/submit_tex.html) 只打包英文入口、实际依赖、匹配的 BBL 和文献文件，排除第二入口、成稿 PDF、同步缓存及日志。第 1012 至 1019 行有被禁用的 AI 使用说明，源码中另有注释邮箱。按可公开源码审阅这些内容，若所述实质性参与属实，建议在可见致谢中准确披露作者核验过的使用范围。
- 项目自带测试 186 项通过。按归档 CSV 重算的四张 benchmark 表及分类表与 TeX 逐字一致。没有重跑全部 15,619 例或外部编译器计时，不能据此保证不同机器的时间或所有输入的精度。
- 重跑 `verify14.py` 得 $(17,54,1)$，`nonrepeating14.py` 得 4,096/4,096。`crosscheck14.py` 得 $(198,163,1)$，6,720 个末态两层均为 1，两个阴性对照均为 0。`crosscheck_lists.py` 在 13 个词上两种实现均一致，其中五个为 1。第二种实现没有覆盖每个布局。
- 全量运行 `certificate/lists14.py --check` 完成 406 个配对检查。输出的 45,709 个阳性代表与 `results/lists14.txt` 逐字节一致。重跑 `scripts/taxonomy.py` 得到表 6 全部计数，`scripts/list_ranks.py` 的满秩组最小奇异值比 $3.2\times10^{-8}$，低秩组最大比 $1.2\times10^{-16}$。重算验证程序的输出，几何解释和分类排除仍需阅读证明。
- 新增独立证据见[秩见证](technical_notes.md)和[奇异向量修正实验](probe_bisection.py)。后者在仓库根目录、项目 Python 环境中运行 `python -B review/probe_bisection.py` 即可，不覆盖归档。各分报告按冻结时点保留，综合复算补足了部分报告未做的全量检查。
- 以上是技术审阅，未穷尽全球同期预印本，也没有逐行形式化证明。特别是外部优先权、附录 C 的严格舍入界和任意退化目标的终止保证仍不能据现有材料作确定性宣称。
