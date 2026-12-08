# Idea 25 对抗性评审 · Round 1

**判定：REVISE**——现在的叙事会被打死，但核心里有一个能活的硬结果。

## 1. 逻辑攻击

### 1.1 permutation null 是不是同义反复

null 只用 W0 的 binade 图 + |dW| 直方图，不用任何位置信息。所以「null 四位吻合」≡「|dW| ⊥ binade(W0)」，是换个说法，不是发现。**把 0.0815 vs 0.0815 当主结果，论文第一轮就死。**

但这个条件独立性可被证伪，所以不平凡：SFT@50 超出 null +0.26，SFT@10 超 +0.19，真实 RL 超 +0.006（4x batch 涨到 +0.015）；JustRL 这种长程 run 里 corr(log2|W0|, log2|dW|)=**+0.569**。尺子有检测力，但必须用 SFT 画出灵敏度曲线来证明。

### 1.2 公开 checkpoint 上结论成立，但分成两类

我用本地 cache 独立复算了 Table 2 的 block 13，你自己那轮 5-run 复现（`results/public_ds15b.json`）也跑完了。两边一致。

**(a) 两个真实独立 RL run 的跨运行 Jaccard（block 13）：**

| block 13 | J_obs | Bernoulli | binade-null | 缺口解释率 |
|---|---|---|---|---|
| q_proj | 0.3416 | 0.2392 | 0.3414 | 99.7% |
| o_proj | 0.3140 | 0.2076 | 0.3132 | 99.3% |
| down_proj | 0.3553 | 0.2539 | 0.3549 | 99.6% |
| **pooled** | **0.3459** | **0.2443** | **0.3454** | **99.6%** |

fp32 dW 余弦仅 +0.02~+0.07，符号一致 0.52~0.56。**不同数据集、不同算法、几千步的两个 RLVR run，mask 重叠超出 Bernoulli 的部分 99.6% 被 W0 幅度分层解释，而方向几乎正交。**

**(b) 你的 5-run 全矩阵把这件事讲得更准确。** 10 对里有一个干净的二分，判据是 fp32 余弦：

| 类别 | n | 缺口解释率中位数 |
|---|---|---|
| 近正交对（cos ≤ 0.2，含 DeepScaleR\|Nemotron、Archer\|Nemotron 等） | 7 | **99.2%** |
| 相关对（cos > 0.2，全是 DeepScaleR/DeepCoder/Archer 这种同源配方） | 3 | 90.1%，最低 DeepScaleR\|DeepCoder 69.8%（cos=+0.73） |

**这比「全是伪像」更强也更可辩护**：两个 run 真无关时，高 Jaccard 99% 来自幅度图；共享配方/数据时才有真重叠，而那时 fp32 余弦会直接告诉你。所以 Table 2 的 Jaccard **对「是否共享训练信号」毫无判别力**，两种情形都给 0.55~0.60。这是要写进摘要的句子。

这里用 binade-conditional null。纯 permutation null 在长程 run 上**对不上**（q_proj 0.1522 vs 实测 0.3416），因为那时 |dW| 和 |W0| 已高度相关。不讲清就是偷换 null。

**(c) principal / low-mag，DeepScaleR（fp32 发布的真实长程 run）：**

| tensor | princ | null | low | null |
|---|---|---|---|---|
| L0.q_proj | 0.0081 | 0.0075 | 0.3360 | 0.3345 |
| L13.o_proj | 0.0553 | 0.0552 | 0.3644 | 0.3658 |
| L20.down_proj | 0.0765 | 0.0784 | 0.3100 | 0.3107 |

12 个 (层,类型) 全部三位吻合，random baseline 0.1。**「亚随机避开 principal、超随机偏好低幅度」被 null 完全解释。** 其 fp32 delta 的 corr(log2|W0|,log2|dW|)=−0.001。

**(d) 但 stripes 会反杀：** DeepScaleR 条纹的 row R² +0.84~+0.95，而 **JustRL 的 R² 是大负数**（−2.8 ~ −9.8），null 预测和实测反着走。条纹里有真训练产物。你 MiniCPM 上 R² 0.4–0.8 只能说「解释掉一部分」。

### 1.3 rotation 反驳失败，但有更强的替代

你的说法是「旋转改变幅度图」。我验了 L20 o_proj：整体旋转 / per-head 128 维旋转 / 列置换下，binade 熵 1.824→1.773~1.824，null 预测 Jaccard 0.7800→0.7804~0.7819。**幅度分布几乎不变，这个说法是错的。** 旋转摧毁的是「坐标与幅度的配对」。纯列置换最干净：幅度分布完全不变（0.7800），不改变任何曲率或几何，只换坐标标签，重叠照样崩。做成独立 figure，是对 Three-Gate 因果论证最有力的一击。

### 1.4 混淆因素

| 质疑 | 判断 |
|---|---|
| 100 步 vs 几千步 | 原本致命，被公开 checkpoint 复算救了。必须把它提为主结果，MiniCPM 降为受控臂 |
| 无 KL / 无 clipping / fp32 master / 单模型 / 仅 GSM8K | 不影响 shuffled 臂的因果性（只需期望梯度为零），但限制外推；公开 checkpoint 覆盖 verl 默认配置 |
| lr=1e-6 偏小 | **真实威胁。** 2511.08567 和 PULSE 都说 lr 是主控变量，不扫描就是「只在你挑的 lr 下成立」 |
| shuffled KL 0.023–0.027 ≠ 0 | 和真实臂 0.067–0.089 只差 3 倍，会被问是不是在学 formatting |
| 2 个种子 | 真 RL 超出 null 的量（+0.006）和种子波动同量级，**统计上站不住**。至少 4 种子 + bootstrap CI |

### 1.5 活下来的 / 死的

**活：**（i）稀疏度、principal 规避、low-mag 偏好被幅度图完全解释，跨运行一致性在无关 run 对之间被解释 99%；（ii）保谱（NSS 6.4e-6 vs 各向同性 6.7e-6，主角 0.0134° vs 0.0143°）在**所有臂**含 shuffled 一致，是位移量级的推论而非 RL 性质；（iii）dW 低稳定秩和 top-64 能量超配在 shuffled 臂同样出现。

**死：**「RLVR 权重几何全是噪声」。fp32 列 profile 跨种子 +0.65、Jaccard 超出量随 batch 单调增长、JustRL 负 R² 条纹，都是真信号。也不能说「null 吻合 ⇒ 无信息」，只能说 bf16 mask 这个**读数**丢掉了信号。

## 2. 新颖性

**有一篇危险近邻：arXiv:2602.03839（PULSE）**。它已提出 BF16 update absorption、|w|/256 阈值、Adam 更新上界定理、「约 96% 权重仅凭幅度就无法更新」、lr 扫描，还明确区分「纯 fp32 消除稀疏性」vs「混合精度保留稀疏性」——后者正是 2511.08567 用来挡精度质疑的论据。**你的机制部分已被发表。** 但它全文检索 Jaccard=0、cross-run=0、shuffl=0、singular=0，**跨运行一致性 + principal 规避 + 零信号臂仍是空白**。

其余：**2509.04259** Sec 6 只有一段话（稀疏性源于 bfloat16，fp32 训练性能相同但无稀疏性、ΔW 满秩），无细节无跨运行。**Ares** 的 random-reward 只针对梯度谱，不碰权重 mask，故不构成否定（你的 fp32 列 profile +0.65 正好是桥），但要正面回应。**2609.36262**（出自 2505.11711 原作者组）用对角 Fisher 讲稀疏性「与任何特定奖励无关」，必须差异化。**2602.01599** 用随机 1% mask 匹配全参 RLVR，是盟友。

**「Anonymous 2026c」已定位**：OpenReview **RQwMDUEzSQ**，*One bit in a hundred: the sparse signed substructure of behavioral weight edits*，对象是 behavioral edits 不是 RLVR 足迹，不冲突但要引。

## 3. 重要性

不是脚注，但也不是「推翻共识」。靠这些结论吃饭的：2511.08567 自己推的 RL-native geometry-aware PEFT 路线（用 principal 规避论证 PiSSA 不适合 RL）、「RL 保守/保谱」叙事、2606.18521 的 sparsity curse。稀疏 RL 微调和通信压缩不受伤，他们只要稀疏性存在。

**最强的诚实标题**：那套 bf16 读数对「两个 run 是否共享训练信号」没有判别力——在公开 RLVR checkpoint 上，无关的两个 run 与真正相关的两个 run 给出同样高的 Jaccard，前者 99% 来自预训练权重的幅度图。奖励驱动的结构确实存在，但只在 fp32 方向和列结构里，bf16 mask 看不见。

别写「RLVR 几何是 Adam 噪声」，写「这套测量工具在自己的零假设下不显著」+「信号在哪」，更难被打。

## 4. 必做的四个实验

1. **公开 checkpoint 复算升为主结果**（已完成大半）。把 5-run 全矩阵按 fp32 余弦分组报告，并逐层展开。配一张「cos vs 缺口解释率」散点图——这是全文最有说服力的一张。
   → *打死条件*：近正交对（cos≈0）的解释率掉到 90% 以下，或者解释率与 cos 无单调关系（那就不是「真重叠才拉开缺口」这套机制）。
2. **lr 扫描**（1e-7~1e-5，≥3 点，真实+shuffled）。不做会被直接拒。
   → *打死条件*：null 吻合只在 lr ≤1e-6 成立，高 lr 下真实臂显著脱离。
3. **检测力曲线**：用 SFT 作已知信号源做位移匹配的插值臂（纯噪声→纯 SFT），画「null 超出量 vs 信号占比」。这是回应 1.1 的唯一硬办法。
   → *打死条件*：需要 >50% 信号占比才能让 Jaccard 显著超 null，那这读数对任何现实信号都不敏感，退化为方法论脚注。
4. **把 fp32 侧的真信号做成正面结果**：列 profile +0.65、Jaccard 超出量的 batch 依赖（+0.0006→+0.0154）、JustRL 负 R² 条纹，给出标度律。
   → *打死条件*：外推显示 verl 典型 batch（×100）和步数（×30）下，真实臂超出 null 的量会达到已发表论文的量级——那你只是在噪声极限里做实验。**最大生存风险，必须正面算。**

强烈建议（非必需）：复现 Ares 的梯度谱 random-reward 对照，桥接「梯度有信号 / mask 无信号」。

---

## 引用清单

- arXiv:2505.11711 — Mukherjee et al., *RL Finetunes Small Subnetworks in LLMs*, NeurIPS 2025。稀疏子网络 + 跨种子一致性原始主张。
- arXiv:2511.08567 — Zhu et al., *The Path Not Taken*。Def 2.1 bf16 probe、Table 2 block-13 Jaccard、Fig 5 principal 规避、Fig 6 rotation、Three-Gate；Sec 2.3 自认 verl optimizer state 在 fp32，故称精度不能单独解释。
- arXiv:2509.04259 — Shenfeld, Pari & Agrawal, *RL's Razor*。Sec 6：稀疏性源于 bfloat16，fp32 训练性能相同但无稀疏性，ΔW 满秩。仅一段。
- arXiv:2602.03839 — Miahi & Belilovsky, *PULSE*。BF16 update absorption、|w|/256、Adam 上界、96% 幅度冻结、lr 扫描。**最强近邻。**
- arXiv:2609.36262 — Zhang, Mukherjee & Peng, *Update Sparsity through the Lens of Fisher*。对角 Fisher 的奖励无关解释。
- arXiv:2602.01599 — Adewuyi, Okibe & Ivanov, *Multiple Ticket Hypothesis*。随机 1% mask 匹配全参 RLVR。
- arXiv:2610.16533 — Chen, Zhao & Wen, *Ares*。random-reward 对照，仅梯度谱。
- arXiv:2606.18521 — Wu et al., *Sparsity Curse*, KDD 2026。建立在稀疏 + off-principal 之上。
- arXiv:2610.07853 — Sahai, Raj & Srivastava。bf16 cast 回退低学习率改动。
- OpenReview **RQwMDUEzSQ**（ICLR 2027，即 2610.37719 所引 "Anonymous 2026c"）— *One bit in a hundred*。sign-shuffle null，对象为 behavioral edits。
- OpenReview k6BT3nnxkR（2026a）— *Analyzing weight-space orientation for measuring entropy and accuracy in RLVR*。

两篇 OpenReview 投稿**未读全文**（浏览器验证拦截），仅从 2610.37719 参考列表确认题目与 ID。

---

## 附：本轮新跑的分析（CPU，未动 GPU）

全部基于 `$HF_HOME/hub` 的 checkpoint，除本文外未改仓库任何文件。DeepScaleR 权重是我新下的（仅 shard 1 + index，临时 `HF_HUB_OFFLINE=0`），block 13 的 7 个 linear 都在 shard 1；它以 fp32 发布，施加 Def 2.1 探针前先 cast 到 bf16。

它的 fp32 delta 给 corr(log2|W0|,log2|dW|)=−0.001，而 bf16 存储的 JustRL 给 +0.569——这个差异值得单独讲：**bf16 存储会把「幅度无关的更新」在累积中变成「幅度相关的足迹」。**
