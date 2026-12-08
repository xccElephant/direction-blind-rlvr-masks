# Idea 25 对抗性评审 · Round 2

**判定：REVISE（接近 ACCEPT）。** 四条必做实验三条过了，一条结论对但解释错了，必须改。另有一处措辞会被当成硬伤。下面每个数字我都在 CPU 上自己重算过，脚本在 `/tmp/r2_*.py`，没动仓库里别的文件。

## 1. 我复算出来的两个纠正

### 1.1 检测力曲线横轴错了：bf16 掩码对方向零响应

你说「真实对落在同一条曲线上」。按 fp32 cosine 对齐读，**不成立**，真实 RL 对的 J−Mag 比曲线同 cos 处高 4.5–6.2 倍：

| 对 | cos | J−Mag 实测 | 曲线预测 | 倍数 |
|---|---|---|---|---|
| true s0\|s1 @50 | 0.141 | 0.0072 | 0.0013 | 5.7x |
| bigbatch true @50 | 0.217 | 0.0135 | 0.0022 | 6.1x |
| bigbatch true @25 | 0.241 | 0.0166 | 0.0027 | 6.2x |
| true @100 | 0.096 | 0.0037 | 0.0008 | 4.5x |
| SFT@10 对 | 0.950 | 0.1938 | 0.2009 | 0.96x |

根因查到了。74 个线性张量上把 s=0.5 混合拆两半（`/tmp/r2_axis.py`）：

| 臂 | cos | pearson(\|dW_A\|,\|dW_B\|) | J−Mag |
|---|---|---|---|
| 共享方向、幅度独立 | 0.109 | 0.0008 | **0.0007** |
| 共享幅度、符号随机 | −0.0001 | 0.047 | **0.0109** |
| 标准 s=0.5 | 0.478 | 0.047 | 0.0112 |
| s=0 | 0.010 | 0.0008 | 0.0005 |

**共享幅度那一臂 cosine 是零却贡献了全部超出量；共享方向那一臂 cosine 0.11，超出量等于零。** 换成 `pearson(|dW|)` 做横轴，真实对立刻回到曲线上：合成 s=0.3 absr 0.0155 → J−Mag 0.0038，true@50 absr 0.0327 → 0.0069，bigbatch absr 0.0586 → 0.0131，同一条单调线。

这不是小修。主张从「Jaccard 分不出有没有共享信号」升级成**「bf16 掩码是纯幅度读数，对共享方向的响应恒为零」**，更强、更可证伪，并直接解释了 principal avoidance 为什么是伪像（principal 性是方向性质，掩码看不见方向）。但你的图是用 cosine 画的，审稿人一算就发现真实点偏离 6 倍，整篇可信度会崩。**必改。**

### 1.2 「无关的 run」这个标签是错的

99.2% 解释率我复核无误（`/tmp/r2_public_absr.py` 独立重算，近正交 7 对 99.3%–99.5%）。但解释率高 ≠ 无共享结构。我算了行/列幅度 profile 相关，并把 W0 的 profile 偏回归掉：

L15.q_proj：DSR\|Pv1 cos 0.021，行 profile 相关 **0.80**，扣掉 W0 后偏相关 **0.83**；DCo\|Pv1 0.85→0.90；Arc\|Pv1 0.88→0.91；Pv1\|Pv2 0.88→0.92。L20.down_proj 弱得多（DSR\|Pv1 0.29→0.12）。

fp32 方向几乎正交的两个 run，行幅度 profile 相关 0.8–0.9，而且不是 W0 造成的。措辞必须从「无关的两个 run」改成**「fp32 方向正交的两个 run」**，否则认真的审稿人五分钟就能证伪你的用词。

顺带：MiniCPM 上这个结构**需要奖励**。列 profile 相关 true\|true 0.44，shuffled\|shuffled 0.016，true\|shuffled 0.023，bigbatch 0.54。fp32 列结构是真信号，和 bf16 掩码无判别力不矛盾——这正是该主打的二分。

## 2. 旋转对照：我把它做成了全文最硬的一张图

你现在的读法（跨坐标系塌到随机、shuffled 一样塌）只用了一半信息，而且那个塌陷有个平凡解释：两个掩码定义在不同 W0 上，连可比的坐标都没有。审稿人会说这是循环论证。

L25 是纯旋转层，`o_rot = o0 @ B`。我把旋转臂的 fp32 更新用 `dO_rot @ Bᵀ` 写回原坐标系，再 round 到原始 W0 上（`/tmp/r2_rot_mask2.py`，先验证了重构的 W0_rot 与落盘文件逐位相同）：

| L25 o_proj @50 | J | Mag | J−Mag |
|---|---|---|---|
| true s0 \| rot_true s0，原生坐标 | **0.060** | — | — |
| 同一对，映射回原坐标系 | **0.420** | 0.411 | +0.009 |
| true s0 \| true s1（同坐标系） | 0.437 | 0.425 | +0.012 |
| shuf s0 \| rot_shuf s0，映射后 | 0.412 | 0.411 | +0.001 |

**同一个更新换个坐标系写出来，掩码重叠从 0.060 恢复到 0.420。** 更漂亮的是 fp32 cosine：true\|rot_true 原生 −0.003，映射后 **+0.175**，而 true\|rot_shuffled 映射后只有 −0.022。旋转臂学到的东西跟未旋转臂是同一个（cos 0.17 vs 同坐标系种子间 0.21），只是写在另一组基里。

2511.08567 Sec 4.3 用这个塌陷论证「预训练几何因果地决定 RL 更新」。你现在可以说：**塌陷的是坐标记号，不是学到的方向；把方向搬回来，重叠全回来。** 这比「旋转破坏坐标与幅度的对应关系」强一个量级，而且不依赖 shuffled 臂（shuffled 臂仍有用，它证明残余的 +0.009 才是奖励带来的）。建议直接当 Figure 1。

## 3. lr 扫描：降级，但别删

不再是生死线。快照其实都落盘了（lr3e6 和 lr1e5 的 step 10/25/50 都在），我拿它们重算过；lr 1e-5 真实臂第 41–50 步 reward 0.004、梯度 rms 4.4e-6，shuffled 臂 g_rms 恒为 0，模型打崩，这个点给不出干净对照；而真正要控的变量不是 lr，是**位移量级 / 可见比例**，lr 只是代理。

现成数据已覆盖：

| 臂 | relΔW | 可见比例 | cos | J−Mag | 解释率 |
|---|---|---|---|---|---|
| lr1e-6 true@50 | 3.9e-4 | 0.099 | 0.133 | 0.0065 | 98.3% |
| lr3e-6 true@50 | 1.2e-3 | 0.275 | 0.027 | 0.0006 | 99.8% |
| lr1e-5 true\|shuf@50 | 3.3e-3 | 0.578 | 0.002 | 0.0003 | 99.8% |

注意 lr3e-6 种子间 cos 反而掉到 0.027——学习率一高，种子间方向一致性先没了，和「高 lr 下真实臂脱离 null」正相反。

**过关的扫描设计**：横轴用可见比例 p 而非 lr，覆盖 p ∈ [0.05, 0.65]（公开 checkpoint 实测 0.28–0.64），每个 p 同时给 true-true 和 shuffled-shuffled，报 J−Mag 和 pearson(|dW|)。现有 lr1e-6/3e-6 × 步数 10/25/50 已铺满 p=0.05–0.28，缺 p>0.3 的**没崩的**真实臂。最省事的补法是 bigbatch 跑到 100 步，或 lr 2e-6 跑 100 步，别再碰 1e-5。

## 4. 批量外推：基本解除，还差一块

上一轮我判为最致命。现在：

（a）超出量绑定到幅度对齐后，batch 不再是独立坐标轴。bigbatch absr 0.059 vs 普通 0.033，J−Mag 0.0131 vs 0.0069，比值 1.79 vs 1.92，同一条曲线。

（b）我在**公开 checkpoint 自己的可见度区间**重做了检测力曲线（`/tmp/r2_public_power.py`，噪声对 Arc\|Pv1，信号对 DSR\|DCo，p≈0.52）：s=0 → J−Mag 0.0012 / 解释率 99.3%，s=0.3 → 0.0114 / 94.1%，s=0.5 → 0.0257 / 86.9%，s=1 → 0.0969 / 62.1%。**在公开 run 真实可见度下，读数灵敏度和 MiniCPM 同量级甚至更好**，而五对近正交公开 run 实测全在 0.0007–0.0020，对应 s < 0.1。这是对外推质疑最直接的回答：不是「你的小实验看不见信号」，而是「在他们自己的 checkpoint 上、用他们自己的尺度，信号就是不在那儿」。

差的一块：**更大 batch 会不会让幅度对齐本身系统性变强**。(a) 只有两个 batch 点，拟合不出标度律。要解除必须给 ≥3 个 batch 点（6 / 24 / 96 prompts）在匹配位移下的 absr，外推到 verl 典型 batch。若 absr 随 batch 呈幂律且外推到 1024 batch 时超过 0.3（解释率 < 90%），这条风险重新激活。

## 5. 新颖性：危险近邻从 PULSE 变成 2610.37719

我重读了 2610.37719（Shiromani, *What a Weight Update Buys*）。比 PULSE 更贴：§5 明确报告「训练 bf16 参数且无 fp32 master copy 会冻结 36–99% 坐标、leverage 降七倍，并**制造出 fp32 训练不存在的、更新幅度与对角 Fisher 之间的对齐**」；Appendix A truncation ladder 显示把小系数置零会把 magnitude alignment 从 1.26 抬到 3.17，并明说「最稀疏的已发布 delta 的 alignment 是其 fp32 训练值的上界」。它还做了 sign-flip null（ρ_sign）和 profile null。

**「bf16 把幅度无关的更新变成幅度相关的足迹」这个机制，现在有两篇独立论文占住（PULSE 讲阈值，2610.37719 讲它伪造 Fisher 对齐）。机制新颖性基本归零。**

但两篇都**没有**：跨 run 掩码重叠（全文 Jaccard 命中 0 次）、零信号训练臂、principal/low-mag 重叠、公开 RLVR checkpoint 的口径与血缘审计、以及「掩码对方向零响应」的幅度-方向分解。2610.37719 自己也只说 Zhang et al. 的 Fisher 解释「正是我们 magnitude alignment 所测的量」，没反驳 2511.08567 的任何跨 run 结论。

## 6. Table 1 口径与血缘：都复核无误，血缘很硬

Table 1：DeepScaleR 53.76 / DeepCoder 45.48 / Archer 52.46 / ProRL-v1 38.36 都对得上论文，唯独 ProRL-v2 用 Def 2.1 算是 24.46，论文写 36.3 = bf16 舍入值 36.34。根因确认：五个 checkpoint 的 config 全写 `torch_dtype: bfloat16`，实际存储 DSR/DCo/Pv2 是 fp32、Arc/Pv1 是 bf16。Def 2.1 的 η=1e-3 只在双方都以 bf16 存储时等价于逐位相等，fp32 存储时退化成相对容差。**同一列混了两种口径，口径由上传者选的存储格式决定。**

血缘：DSR 与 DCo 有 6853 行 embedding 在 fp32 下**逐位完全相同且两者都已偏离 base**，其余任意一对最多 1 行。我查了这些行的内容——全是普通 BPE token（`urrent`、`olumn`、`Ġinclud` 这类），没有 special token，没有零行，bf16 可表示比例只有 1.9%，即它们是全精度 fp32 值。23 位尾数逐位撞上 6853 次，概率是零。全局 cos 0.734，嵌套关系预测 ||d_DSR||/||d_DCo|| = 0.716。**DeepCoder 从 DeepScaleR 续训，这条可以当证明写。**

ProRL v1/v2：排除了你没查清的那个假说。v1 是 bf16 存储、v2 是 fp32，但双边 bf16 舍入只会把 cos 从 0.765 衰减到 0.570，不可能到 0.075。两者范数 7.177 / 7.222（比值 0.994），cos 0.075——两个几乎同长、几乎正交的位移。最可能是 v2 从 base 重训而非从 v1 续训，但**写进论文前要么查清、要么只陈述事实不下结论**。

## 7. 一条你可能解读过头

「谱保持在所有臂一致 ⇒ 保谱不是 RL 的性质」。推论对，但作用域比你写的小：它只说明**在 relΔW ~ 3e-4 的位移下**，任何同范数扰动都保谱。2511.08567 的 run 位移大一个量级（公开 checkpoint 可见比例 0.28–0.64）。需要在公开 checkpoint 上直接做这个对照（DeepScaleR 的 delta vs 同范数各向同性扰动比 NSS），否则「位移量级的推论」只在你自己的小位移里成立。纯 CPU，半小时能跑完，建议补。

## 8. 判决与还缺什么

**REVISE**，按优先级：

1. **换轴重做检测力曲线**（横轴 `pearson(|dW_A|,|dW_B|)`，cosine 降为次轴），幅度-方向分解做成独立一组臂。不做这条，图是错的。*打死条件*：换轴后真实对仍系统性偏离 >2 倍，说明还有第三个变量在控制掩码重叠。
2. **旋转对照升级成映射回原坐标系的版本**（§2）。*打死条件*：映射后重叠不恢复（仍 <0.1），说明旋转确实改变了 run 学到的东西，2511.08567 的因果解读站得住。
3. **batch 标度律**：≥3 个 batch 点、匹配位移下的 absr 与 J−Mag。*打死条件*：absr 幂律外推到 verl 典型 batch 时解释率跌破 90%。
4. **公开 checkpoint 上的保谱对照**（§7）+ **把近正交对的行 profile 相关写进论文**（§1.2）。*打死条件*：公开 checkpoint 上真实 delta 的 NSS 显著低于同范数各向同性扰动。

种子数仍是 2，真实臂超出量 0.0065–0.0135 与种子波动同量级。至少补到 4 种子 + bootstrap CI，上一轮提过，还没做。

## 9. 标题与主张

比上一轮**更强**，但换个维度强：

> **bf16 更新掩码是一个纯幅度读数。它对两个 run 是否共享更新方向零响应，只对是否共享更新幅度有响应——而幅度几乎完全由预训练权重的 binade 图决定。**

副标题级三句：（i）已发表的跨 run 一致性、principal 规避、low-mag 偏好，在五个公开 RLVR checkpoint 上有 99.3%–99.5% 被幅度零假设解释；（ii）零信号臂（期望梯度精确为零）给出与真实奖励**无法区分**的全部四个签名；（iii）函数等价旋转造成的重叠塌陷是坐标记号的塌陷，把更新写回原坐标系，重叠和方向一致性都回来。

别写「RLVR 几何是 Adam 噪声」。你自己的数据反对：fp32 列 profile 跨种子 0.44（shuffled 0.016），真信号存在，只是 bf16 掩码这个**仪器**看不见。

## 10. 投什么

扣掉机制（PULSE + 2610.37719 已占），剩下：跨 run 不可判别性 + 零信号臂 + 旋转的坐标系解释 + 公开 checkpoint 口径与血缘审计 + 幅度-方向分解。这是一篇**测量方法论 + 文献审计**论文，不是机制发现。

够 ICLR / NeurIPS 主会，**前提是旋转那张图和换轴那张图都做出来**。只靠「null 吻合到四位」会被当成同义反复打成 workshop。血缘那条（DeepCoder 是 DeepScaleR 续训，所以 Table 2 的「5 个独立 run」至少有一对不独立）本身值一个 limitations 小节，而且是**可验证、不可反驳**的那种证据。

旋转映射那条若做扎实，我认为可以冲 oral/spotlight——「一个被用作因果证据的现象其实是坐标记号的产物」是审稿人会记住的结果。

---

## 引用清单（Round 2 新增 / 更新）

- **arXiv:2610.37719** — Shiromani, *What a Weight Update Buys: Leverage Across Training Stages*。**升级为最危险近邻。** §5：无 fp32 master copy 的 bf16 训练冻结 36–99% 坐标、leverage 降七倍、**制造 fp32 训练不存在的「更新幅度 ↔ 对角 Fisher」对齐**；Appendix A truncation ladder：置零小系数把 magnitude alignment 从 1.26 抬到 3.17，并声明稀疏已发布 delta 的 alignment 是 fp32 值的上界；有 sign-flip 与 profile null。全文无 Jaccard、无跨 run 掩码重叠、无零信号训练臂。
- arXiv:2602.03839 — Miahi & Belilovsky, *PULSE*。bf16 update absorption、|w|/256 阈值、Adam 上界、96% 幅度冻结、lr 扫描。机制已发表；无跨 run、无 Jaccard。
- arXiv:2511.08567 — Zhu et al., *The Path Not Taken*。被攻击的主目标。Def 2.1（η=1e-3 < 2⁻⁹ 故称等价于逐位相等——**此等价仅在双方 bf16 存储时成立**）、Table 1 稀疏度、Table 2 block-13 Jaccard、Fig 5 principal 规避、Sec 4.3 rotate/permute 因果论证、Three-Gate。
- arXiv:2505.11711 — Mukherjee et al., *RL Finetunes Small Subnetworks in LLMs*, NeurIPS 2025。稀疏子网络 + 跨种子一致性原始主张。
- arXiv:2509.04259 — Shenfeld, Pari & Agrawal, *RL's Razor*。§6 一段：稀疏性源于 bfloat16，fp32 训练性能相同但无稀疏性，ΔW 满秩。
- arXiv:2609.36262 — Zhang, Mukherjee & Peng。对角 Fisher 的奖励无关解释；2610.37719 明说这正是它 magnitude alignment 所测的量，两者一起引。
- arXiv:2602.01599 — Adewuyi, Okibe & Ivanov, *Multiple Ticket Hypothesis*。随机 1% mask 匹配全参 RLVR，盟友。
- arXiv:2610.16533 — Chen, Zhao & Wen, *Ares*。random-reward 对照仅针对梯度谱，不碰权重掩码。
- arXiv:2606.18521 — Wu et al., *Sparsity Curse*, KDD 2026。建立在稀疏 + off-principal 之上。
- arXiv:2610.07853 — Sahai, Raj & Srivastava。bf16 cast 回退低学习率改动。
- OpenReview **RQwMDUEzSQ** — *One bit in a hundred*（2610.37719 所引 Anonymous 2026c）。sign-shuffle null，对象是 behavioral edits。**未读全文**，仅从参考列表确认。
- OpenReview **k6BT3nnxkR** — *Analyzing weight-space orientation...*（Anonymous 2026a）。**未读全文**，同上。

---

## 附：本轮我自己跑的核验（全部 CPU，未启动 GPU 任务，未修改仓库其他文件）

| 脚本 | 查什么 | 结论 |
|---|---|---|
| `/tmp/r2_axis.py` | 74 张量换轴 + 幅度/方向分解 | 掩码对方向零响应，横轴要换 |
| `/tmp/r2_rot_mask2.py` | 旋转更新映射回原坐标系后的掩码重叠 | 0.060 → 0.420，塌陷是坐标记号 |
| `/tmp/r2_rot_mapback.py` | 映射后的 fp32 cosine | −0.003 → +0.175，旋转臂学到同一方向 |
| `/tmp/r2_public_absr.py` `/tmp/r2_public_power.py` | 公开 10 对 absr；p≈0.52 下检测力曲线 | 解释率复核无误；公开可见度下灵敏度更好 |
| `/tmp/r2_public_profile.py` | 近正交对行/列 profile 偏相关 | 0.8–0.9，「无关」要改 |
| `/tmp/r2_rowprofile.py` | MiniCPM 上 profile 相关是否需要奖励 | true 0.44 vs shuffled 0.016，需要 |
| `/tmp/r2_lr_scan.py` | lr1e-6/3e-6/1e-5 已落盘快照 | 高 lr 下 null 吻合更好，不是威胁 |
| `/tmp/r2_lineage.py` `/tmp/r2_embed_rows.py` | 血缘、ProRL 舍入假说、6853 行内容 | 血缘成立；舍入假说排除 |

`results/g25.json`、`g100.json` 本轮没用到。
