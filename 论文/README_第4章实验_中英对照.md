# 第 4 章 实验 / Chapter 4 Experiments

审阅稿。以 [英文论文初稿](main.tex) 的第四章为底稿，按小节提供中文和英文，共用表格。第 4.2.2 节使用 238 例纯网络基线复跑结果。

Review draft aligned to Chapter 4 of the [English manuscript](main.tex). Chinese and English text share the same tables. Section 4.2.2 reports the 238-case network baseline rerun.

## 4.1 数据集、训练与评价 / Dataset, training, and evaluation

**中文。** 数据主要来自 ABC 的 CAD 模型，并补充少量 Fusion 360 模型。构造样本时，先选择一个删除后可形成闭合开口的自由曲面，将删除面保存为参考，将保留的 B-rep 作为输入。随后采样开口和邻接面，用 MakeFilling 构造初始补片，并保存训练输入和参考面采样。最终有 2,508 例，其中训练 2,018 例、验证 252 例、测试 238 例。

固定基函数版本以第三章的几何损失监督 MakeFilling 初值上的控制点修正，使用 AdamW 和随机旋转增强，训练 50 轮。随后，网络增加对节点和权重的预测，从第 50 轮的权重开始，在相同训练划分上续训 25 轮。实验使用 Windows 下的 WSL、Python 3.10、Open CASCADE（pythonocc-core 7.5.1）及支持 CUDA 的 PyTorch。

**English.** We construct local completion cases from ABC CAD models and a smaller Fusion 360 supplement. For each case, we remove a freeform face that leaves a closed opening. The remaining B-rep is the input, and the removed trimmed face is the reference. We sample the opening and neighboring faces, construct a MakeFilling initial patch from the partial model, and store the inputs and reference samples. The final dataset contains 2,018 training, 252 validation, and 238 test cases.

The fixed-basis model learns control-point corrections to the MakeFilling initialization under the geometric supervision in Chapter 3. We train for 50 epochs with AdamW and random rotation augmentation. We then add knot and weight predictions to the network and resume training from the epoch-50 checkpoint for 25 more epochs on the same training split. Experiments use Python 3.10 under WSL on Windows, Open CASCADE through pythonocc-core 7.5.1, and CUDA-enabled PyTorch.

**中文。** 两张基线表统一用开口包围盒对角线 $s$ 归一化。待评价表面和参考面各按三角面积抽取 1,024 点。

- **平方 CD**是两个方向平均最近点平方距离之和，衡量整体形状差异。
- **开口间隙（几何基线）**在原开口的每条非退化边上取至多 65 个等弧长样点，找各点到待测三角曲面域的最近距离。逐例取最大值，除以开口对角线 $s$，再乘 $10^6$，单位为 ppm。例如，100 ppm 是 $s$ 的 0.01%。
- **P95 点距**取双向最近点距离合并后的第 95 百分位，描述误差较大的局部。
- **F-score@1%**是在 $0.01s$ 容差下预测点和参考点命中比例的调和平均，衡量该容差下的表面重合度。

原 235 例 XNURBS 实验将开口点投影到补片未裁剪的支撑曲面，以 100 ppm 作为采样接合阈值。该实验的平均点到裁剪面距离则采样两张曲面、投影到对方的裁剪面，并计算双向面积加权平均，用于衡量形状差异。消融实验通过 $AP=b$ 的最大残差检查采样位置约束。曲率变化指标 $J$ 在归一化 UV 网格上，对反双曲正弦变换后的平均曲率和弯曲度的相邻差分施加平滑 L1 惩罚，取有效惩罚的均值加最大 5% 惩罚均值的一半。

**几何补全和水密性。** STEP 可回读且恰好新增一个面即计为几何补全。开口间隙衡量新增面贴合开口的程度。水密性单独检查回读后的整件模型是否为有效闭合 B-rep，且没有非退化自由边。

**English.** Both tables normalize distances by the opening bounding-box diagonal $s$. We draw 1,024 samples on each evaluated and reference surface in proportion to triangle area.

- **Squared CD** sums the two directional mean squared nearest-point distances and measures overall shape discrepancy.
- **Opening gap (geometric baselines)** is the largest distance from opening samples to the evaluated triangulated surface domain. We use up to 65 arc-length samples per nondegenerate edge, divide the maximum distance by $s$, and multiply by $10^6$ to report it in ppm. For example, 100 ppm is 0.01% of $s$.
- **P95** is the 95th percentile of the combined bidirectional nearest-point distances. It describes the upper tail of the shape error.
- **F-score@1%** is the harmonic mean of the fractions of predicted and reference samples within $0.01s$ of the opposite sample set. It measures overlap at that tolerance.

The earlier 235-case XNURBS experiment projects opening samples onto the untrimmed support surface and applies a 100 ppm attachment threshold. Its mean point-to-trimmed-face distance uses the two area-weighted directional averages from sampled points to the opposite trimmed CAD face. The ablations check the maximum residual of $AP=b$. The curvature variation $J$ applies a smooth L1 penalty to neighboring differences of asinh-transformed mean curvature and curvedness on the normalized UV grid. It combines the mean valid penalty with half the mean of the largest 5% of penalties.

**Geometric completion and watertightness.** A readable STEP file with exactly one added face counts as a geometric completion. The opening gap measures how closely the face fits the opening. A watertight completion must read back as a valid closed B-rep with no nondegenerate free edges.

## 4.2 几何与生成基线对比 / Geometric and generative baseline comparisons

### 4.2.1 几何基线 / Geometric baselines

**中文。** 在 238 例测试案例上，本文方法将 MakeFilling 初始补片的平均 CD 从 $7.959\times10^{-4}$ 降至 $6.128\times10^{-4}$（降低 23.00%），211 例有所改善。原 235 例 XNURBS 比较中，本文方法的平均 CD 与平均点到裁剪面距离分别降低 3.73% 和 19.44%，100 ppm 接合通过率由 69.79% 提高至 94.04%。下表用统一协议比较本轮同时取得两种 CAD 补片的 170 例。

**English.** On 238 test cases, our method reduces mean CD from $7.959\times10^{-4}$ for MakeFilling to $6.128\times10^{-4}$ (23.00%), with improvements in 211 cases. In the earlier 235-case XNURBS comparison, our method reduces mean CD and mean point-to-trimmed-face distance by 3.73% and 19.44%, respectively. The 100 ppm attachment pass rate rises from 69.79% to 94.04%. The table applies the unified protocol to the 170 cases with both CAD patches available in this rerun.

| 方法 / Method | 平方 CD / Squared CD ↓ | 开口间隙 / Opening gap (ppm) ↓ | P95 (% of $s$) ↓ | 平均 $F_{1\%}$ / Mean $F_{1\%}$ ↑ |
| --- | ---: | ---: | ---: | ---: |
| XNURBS | 0.000269 | 103.56 | 1.92 | 0.4926 |
| 本文 / Ours | 0.000244 | 49.26 | 1.87 | 0.5581 |

距离列取逐例统计量的中位数，F-score 取跨例均值。Distance columns report case-wise medians. The F-score is averaged across cases. [原 235 例间隙分布 / Original 235-case gap distribution](figures/fig2_boundary.pdf)

原 235 例的联合通过标准还要求补片的 CD 不超过同一开口的 MakeFilling 初始补片 $P_0$。The joint criterion for the original 235 pairs also requires the patch CD to be no greater than that of the MakeFilling initial patch $P_0$ for the same opening.

| 方法 / Method | 间隙不超过 100 ppm / Gap at most 100 ppm | 同时满足间隙和 CD 要求 / Joint pass |
| --- | ---: | ---: |
| XNURBS | 164/235（69.79%） | 105/235（44.68%） |
| 本文 / Ours | 221/235（94.04%） | 195/235（82.98%） |

### 4.2.2 B-rep 生成网络 / Generative B-rep networks

**中文。** 本节比较 BrepGen、BrepDiff 和 AutoBrep。BrepGen 与 BrepDiff 要留一个位置给新面，输入至多能保留 49 个面。238 例中有 74 例满足这一限制，BrepGen 拆分周期面后剩 66 例。按相同的直接曲面拟合与导出规则，BrepGen 有 **66/66** 例、BrepDiff 有 **73/74** 例导出可回读且恰好新增一个面的 STEP，计为几何补全。直接导出将新面加入原模型，水密验收均为 0 例。BrepGen 的原生重建在已知面边环闭合处中止，BrepDiff 的官方拓扑重建在本地环境中未运行。

将 238 个测试案例全部提交给 AutoBrep，关闭边界修复。36 例超过检查点的 200 面输入上限，71 例超过 3,000 个 token 的上下文上限，2 例因边线样点重合于一点而在预处理阶段被拒绝。其余 129 例生成了 516 个候选，均未导出补全 STEP。339 个候选用完可用的 token 额度仍未生成补全结束标记（EOC），155 个候选的生成边无法匹配所引用的开口自由边，另有 22 个因标记格式或拓扑错误被拒绝。此前启用边界修复的试验中，案例 0076 导出了可回读的有效闭合实体。

**English.** We evaluate BrepGen, BrepDiff, and AutoBrep. BrepGen and BrepDiff accept up to 49 retained faces when one face is requested. Of the 238 test cases, 74 meet this limit and 66 also fit after BrepGen splits periodic faces. Using the same direct surface-fitting export, BrepGen produces a readable STEP with one added face in **66/66** cases and BrepDiff in **73/74** cases. These count as geometric completions. Both direct export paths append the face without sewing, so their watertight counts are zero. BrepGen's native reconstruction stopped at regenerated edge loops, and BrepDiff's official topology reconstruction was unavailable in this environment.

We submitted all 238 test cases to AutoBrep with boundary repair disabled. Of these, 36 exceeded the checkpoint's 200-face input limit, 71 exceeded its 3,000-token context window, and two failed during preprocessing because their edge samples collapsed to a point. The remaining 129 cases produced 516 candidates and no completed STEP. The decoder rejected 339 candidates that reached their available token budget without an end-of-completion token (EOC), 155 whose generated edges failed to match the referenced free edges, and 22 for other token-format or topology errors. An earlier run with boundary repair enabled yielded one readable, valid closed solid, case 0076.

下表将网络生成的 UV 网格曲面与本文方法在同一开口上的网格曲面配对，报告平方 CD、P95 点距和 F-score。

The table compares the generated UV-grid surfaces with our grids on the same openings using squared CD, P95, and F-score.

| 方法 / Method | 配对数 / Pairs | 平方 CD / Squared CD ↓ | P95 (% of $s$) ↓ | 平均 $F_{1\%}$ / Mean $F_{1\%}$ ↑ |
| --- | ---: | ---: | ---: | ---: |
| BrepGen | 66 | 2.79 | 187.14 | 0.0014 |
| 本文 / Ours | 66 | 0.000316 | 2.08 | 0.4868 |
| BrepDiff | 71 | 4.77 | 226.65 | 0.0041 |
| 本文 / Ours | 71 | 0.000316 | 2.07 | 0.4921 |

距离列取逐例统计量的中位数，F-score 取跨例均值。Distance columns report case-wise medians. The F-score is averaged across cases. [统一协议逐例数据 / Per-case data](../outputs/brep_network_comparison_20261206/aligned_chapter4/per_case.csv) · [统计汇总 / Summary](../outputs/brep_network_comparison_20261206/aligned_chapter4/summary.json)

[AutoBrep 238 例运行记录 / Full 238-case run](../outputs/brep_network_comparison_20261206/autobrep_full238_20261207/README.md)

## 4.3 曲面修正的定性分析 / Qualitative analysis of surface corrections

**中文。** 选取来自不同几何组的 0147、0250 和 0037 三例，CD 分别降低 76.04%、75.60% 和 62.66%。在这三例和 0209 的 A–A′ 截面上，由输出截面高度减去真值截面高度得到带符号偏差。四例修正后的平均绝对高度偏差均减小。

**English.** Cases 0147, 0250, and 0037 come from different geometry groups and show CD reductions of 76.04%, 75.60%, and 62.66%. For these three cases and case 0209, we subtract the reference A–A′ profile from each output profile to obtain the signed height difference. Mean absolute height differences decrease after refinement on all four selected cuts.

曲面图在相同视角下展示真值、MakeFilling 和修正结果，截面图展示轮廓及其相对于真值的高度偏差。The surface figure uses a common view for the reference, MakeFilling, and refined surfaces. The section figure shows the profiles and their signed height differences from the reference. [曲面对比 / Surface comparison](figures/fig3_qualitative.pdf) · [局部截面 / Local sections](figures/fig4_details.png)

## 4.4 投影、幅值和池化消融 / Projection, amplitude, and pooling controls

**中文。** 本节比较光滑度量投影和幅值选择各自的作用。网络修正补片形状时，可能把边缘带离开口。投影会调整控制点，让边界采样点回到给定位置，并把所需修正平滑地分布到补片上。幅值表示最终保留多少网络修正。$\alpha=1$ 代表保留完整修正，减小 $\alpha$ 可以减弱较大的曲率波动。

在 238 个测试样本上，各学习方案共享同一个可行初值和网络原始修正。省略最终投影时，0 例达到 $10^{-6}$ 的采样位置容限。加入光滑度量投影后，238 例全部通过，逐例最大位置残差的平均值约为 $6.21\times10^{-9}$。在投影基础上再做幅值选择，平均 $J$ 从 29.52 降到 28.36，平均 CD 从 $5.924\times10^{-4}$ 升到 $6.128\times10^{-4}$，238 例仍全部通过位置检查。

**English.** We test the contributions of smooth-metric projection and amplitude selection. A network update can pull the patch boundary away from the opening. Projection adjusts the control grid to restore the sampled boundary positions and distributes the correction smoothly over the patch. Amplitude controls how much of the feasible shape change is kept. A full update uses $\alpha=1$, and a smaller value can reduce curvature fluctuations.

On the 238 test cases, the learned variants share the same feasible initial grid and raw network update. Without the final projection, zero cases meet the $10^{-6}$ sampled positional tolerance. Smooth-metric projection brings all 238 cases within tolerance, with a mean maximum residual of about $6.21\times10^{-9}$. Adding amplitude selection lowers mean $J$ from 29.52 to 28.36 and increases mean CD from $5.924\times10^{-4}$ to $6.128\times10^{-4}$. All 238 cases still pass the position check.

| 方法 / Method | 幅值选择 / Amplitude selection | 平均 CD / Mean CD ($10^{-4}$) ↓ | 曲率变化 / Curvature variation $J$ ↓ | 位置通过 / Position pass ($\leq10^{-6}$) |
| --- | --- | ---: | ---: | ---: |
| 初始曲面 / Initial surface | — | 7.959 | 26.40 | 95/238 |
| 无最终投影 / No final projection | 否 / No | 5.954 | 30.03 | 0/238 |
| 光滑度量投影 / Smooth-metric projection | 否 / No | 5.924 | 29.52 | 238/238 |
| 本文（光滑度量） / Ours (smooth metric) | 是 / Yes | 6.128 | 28.36 | 238/238 |

**中文。** 在 238 个测试样本上，仅改变推理阶段的 $9\times9$ 解码器池化设置。两组共享固定检查点、初始补片、裁剪投影、曲率幅值规则和 CPU 环境。启用池化使平均 CD 降低 8.60%，平均 $J$ 降低 11.20%。两种设置均通过全部位置检查。

**English.** On the 238 test cases, we vary only $9\times9$ decoder pooling at inference. The two settings share the frozen checkpoint, initial patches, trimming projection, curvature-based amplitude rule, and CPU. Pooling reduces mean CD by 8.60% and mean $J$ by 11.20%. Both settings pass all position checks.

| 设置 / Setting | 平均 CD / Mean CD ($10^{-4}$) ↓ | 平均 $J$ / Mean $J$ ↓ | 位置通过 / Position pass |
| --- | ---: | ---: | ---: |
| 池化开启 / Pooling on | 6.1283 | 28.3614 | 238/238 |
| 池化关闭 / Pooling off | 6.7053 | 31.9381 | 238/238 |
| 开启减关闭，95% 配对区间 / On minus off, 95% paired interval | −0.5770 [−0.9155, −0.2627] | −3.5766 [−4.4637, −2.7719] | 0 |

## 4.5 几何监督和控制点监督 / Geometric and control-point supervision

**中文。** 本节比较同一补全网络在控制点监督和几何监督下的表现。控制点监督把预先拟合好的控制网当作标准答案。具体做法是固定每个初始补片的 NURBS 基函数，用 80 步优化控制点，使补片贴近参考面，再训练网络预测这组控制点。几何监督直接比较网络输出曲面和参考面，对两者的采样点计算平方 CD。

两种方案从相同预训练模型开始，均使用 2,018 个训练案例，分别以种子 42、43、44 训练两轮，并在同一套 252 个验证样本和 238 个测试样本上评价。两种方案的验证平均 CD 均低于初始补片的 $9.428\times10^{-4}$。几何监督的平均 CD 比控制点监督在验证集低 11.75%，在测试集低 14.05%。

**English.** We compare control-point and geometric supervision for the same completion network. Control-point supervision uses a fitted control grid as the training target. For each case, we fix the initial NURBS basis and optimize its controls for 80 steps to fit the reference face. The network learns to reproduce that fitted grid. Geometric supervision compares samples on the predicted and reference faces directly using squared CD.

Both settings start from the same pretrained model and use all 2,018 training cases. Each setting is trained for two epochs with seeds 42, 43, and 44 and evaluated on the same 252 validation and 238 test cases. Both validation means are below the initialization CD of $9.428\times10^{-4}$. Geometric supervision reduces mean CD by 11.75% on validation and 14.05% on test relative to control-point supervision.

| 监督方式 / Supervision | 验证 / Val. 42 | 验证 / Val. 43 | 验证 / Val. 44 | 验证均值 ± 标准差 / Val. mean ± s.d. | 测试均值 / Test mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| 控制点 / Control-point | 8.058 | 8.013 | 8.175 | 8.082 ± 0.083 | 7.058 |
| 几何 / Geometric | 7.059 | 7.129 | 7.209 | 7.132 ± 0.075 | 6.067 |

表中 CD 的单位为 $10^{-4}$，测试列使用第 2 轮检查点。CD is reported in units of $10^{-4}$. The test column uses the epoch-2 checkpoints.
