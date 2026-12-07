# 第 5、6 章中英文对照 / Bilingual Chapters 5 and 6

审阅稿。英文取自当前论文正文，中文逐节对应，图与表共用。 [论文正文 / Manuscript](main.tex)

## 5. 讨论 / Discussion

**中文。** 实验表明，本文方法改善了形状恢复和采样位置的接合精度。本章解读实验结果，并结合一个修正后效果变差的案例，讨论自建数据集的规模和几何多样性，以及模型的泛化能力。

**English.** The experiments show benefits in shape recovery and sampled attachment accuracy. This section discusses the results and an unfavorable refinement, focusing on the limited size and diversity of the self-assembled dataset and the model's generalization.

### 5.1 实验结果解读 / Interpretation of the experimental results

**中文。** 本文方法将曲面形状修正与明确的接合位置控制结合起来。在 238 个测试案例上，完整流程降低了相对于初始补片的平均 CD。与 XNURBS 的逐例对比中，差异最明显的两项是平均点到裁剪面距离和采样边界间隙。

消融实验说明了各步骤的作用。投影使补片满足所选裁剪样点的位置约束，光滑度量决定为满足闭合条件而施加的修正如何分布。幅值选择进一步减小曲率变化，同时会使平均 CD 有所上升。形状恢复、修正的平滑程度和位置约束的满足程度分别反映补全质量的不同方面。

**English.** The main benefit is the combination of shape refinement and explicit positional control. On the 238-case test set, the complete workflow improves mean CD over initialization; in the paired XNURBS comparison, its clearest advantages concern mean trimmed-face distance and sampled attachment gaps.

The controlled comparisons clarify why the components are separated. Projection preserves the selected trimming positions, whereas the smooth metric changes how the closure correction is distributed. Amplitude selection additionally moderates curvature variation, with some cost in mean CD. Thus, shape recovery, correction regularity, and positional feasibility represent complementary objectives rather than a single measure of completion quality.

### 5.2 失败案例与数据集局限 / Failure cases and dataset limitations

**中文。** 图 5 比较了案例 0003 的三个截面。初始曲面的截面轮廓接近参考面，网络修正后出现向内凹陷。整个补片的 CD 从 $3.427\times10^{-4}$ 升至 $10.677\times10^{-4}$，增幅为 211.51%。修正后的补片仍满足裁剪样点处的位置方程。

现有数据集由作者收集和构建，共有 2,508 个曲面补全案例。数据规模和几何多样性有限，训练样本对实际应用中的曲面形状、开口边界和邻接面配置的覆盖可能不足。

这些覆盖不足的几何类型可能更难泛化，案例 0003 就体现了这种风险：初始面已接近参考面，预测修正仍可能把内部曲面推离参考面，同时满足采样位置约束。

**English.** Figure 5 compares three cross-sections in case 0003. The initial profiles closely follow the reference, while the refined profiles bow inward relative to it. Over the full patch, CD increases from $3.427\times10^{-4}$ to $10.677\times10^{-4}$, a rise of 211.51%. The update still satisfies the positional equations at the sampled trimming locations.

The current dataset was collected and assembled by the authors and contains 2508 surface-completion cases. Its size and geometric diversity remain limited, so the training examples may not sufficiently cover the range of surface shapes, opening boundaries, and neighboring-face configurations encountered in practice.

This limited coverage may restrict generalization to geometries that are poorly represented in the training set and may contribute to failures such as case 0003. For these cases, an inaccurate learned correction can move an initially close surface away from the target even when the sampled attachment constraints remain satisfied.

[图 5：案例 0003 的修正退化 / Figure 5: Unfavorable refinement in case 0003](figures/fig5_regression.png)

**中文图注。** 左上图为截面位置和修正前后整个补片的平方 Chamfer 距离。A–A′ 截面位于左下，B–B′ 位于右上，C–C′ 位于右下。坐标和高度均以开口尺度 $s$ 归一化。A–A′ 截面标注了三张截面共用的线型。括号标记最大向内偏差，单位为 $10^{-3}s$。

**English caption.** Unfavorable refinement in case 0003. The upper-left panel shows the cut locations and the whole-patch squared Chamfer distance before and after refinement. The A--A′ profile is at lower left, B--B′ at upper right, and C--C′ at lower right. Coordinates and heights are normalized by the opening scale $s$. The A--A′ profile identifies the shared line styles. Brackets mark the maximum inward deviations in units of $10^{-3}s$.

### 5.3 NURBS 参数学习、数据扩充与网络架构 / NURBS-parameter learning, dataset expansion, and network architecture

**中文。** 我们进一步研究网络能否修正初始 NURBS 参数化。初步扩展预测有界的对数权重修正和保持节点顺序的内部节点偏移。每次参数更新后，网络重新构造有理配点矩阵并投影控制网，使所选裁剪样点满足 $A^*P^*=b$。下表在同样的 238 个测试案例上比较该扩展、MakeFilling 和固定基函数网络。

**English.** We also examined whether the network can refine the parameterization itself rather than keeping the initial NURBS basis fixed. A preliminary extension adds bounded logarithmic weight corrections and monotone shifts of the interior knots. After each parameter update, the network rebuilds the rational collocation matrix and projects the control grid so that $A^*P^*=b$ at the selected trim samples. the table below compares this extension with MakeFilling and the fixed-basis network under the same 238-case test protocol.

**表注。** 两个神经网络采用相同的单步推理流程，省略基于曲率的幅值选择。各误差指标越小越好。最大残差衡量选定样点处的 G0 配点方程 $A^*P^*=b$。

**English caption.** Controlled comparison of the preliminary parameter-aware extension on 238 test cases. The two neural models use the same single-step inference protocol without the curvature-based amplitude rule. Lower values are better. The maximum residual column refers to the sampled G0 collocation equations $A^*P^*=b$, not to a continuous-curve proof.

| 方法 / Method | 更新的 NURBS 自由度 / Updated NURBS DOFs | 平均 CD / Mean CD ($10^{-4}$) ↓ | 曲率变化 / Curvature variation $J$ ↓ | 公平性损失 / Fairness ($10^{-3}$) ↓ | 最大采样 G0 残差 / Max. sampled G0 residual ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| MakeFilling | — | 7.959 | 26.396 | 4.049 | $2.02\times10^{-3}$ |
| 固定基函数网络 / Fixed-basis network | $P$ | 5.924 | 29.522 | 4.321 | $1.19\times10^{-7}$ |
| 参数化网络 / Parameter-aware network | $P,W,U,V$ | 5.949 | 32.365 | 4.127 | $1.19\times10^{-7}$ |

**中文。** 与 MakeFilling 相比，参数化网络的平均 CD 下降 25.25%，238 例中有 213 例改善。与固定基函数网络相比，平均 CD 上升 0.42%，公平性损失下降 4.49%。曲率变化分别比固定基函数网络和 MakeFilling 上升 9.63% 和 22.61%。这说明新增参数提供了可用的优化自由度，本轮短期试验的主要形状指标仍以固定基函数网络较好。

验证结果表明，新增分支确实更新了初始参数化。最大对数权重修正为 $2.47\times10^{-3}$，内部节点偏移的均方根为 $6.89\times10^{-4}$，节点顺序有效率为 1.0，未发现顺序违规。最大采样 G0 残差为 $1.19\times10^{-7}$，低于 $10^{-6}$ 的部署阈值。更密集的边界诊断值由 MakeFilling 的 $2.18\times10^{-3}$ 降至 $1.09\times10^{-3}$。该结果仍为采样层面的评价。

后续将收集更多 CAD 模型和曲面补全样本，扩大自由曲面形状、开口边界及邻接面配置的覆盖，重点补充当前数据中较少见的几何类型。

下一阶段将扩充数据，并在明确的有效性和顺序约束下联合学习所有 NURBS 参数，包括控制点、有理权重、节点向量与重数以及曲面次数。若保留面无法唯一确定补片参数域，还将学习裁剪参数化。我们将在相同训练和评价条件下比较候选架构，检验其能否减少修正退化、在更密集的裁剪样点上保持接合，并改善泛化。

**English.** Relative to MakeFilling, the parameter-aware network lowers mean CD by 25.25% and improves 213 of 238 cases. Relative to the fixed-basis network, its mean CD is 0.42% higher, although its fairness loss is 4.49% lower. Curvature variation increases by 9.63% relative to the fixed-basis model and by 22.61% relative to MakeFilling. Thus, the additional parameters expose a usable optimization direction but do not yet improve the main shape metric under this short trial.

The validation outputs show that the new branches are active rather than collapsing to the initial parameterization. The maximum logarithmic weight correction is $2.47\times10^{-3}$, the root-mean-square interior-knot shift is $6.89\times10^{-4}$, and the knot-order validity fraction is 1.0 with no order violations. The maximum sampled G0 residual remains $1.19\times10^{-7}$, below the $10^{-6}$ deployment threshold. The denser boundary diagnostic also decreases from $2.18\times10^{-3}$ for MakeFilling to $1.09\times10^{-3}$, although it is not a continuous-curve G0 certificate.

Future work will expand the self-assembled dataset by collecting more CAD models and constructing additional surface-completion cases. We will broaden the coverage of surface shapes, opening boundaries, and neighboring-face configurations, with particular attention to geometries that are underrepresented in the current data.

The next stage will jointly increase the dataset and train the network to update all NURBS parameters: control points, rational weights, knot vectors and multiplicities, and degrees under explicit ordering and validity constraints. We will also learn trimming parameterizations when the retained faces do not determine a unique patch domain. Candidate architectures will be compared under the same training and evaluation settings to assess whether they reduce unfavorable refinements, preserve attachment on dense trim samples, and improve generalization.

## 6. 结论 / Conclusion

**中文。** 本文提出一种裁剪约束下的残差学习方法，用于在给定开口处恢复缺失的 CAD 自由曲面。方法通过开口及其邻接面提供的信息修正 MakeFilling 生成的 NURBS 补片，并通过可微投影保持裁剪样点处规定的接合位置。在测试案例上，固定基函数流程较 MakeFilling 初值的平均平方 Chamfer 距离下降 23.00%，与 XNURBS 逐例对比时获得更小的采样接合间隙。相较于纳入评估的 B-rep 生成网络，本文方法能在更多开口上生成可用补片。参数化初步试验还表明，网络能够调整内部权重和节点，并在更新后恢复采样 G0 配点约束。后续将扩大数据集的几何多样性，并将联合参数学习拓展至全部 NURBS 参数。

**English.** We presented a trimming-constrained residual learning method for recovering a missing freeform CAD face at a prescribed opening. The method refines a MakeFilling NURBS patch using cues from the opening and neighboring faces, while a differentiable projection preserves the prescribed attachment positions at trim samples. On the test cases, the fixed-basis workflow reduces mean squared Chamfer distance by 23.00% relative to MakeFilling initialization, yields smaller sampled attachment gaps than XNURBS in paired tests, and produces usable patches on more openings than the evaluated B-rep generators. A preliminary parameter-aware trial further shows that the network can adjust internal weights and knots and then restore the sampled G0 collocation constraints. Future work will expand the geometric diversity of the dataset and extend joint parameter learning to all NURBS parameters.
