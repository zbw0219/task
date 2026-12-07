# 第 3 章 方法 / Chapter 3 Method

中文和英文均按正文顺序展示公式（1）至（15），使用相同编号。 [论文正文 / Manuscript](main.tex)

第 3.1 节定义补全目标。第 3.2 节沿架构图说明数据流。第 3.3 节推导裁剪约束投影。第 3.4 节讲解曲面求值及梯度。第 3.5 节给出训练损失。

Section 3.1 defines the NURBS completion problem. Section 3.2 describes how the network predicts patch corrections from the opening and neighboring faces. Section 3.3 derives the projection that enforces the sampled trimming constraints. Section 3.4 explains how geometric gradients reach the control points, knots, and network parameters. Section 3.5 gives the training losses.

## 3.1 问题定义 / Problem Formulation

### 中文

给定开口 $\Gamma$ 及其邻接面 $\mathcal F_{\rm sup}$，恢复裁剪域 $\Omega$ 内的 NURBS 补片。曲面由控制点 $P_{ij}$ 和基函数参数 $\Theta=(U,V,\{w_{ij}\})$ 决定。

$$
\begin{aligned}
s^{(\Theta)}(u,v;P)&=\sum_{i,j}R^{(\Theta)}_{ij}(u,v)P_{ij},
   \qquad (u,v)\in\Omega,\\
R^{(\Theta)}_{ij}(u,v)&=
\frac{w_{ij}N_{i,p}(u;U)N_{j,q}(v;V)}
{\sum_{r,s}w_{rs}N_{r,p}(u;U)N_{s,q}(v;V)} .
\end{aligned}
\tag{1}
$$

$U,V$ 是节点向量，$w_{ij}$ 是正有理权重，$N_{i,p},N_{j,q}$ 是两方向的 B-spline 基函数，$p,q$ 为次数。$R_{ij}^{(\Theta)}$ 给出控制点对当前曲面位置的贡献。

网络修正 MakeFilling 生成的初始控制网 $P_0$。固定基函数模型只更新控制点，参数化扩展还预测有界的内部节点偏移和对数权重变化。

$$
w_{ij}=w^0_{ij}\exp(\delta_{ij;\theta}),\qquad
U=U_0+\Delta U_\theta,\qquad V=V_0+\Delta V_\theta.
\tag{2}
$$

$U_0,V_0,w^0_{ij}$ 来自初始补片。次数、节点重数、边界权重和裁剪曲线固定。

裁剪配点 $\xi_k$ 处的基函数值构成 $A^{(\Theta)}$ 的第 $k$ 行，$b_k$ 是该点应贴合的开口位置。训练在满足这些采样位置的前提下，将预测面与第 $t$ 例的参考样点 $\mathcal Y^{(t)}$ 比较。

$$
\min_\theta\ \frac{1}{|\mathcal T|}
  \sum_{t\in\mathcal T}\mathcal L^{(t)}
     \bigl(P_\theta^{*(t)},\Theta_\theta^{(t)},\mathcal Y^{(t)}\bigr),
\qquad A^{(\Theta_\theta^{(t)})}P_\theta^{*(t)}=b^{(t)} .
\tag{3}
$$

$\mathcal T$ 是训练集，$\theta$ 是网络参数。$P_\theta^{*(t)}$ 是投影后的控制网，$\Theta_\theta^{(t)}$ 是该例的节点和权重。固定基函数模型沿用它们的初始值。

### English

Given an opening $\Gamma$ and its neighboring faces $\mathcal F_{\rm sup}$, we recover a trimmed NURBS patch on the UV domain $\Omega$. Its control points $P_{ij}$ and basis parameters $\Theta=(U,V,\{w_{ij}\})$ define

$$
\begin{aligned}
s^{(\Theta)}(u,v;P)&=\sum_{i,j}R^{(\Theta)}_{ij}(u,v)P_{ij},
   \qquad (u,v)\in\Omega,\\
R^{(\Theta)}_{ij}(u,v)&=
\frac{w_{ij}N_{i,p}(u;U)N_{j,q}(v;V)}
{\sum_{r,s}w_{rs}N_{r,p}(u;U)N_{s,q}(v;V)} .
\end{aligned}
\tag{1}
$$

where $U,V$ are knot vectors, $w_{ij}$ are positive rational weights, and $N_{i,p},N_{j,q}$ are B-spline bases of degrees $p,q$ [piegl1997](references.bib).

The network refines the MakeFilling control grid $P_0$. The fixed-basis model updates only the controls. The parameter-aware extension also predicts bounded corrections to the interior knots and weights,

$$
w_{ij}=w^0_{ij}\exp(\delta_{ij;\theta}),\qquad
U=U_0+\Delta U_\theta,\qquad V=V_0+\Delta V_\theta.
\tag{2}
$$

where $U_0,V_0,w^0_{ij}$ come from the initial patch. The degrees, knot multiplicities, boundary weights, and trim curves are fixed.

For each trim sample $\xi_k$, $A^{(\Theta)}_{k,(i,j)}=R^{(\Theta)}_{ij}(\xi_k)$, and $b_k$ is the prescribed opening point. Training compares the projected patch $(P_\theta^{*(t)},\Theta_\theta^{(t)})$ with the deleted face samples $\mathcal Y^{(t)}$ on each training case $t\in\mathcal T$,

$$
\min_\theta\ \frac{1}{|\mathcal T|}
  \sum_{t\in\mathcal T}\mathcal L^{(t)}
     \bigl(P_\theta^{*(t)},\Theta_\theta^{(t)},\mathcal Y^{(t)}\bigr),
\qquad A^{(\Theta_\theta^{(t)})}P_\theta^{*(t)}=b^{(t)} .
\tag{3}
$$

The basis parameters $\Theta_\theta^{(t)}$ stay at their initial values in the fixed-basis model. Inference uses the partial CAD model to produce the editable patch.

## 3.2 整体架构 / Overall Architecture

### 中文

沿图 1 从上到下看，开口和邻接面先用于构造初始补片，网络再预测控制点位移。第二次投影完成后，同一个控制网分别进入训练和推理分支。

![图 1：局部 CAD 曲面补全架构](figures/fig1_framework.png)

图中的 $P_0^{\rm proj}$、$\Delta P_0$ 和 $Q$ 对应正文的 $\bar P_0$、$\Delta P_\theta$ 和 $Q_H$。

**1. 初始化并投影。** 图的上方，MakeFilling 从开口和邻接面生成初始曲面和裁剪环。需要时，用精确节点插入将控制网统一到 $23\times23$，即 $L=529$ 个控制点。坐标以开口采样点的均值为中心，按包围盒对角线缩放。第一次投影使初始控制网 $\bar P_0$ 满足采样约束 $A\bar P_0=b$。

**2. 编码两路信息。** 左侧边界编码器把采样几何和裁剪 p 曲线组织成整边、分段特征。循环注意力和连续性分数共同形成解码器使用的边界记忆 $M$，边长加权得到全局描述 $g$。右侧曲面编码器融合 $g$、$\bar P_0$ 的控制网特征及 NURBS 上下文 $C$。$C$ 包含权重、节点、次数和矩阵 $A$。节点交叉注意力进一步丰富图中标作 $X$ 的逐控制点查询特征。

**3. 预测位移，再做投影。** 解码器用控制点查询读取边界记忆 $M$，两个轴向控制块沿网格两个方向交换信息。残差头先输出 $Z_\theta$，再池化到 $9\times9$、双线性上采样并限制原始位移的幅值。

$$
\Delta P_\theta=
0.1\tanh\!\left(\mathcal I_{9\to23}\mathcal A_{23\to9}Z_\theta\right).
\tag{4}
$$

$\mathcal A_{23\to9}$ 是平均池化，$\mathcal I_{9\to23}$ 是双线性上采样。$\Delta P_\theta$ 是投影前的三维控制点位移。图右侧的第二次投影将学习修正与 $\bar P_0$ 合成满足 $AP^*=b$ 的控制网 $P^*$。节点或权重更新时，投影采用依据新基函数重建的配点矩阵。

**4. 分流到训练与推理。** 左下的训练分支用 NURBS-Diff 对 $P^*$ 求值，通过与删除面比较得到几何损失。右下的推理分支在可行初值与完整修正之间选取修正幅值。

$$
P(\alpha)=\bar P_0+\alpha(P^*-\bar P_0),\qquad
AP(\alpha)=b.
\tag{5}
$$

$\alpha=1$ 使用完整修正，$\alpha=0$ 使用可行初值。固定基函数推理从大到小检查 $\alpha\in\{1,0.75,0.5,0.25,0.125,0\}$，保留首个满足 $J(P(\alpha))\le 2\max\{J(P_0),10^{-5}\}$ 的有效候选。如果没有候选满足阈值，则选取 $J$ 最小的有效候选并标记该例。选定控制网后，在原 CAD 坐标下重建裁剪补片并导出 STEP。闭合实体另做缝合及拓扑检查。

### English

Figure 1 follows the opening and neighboring faces through initialization, encoding, residual prediction, and projection. The projected control grid then feeds the training and inference branches.

**Figure 1.** Fixed-basis completion pipeline from the input opening and adjacent faces (top) to the training and inference branches (bottom). The figure uses $P_0^{\rm proj}$, $\Delta P_0$, and $Q$ for $\bar P_0$, $\Delta P_\theta$, and $Q_H$ in the text. [View the architecture](figures/fig1_framework.pdf)

**Initialize and project.** At the top, MakeFilling [occtfilling](references.bib) provides the initial surface and trim wire. Exact knot insertion brings the control grid to $23\times23$ ($L=529$ control points) where needed. We center the coordinates at the mean of opening samples and scale them by the diagonal of their bounding box. The first projection makes the initial grid $\bar P_0$ satisfy $A\bar P_0=b$ at the sampled trim locations.

**Encode the boundary and the patch.** On the left, the boundary encoder groups sampled geometry and trim p-curves into edge and segment tokens. Cyclic attention and continuity scores produce boundary memory $M$ for the decoder. The length-weighted descriptor $g$ goes to the surface encoder on the right. This encoder combines $g$ with control-grid features from $\bar P_0$ and NURBS information $C$ (weights, knots, degrees, and $A$). Knot cross-attention enriches the resulting control-point queries, marked $X$ in the figure.

**Decode and project the residual.** The control queries read $M$ through boundary cross-attention. Two axial control blocks exchange information along both grid directions. The residual head predicts displacement logits $Z_\theta$ at each control point. Pooling to $9\times9$, bilinear upsampling, and the bounded output in Eq. (4) give the raw update

$$
\Delta P_\theta=
0.1\tanh\!\left(\mathcal I_{9\to23}\mathcal A_{23\to9}Z_\theta\right).
\tag{4}
$$

The second projection combines this update with $\bar P_0$ to obtain $P^*$ satisfying $AP^*=b$. With learned knots and weights, it instead enforces the equations using the rebuilt collocation matrix (Section 3.4).

**Train or export.**

In training, NURBS-Diff evaluates the patch from $P^*$ and compares it with the deleted face through the geometric loss. In fixed-basis inference, the lower-right branch selects how much of the projected update to keep,

$$
P(\alpha)=\bar P_0+\alpha(P^*-\bar P_0),\qquad
AP(\alpha)=b.
\tag{5}
$$

We evaluate $J$ at $\alpha\in\{1,0.75,0.5,0.25,0.125,0\}$ in descending order. We keep the first valid candidate with $J(P(\alpha))\le 2\max\{J(P_0),10^{-5}\}$, or the valid candidate with the lowest $J$ if none meets the threshold. The latter case is flagged. We rebuild the trimmed patch in the original CAD coordinates and export it as STEP. A closed solid requires a separate sewing and topology check.

## 3.3 裁剪约束上的光滑度量投影 / Smooth-Metric Projection onto Trimming Constraints

### 中文

**问题与设计。** 裁剪曲线可能经过矩形 UV 域内部，移动控制点会改变采样接合位置。固定基函数模型在初始拟合和残差更新后使用同一种投影，在满足 $AP=b$ 的同时限制控制网修正的大小和局部变化。

在归一化 UV 网格上，设 $a_\ell$ 为有效裁剪样点 $\zeta_\ell$ 的梯形积分权重，$R$ 是展平的有理基函数行向量。沿 $u,v$ 方向的二阶导数分别乘以 $\sqrt{a_\ell}$、$\sqrt{2a_\ell}$ 和 $\sqrt{a_\ell}$ 后组成 $B$，即 $R_{uu}$、$R_{uv}$、$R_{vv}$ 三项的加权矩阵。对候选控制网 $X$，有

$$
\begin{aligned}
\Pi_H(X)&=\operatorname*{arg\,min}_{P:\,AP=b}
 \frac{1}{2}\operatorname{tr}\!\left((P-X)^\top H(P-X)\right),\\
H&=L^{-1}I+\lambda B^\top B,\qquad \lambda=10^{-3}.
\end{aligned}
\tag{6}
$$

$H$ 是度量矩阵，$L$ 是控制点数。$L^{-1}I$ 约束控制网改动的大小，$\lambda B^\top B$ 约束改动在曲面上产生的二阶变化。

**求解。** 对满行秩矩阵 $A$，将 $A^\top$ 分解为 $[Y\ Z][T^\top\ 0]^\top$。$T$ 为上三角矩阵，$Z$ 的列张成 $A$ 的零空间。先解 $T^\top D_{\rm f}=b-AX$，得到可行解 $P_{\rm f}=X+YD_{\rm f}$，再求解下式确定零空间修正 $ZC$ 中的系数 $C$。

$$
(Z^\top HZ)C=-Z^\top H(P_{\rm f}-X).
\tag{7}
$$

最终投影为 $P_{\rm f}+ZC$。以双精度求解，并对单精度输出按 $10^{-6}$ 的容限检查残差。对初值和学习残差分别投影后，有

$$
P^*=\Pi_H(\bar P_0+\Delta P_\theta)
   =\bar P_0+Q_H\Delta P_\theta,\qquad
Q_H=Z(Z^\top HZ)^{-1}Z^\top H,\qquad AQ_H=0 .
\tag{8}
$$

$Q_H$ 将位移投到保持采样位置的方向上，因此 $AQ_H=0$。已有的可行候选保持其位置，零空间维数为零时 $Q_H=0$。接合保证适用于所选配点。

### English

**Problem.** The trim wire can pass through the interior of the rectangular UV domain, so moving a control point can shift the attachment curve even when control-grid rim points are held fixed. Ordinary Euclidean projection can enforce the collocation equations, but its control-space norm gives no weight to how rapidly the resulting closure correction varies on the surface.

**Design.** For the fixed-basis model, we use the same smooth-metric projection to make $P_0$ feasible and to restore feasibility after adding the learned residual. We obtain the collocation pairs from dense samples on the OCC trim wire and select numerically independent rows for the solve. The projection penalizes both the size of the required control correction and the second derivatives of the surface displacement induced by that correction over $\Omega$.

**Mathematical implementation.** On a regular UV grid mapped to the unit box, let $a_\ell$ be the normalized trapezoidal weight at a valid trim-domain sample $\zeta_\ell$. Let $R$ denote the row vector of flattened rational basis values. Stack the rows $\sqrt{a_\ell}R_{uu}(\zeta_\ell)$, $\sqrt{2a_\ell}R_{uv}(\zeta_\ell)$, and $\sqrt{a_\ell}R_{vv}(\zeta_\ell)$ to form the operator $B$, using derivatives in normalized UV coordinates. For a candidate control matrix $X$, the solve is

$$
\begin{aligned}
\Pi_H(X)&=\operatorname*{arg\,min}_{P:\,AP=b}
 \frac{1}{2}\operatorname{tr}\!\left((P-X)^\top H(P-X)\right),\\
H&=L^{-1}I+\lambda B^\top B,\qquad \lambda=10^{-3}.
\end{aligned}
\tag{6}
$$

For full-row-rank $A$ with $m$ rows, write its complete QR factorization as $A^\top=[Y\ Z]\,[T^\top\ 0]^\top$, where $T$ is upper triangular and the columns of $Z$ span $\ker A$. The triangular solve $T^\top D_{\rm f}=b-AX$ gives $P_{\rm f}=X+YD_{\rm f}$. The projected solution $P_{\rm f}+ZC$ minimizes the objective over the remaining degrees of freedom by solving

$$
(Z^\top HZ)C=-Z^\top H(P_{\rm f}-X).
\tag{7}
$$

The implementation constructs the fixed basis operators and solves in double precision, then checks the numerical constraint error of the returned controls against a tolerance of $10^{-6}$ for single-precision outputs. The affine projection gives $\bar P_0=\Pi_H(P_0)$ and

$$
P^*=\Pi_H(\bar P_0+\Delta P_\theta)
   =\bar P_0+Q_H\Delta P_\theta,\qquad
Q_H=Z(Z^\top HZ)^{-1}Z^\top H,\qquad AQ_H=0 .
\tag{8}
$$

When the null space is trivial, the affine constraints leave no residual freedom and $Q_H=0$.

**Design advantage.** The null-space update gives $AP^*=b$ in exact arithmetic, so the predictor can improve shape while preserving the selected attachment positions. A feasible proposal is a fixed point of the projection. If closure requires a correction, the metric discourages rapid changes in that correction while leaving the candidate surface itself unpenalized by this term. The guarantee applies at the collocation samples. Dense trim agreement and higher-order contact are evaluated separately.

## 3.4 可微 NURBS 评估与梯度（NURBS-Diff） / Differentiable NURBS Evaluation (NURBS-Diff)

### 中文

投影后，NURBS-Diff 在有效的 UV 样点上求出位置、导数、法向和曲率。令 $C_{ij}=w_{ij}N_{i,p}(u;U)N_{j,q}(v;V)$、$F=\sum_{ij}C_{ij}P^*_{ij}$、$D=\sum_{ij}C_{ij}$。下式对 $F/D$ 应用商法则，$\alpha,\beta$ 在此处表示 $u$ 或 $v$ 的求导方向。

$$
\hat s=\frac{F}{D},\qquad
\hat s_\alpha=\frac{F_\alpha-\hat s D_\alpha}{D},\qquad
\hat s_{\alpha\beta}
=\frac{F_{\alpha\beta}-\hat s_\alpha D_\beta-\hat s_\beta D_\alpha-\hat s D_{\alpha\beta}}{D}.
\tag{9}
$$

一阶导数的叉积给出面积因子和法向，曲率由第一、第二基本形式得到。

**控制点梯度。** $g_a$ 是位置损失对预测采样点 $\hat s_a$ 的梯度，$R_{\rm s}$ 将所有预测样点的基函数行堆叠起来，$\hat{\mathbf S}_{\rm s}$ 是相应的点坐标矩阵。

$$
\nabla_{P^*_{ij}}\mathcal L_{\rm pos}
=\sum_a R^{(\Theta)}_{ij}(u_a,v_a)g_a,\qquad
\nabla_{\Delta P_\theta}\mathcal L_{\rm pos}
=Q_H^\top R_{\rm s}^\top\nabla_{\hat{\mathbf S}_{\rm s}}\mathcal L_{\rm pos}.
\tag{10}
$$

第一个表达式把各样点的梯度按有理基函数权重累加到控制点 $P^*_{ij}$。第二个表达式通过 $Q_H^\top$ 将梯度传给原始位移 $\Delta P_\theta$，对应固定基函数模型的光滑投影。法向和曲率损失还通过式（9）的曲面导数回传。

**节点梯度。** 零次 B-spline 基函数的前向值由 $U_i\le u<U_{i+1}$ 决定。反向传播用标准差 $\sigma=10^{-2}$ 的高斯函数 $G_\sigma$ 近似区间端点的梯度。

$$
\widetilde{\partial}_{U_k}N_{i,0}(u)
=-\mathbf 1\{k=i\}G_\sigma(u-U_i)
+\mathbf 1\{k=i+1\}G_\sigma(u-U_{i+1}).
\tag{11}
$$

$U_k$ 表示求导的节点。移动左端点会缩小区间，对应负号。移动右端点会扩大区间，对应正号。高次基函数的梯度通过 Cox–de Boor 递推反传，$V$ 方向采用同样规则。固定控制点 $P^*$ 后，活动节点 $\kappa$ 对曲面点的直接作用可用商法则计算。

$$
\left.\frac{\partial \hat s}{\partial\kappa}\right|_{P^*}
=\frac{1}{D}\sum_{ij}(P^*_{ij}-\hat s)\,
       \frac{\partial C_{ij}}{\partial\kappa}.
\tag{12}
$$

上式中的 $\partial C_{ij}/\partial\kappa$ 表示节点变化如何影响该控制点在当前采样位置的基函数权重。

**总梯度。** 更新节点和权重后，参数化模型重建 $A^*$，对候选网格 $X$ 求解 $(A^*A^{*\top})\Lambda=A^*X-b$，返回 $X-A^{*\top}\Lambda$。节点和权重既改变曲面基函数，也通过 $A^*$ 改变投影后的控制点。令 $\eta\in\{U,V,w\}$ 表示这三类参数块。

$$
\nabla_\theta\mathcal L_{\rm geom}=(D_\theta P^*)^\top\nabla_{P^*}\mathcal L_{\rm geom}+\sum_{\eta\in\{U,V,w\}}(D_\theta\eta)^\top\left.\nabla_\eta\mathcal L_{\rm geom}\right|_{P^*}.
\tag{13}
$$

第一项经过 $P^*$，包含解码器和投影求解的梯度。第二项固定 $P^*$，计算节点和权重通过曲面基函数产生的直接贡献。总体训练梯度为 $\nabla_\theta\mathcal L=\sum_j c_j\nabla_\theta\mathcal L_j$，由 AdamW 用来更新网络参数 $\theta$。

### English

After projection, the NURBS-Diff evaluator [nurbsdiff2022](references.bib) computes positions, normals, area factors, and curvatures at valid UV samples. Let $C_{ij}=w_{ij}N_{i,p}(u;U)N_{j,q}(v;V)$, $F=\sum_{ij}C_{ij}P^*_{ij}$, and $D=\sum_{ij}C_{ij}$. For parameter directions $\alpha,\beta\in\{u,v\}$,

$$
\hat s=\frac{F}{D},\qquad
\hat s_\alpha=\frac{F_\alpha-\hat s D_\alpha}{D},\qquad
\hat s_{\alpha\beta}
=\frac{F_{\alpha\beta}-\hat s_\alpha D_\beta-\hat s_\beta D_\alpha-\hat s D_{\alpha\beta}}{D}.
\tag{9}
$$

The cross product of the first derivatives gives the area factor and normal. The first and second fundamental forms give the principal curvatures.

**Control-point gradients.** Let $g_a=\nabla_{\hat s_a}\mathcal L_{\rm pos}$ be the gradient that a position-based geometric loss sends to predicted sample $a$. With the basis fixed, a control point changes that sample in proportion to its rational basis value. Each control receives the weighted sum of the sample gradients. Writing $R_{\rm s}$ for the matrix of sample basis rows and $\hat{\mathbf S}_{\rm s}$ for the predicted sample matrix, the fixed-basis smooth projection transmits this gradient to the raw residual as

$$
\nabla_{P^*_{ij}}\mathcal L_{\rm pos}
=\sum_a R^{(\Theta)}_{ij}(u_a,v_a)g_a,\qquad
\nabla_{\Delta P_\theta}\mathcal L_{\rm pos}
=Q_H^\top R_{\rm s}^\top\nabla_{\hat{\mathbf S}_{\rm s}}\mathcal L_{\rm pos}.
\tag{10}
$$

The projection Jacobian $Q_H$ maps control updates into directions that preserve $AP=b$. Losses on normals and curvatures send additional gradients through the derivative expressions in Eq. (9).

**Knot gradients.** Moving a knot changes the support interval of a degree-zero basis function and the coefficients of the higher-degree Cox--de Boor recursion. The forward evaluation uses the exact interval indicator $N_{i,0}(u)=\mathbf 1\{U_i\leq u<U_{i+1}\}$ in the interior. In the backward pass, we replace the boundary impulse of this indicator by a narrow Gaussian $G_\sigma$ with standard deviation $\sigma=10^{-2}$ in knot-coordinate units. For a knot index $k$, the resulting degree-zero gradient is

$$
\widetilde{\partial}_{U_k}N_{i,0}(u)
=-\mathbf 1\{k=i\}G_\sigma(u-U_i)
+\mathbf 1\{k=i+1\}G_\sigma(u-U_{i+1}).
\tag{11}
$$

Moving the left boundary rightward shrinks the interval, while moving the right boundary rightward expands it. The signs in Eq. (11) express these two effects. For higher degrees, automatic differentiation applies the product rule to the recursion coefficients and the lower-degree basis values. The same rule applies to the $V$ direction. For an active knot $\kappa$, the direct effect on a surface sample at fixed controls follows from the quotient rule,

$$
\left.\frac{\partial \hat s}{\partial\kappa}\right|_{P^*}
=\frac{1}{D}\sum_{ij}(P^*_{ij}-\hat s)\,
       \frac{\partial C_{ij}}{\partial\kappa}.
\tag{12}
$$

**Total gradient.** In the parameter-aware experiment, we rebuild $A^*$ using the predicted knots and weights, then use the differentiable Euclidean projection. For candidate controls $X$, this solves $(A^*A^{*\top})\Lambda=A^*X-b$ and returns $X-A^{*\top}\Lambda$. A knot change therefore affects both the surface basis directly and the projected controls through $A^*$. Weight changes follow the same two paths. To make these contributions explicit, write $\eta\in\{U,V,w\}$ for a learned parameter block and $\mathcal L_{\rm geom}$ for the terms evaluated on the projected surface. Their network gradient is

$$
\nabla_\theta\mathcal L_{\rm geom}=(D_\theta P^*)^\top\nabla_{P^*}\mathcal L_{\rm geom}+\sum_{\eta\in\{U,V,w\}}(D_\theta\eta)^\top\left.\nabla_\eta\mathcal L_{\rm geom}\right|_{P^*}.
\tag{13}
$$

The Jacobian products use flattened arrays. $D_\theta P^*$ includes both the decoder and the projection solve, including its dependence on the updated $A^*$. For the loss terms and weights $c_j$ in Eq. (15), the total gradient is $\nabla_\theta\mathcal L=\sum_j c_j\nabla_\theta\mathcal L_j$. AdamW uses this gradient to update $\theta$. The fixed-basis model omits the gradients for the frozen parameter blocks.

## 3.5 训练目标 / Training Objectives

### 中文

主要形状损失是面积加权的对称平方 Chamfer 距离。$\hat s_a$ 与 $y_b$ 是预测面和参考面的有效样点，$j(a)$ 与 $i(b)$ 是双向最近邻索引。

$$
\mathcal L_{\rm CD}=
 \sum_a\omega_a\left\lVert \hat s_a-y_{j(a)}\right\rVert^2+
 \sum_b\nu_b\left\lVert y_b-\hat s_{i(b)}\right\rVert^2,
\tag{14}
$$

$\omega_a$ 和 $\nu_b$ 分别在各自曲面上归一化。预测点的权重来自雅可比面积因子，参考点的权重来自参考面采样。计算 Chamfer 和法向损失的梯度时，预测面积权重从计算图分离。

- **法向与边界。** 法向损失 $\mathcal L_{\rm n}$ 在双向最近邻上使用 $1-|\mathbf n_x\cdot\mathbf n_y|$。边界 $G^1$ 项 $\mathcal L_{G^1}$ 在有可靠标注的边上，以置信度加权计算 $1-(\mathbf n_P\cdot\mathbf n_{\rm sup})^2$，其中 $\mathbf n_P$ 和 $\mathbf n_{\rm sup}$ 是预测补片和支撑面的法向。$\mathcal L_{\partial,\max}$ 对每例取最大的有效采样位置间隙，再对所有案例取平均。
- **折叠与曲率。** $\mathcal L_{\rm fold}$ 惩罚相对初值过小的雅可比比值，并抑制相邻法向反转。$\mathcal L_{\rm cv}$ 取逐例曲率变化 $J$ 的平均值，$J$ 由有效惩罚均值与最大 5% 惩罚均值的一半组成。
- **规整。** $\mathcal L_{\rm res}$ 惩罚更新量 $P^*-\bar P_0$ 的一、二阶有限差分，内部权重为 0.1 和 1。$\mathcal L_{\rm abs}$ 取预测面的薄板能量密度均值，加上最大 5% 能量密度均值的一半。$\mathcal L_{\rm rel}$ 惩罚 $\log(r/0.98)$ 正部的平方，$r$ 是预测面与初始面的平均薄板能量密度之比，分子和分母均加上数值下限。
- **参数正则。** $\mathcal L_{\rm knot}$、$\mathcal L_{\rm weight}$ 和 $\mathcal L_{\rm wsmooth}$ 分别约束内部节点位移、权重对数比和相邻权重的差异。

$$
\begin{aligned}
\mathcal L={}&\mathcal L_{\rm CD}
 + 0.003(\mathcal L_{\rm n}+\mathcal L_{G^1}+\mathcal L_{\rm rel})
 + 0.5\mathcal L_{\partial,\max}\\
 &+ 0.01(\mathcal L_{\rm fold}+\mathcal L_{\rm res})
 + 3\times10^{-6}\mathcal L_{\rm abs}
 + 3\times10^{-5}\mathcal L_{\rm cv}\\
 &+ 0.01\mathcal L_{\rm knot}
 + 10^{-4}\mathcal L_{\rm weight}
 + 10^{-3}\mathcal L_{\rm wsmooth}.
\end{aligned}
\tag{15}
$$

式（15）的系数是各损失的训练权重。固定节点和权重时，三个参数正则项为零。训练使用幅值选择前的 $P^*$，验证与推理应用曲率幅值规则。训练使用 AdamW、权重衰减 $10^{-4}$、批大小 2、4 步梯度累积和随机旋转。X20_11 在前 10 轮的基础上续训 40 轮，保留优化器矩估计，余弦学习率由 $5\times10^{-6}$ 降至 $10^{-6}$。

### English

Let $\hat s_a$ be a valid point sampled on the network-predicted surface and let $y_b$ be a valid point sampled on the reference surface. Let $j(a)$ and $i(b)$ denote the corresponding nearest-neighbor indices in the opposite point set. The primary shape loss is the area-weighted symmetric squared Chamfer distance,

$$
\mathcal L_{\rm CD}=
 \sum_a\omega_a\left\lVert \hat s_a-y_{j(a)}\right\rVert^2+
 \sum_b\nu_b\left\lVert y_b-\hat s_{i(b)}\right\rVert^2,
\tag{14}
$$

where $\omega_a$ and $\nu_b$ each sum to one over the valid samples of their own surface. We normalize the predicted Jacobian area factors $J_S$ to obtain $\omega_a$ and use area weights from reference sampling for $\nu_b$. The training configuration detaches predicted area weights before differentiating the Chamfer and normal losses.

The remaining terms supervise boundary attachment, local orientation, and surface regularity.

- **Normal and boundary alignment.** $\mathcal L_{\rm n}$ uses $1-|\mathbf n_x\cdot\mathbf n_y|$ on the same bidirectional nearest-neighbor pairs. $\mathcal L_{G^1}$ uses $1-(\mathbf n_P\cdot\mathbf n_{\rm sup})^2$ on labeled, reliable boundary edges, with confidence weights. $\mathcal L_{\partial,\max}$ averages the largest valid position gap per case, using dense boundary supervision when supplied and the sampled edge UVs otherwise. This term penalizes the worst sampled gap on the boundary supervision set.
- **Folding and curvature variation.** $\mathcal L_{\rm fold}$ penalizes small signed and unsigned Jacobian ratios relative to the input seed and opposes reversals between adjacent predicted normals. $\mathcal L_{\rm cv}$ penalizes local changes in mean curvature and curvedness on the valid UV grid. It averages the per-case statistic $J$, which combines a mean penalty and half the mean of the largest 5% of penalties (Section 4.1).
- **Fairness.** $\mathcal L_{\rm res}$ penalizes first and second finite differences of the projected update $P^*-\bar P_0$, with internal weights 0.1 and 1. $\mathcal L_{\rm abs}$ combines the mean normalized thin-plate density of the predicted surface with half the mean of its largest 5% of values. $\mathcal L_{\rm rel}$ penalizes the squared positive part of $\log(r/0.98)$, where $r$ is the ratio of mean thin-plate densities of the predicted and seed surfaces with a numerical floor added to each.
- **Parameter regularization.** The parameter-aware extension adds $\mathcal L_{\rm knot}$, which penalizes interior-knot displacement, together with a logarithmic weight penalty $\mathcal L_{\rm weight}$ and a first-difference smoothness term $\mathcal L_{\rm wsmooth}$ over neighboring weights. These terms restrict the newly introduced degrees of freedom to bounded, spatially coherent changes.

The training objective combines these terms using the weights in Eq. (15).

$$
\begin{aligned}
\mathcal L={}&\mathcal L_{\rm CD}
 + 0.003(\mathcal L_{\rm n}+\mathcal L_{G^1}+\mathcal L_{\rm rel})
 + 0.5\mathcal L_{\partial,\max}\\
 &+ 0.01(\mathcal L_{\rm fold}+\mathcal L_{\rm res})
 + 3\times10^{-6}\mathcal L_{\rm abs}
 + 3\times10^{-5}\mathcal L_{\rm cv}\\
 &+ 0.01\mathcal L_{\rm knot}
 + 10^{-4}\mathcal L_{\rm weight}
 + 10^{-3}\mathcal L_{\rm wsmooth}.
\end{aligned}
\tag{15}
$$

The three parameter-regularization terms vanish when weights and knots are frozen. We optimize the network with AdamW, weight decay $10^{-4}$, batches of two cases, four-step gradient accumulation, and random rotation augmentation. The adopted X20_11 checkpoint continues the first ten epochs for forty more epochs, preserving optimizer moments and restarting the cosine learning-rate schedule from $5\times10^{-6}$ toward $10^{-6}$. The training objective uses $P^*$ before amplitude selection. The curvature-based rule is applied to validation and inference outputs.
