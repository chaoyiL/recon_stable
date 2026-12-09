# 方法

## 3.1 问题表述与测量模型

我们从单个相机视角重建可变形、带 marker 图案的薄膜的三维形状。输入为薄膜的一帧线性 RGB 图像、无接触参考（参考图或学习得到的背景模型）以及标定后的相机。输出为材料网格上的法向位移场及对应的曲面点。重建把图像中混合的两个量分开：薄膜的整体弯曲由印刷 marker 编码，局部压入由颜色残差编码。

相机通过带径向与切向镜头畸变的针孔投影，把三维点 $\mathbf X$ 映射为图像点 $\mathbf u=\pi(\mathbf X)$。图像在每个像素处给出线性 RGB 值 $\mathbf I(\mathbf u)\in\mathbb R^3$。薄膜用毫米单位的材料坐标 $\mathbf a=(a,b)$ 参数化。marker 曲面记为 $Q(\mathbf a)$，用于光度重建的、相对 marker 层偏移的曲面记为 $Q_c(\mathbf a)$。未知法向位移为沿 $Q_c$ 的单位法向 $\mathbf n(\mathbf a)$ 的 $w(\mathbf a)$。表 1 汇总了符号。

**表 1.** 本节使用的符号。

| 符号 | 含义 | 单位 |
|---|---|---|
| $\mathbf I(\mathbf u)$ | 线性 RGB 图像 | — |
| $\pi(\cdot)$ | 带镜头畸变的相机投影 | — |
| $Q(\mathbf a)$ | marker 曲面 | mm |
| $Q_c(\mathbf a)$ | 接触面 | mm |
| $\mathbf a=(a,b)$ | 原生材料坐标 | mm |
| $(s,t)$ | 归一化弧长坐标 | — |
| $\mathbf n$ | 单位曲面法向 | — |
| $E=[\mathbf e_1,\mathbf e_2]$ | 正交切基 | — |
| $\boldsymbol\beta=(\beta_1,\beta_2)$ | 局部曲面坡度 | — |
| $w$ | 法向位移 | mm |
| $d_c$ | 接触面的法向偏移 | mm |
| $h$ | 压入深度 | mm |
| $R$ | 压头半径 | mm |
| $S$ | 形状算子 | mm$^{-1}$ |

相机内参与畸变由 20 个视角的 7 × 5 圆点标定板标定，板间距 25 mm（15 个标定视角、5 个验证视角），使下文的每次投影都使用同一度量相机模型。模板细节列于表 2。

## 3.2 由 marker 恢复整体曲面

本阶段的目的是在不受局部压入影响的情况下恢复薄膜的大尺度弯曲。marker 印在不可伸长的聚氯乙烯（PVC）底层上；局部硅胶压入因此使可见 marker 构型近似位于整体曲面的等距偏移面上。过 marker 中心的光滑曲面提供了局部重建所用的整体几何。

参考图为 48 个 marker 分配固定的物理身份，这些 marker 按 6 × 8 网格排列，以固定间距覆盖标记区域。对于具有可见 marker 中心 $\{\mathbf u_k\}$、模板坐标为 $\{\mathbf a_k\}$ 的一帧，曲面表示为张量积三次多项式：
$$
Q(\mathbf a)=\sum_{i=0}^{3}\sum_{j=0}^{3}\mathbf c_{ij}\,\psi_i(a)\psi_j(b),
\qquad \mathbf c_{ij}\in\mathbb R^3,
\tag{1}
$$
其中 $\psi_i$ 是模板矩形上的归一化单项式，每个坐标分量的 16 个系数为未知量。归一化改善了系数条件数；下方的度量残差使参数化接近物理毫米。

系数由三组残差估计。第一组衡量 marker 重投影：
$$
\mathbf r_k^{\mathrm{pix}}
=\sqrt{c_k}\,
\frac{\pi(Q(\mathbf a_k))-\mathbf u_k}{\sigma_p},
\tag{2}
$$
其中 $c_k$ 是 marker 置信度，$\sigma_p$ 是像素噪声尺度。第二组约束近似等距参数化：
$$
\mathbf r_k^{\mathrm{met}}=
\frac{1}{\sigma_m}
\begin{pmatrix}
(\|Q_a\|^2-1)/2\\
(\|Q_b\|^2-1)/2\\
Q_a\cdot Q_b
\end{pmatrix},
\tag{3}
$$
其中 $\sigma_m$ 是度量噪声尺度。这些项使 $a$ 与 $b$ 以近似单位速度前进，并在曲面上保持正交。第三组包含高阶系数的弱正则、在曲面片稠密采样上的正深度惩罚，以及首帧之后用透视 n 点（PnP）位姿把上一帧曲面与当前 marker 对齐得到的、尺度为 $\sigma_t$ 的时序先验。所有残差堆叠后以 soft-L1 损失最小化。PnP 位姿也提供初始假设；没有时序先验时，会尝试多个弯曲轴和两种曲率符号。

为只保留全局一致的拟合，我们要求最少可见 marker 数、足够的空间覆盖，以及重投影与度量误差上限；阈值列于表 2。超过三倍中位数绝对偏差的观测被剔除一次后重新拟合；两个位姿对齐分支的 RMS 差超过 0.5 mm 时视为歧义并拒绝。这些门限避免局部正确但全局错误的 marker 分配进入光度阶段。

## 3.3 材料坐标图与接触面

材料坐标图的目的是在薄膜运动时，跨帧、跨两张图比较同一材料点的颜色。坐标图建立在接触面而非 marker 曲面上，因为光度层位于接触面偏移处。对单位法向 $\mathbf n=(Q_a\times Q_b)/\|Q_a\times Q_b\|$，接触面为
$$
Q_c(\mathbf a)=Q(\mathbf a)+d_c\,\mathbf n(\mathbf a),
\tag{4}
$$
其中 $d_c$ 以毫米为单位。我们在切向延拓后的参考曲面上建立坐标图，使可见硅胶与一条窄外推带共享同一参数域。

沿两族材料曲线，弧长为
$$
s(\mathbf a)=\frac{\int_{a_0}^{a}\|\partial_\alpha Q_c(\alpha,b)\|\,d\alpha}
{\int_{a_0}^{a_1}\|\partial_\alpha Q_c(\alpha,b)\|\,d\alpha},
\qquad
t(\mathbf a)=\frac{\int_{b_0}^{b}\|\partial_\beta Q_c(a,\beta)\|\,d\beta}
{\int_{b_0}^{b_1}\|\partial_\beta Q_c(a,\beta)\|\,d\beta}.
\tag{5}
$$
映射 $F(\mathbf a)=(s,t)$ 在规则原生网格上制表，从 $129\times129$ 开始，加密到 $257\times257$、$513\times513$ 和 $1025\times1025$。当共享节点的 $s$、$t$ 值变化不超过 $10^{-5}$，且行列长度的相对变化不超过 $10^{-5}$ 时，接受该次加密。在切向延拓引入的导数跳变处，每条坐标曲线分段用两点 Gauss 求积；其余位置使用累积梯形法。正向映射由表格双线性插值计算；逆向映射 $F^{-1}(s,t)$ 从最近表格节点出发，用带解析表格 Jacobian 的 Newton 迭代求解。

参考黑框轮廓反投影到 $Q_c$ 上，以确定原生参数边界。marker 域通过一阶切向延拓扩展到边界之外：
$$
Q_{\mathrm{ext}}(\mathbf a)=Q(\mathbf a^{\ast})
+\Delta a\,Q_a(\mathbf a^{\ast})
+\Delta b\,Q_b(\mathbf a^{\ast})
+\Delta a\,\Delta b\,Q_{ab}(\mathbf a^{\ast}),
\tag{6}
$$
其中 $\mathbf a^{\ast}$ 是边界截断参数，$\Delta\mathbf a=\mathbf a-\mathbf a^{\ast}$。该延拓在原始边界处保持曲面位置和一阶导数连续。坐标图因此覆盖整个可见薄膜，包括 marker 阵列之外的条带。参考材料网格在 $(s,t)$ 上有 $400\times143$ 个节点，对应原生坐标由逆坐标图得到。对于新的一帧，同一坐标图在按长宽比匹配的网格上采样：长边保留 400 点，短边按当前曲面的物理长宽比确定。

## 3.4 光度残差

本阶段的目的是把颜色图像转换为局部朝向线索。相机给出 8 位编码值；对归一化编码值 $\varepsilon\in[0,1]$，线性值为
$$
L(\varepsilon)=
\begin{cases}
\varepsilon/4.5, & \varepsilon<0.081,\\[2pt]
\left(\dfrac{\varepsilon+0.099}{1.099}\right)^{1/0.45}, & \varepsilon\geq0.081,
\end{cases}
\tag{7}
$$
这是采集链路所用 BT.709 传递函数的逆函数 [MISSING: citation for the BT.709 transfer function]。$L$ 的三个通道构成线性 RGB 图像 $\mathbf I$。

对材料点 $\mathbf a$，当前曲面与参考曲面在同一 $\mathbf a$ 处求值，并分别投影到各自图像坐标。有符号残差为
$$
\Delta\mathbf I(\mathbf a)=
\mathbf I_{\mathrm{cur}}\!\left(\pi(Q_{\mathrm{cur}}(\mathbf a))\right)
-\mathbf I_{\mathrm{ref}}\!\left(\pi(Q_{\mathrm{ref}}(\mathbf a))\right),
\tag{8}
$$
或者，在使用学习背景模型时，
$$
\Delta\mathbf I(\mathbf a)=
\mathbf I_{\mathrm{cur}}\!\left(\pi(Q_{\mathrm{cur}}(\mathbf a))\right)
-B\!\left(s(\mathbf a),t(\mathbf a),\boldsymbol\kappa(\mathbf a)\right).
\tag{9}
$$
关键在于：两张图在相同材料坐标处采样，而非相同像素处；当前与参考曲面的投影不同，坐标图提供对应关系。marker 上的像素、饱和像素以及四邻域插值无效的样本被排除。残差在三个通道中均保留符号。

学习背景模型由材料坐标和局部曲率预测无接触线性 RGB。其输入为 $(s,t,\kappa_{11},\kappa_{12},\kappa_{22})$，其中 $\kappa_{ij}$ 的单位为 mm$^{-1}$。两个材料坐标既直接输入，也通过 1、2、4、8 周期的 Fourier 特征输入；曲率按通道标准化后输入。这些特征使模型能表示材料坐标上的平滑光照变化，同时保留局部曲率依赖。网络有两个 ReLU 隐藏层和一个三通道 sigmoid 输出：
$$
B(s,t,\boldsymbol\kappa)=\varsigma\!\left(
W_3\,\mathrm{ReLU}\!\left(
W_2\,\mathrm{ReLU}\!\left(W_1\phi(s,t,\boldsymbol\kappa)+\mathbf b_1\right)+\mathbf b_2\right)+\mathbf b_3\right),
\tag{10}
$$
其中 $\varsigma$ 是逻辑 sigmoid，$\phi$ 是上述特征映射。它在非接触材料点上以均方误差训练，训练区域排除球体投影和保护带。背景使用跨外推接缝平滑后的曲率；下文的坡度模型在同一局部切基中使用未平滑曲率。

方法也支持用参考图替代学习背景。该变体直接使用式 (8)，模型在同一批参考图相减样本上训练。几何、坐标图和局部求解器相同，仅无接触颜色的来源不同。

## 3.5 基于球面的坡度标签

本阶段的目的是从已知压头获得直接的局部坡度标签。半径为 $R$ 的球体相对当前接触面放置。在图像标定中，将图像点逆投影到曲面，得到锚点 $\mathbf A$ 与局部基 $(\mathbf A,\mathbf e_1,\mathbf e_2,\mathbf n_0)$；对给定压入深度 $h\in(0,R]$ 和侧别 $\sigma\in\{-1,+1\}$，球心为
$$
\mathbf C=\mathbf A+\sigma(R-h)\mathbf n_0.
\tag{11}
$$
在视频标定中，$\mathbf C$ 由手眼变换测得；$\mathbf A$ 是 $\mathbf C$ 到曲面的最近点，$\mathbf n_0$ 是 $\mathbf A$ 处的曲面法向，核心深度为 $h=R-\left|(\mathbf C-\mathbf A)\cdot\mathbf n_0\right|$。两种放置方式为下文标签计算提供相同量。

球面与接触面的交线沿锚点出发的 128 个参数方向搜索；$\|Q_c(\mathbf a)-\mathbf C\|^2-R^2$ 的变号区间夹住每个交点，先用割线步、再用二分法细化。零边界位移假设认为所得闭合曲线同时位于接触面和球面上。在锚点切平面内，该曲线半径为
$$
a_{\mathrm{geom}}=\sqrt{R^2-(R-h)^2}=\sqrt{h(2R-h)}.
\tag{12}
$$

对每个材料网格点，将过其像素的相机射线与球面求交。两个根对应近球冠和远球冠；根据锚点法向与给定侧别选择分支，整幅图使用同一分支。若 $\mathbf P$ 为交点，球面法向为 $\mathbf n_{\mathrm{gt}}=-\sigma(\mathbf P-\mathbf C)/R$，局部坡度标签为
$$
\boldsymbol\beta_{\mathrm{gt}}
=-\frac{E^{\top}\mathbf n_{\mathrm{gt}}}{\mathbf n_{\mathrm{gt}}\cdot\mathbf n_0},
\tag{13}
$$
这是推理时法向—坡度关系的逆：
$$
\mathbf n=\frac{\mathbf n_0-E\boldsymbol\beta}{\sqrt{1+\|\boldsymbol\beta\|^2}}.
\tag{14}
$$
仅保留球面法向朝向局部曲面片、射线交点有效且投影点落在接触区内的标签。训练时，刚性接触核心区按归一化半径选取：
$$
u=\frac{r_{\perp}}{a_{\mathrm{geom}}},\qquad u\leq\alpha,
\tag{15}
$$
其中 $r_{\perp}$ 是锚点切平面内到锚点轴的距离，$\alpha\in(0,1]$ 是核心区比例。接触区外的点提供零坡度背景样本，把模型锚定在零色差处。

图像变体在三面板编辑器中放置接触中心与深度；视频变体使用测量位姿。两种流程产生相同的 $(\boldsymbol\beta_{\mathrm{gt}},u)$ 标签。球半径在每个标定批次内固定，标签生成与评估使用同一半径。

## 3.6 坡度回归

本阶段的目的是学习从光度残差到局部坡度的映射。输入特征向量为
$$
\mathbf x=(\Delta\mathbf I,s,t,\kappa_{11},\kappa_{12},\kappa_{22}),
\tag{16}
$$
报告的模型使用全部八个分量；仅颜色、位置条件或曲率条件的变体使用其子集。特征用训练均值 $\boldsymbol\mu$ 和尺度 $\boldsymbol\sigma$ 标准化。一个小型多层感知机（MLP）以三个 32 单元 tanh 隐藏层和线性两单元输出产生坡度。为强制“零色差对应零坡度”的物理锚定，网络计算两次：
$$
\boldsymbol\beta_\theta(\mathbf x)
=f_\theta\!\left(\frac{\mathbf x-\boldsymbol\mu}{\boldsymbol\sigma}\right)
-f_\theta\!\left(\frac{\mathbf x_0-\boldsymbol\mu}{\boldsymbol\sigma}\right),
\qquad
\mathbf x_0=(0,s,t,\kappa_{11},\kappa_{12},\kappa_{22}),
\tag{17}
$$
其中第二项是同一位置和曲率下零残差的网络响应。输出以按图片均衡的余弦损失训练：
$$
\mathcal L=
\frac{1}{N}\sum_{i=1}^{N}\omega_{g(i)}
\left[
1-
\frac{1+\boldsymbol\beta_i\cdot\boldsymbol\beta_i^{\mathrm{gt}}}
{\sqrt{1+\|\boldsymbol\beta_i\|^2}\sqrt{1+\|\boldsymbol\beta_i^{\mathrm{gt}}\|^2}}
\right],
\qquad
\omega_{g}=\frac{N}{M\,N_g},
\tag{18}
$$
其中 $g(i)$ 是样本 $i$ 所属图片，$M$ 是训练图片数，$N_g$ 是图片 $g$ 的样本数。归一化使每张图的贡献相等，与接触面积无关。支持两种训练计划：固定轮数预算；以及整图开发集划分，先选轮数，再在全部训练图上重训。报告的模型使用固定轮数预算。

另外实现了离散查找表（LUT）变体。它把三个残差通道量化为 $64^3$ 网格，在非空节点存储经中位数绝对偏差滤波和角度 RMS 门限后的平均坡度，空节点由最近八个有效节点按距离平方反比填充，查询时对周围八个节点做三线性插值。本研究使用连续 MLP 重建；LUT 作为离散参照保留。

## 3.7 位移场重建

本阶段的目的是把局部坡度积分成法向位移场。接触面提供度量 $G=J^{\top}J$（其中 $J=[Q_a,Q_b]$）、正交切基 $E$ 和形状算子 $S$。两个导出算子把参数空间导数与局部切基联系起来：
$$
K=E^{\top}J G^{-1},\qquad S_2=E^{\top}SE.
\tag{19}
$$
这里 $K$ 把参数梯度映射为曲面梯度的两个切向分量，$S_2$ 是局部基下的形状算子。实现中采用的测量坡度与位移之间的一阶关系为
$$
K\nabla w+w\,S_2\boldsymbol\beta=\boldsymbol\beta.
\tag{20}
$$
$w=0$ 时，该式退化为 $\nabla_s w$ 的局部分量等于 $\boldsymbol\beta$；曲率项补偿法向位移 $w$ 引起的曲面度量变化，该关系是求解器使用的一阶线性化，假设坡度在变形后的曲面上测量。该方程施加于每个具有有效光度残差、且属于有效域腐蚀后内部的材料点。

有效域外环及其相邻的第一内层固定为零位移。该边界条件防止解漂移，并使外缘的单侧导数为零。marker 孔洞及其他没有光度方程的内部点不固定，而通过加权调和关系与有效邻点连接：
$$
w_i=\sum_{j\in\mathcal N(i)}\omega_{ij}w_j,
\qquad
\omega_{ij}=\frac{r_{ij}^{-2}}{\sum_{k\in\mathcal N(i)}r_{ik}^{-2}},
\tag{21}
$$
其中 $r_{ij}$ 是相邻网格点间的三维距离。对每个内部未知量加入弱零位移先验：
$$
\sqrt{\lambda}\,w_i=0,
\tag{22}
$$
其中 $\lambda$ 的单位为 mm$^{-2}$；这是筛选泊松/Tikhonov 阻尼，用于抑制远离接触区的长波漂移。阻尼长度为 $1/\sqrt{\lambda}$。

中心差分梯度算子有四个独立的棋盘零模，分别位于四个行/列奇偶子网格。四个闭合行要求每个奇偶分量的双线性外推到网格原点为零，从而固定这些零模。加入这些行后，离散系统在内部有唯一解。

位移由最小二乘解得到：
$$
\min_{w}\;\|Aw-b\|^2,
\tag{23}
$$
其中 $A$ 堆叠式 (20) 的光度行、式 (21) 的孔洞行、式 (22) 的先验行和四个闭合行；$b$ 含测量坡度，其余为零。系统用矩阵自由的最小二乘最小残差（LSMR）Krylov 求解器求解 [MISSING: citation for the LSMR algorithm]，只使用算子及其伴随，不显式构造 $A$。求解在图形处理器上以单精度进行，几何与物理邻距保持输入精度。最终曲面与法向为
$$
Y(\mathbf a)=Q_c(\mathbf a)+w(\mathbf a)\,\mathbf n(\mathbf a),
\qquad
\mathbf n_Y(\mathbf a)=\frac{\mathbf n(\mathbf a)-E\boldsymbol\beta(\mathbf a)}{\sqrt{1+\|\boldsymbol\beta(\mathbf a)\|^2}}.
\tag{24}
$$

## 3.8 标定协议与实现细节

坡度模型在标定集的球面标签样本上训练。使用留出评估时，按帧划分图片，使同一帧的所有样本只在一侧，留出图不参与训练或轮数选择。主要法向误差指标为预测法向与标签法向的夹角：
$$
\epsilon_i=\arccos\!\left(\hat{\mathbf n}_i\cdot\mathbf n_i^{\mathrm{gt}}\right),
\qquad
\mathrm{RMS}_\epsilon=\sqrt{\frac{1}{N}\sum_{i=1}^{N}\epsilon_i^2},
\tag{25}
$$
其中 $\hat{\mathbf n}_i$ 是预测单位法向，$\mathbf n_i^{\mathrm{gt}}$ 是球面标签；按留出图和刚性接触核心区 $u\leq\alpha$ 报告。背景性能用球体保护带外非接触点的 RGB RMSE 衡量。法向指标与坡度标签使用同一核心区掩码，避免模型因拟合接触区柔性边缘而得分。

表 2 列出重建模型使用的数值设置。接触面偏移、球半径和核心区比例在一个标定批次内固定。推理阶段也强制校验该偏移，使坐标图、标签和求解器指向同一曲面。

**表 2.** 重建模型使用的数值设置。

| 设置 | 数值 |
|---|---|
| 图像尺寸 | 640 × 480 |
| marker 网格 | 48 个 marker，6 × 8 |
| marker 模板跨度 | 15 × 42 mm |
| 最少可见 marker 数 | 至少 32 个（共 48 个） |
| 最小跨度覆盖率 | 两个方向均为 75% |
| 最大重投影 RMS | 1.5 px |
| 最大度量误差 | 0.08 |
| 异常点剔除 | 三倍中位数绝对偏差，剔除一次 |
| 歧义分支阈值 | 0.5 mm RMS |
| 接触面偏移 $d_c$ | 8.33 mm |
| 像素噪声 $\sigma_p$ | 0.5 px |
| 度量噪声 $\sigma_m$ | 0.015 |
| 时序先验尺度 $\sigma_t$ | 3 mm |
| 曲率平滑半宽 | 2.0 mm |
| 观测网格 | 400 × 143 |
| 坐标图加密 | 129 → 1025，容差 $10^{-5}$ |
| 球半径 $R$ | 3.0 mm |
| 核心区比例 $\alpha$ | 0.65 |
| 背景网络 | 21–32–32–3，12 轮 |
| 坡度网络 | 3 个 32 单元隐藏层，200 轮，批大小 1024，Adam，学习率 $10^{-3}$ |
| 背景零坡度比例 | 0.25 |
| 阻尼 $\lambda$ | 0.005 mm$^{-2}$ |
| LSMR 容差 | $10^{-6}$ |
| 求解精度 | float32 |

重建在单个图形处理器上运行。相机图像只解码一次；marker 拟合和光度掩码在主机计算；材料网格求值、曲率、坡度推断和稀疏求解在设备上运行。参考坐标图、冻结材料网格和模型参数在整个序列中缓存；每帧只传输当前图像、掩码和拟合的 marker 系数。

## 3.9 印章形貌评价

以 STEP 凸起顶面为配准源，以重建的全部有效胶面点为目标。通过带字符身份的图像投影约束筛选多初值解，在固定尺度下取得一套六自由度刚体位姿。各字符共用旋转 $R$ 和平移 $t$。这一步以 STEP 顶面到有效胶面点的面积加权平均最近距离为目标。

冻结该位姿，分别计算顶面组和侧壁组的单向 Chamfer 距离。用 $S$ 表示某一组 STEP 面的采样点，$a_i$ 表示采样点 $p_i$ 代表的 CAD 面积，$G$ 表示有效重建胶面点集。两组均使用

$$
D(S)=\frac{\sum_{p_i\in S}a_i\min_{q\in G}\|Rp_i+t-q\|_2}{\sum_{p_i\in S}a_i}.
$$

距离单位为 mm。侧壁组由顶面边界邻接的凸起侧壁构成，包括字孔内壁。合计距离用两组的总面积加权。顶面分数描述刚体对齐后的形貌误差。侧壁分数描述胶面接近理想 STEP 侧壁的程度，受实际接触范围、陡坡处胶面变形和重建分辨率共同影响。配准稳定性以通过字符身份检查的不同初值在同一批 STEP 顶面采样点上产生的位置偏移衡量。

## 缩略语

BT.709 — ITU-R BT.709 建议书。

LUT — 查找表。

LSMR — 最小二乘最小残差。

MLP — 多层感知机。

PnP — 透视 n 点。

RGB — 红、绿、蓝。

RMSE — 均方根误差。

RMS — 均方根。
