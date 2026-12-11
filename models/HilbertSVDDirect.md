# HilbertSVDDirect

独立模型文件 `HilbertSVDDirect.py`，直接预测未来共享坐标和个体残差的绝对相位增量：

\[
G=U^\top D,\quad E=D-UG,\quad P_\perp=I-UU^\top,
\]
\[
\hat G=F_G(G),\qquad \hat E=P_\perp F_E(E),\qquad
\hat D_0=U\hat G+\hat E.
\]
\[
\hat D(h)=\alpha(h)\hat D_0(h)+(1-\alpha(h))\bar D,
\qquad \bar D=\operatorname{mean}_t D.
\]
\[
\hat\Phi(L+h)=\Phi(L)+\sum_{j=1}^h\hat D(j).
\]

两个相位 MLP 的输出不外加历史均值；重构直接相加，不含共享/个体分量增益。残差使用两次小矩阵乘法完成正交投影，不显式构造通道数平方的投影矩阵。

Horizon 门沿用 `sigmoid(gate_bias - softplus(gate_decay) * h / seq_len)`，随预测距离单调不增，在每个相位增量上融合，再累积为相位。

## 相位预测头初始化

两个相位预测头采用可训练的均值外推初始化，避免零头使初始 `D0_hat` 为零：

1. 时间嵌入的第 0 个坐标权重设为 `1 / (seq_len - 1)`，其偏置与 token embedding 的第 0 个坐标设为零。
2. 非线性分支对应第 0 个输出坐标的线性层权重、偏置设为零，因此经过 GELU/dropout 后仍为零。
3. 所有 horizon 的 decoder 初始读取第 0 个隐藏坐标，权重为 1、偏置为零；其他隐藏坐标保留随机初始化，可在训练时参与输出。

因此在初始状态（包括启用 dropout 的训练模式）有：

\[
F_G(G)=\operatorname{mean}_tG,\qquad
F_E(E)=\operatorname{mean}_tE,
\]
\[
\hat D_0\approx\bar D,\qquad \hat D\approx\bar D.
\]

误差仅来自浮点运算。所有这些权重都可训练，forward 中没有额外均值支路。训练后预测头可偏离均值，也能直接输出零；若两路输出均为零，则按公式得到 `D_hat=(1-alpha)*bar_D`。

其余流程沿用现有模型：全部训练历史窗口校准并冻结 `U/r`、历史窗口标准化、振幅预测、特征块长度平衡、信号 MLP 解码器、损失及训练测试入口。振幅预测头仍为零初始化的变化量头，信号解码器的输出头仍采用小随机初始化。

`forecast(..., return_components=True)` 提供 `g_future`、`e_raw_future`、投影后的 `e_future`、`shared_delta`、`residual_delta`、`learned_delta`（即 `D0_hat`）、`prior_delta`、`gate`、`future_delta` 和 `future_phase`。

运行方式见[全部数据集脚本](../scripts/long_term_forecast/HilbertSVDDirect.md)。
