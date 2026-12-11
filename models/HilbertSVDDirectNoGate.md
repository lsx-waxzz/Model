# HilbertSVDDirectNoGate

`HilbertSVDDirect` 的独立 horizon 门控消融版本：

\[
\hat G=F_G(G),\qquad \hat E=(I-UU^\top)F_E(E),
\]
\[
\hat D=\hat D_0=U\hat G+\hat E,\qquad
\hat\Phi(L+h)=\Phi(L)+\sum_{j=1}^h\hat D_0(j).
\]

模型移除了 `horizon_gate()`、`gate_bias`、`gate_decay`、`horizon` 缓冲区以及历史均值先验融合。`future_delta` 直接等于 `learned_delta`，不经过缩放或混合。

两个相位 MLP 保留原来的可训练均值外推初始化，因此初始重构仍约等于历史平均相位增量，初始相位可以正常推进。均值映射由 MLP 内部权重实现，仅是初始化方式；forward 没有额外的均值支路。如果训练后的两路预测均为零，未来相位增量就是零。

全部训练历史窗口校准 `U/r`、残差正交投影、振幅头、信号解码器、特征块长度平衡、标准化及损失均沿用原模型。`basis_phase_mean` 仍保存训练基底校准统计量，不参与预测先验融合。

`return_components=True` 保留共享/个体预测、`learned_delta`、`future_delta`、`future_phase` 等诊断量，移除了 `gate` 和 `prior_delta`。

运行方式见[全部数据集脚本](../scripts/long_term_forecast/HilbertSVDDirectNoGate.md)。
