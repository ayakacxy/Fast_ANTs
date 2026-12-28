# 优化实现

[English](../en/optimizations.md) · [简体中文](optimizations.md) · [文档](index.md)

配准会反复执行图像采样、直方图累加、邻域统计和位移场更新。多数优化针对这些运算的内存访问和重复计算，另一些用于减少内核启动或 CPU／GPU 同步。更新公式见[配准算法](algorithms.md)。

## 下文使用的数组规模

| 符号 | 含义 |
| --- | --- |
| $N$ | 度量使用的样本数 |
| $V=n_xn_yn_z$ | 图像或场网格的体素数 |
| $P$ | 线性变换参数数 |
| $B$ | 每个强度轴的直方图分箱数 |
| $C$ | 已分配的局部直方图块数 |
| $K$ | 执行分块的 CPU 工作线程数 |
| $W$ | CC 行队列保留的平面统计数 |

下文流程图说明各算子的数据流向，内存量级概括主要工作缓冲区大小；其中 $C$ 为局部直方图分块数，区别于 CPU 线程数 $K$。

## 1. CPU 编译与并行任务

Numba 将体素和样本循环编译为本地代码，独立行、切片、样本块和滤波线使用 `prange`。各线程写入不同输出区域或私有直方图，再合并结果，避免对共享 PDF 单元进行并发浮点更新。

小数组使用串行路径以减少线程调度开销。`--cpu-threads`（别名 `--threads`）设置 Numba CPU 工作线程数，算子还会根据输入规模决定是否并行，编译后的函数供后续进程缓存复用。

不同算子的并行单位不同：图像采样按样本划分，场运算按行或切片划分，递归滤波按线划分，同时保持每条线内部的递推顺序。

CPU FP32 与 FP64 的核心算子使用显式 LLVM 向量原语（在 Apple Silicon NEON 与 x86 SIMD 上映射为 128 位 `v4f32` 和 `v2f64` 指令）。线程负责独立分块、切片或条带，向量通道处理块内相互独立的分箱、参数通道、位移分量或相邻 x 体素。

在 x86 平台上，LLVM 会面向主机指令集生成代码（如 Xeon Gold 6230 上的 AVX2 与 AVX-512）。显式 128 位向量原语在各 CPU 架构上保持一致的舍入行为。

| 运算 | 向量通道 |
| --- | --- |
| 稠密整数采样映射 | 四个相邻样本，各自保留整数单元与 FP32 偏移 |
| 三次 Parzen 累加 | 四个相邻移动图像分箱（FP32 `v4f32` 或 FP64 `2×v2f64`），各自维护独立求和 |
| 导数 PDF 累加 | 连续变换参数通道（FP32 四路或 FP64 二路） |
| 位移场高斯卷积 | 16 个相邻 x 体素（FP32 `4×v4f32` Kahan）或 8 个相邻 x 体素（FP64 `4×v2f64` 对称折叠） |
| 紧致 4 通道场插值 | 单个 `v4f32` 寄存器并行处理全部 3 个位移分量与对齐填充 |

直方图向量通道不跨样本求和，各分箱与参数通道严格保持标准 IEEE 浮点舍入及标量累加顺序，不足向量宽度的尾部由标量循环处理。

源码：[共享几何](../../src/fast_ants/backends/cpu/common/geometry.py)、[FP64 滤波内核](../../src/fast_ants/backends/cpu/fp64/filter_kernels.py)、[FP64 Parzen SIMD](../../src/fast_ants/backends/cpu/fp64/metrics/parzen64.py)、[FP32 稠密内核](../../src/fast_ants/backends/cpu/fp32/dense_kernels.py)、[FP32 Parzen SIMD](../../src/fast_ants/backends/cpu/fp32/metrics/parzen.py)、[四样本映射](../../src/fast_ants/backends/cpu/fp32/metrics/coordinates.py)。

## 2. Mattes MI：分离度量值计算与导数计算

一次度量求值需要变换采样点、插值移动图像、判断有效样本并累加 Parzen 权重，导数求值还需要图像梯度和变换 Jacobian。黄金分割线搜索对多个试探位置只计算度量值，因此这些试探会跳过梯度和 Jacobian。

[FP64 融合度量](../../src/fast_ants/backends/cpu/fp64/metrics/linear_fused.py)将带中心的变换计算、物理坐标到索引的映射、有效范围检查、插值及可选有限差分合并在单次样本循环中，坐标和梯度分量均保存在标量寄存器中，省去每样本的小数组分配。

```mermaid
flowchart TD
    Fixed["缓存的固定样本与分箱"] --> HistValue
    Fixed --> HistDerivative
    Trial["变换参数"] --> Map
    Image["移动图像"] --> Interpolate
    subgraph Sampling["采样计算"]
        Map["变换与局部坐标"] --> Interpolate["有效范围检查与插值"]
        Interpolate --> Need{"是否需要导数？"}
        Need -->|否| Values["强度与有效性"]
        Need -->|是| Gradients["强度、有效性与物理梯度"]
    end
    Values --> HistValue["仅累加联合 PDF"]
    Gradients --> Jacobian["计算小型 Jacobian 乘积"]
    Jacobian --> HistDerivative["累加 PDF 与导数通道"]
    HistValue --> Finalize["归一化 PDF 并计算 MI"]
    HistDerivative --> Finalize
```

图中是数学数据流，各后端的循环和内核划分不同：

| 路径 | 采样和直方图之间保留的数据 |
| --- | --- |
| CPU FP64（仅度量值） | `values[N]` 和 `states[N]` |
| CPU FP64 导数 | 上述数组及 `gradients[N,3]`，参数乘积在直方图累加时计算 |
| CPU FP32 流式导数 | 每块内部完成采样、梯度、Jacobian 乘积和 PDF 更新，不保留样本规模的梯度或 `[N,P]` 导数数组 |
| Metal 流式导数 | 强度、状态、`[N,3]` 梯度、移动分箱及小数部分，参数乘积在直方图内核中计算 |

CPU FP64 和 Metal 都会保留 $O(N)$ 的逐样本缓冲，从而省去随参数数量增长的完整 $N\times P$ 强度导数数组。内置线性模型在兼容的无掩膜输入下默认采用该融合路径，带掩膜图像或自定义变换模型则走通用求值路径。

## 3. 固定分箱索引与私有直方图

移动变换改变时，固定图像的分箱不会改变，每次试探都重新分箱会重复计算。度量初始化时准备固定强度、分箱和稳定分组顺序；移动图像的有效范围、强度检查和有效计数仍对每个试探位置重新计算。

CSR 形式的计划保存 `indices[N]` 和 `offsets[B+1]`，分箱 $b$ 的样本位于 `indices[offsets[b]:offsets[b+1]]`。GPU 通过整数计数、前缀和及稳定分散写入建立计划，无须下载样本数据。

```mermaid
flowchart LR
    Fixed["固定分箱编号"] --> Counts["统计每箱样本数"]
    Counts --> Prefix["前缀偏移 B+1"]
    Prefix --> Order["稳定样本顺序 N"]
    Order --> Heavy["样本较多的固定分箱行"]
    Order --> Other["其他分箱行"]
    Heavy --> PartA["行分块 A"]
    Heavy --> PartB["行分块 B"]
    Other --> PartC["行分块 C"]
    PartA --> LocalA["私有直方图"]
    PartB --> LocalB["私有直方图"]
    PartC --> LocalC["私有直方图"]
    LocalA --> Merge["合并局部行或 PDF"]
    LocalB --> Merge
    LocalC --> Merge
    Merge --> Result["联合 PDF B x B 与导数"]
    Avoid["省去完整 N x P 导数存储"] -.-> Merge
```

### CPU FP64：拆分样本集中的分箱行

背景强度可能将大量样本集中到一个固定分箱。如果每个分箱只分配一个线程，多数线程就会空闲。分块路径将长行拆为每块最多 32768 个样本的任务；每个任务只负责一个固定分箱行，因此私有直方图使用 `[1,B]`，无需完整 `[B,B]` PDF。

导数任务保存 `[1,B,P]` 局部结果，每个样本的 Jacobian 乘积在任务中只计算一次。合并局部行时使用 Neumaier 补偿求和，合并顺序不由线程完成顺序决定。

多线程可用时，调度器从 16384 个样本开始启用并行采样。直方图路径还取决于最大分箱行的样本数：较小行使用按行并行或串行求值，其他集中分布也可按导数通道拆分。

### CPU FP32：可复用流式工作区

任务按可被工作线程数整除的块数划分（常规多核下为 40–80 块，上限 128 块），以平衡各分辨率下的线程负载。各块预先分配 `[C,B,B]` 联合分布数组及 `[C,B,B,P]` 导数数组（均配对补偿求和数组），并在多次迭代间复用。

在分块内部，坐标映射、三线性插值、梯度、Jacobian 乘积与直方图更新在一次流式遍历中完成，无需在内存中生成样本级梯度或导数数组。稠密整数采样计划每次映射四个样本：当分箱数不超过 255 时，固定分箱索引以 `uint8` 压缩存储，内部体素省去冗余边界截断；三次 B 样条权重把缩放因子提取为单次向量除法，6 参数刚体与 12 参数仿射路径则将 Parzen 权重与导数累加融合进四路 SIMD 循环，同时保持固定的块合并顺序。

当移动图像背景零值占比足够高（全图零值至少 20% 且经 3×3×3 邻域检查后可跳过体素比例至少 10%）时，通过三趟可分离扫描生成每体素 1 字节的掩膜，标记梯度邻域全为零的体素，求值时直接跳过全部 6 次偏移插值。

### Metal：参数通道共享采样结果

导数采样内核返回 5 个数组（强度、状态、梯度、分箱编号与小数部分），共 $7N$ 个 32 位元素。直方图阶段跨参数通道复用梯度，无须构建完整的样本—参数乘积数组。

借助固定分箱计划，导数行划分为 128 份以并行累加；仅计算度量值时只需维护单个直方图通道，划分为最多 512 份来打散大型背景行，由 SIMD 组按行、块和通道完成累加。

| 主要临时存储 | 主要数组规模 |
| --- | --- |
| 完整强度导数 | $NP$ 个标量 |
| CPU FP64 行分块导数 | $CBP+B^2P$，另有 $O(N)$ 采样强度／梯度 |
| CPU FP32 流式工作区 | $CB^2(P+1)$，另有独立补偿数组 |
| Metal 流式导数 | $O(N)+CB^2(P+1)$ |

源码：[FP64 分块累加](../../src/fast_ants/backends/cpu/fp64/metrics/linear_fused.py)、[FP32 度量值工作区](../../src/fast_ants/backends/cpu/fp32/metrics/value.py)、[FP32 导数工作区](../../src/fast_ants/backends/cpu/fp32/metrics/derivative.py)、[全零背景跳过](../../src/fast_ants/backends/cpu/fp32/metrics/background.py)、[Metal 固定分箱计划](../../src/fast_ants/backends/metal/metrics/mattes/histogram.py)、[Metal 导数](../../src/fast_ants/backends/metal/metrics/mattes/derivative.py)、[Metal 度量值采样](../../src/fast_ants/backends/metal/metrics/mattes/sampling.py)。

## 4. 稀疏 Jacobian 计算与 GPU 端汇总

平移参数直接选择对应梯度分量，稀疏仿射列仅计算非零坐标项；导数内核针对内置线性模型启用这一化简，复合模型或自定义变换则采用通用 Jacobian 表达式。

在 Metal 端，当无移动掩膜、分箱数为 5–32、参数不超过 12 且样本数不少于 16,384 时，PDF 归一化、边缘分布、对数、度量值与下降方向均直接在 GPU 上融合计算完成，并将度量值、$P$ 个下降分量、有效计数与状态打包为 $4(P+3)$ 字节的 `uint32` 控制包回传，避免把完整的 PDF 与导数数组传回 CPU。

源码：[Jacobian 计划](../../src/fast_ants/backends/metal/metrics/mattes/derivative.py)、[GPU 端汇总计算](../../src/fast_ants/backends/metal/metrics/mattes/finalize_fused.py)、[调度与结果解码](../../src/fast_ants/backends/metal/metrics/mattes/metric.py)。

## 5. 局部 CC：复用邻域统计

相邻 CC 窗口共享大部分体素。如果每个中心都重新读取整个三维窗口，会重复访问图像并计算统计量。

CPU FP32 对 yz 平面以局部强度为参考，用两遍计算保存均值、离均差平方和、协方差和计数。带掩膜或非连续输入按 `(z,y)` 行使用下图的统计队列：中心沿 x 移动时加入一个新平面，覆盖离开窗口的队列槽位。

```mermaid
flowchart TD
    Row["固定 z,y 行，沿 x 移动"] --> Incoming["读取新进入的 yz 平面"]
    Incoming --> Pass1["参考强度与补偿均值"]
    Pass1 --> Pass2["中心化方差与协方差"]
    Pass2 --> Ring["W 个平面统计的环形队列"]
    Outgoing["离开窗口的平面槽位"] -->|覆盖| Ring
    Ring --> Chan["用 Chan 公式合并当前平面"]
    Chan --> Stats["窗口均值、方差、协方差、计数"]
    Stats --> Forward["移动图像中心梯度与正向更新"]
    Stats --> Reverse["固定图像中心梯度与反向更新"]
    Stats --> Score["局部 CC 得分"]
    Forward --> Advance["移动中心，复用保留平面"]
    Reverse --> Advance
    Score --> Advance
    Advance --> Incoming
```

每个活跃行保留最多 $W=\min(n_x,2r_x+1)$ 个统计，每个统计包含 7 个 FP32 数值和一个整数计数。当前平面按顺序用 Chan 公式合并，并不通过从平方和中直接减去移出平面的原始方差来更新。

连续且无掩膜的图像沿 $z$ 切片与 $y$ 条带二维划分任务（大体积下采用 `strip_ny = 64` 以控制 Z 轴边界重算开销）走专用可分离路径：将平面有效计数与合并系数提到外层复用，通过 `uint64` 索引使 X、Y、Z 三趟统计合并保持自动向量化；斜交网格内部梯度使用紧致反对称差分模板（在取整前吸附矩阵求逆产生的近整数微小噪声）；按固定行序归约得分，在避免分配全图统计数组的同时确保不同线程数下结果完全一致。两个更新方向共享同一份统计量，且仅直接计算所需的中心体素梯度。

### Metal 窗口与分块

短窗口路径分三趟处理半径 0–4 的窗口（先沿 $x$ 计算中心化统计，再依次在 $y$ 和 $z$ 方向合并并写出双向更新），中间数组占每体素 24 字节（5 个 FP32 通道与 1 个 `uint32` 计数）。对于半径不超过 2 的窗口，分块内核直接将图像强度、有效性以及 `16×4×4` 输出块周围的边界区域加载到 threadgroup 共享内存中一次完成。带掩膜或更大半径的输入则回退至通用邻域实现。

源码：[CPU FP32 队列](../../src/fast_ants/backends/cpu/fp32/metrics/cc_queue.py)、[CPU FP32 可分离 CC](../../src/fast_ants/backends/cpu/fp32/metrics/cc_separable.py)、[CPU FP32 无掩膜 SIMD](../../src/fast_ants/backends/cpu/fp32/metrics/cc_simd.py)、[FP64 双向 CC](../../src/fast_ants/backends/cpu/fp64/metrics/cc_pair.py)、[Metal 窗口遍历](../../src/fast_ants/backends/metal/metrics/cc/window.py)、[Metal 共享内存分块](../../src/fast_ants/backends/metal/metrics/cc/tiled.py)。

## 6. 场滤波、复合与求逆

CPU 位移场高斯平滑采用两趟实现：第一趟按切片融合 X+Y 卷积并使用驻留于 L1 的 Y 轴环形缓冲；第二趟按 4 行 Y 条带划分任务并将活跃 Z 切片暂存于 L1 环形缓冲（`ring_z`）中完成 Z 轴卷积、边界清零与小方差混合，避免 2 次幂切片步长造成的 L1 缓存组冲突。其中 FP32 使用保持严格累加顺序的 16 宽（`4×v4f32`）Kahan 向量原语，FP64 使用 8 宽（`4×v2f64`）对称折叠原语。图像递归高斯滤波直接在三维体积上按 Y/Z 分块遍历，省去全图转置与重排。Metal 端则沿 `[3,z,y,x]` 原生布局流式访问，并在最后一趟融合边界清零与小方差混合。

获取全场范数后，CPU 与 Metal 端 SyN 均在同一次插值写入中完成更新缩放与位移场复合（`scaled_compose`），无需额外分配缩放更新场。CPU 端按行缓存内部体素基址与小数权重后，按通道 `c = 0, 1, 2` 顺序插值以降低多平面并发访存引起的缓存争抢；在 `syn_step` 内部还会同步写出紧致布局供后续逆场求解直接复用。

同网格逆残差直接在局部体素索引和物理位移分量上运算，通过代数消去公共网格映射，既减少坐标往返转换，也保留了大坐标原点附近的亚体素精度。CPU 端在 FP32 下采用 16 字节对齐的 `(*shape, 4)` 紧致场布局配合 `v4f32` 三线性插值原语，在 FP64 下采用 `(*shape, 3)` 紧致场布局；求解器融合“当前轮逆场更新 + 下一轮残差评估”、对零初值跳过冗余复合、剥离边界行，并在单步 SyN 的四次求逆之间复用紧致缓冲。

源码：[FP64 局部残差](../../src/fast_ants/backends/cpu/fp64/local_fields.py)、[FP64 位移场内核](../../src/fast_ants/backends/cpu/fp64/field_kernels.py)、[FP64 滤波内核](../../src/fast_ants/backends/cpu/fp64/filter_kernels.py)、[FP32 逆场工作区](../../src/fast_ants/backends/cpu/fp32/inverse.py)、[FP32 稠密内核](../../src/fast_ants/backends/cpu/fp32/dense_kernels.py)、[Metal 场滤波](../../src/fast_ants/backends/metal/filtering.py)、[缩放与复合](../../src/fast_ants/backends/metal/fields/composition.py)。

## 7. 工作区与图像预处理

顺序 SyN 各层级预先分配平滑缓冲、有效掩膜和逆场工作区，由两批各含四个 `[3,z,y,x]` 场的缓冲交替担任“当前状态”和“输出目标”，从而消除每轮迭代中的整场分配与拷贝开销。内部复用与用户回调及公共算子完全隔离，后者始终获得独立副本。Metal 端还会在单次配准内部缓存正 sigma 的金字塔平滑图像以供跨阶段复用。

```mermaid
flowchart LR
    CurrentA["缓冲 A：4 个当前状态场"] --> ReadK["迭代 k 读取 A"]
    ReadK --> ScratchK["可复用平滑与逆场空间"]
    ScratchK --> WriteB["下一状态写入缓冲 B"]
    WriteB --> ReadNext["迭代 k+1 读取 B"]
    ReadNext --> ScratchNext["前一使用者完成后复用空间"]
    ScratchNext --> WriteA["下一状态写入缓冲 A"]
```

源码：[FP64 SyN 工作区](../../src/fast_ants/backends/cpu/fp64/syn.py)、[FP32 SyN 工作区](../../src/fast_ants/backends/cpu/fp32/syn.py)、[Metal 预处理缓存](../../src/fast_ants/backends/metal/preparation.py)。

## 8. CPU／GPU 异步调度

CPU 读取 GPU 数据会触发同步等待。先提交彼此独立的工作，可以让 CPU 在 GPU 执行期间准备下一步操作。下图展示了 GPU 队列上的提交与依赖顺序。

```mermaid
sequenceDiagram
    participant Host as CPU
    participant Queue as GPU queue
    participant GPU as GPU
    Note over Host,GPU: 线搜索：两个位置已确定的独立试探
    Host->>Queue: 提交试探 A
    Queue->>GPU: 计算 A
    Host->>Host: 准备试探 B
    Host->>Queue: 提交试探 B 与成对结果
    Queue->>GPU: 计算 B 并打包结果
    GPU-->>Host: 回读两个试探值
    Host->>Host: 选择后续自适应试探
    Note over Host,GPU: SyN：得分和更新共用 CC 输出
    Host->>Queue: 提交 CC 更新与得分包
    Queue->>GPU: 计算 CC
    Host->>Queue: 排队平滑与复合
    Note over Host,GPU: 双侧逆场求解的一轮
    Host->>Queue: 提交残差与最大范数计算
    Queue->>GPU: 计算当前残差与最大值
    Host->>Queue: 提交使用设备最大值的本轮更新
    Queue->>GPU: 执行本轮逆场更新
    GPU-->>Host: 读取各活跃侧的误差统计
    Host->>Host: 分别执行阈值检查
    opt 安全检查修正了更新范数上限
        Host->>Queue: 重新计算受影响的本轮更新
    end
    alt 该侧继续且仍有迭代次数
        Host->>Queue: 继续提交下一轮残差计算
    else 该侧完成
        Host->>Host: 保留最终更新场
    end
    Note over Host,GPU: 必需的逆场求解完成后
    GPU-->>Host: 读取已缓存的 CC 得分包
    Host->>Host: 下一 SyN 步前检查外层收敛
```

线搜索仅对相互独立的试探位置进行批处理，根据试探值决定的下一位置在之后准备。CC 得分包只解析一次，供两个方向结果共享。

双向逆场求解合并传输控制标量，同时保持各方独立的迭代计数与停止判据。由于求逆器遵循先更新后判停的顺序，当前轮更新可提前排入队列，仅在决定是否启动下一轮残差前读取停止值。

`MetalContext.submit` 基于 `mx.async_eval` 实现主机准备与 GPU 执行的重叠，完整数组回传仅发生在最终输出阶段。

源码：[Metal 运行时](../../src/fast_ants/backends/metal/runtime.py)、[逆场调度](../../src/fast_ants/backends/metal/fields/overlap.py)、[延后读取 CC 包](../../src/fast_ants/backends/metal/metrics/cc/control.py)、[试探批处理](../../src/fast_ants/backends/metal/metrics/mattes/metric.py)。

## 9. 最终质量检查与 I/O

Metal 端在计算最终 Jacobian 与逆一致性时按 CPU 分块流式读取 FP32 位移场，在计算前逐块转换为 FP64，无需分配完整的 FP64 位移场副本和临时残差数组，仅保留长度不超过 $V$ 的单标量范数数组用于精确分位数计算。

输入图像对采用最多 2 线程并行读取；输出阶段通过 `memoryview` 按 1 MiB 分块写入 NIfTI 载荷，并由最多 3 个写出线程并发写入各输出文件。

源码：[输出质量内核](../../src/fast_ants/quality/output_kernels.py)、[图像 I/O](../../src/fast_ants/io/images.py)、[NIfTI 写出](../../src/fast_ants/io/nifti.py)、[Metal 输出流程](../../src/fast_ants/backends/metal/registration.py)。

## 10. CUDA 配准

### 设备数据与 Mattes 互信息

配准期间图像和四个 SyN 状态场常驻于 GPU FP32 显存，小型几何矩阵、滤波系数与优化器更新由 CPU 执行；每一金字塔层级的网格元数据与控制缓冲区均在迭代间复用。

Mattes 互信息按固定分箱对样本分组，仅需度量值的线搜索试探自动跳过梯度与 Jacobian 计算。导数核将变换矩阵缓存在共享内存中，展开参数循环并在寄存器中统计无效背景样本，在正交与斜交网格上均跳过邻域全零体素的偏移采样。预热后的采样、直方图与汇总内核在多条 CUDA 流上并发执行并捕获为 CUDA Graph，仅通过锁页内存与 CPU 交换少量控制标量。

### CC、滤波与逆场

针对无掩膜 `radius=2` SyN 阶段，局部 CC 采用沿 Z 轴滑动窗口的共享内存可分离核，同步输出双向更新并同时直接计算正交或斜交网格上的中心梯度。场高斯滤波结合连续访存的 X/Z 轴内核与基于共享内存的 Y 轴分块内核，在最后一趟同时完成边界清零与小方差混合。

SyN 的更新缩放、复合与双向逆场迭代将两侧控制参数合并传入 GPU，直接在设备端完成 FP64 缩放系数计算、位移场复合与逆场更新，大幅减少每次迭代中的 CPU/GPU 同步，同时两侧各自保留独立的收敛判断。

### 输出质量与写出

CUDA 最终质量检查在 GPU 上将 FP32 位移场提升为原生 FP64，完成 Jacobian、有限值检查与精确分位数统计后，再传回统计摘要和最终产物。共享 NIfTI 写出器默认使用 gzip level 0（装有 `pigz` 时每文件双线程并发写入），设置 `FAST_ANTS_GZIP_LEVEL=1` 即可启用压缩。

源码：[CUDA 运行时](../../src/fast_ants/backends/cuda/runtime.py)、[Mattes 调度](../../src/fast_ants/backends/cuda/metrics/mattes/metric.py)、[CC 算子](../../src/fast_ants/backends/cuda/metrics/cc/operators.py)、[CC 滑窗核](../../src/fast_ants/backends/cuda/metrics/cc/window.py)、[场滤波](../../src/fast_ants/backends/cuda/filtering.py)、[逆场调度](../../src/fast_ants/backends/cuda/fields/inverse.py)、[输出质量检查](../../src/fast_ants/backends/cuda/output_quality.py)和 [NIfTI 写出](../../src/fast_ants/io/nifti.py)。

## 数值稳定性与性能分析

中心化窗口统计、补偿求和、成对归约、局部坐标系运算以及差分驱动的高斯二阶节共同抑制了标准浮点下的相消与累积漂移，并在算子融合中保持样本有效性、物理单位、复合顺序与停止条件不变。实际运行时间主要取决于图像尺寸、迭代次数、采样密度、内存带宽、缓存状态与同步开销，性能测量工具见[验证工具说明](../../validation/README.zh-CN.md)。
