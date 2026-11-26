# 踩过的坑

这份文档只记录**实测复现过的**问题：每一条都有触发条件、测量数据和修法。
没有"理论上可能"的猜测。所有数字都可以用 `tools/verify_*.py` 重新跑出来。

环境：Python 3.12.10 运行时 / 3.9.13 验证（numpy 2.0.2, scipy 1.13.1），
Windows，fc=1000 Hz，fs=8000 Hz。

排序按"如果不知道会浪费多少时间"。

---

## 坑 1（最重要）：IIR 双线性变换丢掉了 $z=-1$ 的零点

### 现象

$N=6$ 的 Butterworth 低通，通带里出现 $+1.01$ dB 的隆起。
示波器上看不出来，频响图上一眼就看见。

| N | 漏零点 通带峰 | 补上零点 | 根映射（本库） |
|---|---|---|---|
| 2 | $+0.126$ dB | $+0.224$ dB | $+0.224$ dB |
| 3 | $+0.452$ dB | $+0.053$ dB | $+0.053$ dB |
| 4 | $+0.661$ dB | $+0.012$ dB | $+0.012$ dB |
| **6** | **$+1.010$ dB** | $+0.001$ dB | $+0.001$ dB |
| 8 | $+1.347$ dB | $+0.000$ dB | $+0.000$ dB |
| 10 | $+1.684$ dB | $+0.000$ dB | $+0.000$ dB |
| 12 | $+2.020$ dB | $+0.000$ dB | $+0.000$ dB |

复现：`python tools/verify_iir.py`，第 4 节。
图：`shots/06_iir_pitfall.png`。

### 原因

$N$ 阶 Butterworth 原型是 $\omega_c^N / \prod_{k}(s - p_k)$：
$N$ 个极点，**零个有限零点**。分子是 0 次，分母是 $N$ 次。

双线性变换 $s = 2f_s(z-1)/(z+1)$ 之后，那 $N$ 个"无穷远处的零点"
必须落在 $z = -1$（$s = \infty$ 的像）。正确结果：

$$H(z) = \frac{\omega_c^N (z+1)^N}{\sum_k c_k (2f_s)^k (z-1)^k (z+1)^{N-k}}$$

"化简"时**把分子写成常数 $\omega_c^N$**，就丢了 $(z+1)^N$。

### 为什么这个 bug 特别难发现

四个诱人的假象全都成立：

1. **DC 增益精确等于 1** —— 因为归一化本来就是在 DC 处做的
2. **Nyquist 增益精确等于零** —— 分母里的 $(z+1)^N$ 还在
3. **阻带滚降斜率正确** —— $-20N$ dB/decade 一点不差
4. **极点位置完全正确** —— 因为极点根本没经过分子

只有通带内部那 1–2 dB 是错的。而通带在多数"看起来对不对"的检查里
是最不敏感的部分。

### 另一个更常见的误判

搜索这个问题时，绝大多数解释都指向"多项式展开的数值误差"，
说 $(z-1)^k(z+1)^{N-k}$ 的中间系数达到 $10^8$，float64 只有 16 位，
减法是灾难性的。

**这个解释在本机实测不成立。** `poly_substitution_correct()` 补上
$(z+1)^N$ 之后，与根映射的结果在 $N=12$ 时仍然吻合到 $10^{-9}$ 相对误差：

```
N=6  correct-expansion vs root-mapped: 2.3e-11
N=8  correct-expansion vs root-mapped: 1.4e-10
N=12 correct-expansion vs root-mapped: 8.0e-10
```

float64 的 16 位有效数字足够容纳这个动态范围。**真正的问题只有零点缺失。**

### 修法

两条路，代码里都实现了：

**路线 A（本库采用）**：根本不展开。保留根，映射根，从根重建系数。

```python
poles_a = butter_analog_poles(n, prewarp(fc, fs))   # 模拟域极点
zz, pp, _ = bilinear_map_roots([], poles_a, 1.0, fs)  # 补 z=-1，逐个映射
g = _gain_from_response(zz, pp, fs, "dc")
b = roots_to_poly(zz, g)     # Vieta，良态方向
a = roots_to_poly(pp, 1.0)
```

**路线 B**：非要展开多项式的话，分子必须是 $\omega_c^N(z+1)^N$ 而不是
$\omega_c^N$。见 `poly_substitution_correct()`。

验证：`dsp/iir.py` 的 `butter_lowpass()` 与 `scipy.signal.butter()` 的
系数差在 $N=1\ldots10$ 全部 $< 3.6\times10^{-15}$。

### 附带发现：极点半径不是 $f_c$ 的单调函数

调试时假设"$f_c$ 越高极点越靠近单位圆"，测试立刻失败：

| $f_c$ | $\max\lvert p\rvert$ |
|---|---|
| 200 Hz | 0.9603 |
| 500 Hz | 0.9054 |
| 1000 Hz | 0.8310 |
| 2000 Hz | 0.7673 |
| 3500 Hz | 0.9054 |

因为极点从 $z \approx +1$（低 $f_c$）出发，经过 $z = 0$（$f_c = f_s/4$），
再到 $z \approx -1$（高 $f_c$）。$f_s/4$ 处离单位圆最远。
这个非单调性写进了 `test_pole_radius_follows_the_cutoff_non_monotonically`。

---

## 坑 2：忘记预畸变，$-3$ dB 点偏了 4.7%

### 现象

$f_c = 1000$ Hz 的 6 阶低通，实测 $-3$ dB 在 **953.12 Hz**，差了 $-46.88$ Hz。

### 原因

双线性变换的 $\omega = 2\arctan(\Omega/2f_s)$ 是**非线性压缩**。
直接把模拟截止频率设成 $2\pi f_c$，映射回来就低于 $f_c$。

$1000/8000 = 1/8$，$\tan(\pi/8) = 0.4142$，而 $\pi/8 = 0.3927$，比值 $1.0549$。
反过来 $1/1.0549 = 0.9480$ → $948$ Hz。实际 $953.12$ Hz（含高阶修正）。

### 修法

```python
def prewarp(f, fs):
    return 2.0 * fs * math.tan(math.pi * f / fs)
```

用预畸变后的 $\Omega_a$ 设计模拟原型。修完 $-3$ dB 落在 $1000.0000\pm0.0001$ Hz。

### 但注意：预畸变只对齐 $-3$ dB 点，不对齐整条曲线

测试里我曾断言"数字响应应等于模拟 Butterworth 公式
$1/\sqrt{1+(f/f_c)^{2N}}$"，结果 $N=2$、$f=200$ Hz 时差 $1.5\times10^{-4}$。

**这是对的，不是 bug。** 预畸变保证的是 $f_c$ 处精确相等
（实测 $|H(f_c)| - 1/\sqrt{2} = 2.2\times10^{-16}$），
在 $f_c$ 以下数字响应**略高于**模拟曲线，因为频率轴被压缩了。
所以断言应该写成"数字 $\ge$ 模拟，且差距随 $f \to f_c$ 增大"，
而不是"相等"。见 `test_lowpass_matches_the_analog_butterworth_lower_bound`。

---

## 坑 3：高通变换用错了原型

### 现象

高通滤波器的频响和低通一模一样（只是顺序反了），阻带完全没建立。

### 原因

```python
# 错的
poles_lp = butter_analog_poles(n, wa)
poles_a = [wa / p for p in poles_lp]      # = wa/(wa*p') = 1/p'
```

$s \to \omega_c/s$ 必须作用在**归一化原型**（$\omega_c = 1$）上。
用已经带 $\omega_c$ 的极点做这个变换，$\omega_c$ 被约掉了。

### 修法

```python
poles_norm = butter_analog_poles(n, 1.0)   # 归一化
poles_a = [wa / p for p in poles_norm]     # 现在 wa 真的生效
```

修完与 `scipy.signal.butter(..., btype="highpass")` 的系数差 $< 1.8\times10^{-15}$。

---

## 坑 4：$N$ 不是 2 的幂时，频率轴算错了

### 现象

`nfft = 192` 的 STFT，一个 1000 Hz 正弦的峰值显示在 **1333.3 Hz**。

### 原因

```python
# 错的
freqs = [k * fs / nfft for k in range(n_bins)]   # nfft = 192
```

但 FFT 实际跑在 `next_pow2(192) = 256` 点上，所以 bin 间距是
$f_s/256$，不是 $f_s/192$。$192/256 = 0.75$，$1000/0.75 = 1333.3$——正好对上。

### 修法

区分两个长度，并用正确的那个算频率轴：

```python
nfft_fft = _fft.next_pow2(nfft)      # FFT 长度
freqs = [k * fs / nfft_fft for k in range(n_bins)]
```

**概念上要分清**：补零不增加信息，只增加频点密度。
所以带零填充时"分辨率"和"bin 间距"是两个不同的数——分辨率由窗长
`nfft` 决定，bin 间距由 FFT 长度决定。

---

## 坑 5：对称窗 vs 周期窗，混用导致 4e-3 的误差

### 现象

STFT 与 `scipy.signal.stft` 比对，相对误差 $4\times10^{-3}$。不大不小，
既不像 bug 也不像舍入误差。

### 原因

两种 Hann 窗：

$$w_{\text{sym}}[n] = 0.5 - 0.5\cos\frac{2\pi n}{N-1}
\qquad
w_{\text{per}}[n] = 0.5 - 0.5\cos\frac{2\pi n}{N}$$

周期窗（分母 $N$）在 $N$ 点上真正周期，$w[0] = 0$ 且 $w[N] = w[0]$。
对称窗（分母 $N-1$）首尾都是零，方便滤波器设计（抽头对称，
群延迟精确是 $(N-1)/2$）。

**STFT 必须用周期窗**：对称窗在 $N$ 点上不周期，帧的首尾不衔接，
每帧都引入一个小跳变。这个跳变的能量正好是 $10^{-3}$ 量级。

`scipy.signal.stft` 默认 `sym=False`（周期），我用的是 `sym=True`。

### 修法

`fir.window()` 加 `periodic` 参数，默认 `True`：

```python
def window(name, n, beta=6.0, periodic=True):   # 频谱分析用
    ...
# 滤波器设计里显式传 False
w = window(win, n, beta, periodic=False)
```

修完 STFT 与 scipy 的相对误差 $1.0\times10^{-15}$。

### 附带发现：COLA 条件也依赖这个

周期 Hann 在 $H = L/2$ 时幅度 COLA 偏差 $4.4\times10^{-16}$；
对称 Hann 是 $3.9\times10^{-3}$。所以"COLA 不成立"可能只是窗的形式选错了。

---

## 坑 6：`normalize` 参数遮蔽了同名函数

### 现象

```python
TypeError: 'bool' object is not callable
```

### 原因

```python
def write_wav(path, samples, fs=8000, normalize=True):
    if normalize:
        samples = normalize(samples)   # 这里的 normalize 是 bool，不是函数
```

Python 的参数名和模块级函数共用同一个作用域。

### 修法

改名 `do_normalize`。这类遮蔽在长函数里尤其隐蔽——报错行号和
"真正的原因"（参数命名）相隔很远。

---

## 坑 7：`sos_from_ba()` 的数值求根把好系数变成坏系数

### 现象

调试 `poly_substitution_naive()` 时，报告的通带峰是 $+0.96$ dB，
但直接算 $(b, a)$ 的频响只有 $+0.0006$ dB。**同一个滤波器，两条路径差 0.96 dB。**

### 原因

`sos_from_ba()` 的流程是：展开系数 $\to$ Durand-Kerner 求根 $\to$ 配对 $\to$ 重建。

中间那步求根是有损的。$N=6$ 的 Butterworth 分母系数动态范围大，
求出的根带 $10^{-5}$ 量级虚部噪声（本该精确共轭对称）。这些噪声在
重建 biquad 时被放大。

### 修法

**设计路径完全跳过这个函数**，用 `sos_from_roots()`：

```python
# 设计时就保留根，不需要求根
zz, pp, _ = bilinear_map_roots(zeros_a, poles_a, 1.0, fs)
sos = sos_from_roots(zz, pp, g)        # 直接从根构造 biquad
```

`sos_from_ba()` 保留但只用于"系数来自外部"的场景（从文件加载、
或演示坏路径），注释里写明这个前提。

### 教训

"把东西变成一个通用格式，再解析回来" 是有代价的。如果上游手里
本来就有更好的表示（根），就不要绕道多项式。

---

## 坑 8：Blackman 在 50% 重叠下不满足 COLA

### 现象

`overlap_add_test(256, 128, "blackman")` 返回偏差 $0.19$。
Hann 和 Hamming 同样条件下都是 $10^{-15}$。

### 原因

不是 bug。Blackman 的主瓣比 Hann 宽（6 bin vs 4 bin），
50% 重叠时两个窗的零点不能互相填满。

Blackman 需要 75% 重叠（$H = L/4$）才满足 COLA，实测偏差 $6.7\times10^{-15}$。

### 修法

代码里没有"修"，而是**把真实性质写成测试**：

```python
if win == "rect":
    assert dev < 1e-9                    # 任何 hop
elif win in ("hann", "hamming"):
    assert dev < 1e-9                    # 50% 和 75%
elif div == 4:
    assert dev < 1e-9                    # Blackman 只在 75%
else:
    print("blackman at 50% overlap is not COLA by design")
```

一开始我写了"所有窗在 50% 重叠下都应满足 COLA"，测试立刻失败——
失败的其实是我的心智模型，不是代码。

---

## 坑 9：`n=16384` 的 FFT 相对误差 2.45e-13，不是 1e-16

### 现象

"相对误差 $<10^{-12}$"的验收线通过了，但深究下去，
$2.45\times10^{-13}$ 比理论舍入界（$\sim10^{-16}$）大三个数量级。

### 原因

不是精度不够，是**测量方式**。

相对误差定义为 $\max|X_{\text{mine}} - X_{\text{numpy}}| / \max|X_{\text{numpy}}|$。
分母是全局最大值，分子是最大绝对误差。对随机信号，最大绝对误差出现在
大幅度的 bin 上——那里是 $16384\times\epsilon \approx 3.6\times10^{-12}$ 的累积。
但除以全局最大值后是 $2.45\times10^{-13}$。

**换个信号就变了**：

| 信号 | 相对误差 |
|---|---|
| random complex | $2.45\times10^{-13}$ |
| real random | $2.73\times10^{-13}$ |
| sine | $2.45\times10^{-13}$ |
| impulse | $0$（精确） |
| DC | $0$（精确） |

冲激和直流的频谱只有加法没有乘法，所以精确。
这个分布本身就说明误差来自浮点累积，不是算法错误。

### 修法

不用"修"。把 `n=16384` 的验收线设在 $10^{-12}$（比实测差 4 倍安全边际），
并在文档里写清误差的量级来源。

### 附带发现：递归版并不比迭代版慢

预期递归版慢 10 倍，实测：

```
n=16384  iterative  20.6 ms
n=16384  recursive  18.8 ms   (0.9x)
```

因为递归版的两个切片 `x[0::2]` / `x[1::2]` 是 C 层操作，
而迭代版的蝶形循环是纯 Python。切片把 $O(N)$ 的工作交给了 C，
递归的额外函数调用反而被抵消。

**所以"迭代版更快"这个常识在纯 Python 里不成立。** 项目里两个版本都保留，
正是因为它们的相对速度与教科书预期相反。

---

## 坑 10：补零后的频谱不能直接和原频谱比

### 现象

验证脚本里写"补零到 2 的幂，频谱应与原 DFT 一致"，16 个用例全 FAIL。

### 原因

补零的频谱是**同一个 DTFT 在更密网格上的采样**，不是原 DFT 的插值。
$X_{\text{pad}}[m] = X(e^{j2\pi m/M})$，而 $X_{\text{orig}}[k] = X(e^{j2\pi k/N})$。
只有 $m = k\cdot M/N$（$N \mid M$）处两者才相等。

我一开始拿 `zp[:n]` 和 `ref` 比——前 $n$ 个 bin 的**索引**不同，当然不等。

### 修法

两种正确的比较：

```python
# 1. 与 numpy 对补零序列的 FFT 比（同一条路径）
ref_pad = np.fft.fft(np.array(padded))
assert rel_err(zp, ref_pad) < 1e-12

# 2. 抽取恒等式：N | M 时，每 M/N 个 bin 回到原频谱
if m % n == 0:
    stride = m // n
    assert rel_err([zp[i * stride] for i in range(n)], ref) < 1e-12
```

### 教训

"补零不增加信息"这句话的精确含义是：**信息量不变，但采样点变了**。
比较两个不同网格上的采样，必须先对齐网格。

---

## 坑 11：`scipy.signal.stft` 的 `spectrum` 缩放不做单边加倍

### 现象

与 scipy 比对，误差恒为 2 倍（$1.0\times10^{0}$）。

### 原因

假设 `scaling="spectrum"` 会像 `rfft` 的工程惯例那样把非 DC/非 Nyquist
的 bin 乘 2。实测：一个全幅正弦在 bin 中心处读到 **0.5**，不是 1.0。

原始验证：

```
bin32 = 0.49999999999999983
sum(w) = 127.500000
raw |X[bin32]| / sum(w) = 0.500000
```

所以 `spectrum` 就是 $|X|/\sum w$，**没有加倍**。

### 修法

验证脚本里删掉 `/2`。删掉之后误差从 2.0 降到 $1.0\times10^{-15}$。

**但我的库也选择了不加倍**——代价是"全幅正弦读到 0.5"看起来反直觉。
理由是：矩阵里的数就是 $|X[k]|/\sum w$，可以直接和手算对上。
加倍是给人看的显示约定，应该在绘图时做，不该藏在数据里。
README 里写清了这个选择。

---

## 坑 12：SVG 里"先字符串拼接再 join"不是优化，是必需

### 现象

10 万点的图生成要 6 秒、文件 6 MB。

### 原因

两个问题叠在一起：

1. **点数不降采样**：10 万个 `<point>` 或 path 顶点，文件必然巨大
2. **`s += x` 循环**：CPython 里对大字符串是 $O(n^2)$

### 修法

```python
# 1. 降采样到 1200 段，但用 min/max 而不是等间隔抽样
def decimate_minmax(xs, ys, budget=1200):
    # 每个桶取 first/min/max/last，保住尖峰
    ...

# 2. 用 list.append + "".join
self.parts.append(...)
return "".join(out)
```

修完：**3.87 ms，18.4 KB**。比目标（50 ms）快 13 倍。

**为什么必须用 min/max 而不是 `xs[::step]`**：

| 方法 | 50k 点中的尖峰（值 99）| 50k 点中的谷（值 -77）|
|---|---|---|
| 等间隔抽样 | **丢失**（max = 0.0）| **丢失**（min = 0.0）|
| min/max 桶 | 保留（99.0）| 保留（-77.0）|

滤波器冲激响应、信号的毛刺都是单点事件，等间隔抽样会把它们全部删掉。
测试 `test_every_nth_decimation_would_lose_the_spike` 钉住这个差异。

---

## 坑 13：热图的文件大小由颜色量化位数决定，不由分辨率决定

### 现象

126×129 的频谱图生成 695 KB 的 SVG。

### 原因

$126\times129 = 16254$ 个格子，如果相邻格子颜色都不同，就是 16254 个 `<rect>`。
每个 rect 约 80 字节 → 1.3 MB。

我试过两个方向：

| 尝试 | 结果 |
|---|---|
| 256 级颜色 + 水平 run-length | 11415 rect |
| 48 级颜色 + 水平 run-length | 9862 rect |
| 垂直合并（相邻行同色合并成高矩形）| 更慢，没减少（频谱图相邻行几乎都不同）|

真实原因：对数扫频的每个频点随时间连续变化，**相邻帧的 dB 值总有细微差别**，
所以水平方向的 run 很短。

### 修法

按像素降采样：矩阵尺寸超过绘图区像素数时，先 box-average 缩小。

```python
max_cols = max(64, int(cv.iw))    # 760 px 宽 → 最多 760 列
max_rows = max(64, int(cv.ih))    # 340 px 高 → 最多 340 行
```

行方向用**点采样**（频率是慢变的，抽样不丢信息），列方向用**平均**
（时间方向的短瞬态不能丢，平均会诚实地变暗）。

320 万格的极端输入（3126 帧 × 1025 bin）：
$749$ ms，$1080$ KB，$15571$ 个 rect。可接受。

**量化位数降到 48 的理由**：340 px 高的图上每行 2.6 px，
48 级色阶已经是亚像素精度；256 级只是让文件变大。

---

## 坑 14：`freqz` 的比对容差不该是 $10^{-14}$

### 现象

101 抽头的 FIR，`freqresp_direct` 与 `scipy.signal.freqz` 差 $4.8\times10^{-14}$，
超过我设的 $10^{-14}$ 门限。

### 原因

`freqz` 内部用 FFT 计算，它在 101 个抽头上的舍入就在 $5\times10^{-14}$ 量级。

这不是"我的实现不准"，而是"两个不同的浮点算法不会给出逐位相同的结果"。

### 修法

容差改成 $10^{-12}$。同时验证了**三个独立实现之间**的一致性：

| 比较 | 误差 |
|---|---|
| direct vs scipy freqz | $4.8\times10^{-14}$ |
| poly vs scipy freqz | $4.8\times10^{-14}$ |
| fft vs scipy freqz | $8.3\times10^{-14}$ |
| **direct vs poly** | $1.8\times10^{-15}$ |

后两项才是真正有意义的断言：direct 和 poly 是同一份数学的两种写法，
应该吻合到接近机器精度。

---

## 坑 15：带通滤波器的增益匹配点导致 $1.5\times10^{-6}$ 的系数差

### 现象

`butter_bandpass()` 的 $b$ 系数与 `scipy.signal.butter()` 差 $1.5\times10^{-6}$
（N=2 时），但 $a$ 系数差 $4.4\times10^{-16}$。

### 原因

分母只由极点决定，两边路径一致，所以精确吻合。
分子的差是**增益匹配点不同**：

* 本库：在几何中心 $f_0 = \sqrt{f_1 f_2}$ 处定增益
* scipy：在模拟域的中心频率处定增益

两个中心频率略有不同（因为预畸变是非线性的），所以增益差一个常数因子。

### 修法

不改。$1.5\times10^{-6}$ 的增益差在 $8$ 位音频里都听不出来。
测试里把带通的 $b$ 容差设成 $10^{-5}$（相对），$a$ 保持 $10^{-14}$（绝对），
并在注释里写明这个差异的来源。

---

## 坑 16：`am` 信号生成后立刻削顶

### 现象

`make_signal("am", 256, 8000, 1000, 2500)` 的最大值是 **1.2705**。

### 原因

```python
car = sine(..., amp=1.0)
mod = [1.0 + 0.7*sin(...)]        # 最大 1.7
return [c * m * amp ...]          # 1.7 * 0.8 = 1.36
```

AM 的包络峰值是 $(1 + \text{depth})$ 倍载波幅度，写的时候只想着"载波
乘调制"，忘了调制会把幅度推到 1 以上。

### 修法

```python
return [c * m * amp / (1.0 + depth) for c, m in zip(car, mod)]
```

除以 $(1+\text{depth})$ 让复合波形不超过 `amp`。

**这类问题在生成器里比在滤波器里更危险**：削顶是硬限幅，会产生
大量高次谐波，在做频谱分析时会污染结果。

---

## 坑 17：`gray` 配色有一个通道偏了 1/255

### 现象

`color_ramp("gray", 16)` 的第一项是 `#0d0d0f`——蓝色比红绿高 2。

### 原因

```python
stops = [(0.0, (0.05, 0.05, 0.06)), (1.0, (1.0, 1.0, 1.0))]
#                      ^^^^ 手误
```

### 修法

三个通道取同一个值：`(0.05, 0.05, 0.05)`。

**为什么值得单列一条**：灰阶配色在频谱图里常用来做"只显示强度"的对比，
一点点色偏会让读者以为有额外的维度编码。测试
`test_gray_ramp_is_actually_gray` 断言三个通道的差 $\le 1$。

---

## 坑 18：`pytest` 是第三方包，破坏了"零依赖"

### 现象

交付标准要求"`pip list` 里除了测试用的 numpy/scipy 没有别的"，
但 `pytest tests/` 需要 pytest。而运行环境（Python 3.12.10）里恰好
没有 numpy/scipy/pytest，只有 3.9.13 里有。

### 修法

测试代码本身**只 import 标准库 + 本库**。`run_tests.py` 提供最小 runner：

* 拦截 `import pytest`，注入一个只有 `mark.parametrize` / `raises` /
  `approx` / `fixture` 的桩模块
* 直接调用 `test_*` 函数，收集 `AssertionError`

实测两条路径都通：

```
Python 3.12（裸，无任何第三方包）:  356 passed, 0 failed, 1 skipped
Python 3.9 + pytest 8.4.2:         357 passed
```

**结构上的代价**：runner 要理解 `parametrize` 和 `fixture`，约 200 行。
相比"必须装 pytest"，这个代价是值得的——交付物可以在任何 Python 上自检。

---

## 坑 19：`F.freqresp()` 在非均匀网格上会悄悄走 FFT

### 现象

本想让任意频点走直接求和，但代码里的均匀网格判断写得太宽松：

```python
if abs(w0) < 1e-15 and all(abs(omegas[i] - i*dw) < 1e-12 for i in range(0, k, max(1,k//32))):
    return freqresp_fft(h, k)      # 只抽查 32 个点
```

只检查了 $w_0 \approx 0$ 和抽样 32 个点，如果频点列表恰好开头是 0、
抽样点又碰巧均匀，就会误判。

### 修法

对 $k \le 4096$ 的情形全查：

```python
step = 1 if k <= 4096 else max(1, k // 4096)
```

并且**两条路径的结果在测试里必须一致**（`test_engines_agree`）：
即使误判，数值也不会错，只是慢。所以这个 bug 的后果是性能，不是正确性。

### 教训

"聪明的自动选择"必须配一条"两条路径结果一致"的测试，
否则你永远不知道它有没有选对。

---

## 坑 20：`ThreadingHTTPServer` 在测试里必须绑定 port 0

### 现象

第一次写 app 测试时固定用 8791 端口，跑第二遍报
`OSError: [WinError 10048] 通常每个套接字地址只允许使用一次`。

### 原因

上一轮的 socket 还在 `TIME_WAIT`，Windows 的默认回收时间约 4 分钟。
`SO_REUSEADDR` 在 Windows 上的语义和 Linux 不同——它允许**抢占**
而不是允许**重用**。

### 修法

测试里绑定 `port 0`，让 OS 分配：

```python
srv = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
port = srv.server_address[1]
```

生产代码的 `free_port()` 用"逐个 bind 试探"，而不是"connect 一下看看"——
后者会连上 `TIME_WAIT` 的 socket 得到假阳性。

---

## 汇总：哪些是真 bug，哪些是心智模型错了

| # | 问题 | 性质 | 影响 |
|---|---|---|---|
| 1 | 丢 $z=-1$ 零点 | **真 bug** | 通带 +1~2 dB |
| 2 | 忘预畸变 | **真 bug** | $-3$ dB 偏 4.7% |
| 3 | 高通用错原型 | **真 bug** | 高通变成低通 |
| 4 | 非 2 幂 nfft 频率轴 | **真 bug** | 峰值频率偏 33% |
| 5 | 对称窗 vs 周期窗 | 真 bug（选错约定）| $4\times10^{-3}$ |
| 6 | `normalize` 遮蔽 | **真 bug** | 直接崩溃 |
| 7 | `sos_from_ba` 求根 | 设计缺陷 | 0.96 dB |
| 8 | Blackman 不 COLA | **不是 bug** | 我的假设错了 |
| 9 | FFT 误差 2.45e-13 | **不是 bug** | 测量方式 |
| 10 | 补零频谱比对 | **不是 bug** | 我比较的对象错了 |
| 11 | `spectrum` 不加倍 | **不是 bug** | 我的假设错了 |
| 12 | SVG 6 秒 | 真问题（性能）| 1000 倍改善 |
| 13 | 热图 695 KB | 真问题（体积）| 见正文 |
| 14 | `freqz` 容差 | **不是 bug** | 门限设错了 |
| 15 | 带通增益点 | **不是 bug** | 约定不同 |
| 16 | AM 削顶 | **真 bug** | 生成即失真 |
| 17 | gray 偏色 | **真 bug** | 视觉误读 |
| 18 | pytest 依赖 | 交付约束冲突 | 见正文 |
| 19 | freqresp 误判 | 潜在性能 bug | 结果仍正确 |
| 20 | 端口 TIME_WAIT | 环境问题 | 见正文 |

**20 条里 8 条是真 bug，7 条是我的假设错了。**
后者其实更值得记：它们说明"我以为是 bug"和"确实是 bug"之间，
隔着一整个验证步骤。