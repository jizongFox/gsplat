# gsplat 中的 2DGS：从原理到代码

本文用中文讲解 gsplat 里 2D Gaussian Splatting（2DGS）的实现：一个 splat 怎样投影到屏幕、怎样决定它覆盖哪些 tile、每个像素的权重怎样计算、梯度怎样传回去。每个公式都对应到具体的函数和变量名。

- 对应代码：`dev/dc` 分支，提交 `71c5908`。
- 本文取代已删除的 `2DGS_Bounding_Box_Explanation`（英文，记号和部分结论已过时）及其 PDF 版 `gsplat/cuda/2dgs.pdf`。
- 文中的公式都用 float64 数值验证过；附录 C 有一个可以自己运行的小例子。
- LaTeX 版（内容相同，带插图）：`2DGS_TUTORIAL_CN.tex`，编译好的 PDF 是 `2DGS_TUTORIAL_CN.pdf`；修改后在 `docs/` 下用 `latexmk -xelatex -outdir=tex_build 2DGS_TUTORIAL_CN.tex` 重新编译，并把 `tex_build/2DGS_TUTORIAL_CN.pdf` 复制回来。

## 目录

1. 文件地图与调用流程
2. 记号约定
3. splat 的几何：带高斯权重的圆盘
4. 射线变换（ray transform）
5. 屏幕上的椭圆：中心、包围盒、长短轴
6. Tile 求交、排序与 Compact Box
7. 光栅化前向
8. 反向传播
9. Python 接口速查
10. 已知限制与注意事项
- 附录 A：GLM 列主序小抄
- 附录 B：与 2DGS 论文记号对照
- 附录 C：自己动手验证

---

## 1. 文件地图与调用流程

| 文件 | 内容 |
|---|---|
| `gsplat/rendering.py`：`rasterization_2dgs` | 入口，串起整个流程 |
| `gsplat/cuda/_wrapper.py` | Python 封装和 autograd：`fully_fused_projection_2dgs`、`rasterize_to_pixels_2dgs`、`rasterize_to_indices_in_range_2dgs`、`projected_surfel_radii`；相机梯度 `_grad_K_2dgs_*`、`_v_viewmats_2dgs_*` |
| `gsplat/cuda/csrc/fully_fused_projection_2dgs_fwd.cu` | 投影前向（非 packed）：射线变换、`radii`、法向；`surfel_centers_fwd_2dgs` 由射线变换算出 `means2d`、`depths` |
| `gsplat/cuda/csrc/fully_fused_projection_packed_2dgs_fwd.cu` | 投影前向（packed） |
| `gsplat/cuda/csrc/fully_fused_projection_2dgs_bwd.cu`、`fully_fused_projection_packed_2dgs_bwd.cu` | 投影反向 |
| `gsplat/cuda/include/2dgs.cuh` | 椭圆中心 `surfel_center`（剔除和 `means2d` 共用）；投影反向的两步：`surfel_center_vjp`（`means2d`、`depths` 对 `M` 的梯度）和 `ray_transforms_vjp`（`M` 到 splat 参数）；常量 `FILTER_INV_SQUARE` |
| `gsplat/cuda/csrc/isect_tiles.cu` | tile 求交、排序键、Compact Box（`cb_derive_q_from_ray_transform`） |
| `gsplat/cuda/include/raster_alpha_2dgs.cuh` | 每个像素的 alpha（`surfel_alpha`）和混合（`surfel_blend`），两种前向 kernel 共用 |
| `gsplat/cuda/csrc/rasterize_to_pixels_2dgs_fwd.cu`、`rasterize_to_pixels_2dgs_fwd_subtile.cuh` | 光栅化前向：`pixel` 和 `subtile` 两种 kernel |
| `gsplat/cuda/csrc/rasterize_to_pixels_2dgs_bwd.cu` | 光栅化反向、致密化梯度 |
| `gsplat/cuda/csrc/projected_surfel_radii.cu` | 独立的工具函数：用局部线性近似估计长轴半径 |
| `gsplat/cuda/_torch_impl_2dgs.py` | 纯 PyTorch 参考实现，测试用 |
| `gsplat/utils.py`：`depth_to_normal` | 由深度图求表面法向 |
| `examples/simple_trainer_2dgs.py` | 训练示例 |
| `tests/test_2dgs.py`、`tests/test_2dgs_subtile.py` | 测试 |

调用流程：

```text
rasterization_2dgs(means, quats, scales, opacities, colors, viewmats, Ks, width, height, ...)
│
├─ fully_fused_projection_2dgs        每个 (相机, splat) 一个线程
│     → radii, means2d, depths, ray_transforms, normals                     （第 4、5 节）
│
├─ isect_tiles（可选 Compact Box）     每个 splat 覆盖哪些 tile，按 (相机, tile, 中心深度) 排序
├─ isect_offset_encode                 每个 tile 在排序列表中的起点                     （第 6 节）
│
├─ 准备 colors：sh_degree 不为 None 时用球谐函数求颜色（再加 0.5）；
│              深度模式下把 depths 拼到 colors 的最后一个通道
│
├─ rasterize_to_pixels_2dgs            每个 tile 一个 block，每个像素一个线程
│     → render_colors, render_alphas, render_normals, render_distort, render_median （第 7 节）
│
└─ 后处理："ED" 模式把深度除以 alpha；"RGB+D"/"RGB+ED" 时用 depth_to_normal 得到 surf_normals；
          normals_coordinate="world" 时把法向转到世界系                            （第 9 节）
```

---

## 2. 记号约定

本文沿用代码的约定：**splat 平面上用 `(u, v)`，屏幕（像素）上用 `(x, y)`**。

| 记号 | 含义 | 代码中的名字 |
|---|---|---|
| `(u, v)` | splat 切平面上的局部坐标，单位是 σ | — |
| `q = (u, v, 1)ᵀ` | 上面的齐次坐标 | — |
| `(x, y)`，`p = (x, y, 1)ᵀ` | 屏幕（像素）坐标及其齐次坐标 | — |
| `(px, py)` | 像素中心：第 i 行第 j 列像素的中心是 `(j + 0.5, i + 0.5)` | `px`、`py` |
| `R`、`t` | 相机的 world-to-camera 旋转、平移 | `viewmats[:3, :3]`、`viewmats[:3, 3]` |
| `K` | 内参 `[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]` | `Ks` |
| `t_u`、`t_v`、`t_w` | splat 的两个切向量和法向（世界系，单位向量） | `quat_to_rotmat(quat)` 的三列 |
| `R_splat = [t_u \| t_v \| t_w]` | splat 自身的旋转矩阵 | `quat_to_rotmat(quat)` |
| `s_u`、`s_v` | 两个切向的尺度 | `scales[0]`、`scales[1]`（`scales[2]` 不使用） |
| `p_k` | splat 中心（世界系） | `means` |
| `mean_c = R p_k + t` | splat 中心（相机系）；`mean_c.z` 是中心深度 | `mean_c`；输出 `depths` |
| `M` | 射线变换（3×3） | `ray_transform`；输出 `ray_transforms` |
| `M_u`、`M_v`、`M_w` | `M` 的三行 | 同名 |
| `d = (1, 1, −1)`，`C = diag(d)` | 单位圆用到的对角矩阵 | `dual_conic_diag` |
| `S = M C Mᵀ` | 由 `M` 算出的 3×3 对称矩阵，元素记作 `S_ij`（5.2 节定义）；几何上是屏幕椭圆的对偶二次曲线（5.5 节） | `S_22` 等 |
| `r = (x, y)` | 屏幕上的点（不带齐次分量） | — |
| `c = (x_c, y_c)` | 屏幕椭圆的中心 | `mean2d`；输出 `means2d` |
| `Σ` | 屏幕椭圆的 2×2 “协方差”（5.9 节定义；代码只算了它的对角线） | `half_extend` |
| `ρ`，`ρ² = u² + v²` | splat 平面上到 splat 中心的距离（σ 单位） | — |

其他写法：

- `·` 表示点积或矩阵乘法，`×` 表示叉积，`ᵀ` 表示转置。
- `M[i][j]` 指第 i 行第 j 列，和数学、PyTorch 的习惯一致；注意它和 GLM 里 `m[i][j]`（第 i 列第 j 行）正好相反，见附录 A。
- `M_u[k]` 指行向量 `M_u` 的第 k 个分量（k = 0, 1, 2），即 `M[0][k]`；`M_v[k]`、`M_w[k]` 同理。
- `v.x`、`v.y`、`v.z` 指向量 `v` 的分量；相机系中 `v.z` 就是深度。
- `1σ`、`3σ` 中的 σ 是标准差，即 `(u, v)` 坐标的单位长度。
- 张量形状里的 `C`、`N`、`nnz`、`H`、`W`、`D` 分别是相机数、splat 数、packed 模式的条目数、图像高、图像宽、颜色通道数；形状里的 `C` 和矩阵 `C = diag(d)` 无关。

---

## 3. splat 的几何：带高斯权重的圆盘

一个 2DGS splat（也叫 surfel）是空间中的一个平面圆盘：

```text
P(u, v) = p_k + u · s_u t_u + v · s_v t_v       splat 平面上的点（世界系）
G(u, v) = exp(−(u² + v²) / 2)                    这个点的高斯权重
```

- `quat_to_rotmat` 会先把四元数归一化，所以 `t_u`、`t_v`、`t_w` 是两两正交的单位向量。乘上尺度以后，`s_u t_u` 和 `s_v t_v` 一般不再是单位长度。
- 在 `(u, v)` 坐标里 σ 就是 1：`u² + v² = 1` 是 1σ 圆，`u² + v² = 9` 是 3σ 圆。圆盘在世界里的实际大小由 `s_u`、`s_v` 决定，所以实际上是一个椭圆盘。
- 法向是 `t_w`，只用来输出法向，不影响位置和权重。投影时把它转到相机系，即 `R t_w`；如果它背向相机，就取反。判断条件是 `dot(−R t_w, mean_c) ≤ 0`：相机在原点，`−mean_c` 指向相机。
- 和 3DGS 的区别：3DGS 投影的是三维椭球的协方差，用透视投影的雅可比矩阵做线性近似。2DGS 的 splat 是平面，像素的权重通过“像素射线与 splat 平面求交”精确计算（7.1 节），没有线性近似。

---

## 4. 射线变换（ray transform）

### 4.1 从 (u, v) 到像素

splat 上的点 `P(u, v)`（第 3 节）在相机系中的坐标是

```text
q_cam = R · P(u, v) + t = u · R s_u t_u + v · R s_v t_v + mean_c
```

把三个系数向量排成一个 3×3 矩阵，定义

```text
uv_to_cam = [R s_u t_u | R s_v t_v | R p_k + t]        （三列依次是 R s_u t_u、R s_v t_v、mean_c）
```

于是 `q_cam = uv_to_cam · q`，其中 `q = (u, v, 1)ᵀ`。再定义 **射线变换**（ray transform）

```text
M = K · uv_to_cam = [K R s_u t_u | K R s_v t_v | K (R p_k + t)]        （3×3）
```

记 `z = q_cam.z`（这个点在相机系的深度），`(x, y)` 为它投影到屏幕上的像素坐标。`K` 的第三行是 `(0, 0, 1)`，所以

```text
(x·z, y·z, z)ᵀ = K · q_cam = M · q
```

也就是说，`M` 把 splat 平面上的齐次坐标 `q` 直接映到像素的齐次坐标。

**按列看**：前两列是两个（带尺度的）切向量的像，第三列是 splat 中心的像。令 `(u, v) = (0, 0)`，就得到中心点的投影 `(M[0][2] / M[2][2], M[1][2] / M[2][2])`。

**按行看**：把 `M` 的三行（行向量）依次记作 `M_u`、`M_v`、`M_w`，上式逐行写开是

```text
M_u · q = x·z,      M_v · q = y·z,      M_w · q = z
x = (M_u · q) / (M_w · q),      y = (M_v · q) / (M_w · q)
```

`K` 的第三行是 `(0, 0, 1)`，所以 `M_w` 就是三列各自在相机系里的 z 分量：

```text
M_w = ( (R s_u t_u).z,  (R s_v t_v).z,  mean_c.z )
```

特别地，`M[2][2] = mean_c.z`，也就是输出的 `depths`。

### 4.2 代码

`fully_fused_projection_2dgs_fwd.cu`（packed 版本相同），这里把 `diag(...)` 简写了：

```cpp
mat3<T> RS_camera = R * quat_to_rotmat<T>(quat) * diag(s_u, s_v, 1);  // [R s_u t_u | R s_v t_v | R t_w]
mat3<T> uv_to_cam = mat3<T>(RS_camera[0], RS_camera[1], mean_c);
mat3<T> K = glm::transpose(
    mat3<T>(Ks[0], 0.0  , Ks[2],
            0.0  , Ks[4], Ks[5],
            0.0  , 0.0  , 1.0));
mat3<T> ray_transform = K * uv_to_cam;
const vec3<T> M_u = glm::row(ray_transform, 0);
const vec3<T> M_v = glm::row(ray_transform, 1);
const vec3<T> M_w = glm::row(ray_transform, 2);
```

GLM 是列主序的，所以构造 `K` 时先按纸上的样子逐行写出，再 `glm::transpose`，见附录 A。`K` 只读取 `fx`、`fy`、`cx`、`cy`，`Ks` 里的其他元素（比如 skew）被忽略。

### 4.3 存储

输出 `ray_transforms` 的形状是 `[C, N, 3, 3]`（packed 时是 `[nnz, 3, 3]`），按 row-major 存 `M` 本身：

```text
ray_transforms[..., 0, :] = M_u,    ray_transforms[..., 1, :] = M_v,    ray_transforms[..., 2, :] = M_w
```

CUDA kernel 里用 `g * 9 + 0..2` 读 `M_u`，`g * 9 + 3..5` 读 `M_v`，`g * 9 + 6..8` 读 `M_w`。

注意：PyTorch 参考实现 `_fully_fused_projection_2dgs` 返回的是 **`Mᵀ`**，测试里会 `permute` 回来。

### 4.4 投影阶段的剔除

满足下面任一条件时 `radii = 0`，这个 (相机, splat) 对在后续步骤中被跳过：

- `mean_c.z` 不在 `[near_plane, far_plane]` 内；
- `S_22 == 0`（`S_22` 是 5.2 节定义的矩阵 `S = M C Mᵀ` 的一个元素，等于 0 表示投影无界，见 5.6 节）；
- `radius <= radius_clip`（`radius` 是投影的像素半径，见 5.8 节）；
- 包围盒 `[means2d ± radius]` 完全在图像外。

投影 kernel 只输出 `radii`、`ray_transforms`、`normals`（packed 时还有 `camera_ids`、`gaussian_ids`）。`means2d` 和 `depths` 由 `_SurfelCenters2DGS`（CUDA 里是 `surfel_centers_fwd_2dgs`）从 `ray_transforms` 算出：`means2d` 用的是和剔除相同的 `surfel_center`（5.4 节），`depths = M[2][2]`，就是 `mean_c.z`。

非 packed 模式下，被剔除条目的 `ray_transforms`、`normals` 不会被写入，内容是未初始化的内存；`means2d`、`depths` 为 0。只应读取 `radii > 0` 的条目。

---

## 5. 屏幕上的椭圆：中心、包围盒、长短轴

splat 的 1σ 圆 `u² + v² = 1` 投影到屏幕上，一般是一个椭圆。为了决定 splat 覆盖哪些 tile，需要知道这个椭圆的中心和包围盒。

### 5.1 先看一个例子

取 `K = I`，splat 正对相机，中心在相机系的 `(1, 0, 2)`，两个（带尺度的）切向量在相机系中是 `(0.5, 0, 0)` 和 `(0, 0.5, 0)`。由 4.1 节，`K = I` 时 `M = uv_to_cam`，三列依次是这两个切向量和中心：

```text
M = [[0.5, 0,   1],        M_u = (0.5, 0,   1)
     [0,   0.5, 0],        M_v = (0,   0.5, 0)
     [0,   0,   2]]        M_w = (0,   0,   2)

x = (M_u · q) / (M_w · q) = (0.5 u + 1) / 2
```

问题：屏幕上的竖直线 `x = a`，对应 splat 平面上的哪些点？

```text
(0.5 u + 1) / 2 = a      ⇒      u = 4a − 2
```

在 splat 平面上，这也是一条竖直线。它碰到单位圆的边，当且仅当 `u = ±1`：

```text
4a − 2 = ±1      ⇒      a = 0.25 或 0.75
```

所以椭圆在屏幕上的 x 范围是 `[0.25, 0.75]`：中心 0.5，半宽 0.25。

思路就是：**把屏幕上的直线“拉回”到 splat 平面，看它是否和单位圆相切。**

### 5.2 一般情况：把屏幕直线拉回 splat 平面

屏幕上的竖直线 `x = a`：

```text
x = a      ⇔      M_u · q = a · (M_w · q)      ⇔      (M_u − a·M_w) · q = 0
```

记 `m = M_u − a·M_w = (m₀, m₁, m₂)`（一个 3 维向量），上式就是 splat 平面上的一条直线：

```text
m₀·u + m₁·v + m₂ = 0
```

原点到这条直线的距离是 `|m₂| / sqrt(m₀² + m₁²)`。直线和单位圆相切，就是这个距离等于 1，即

```text
m₀² + m₁² − m₂² = 0
```

**写成矩阵形式。** 记 `d = (1, 1, −1)`、`C = diag(d)`，把 `m` 看作行向量，相切条件就是

```text
m C mᵀ = 0
```

**定义矩阵 `S`。** 在代入 `m` 之前，先定义 3×3 对称矩阵

```text
S = M C Mᵀ
```

`M` 的三行是 `M_0 = M_u`、`M_1 = M_v`、`M_2 = M_w`，所以 `S` 的第 (i, j) 个元素是第 i 行乘 `C` 再乘第 j 行的转置：

```text
S_ij = M_i C M_jᵀ = M_i[0]·M_j[0] + M_i[1]·M_j[1] − M_i[2]·M_j[2]        （i, j = 0, 1, 2）
例如   S_00 = M_u C M_uᵀ,    S_02 = M_u C M_wᵀ,    S_22 = M_w C M_wᵀ
```

代码写作 `sum(dual_conic_diag * M_i * M_j)`：`dual_conic_diag` 就是 `d`，GLM 里 `vec3 * vec3` 是逐元素相乘，`sum` 再把三个分量加起来。

**代入展开。** 把 `m = M_u − a·M_w` 代入 `m C mᵀ = 0`（`C` 是对称矩阵，所以 `M_w C M_uᵀ = M_u C M_wᵀ`）：

```text
(M_u − a·M_w) C (M_u − a·M_w)ᵀ
  = M_u C M_uᵀ − 2a · M_u C M_wᵀ + a² · M_w C M_wᵀ
  = S_00       − 2a · S_02       + a² · S_22        = 0
```

三个系数正是 `S` 的三个元素。后面还会用到它的其他元素：水平切线用 `S_11`、`S_12`、`S_22`，交叉项 `S_01` 只在 5.9 节出现。`S` 的几何意义见 5.5 节。

用 5.1 的例子检查：`S_00 = 0.5² + 0² − 1² = −0.75`，`S_02 = 0.5·0 + 0·0 − 1·2 = −2`，`S_22 = 0² + 0² − 2² = −4`。方程是 `−0.75 + 4a − 4a² = 0`，两个根正是 0.25 和 0.75。

### 5.3 韦达定理：不解方程，直接得到中心和半宽

一元二次方程 `e₂ a² + e₁ a + e₀ = 0`（`e₂ ≠ 0`）的两个根 `a₁`、`a₂` 满足

```text
a₁ + a₂ = −e₁ / e₂,        a₁ · a₂ = e₀ / e₂
```

证明：有两个根时，`e₂ a² + e₁ a + e₀ = e₂ (a − a₁)(a − a₂) = e₂ a² − e₂ (a₁ + a₂) a + e₂ a₁ a₂`，比较一次项和常数项的系数即可。由此还能得到两根距离的一半：

```text
((a₁ − a₂) / 2)² = ((a₁ + a₂) / 2)² − a₁ · a₂
```

5.2 的方程按次数排好是 `S_22·a² − 2S_02·a + S_00 = 0`，即 `e₂ = S_22`、`e₁ = −2S_02`、`e₀ = S_00`。它的两个根是椭圆左、右两条竖直切线的位置。椭圆关于中心对称，所以：

```text
中心：        x_c = (a₁ + a₂) / 2 = S_02 / S_22
半宽的平方：  ((a₁ − a₂) / 2)² = x_c² − S_00 / S_22
```

y 方向用水平线 `y = a`，把 `M_u` 换成 `M_v` 即可（方程变成 `S_22·a² − 2S_12·a + S_11 = 0`）：

```text
y_c = S_12 / S_22,        半高的平方 = y_c² − S_11 / S_22
```

例子：`x_c = (−2) / (−4) = 0.5`，半宽² = `0.25 − (−0.75) / (−4) = 0.0625`，半宽 0.25，和 5.1 一致。

整个过程没有真正解出 `a₁`、`a₂`，只用到了两根之和与两根之积。

### 5.4 对应的代码

`fully_fused_projection_2dgs_fwd.cu`（有删减）。变量和上面各量的对应关系：`dual_conic_diag` 是 `d`；`S_22` 就是 5.2 节矩阵 `S` 的元素 `S_22`；`f = d / S_22`，所以 `sum(f * M_i * M_j) = S_ij / S_22`。

```cpp
const vec3<T> dual_conic_diag = vec3<T>(1.0f, 1.0f, -1.0f);
const T S_22 = sum(dual_conic_diag * M_w * M_w);
if (S_22 == 0.0f) { radii[idx] = 0; return; }

const vec2<T> mean2d = surfel_center(M_u, M_v, M_w);                      // (S_02, S_12) / S_22，见 2dgs.cuh
const vec3<T> f = (1 / S_22) * dual_conic_diag;                           // 先除以 S_22
const vec2<T> S_00_11_over_S_22 = {sum(f * M_u * M_u), sum(f * M_v * M_v)};
const vec2<T> half_extend = mean2d * mean2d - S_00_11_over_S_22;          // 半宽²、半高²
const T radius = 3.f * sqrt(max(1e-4, max(half_extend.x, half_extend.y)));
```

注意 `half_extend` 存的是**平方**；`radius` 里的 3 倍见 5.8 节。

### 5.5 S 的几何意义：对偶二次曲线

5.2 节只用了竖直线。把它推广到任意屏幕直线 `l = (l₀, l₁, l₂)ᵀ`，它表示 `l₀·x + l₁·y + l₂ = 0`，即 `lᵀ p = 0`。屏幕点满足 `p ∝ M q`（4.1 节），所以

```text
lᵀ (M q) = (Mᵀ l)ᵀ q
```

也就是说，屏幕直线 `l` 拉回到 splat 平面，是系数为 `m = Mᵀ l = l₀·M_uᵀ + l₁·M_vᵀ + l₂·M_wᵀ` 的直线。5.2 节的 `m` 就是 `l = (1, 0, −a)ᵀ` 时的特例（那里把它写成了行向量）。把 5.2 节的相切条件 `mᵀ C m = 0` 代回屏幕：

```text
lᵀ (M C Mᵀ) l = lᵀ S l = 0          （S = M C Mᵀ，见 5.2 节）
```

所以 **`S` 把“拉回 splat 平面，再判断是否和单位圆相切”打包成了一个 3×3 矩阵**：对任意屏幕直线 `l`，只要看 `lᵀ S l` 是否为 0。竖直线 `x = a` 就是 `l = (1, 0, −a)ᵀ`，代入正好得到 5.2 节的方程。

相关的几点：

- `S` 叫屏幕椭圆的**对偶二次曲线**（dual conic）：它描述哪些**直线**和椭圆相切，而不是哪些**点**在椭圆上。
- 单位圆的点方程是 `qᵀ C q = 0`，即 `u² + v² − 1 = 0`；它的对偶二次曲线是 `C⁻¹`。因为 `C⁻¹ = C`，两者恰好是同一个矩阵，所以代码里只有一个 `dual_conic_diag`；但在 `S = M C Mᵀ` 里，它作用的是直线的系数。
- 屏幕椭圆的**点方程**：由 `p ∝ M q` 得 `q ∝ M⁻¹ p`，代入 `qᵀ C q = 0` 得 `pᵀ (M⁻ᵀ C M⁻¹) p = 0`。记 `Q_pt = M⁻ᵀ C M⁻¹`，它需要求 `M` 的逆，而对偶形式只需要 `M` 本身，所以代码用 `S`。两者的关系是 `Q_pt ∝ adj(S) ∝ S⁻¹`（`adj` 是伴随矩阵，`adj(S) = det(S) · S⁻¹`），5.10 节会用到。

### 5.6 S_22 的含义与退化

由 5.2 节，`S_22 = M_w C M_wᵀ = M_w[0]² + M_w[1]² − M_w[2]²`。代入 4.1 节的 `M_w = ((R s_u t_u).z, (R s_v t_v).z, mean_c.z)`：

```text
S_22 = (R s_u t_u).z² + (R s_v t_v).z² − mean_c.z²
```

1σ 圆上各点的深度是 `mean_c.z + u·(R s_u t_u).z + v·(R s_v t_v).z`，取值范围是 `mean_c.z ± sqrt((R s_u t_u).z² + (R s_v t_v).z²)`。所以：

- **`S_22 < 0`**：整个 1σ 圆都在相机前方（z > 0），投影是椭圆。这是正常情况。
- **`S_22 = 0`**：圆刚好碰到 z = 0 平面（过相机光心、平行于成像面），投影无界，上面的二次方程也退化了。代码令 `radii = 0`。测试 `test_projection_2dgs_degenerate_surfel_has_zero_radius` 构造的就是这种情况：`M_w = (2, 0, 2)`，`4 + 0 − 4 = 0`。
- **`S_22 > 0`**：圆跨过了 z = 0 平面，投影是双曲线，按上面公式算出的“包围盒”没有意义。代码目前只判断 `== 0`，没有专门剔除这种情况。

### 5.7 means2d 是椭圆中心，不是 splat 中心点的投影

看一个倾斜的例子：`K = I`，相机系中（取 `R = I`、`t = 0`）splat 中心在 `(0, 0, 2)`，第一个切向量向深度方向倾斜 60°，`s_u t_u = (0.5, 0, 0.866)`，`s_v t_v = (0, 1, 0)`。和 5.1 节一样，`M` 的三列依次是 `(0.5, 0, 0.866)`、`(0, 1, 0)`、`(0, 0, 2)`，所以三行是：

```text
M_u = (0.5, 0, 0),      M_v = (0, 1, 0),      M_w = (0.866, 0, 2)

沿 1σ 圆取 q = (cos θ, sin θ, 1)ᵀ：x(θ) = (M_u · q) / (M_w · q) = 0.5 cos θ / (0.866 cos θ + 2)
  θ = π（这一侧离相机更近）：x = −0.5 / 1.134 = −0.441
  θ = 0（这一侧离相机更远）：x =  0.5 / 2.866 =  0.174

椭圆中心：     x_c = (−0.441 + 0.174) / 2 = −0.133
用公式：       S_02 = M_u C M_wᵀ = 0.5·0.866 + 0·0 − 0·2 = 0.433
               S_22 = M_w C M_wᵀ = 0.866² + 0² − 2² = −3.25
               x_c = S_02 / S_22 = 0.433 / (−3.25) = −0.133
中心点的投影： M[0][2] / M[2][2] = 0 / 2 = 0
```

透视下，离相机近的一半被放大得更多，椭圆中心向近处偏。只有 splat 正对相机时（`M_w` 的前两个分量为 0，比如 5.1 的例子），椭圆中心才和中心点的投影重合。

包围盒要紧贴椭圆，所以 `means2d` 取的是椭圆中心。需要留意：光栅化里的屏幕空间低通项以 `means2d`（椭圆中心）为中心（7.2 节），而致密化梯度对应的是中心点的投影（8.2 节）。

### 5.8 半径 radius 与“3σ”

```text
radius = 3 · sqrt(max(half_extend.x, half_extend.y))      （下限 3 · sqrt(1e-4) = 0.03 像素）
radii  = ceil(radius)
```

tile 求交时用的是以 `means2d` 为中心、半边长为 `radius` 的正方形。这里有三处近似：

1. **取较大的一个，得到正方形**：它包住了 1σ 椭圆放大 3 倍后的轴对齐包围盒，但没有利用椭圆的方向。
2. **“1σ 椭圆绕中心放大 3 倍”不等于“3σ 圆的投影”**：透视下，3σ 圆的投影不是 1σ 椭圆的等比放大，近处一侧会大出更多。以 5.7 的例子来说，3σ 圆上的最小深度是 `2 − 3 × 0.866 = −0.60 < 0`，3σ 圆已经跨到相机后方了。对远处的小 splat，这个近似很好。
3. **在 3σ 处截断**：像素被跳过的条件是 `opacity · exp(−ρ²/2) < 1/255`（`ρ` 是交点到 splat 中心的距离，见第 2 节）。opacity 接近 1 时，splat 最远能影响到 `ρ = sqrt(2 ln 255) ≈ 3.33`，即 3.33σ，所以 3σ 的包围盒会切掉 3σ 到 3.33σ 之间很弱的一圈（3DGS 也一样）。

### 5.9 长轴与短轴

代码没有直接计算长轴和短轴，但用同样的方法很容易得到。

**把 `S` 分块。** 记 `S` 左上角的 2×2 块为 `S₂ₓ₂`，第三列的前两个元素为 `s₂`：

```text
S = [ S₂ₓ₂   s₂   ]        S₂ₓ₂ = [[S_00, S_01],      s₂ = (S_02, S_12)ᵀ
    [ s₂ᵀ    S_22 ]                [S_01, S_11]],
```

由 5.3 节，椭圆中心 `c = (S_02 / S_22, S_12 / S_22)ᵀ = s₂ / S_22`。

**任意方向的切线。** 取一个单位方向 `n = (n₀, n₁)ᵀ`，与它垂直的屏幕直线是 `n₀·x + n₁·y = a`，即 `l = (n₀, n₁, −a)ᵀ`。代入 `lᵀ S l = 0`：

```text
nᵀ S₂ₓ₂ n − 2a · nᵀ s₂ + a² · S_22 = 0          （n = (1, 0)ᵀ 时就是 5.2 节的方程）
```

两个根 `a₁`、`a₂` 是方向 `n` 上的两条切线。用韦达定理（5.3 节）：

```text
a₁ + a₂ = 2 nᵀ s₂ / S_22 = 2 nᵀ c          ⇒   两条切线的中点 = nᵀ c
a₁ · a₂ = nᵀ S₂ₓ₂ n / S_22
半宽²(n) = ((a₁ − a₂) / 2)² = (nᵀ c)² − nᵀ S₂ₓ₂ n / S_22
```

**定义 `Σ`。** 因为 `(nᵀ c)² = nᵀ (c cᵀ) n`，定义 2×2 对称矩阵

```text
Σ = c cᵀ − S₂ₓ₂ / S_22
```

就有 `半宽²(n) = nᵀ Σ n`。逐项写出来：

```text
Σ_00 = x_c² − S_00 / S_22          = half_extend.x
Σ_11 = y_c² − S_11 / S_22          = half_extend.y
Σ_01 = x_c · y_c − S_01 / S_22     （代码没有算；S_01 = sum(dual_conic_diag * M_u * M_v)）
```

所以竖直、水平方向（`n = (1, 0)ᵀ`、`(0, 1)ᵀ`）的半宽平方就是 `Σ` 的对角线，也就是代码里的 `half_extend`。

**`Σ` 就是屏幕椭圆的“协方差”**，即椭圆方程是 `(r − c)ᵀ Σ⁻¹ (r − c) = 1`，`r = (x, y)ᵀ`。理由：中心为 `c` 的椭圆 `(r − c)ᵀ Σ⁻¹ (r − c) = 1` 可以写成 `r − c = Σ^(1/2) w`（`|w| = 1`），它在方向 `n` 上的半宽是 `nᵀ(r − c) = (Σ^(1/2) n)ᵀ w` 的最大值，即 `|Σ^(1/2) n| = sqrt(nᵀ Σ n)`，和上面算出的完全一样；而一个凸图形由它在各个方向上的半宽唯一确定。5.10 节会从点方程再推一次，结果相同。

**长短轴。** 半宽最大的方向是长轴，最小的方向是短轴。记 `λ₁ ≥ λ₂` 为 `Σ` 的两个特征值；对称矩阵的 `nᵀ Σ n` 在单位向量上的最大、最小值就是 `λ₁`、`λ₂`，取到它们的方向就是对应的特征向量。2×2 的情形有闭式解：

```text
λ₁,₂ = (Σ_00 + Σ_11) / 2 ± sqrt( ((Σ_00 − Σ_11) / 2)² + Σ_01² )
半长轴 = sqrt(λ₁)，半短轴 = sqrt(λ₂)
长轴与 x 轴的夹角 φ = ½ · atan2(2 Σ_01, Σ_00 − Σ_11)
```

**例子**：半长轴 2、半短轴 1、旋转 45° 的椭圆，`Σ = [[2.5, 1.5], [1.5, 2.5]]`。

- 轴对齐包围盒只看对角线：半宽 = 半高 = `sqrt(2.5) ≈ 1.58`，既不是 2 也不是 1。
- 特征值：`2.5 ± sqrt(0 + 1.5²)`，即 4 和 1，所以两个半轴是 2 和 1；夹角 `½ · atan2(3, 0) = 45°`。

交叉项 `Σ_01` 决定了椭圆的倾斜，只看包围盒得不到长短轴。

**代码里哪些地方用到了椭圆的形状**。先说明 `projected_surfel_radii`（`projected_surfel_radii.cu`）：它是一个单独导出的工具函数，`rasterization_2dgs` 不调用它。它在 splat 中心处把投影线性化：记 `J` 为屏幕坐标 `(x, y)` 对 `(u, v)` 在 `(u, v) = (0, 0)` 处的 2×2 雅可比矩阵，用 `J Jᵀ` 近似 `Σ`（中心坐标会先被限制在图像附近），再取 `J Jᵀ` 的最大特征值 `λ_max`。splat 正对相机时投影是仿射的，`J Jᵀ = Σ`；splat 倾斜时两者不同。

| 位置 | 用到了什么 | 得到什么 |
|---|---|---|
| 投影阶段的 `radius` | `Σ` 的对角线 | 正方形包围盒 |
| Compact Box（6.2 节） | 完整的 `Σ⁻¹`，含交叉项 | 倾斜的椭圆和 tile 逐个求交 |
| `projected_surfel_radii` | 局部线性近似 `J Jᵀ` | 近似的长轴半径 `3 · sqrt(λ_max)` |

### 5.10 另一条路：点方程与配方

也可以从点方程出发，Compact Box 用的就是这条路。5.5 节定义了屏幕椭圆的点方程矩阵 `Q_pt = M⁻ᵀ C M⁻¹`，并且 `Q_pt ∝ adj(S)`。点方程乘上一个非零常数后不变，所以可以直接用 `adj(S)` 代替 `Q_pt`，不需要求 `M` 的逆。

把 `adj(S)` 分块：记左上角的 2×2 块为 `A`，第三列的前两个元素为 `b`，右下角的元素为 `γ`：

```text
adj(S) = [ A    b ]
         [ bᵀ   γ ]
```

点 `r = (x, y)ᵀ` 在椭圆上，当且仅当 `(x, y, 1) · adj(S) · (x, y, 1)ᵀ = 0`，即

```text
rᵀ A r + 2 bᵀ r + γ = 0
```

**配方**，也就是把坐标原点平移到椭圆中心。定义 `μ = −A⁻¹ b`（使 `A μ + b = 0`），令 `r = μ + Δ` 代入：一次项 `2 Δᵀ (A μ + b)` 为 0，常数项 `μᵀ A μ + 2 bᵀ μ + γ = γ − bᵀ A⁻¹ b`。再定义

```text
κ = bᵀ A⁻¹ b − γ,          Q = A / κ
```

方程就变成

```text
Δᵀ A Δ = κ      ⇔      Δᵀ Q Δ = 1
```

和 5.9 节的 `(r − c)ᵀ Σ⁻¹ (r − c) = 1` 对比，`μ` 就是椭圆中心 `c`（等于 `means2d`），`Q = Σ⁻¹`。

一维的类比：`x² − 6x + 5 = 0` 配方得 `(x − 3)² = 4`，3 是中心，4 是右边的常数。

`isect_tiles.cu` 的 `cb_derive_q_from_ray_transform` 正是这么做的：先由 `M` 算出对称矩阵 `S` 的 6 个独立元素，再按伴随矩阵的公式得到 `c00`…`c22`（即 `A`、`b`、`γ` 的元素），然后计算 `μ`、`κ`（代码中的 `k`）和 `Q`（代码中的 `q00`、`q01`、`q11`）。

---

## 6. Tile 求交、排序与 Compact Box

### 6.1 粗选与排序（`isect_tiles`）

对每个 `radii > 0` 的 (相机, splat)：

1. 用 `[means2d ± radius]` 换算出 tile 范围 `[tile_min, tile_max)`。
2. 对范围内的每个 tile 生成一个 64 位的排序键。记 `camera_id` 为相机编号，`tile_id` 为 tile 在图像中的编号（按行展开），`tile_n_bits` 为表示 `tile_id` 需要的位数，键是

   ```text
   isect_id = camera_id << (32 + tile_n_bits)  |  tile_id << 32  |  depth 的 float32 位模式
   ```

   这里的 depth 是 splat 的中心深度 `depths`。深度为正数时，float32 的位模式按整数比较的顺序与按数值比较相同。
3. 把所有键排序以后，同一相机、同一 tile 的条目排在一起，并按 **splat 中心深度** `depths = mean_c.z` 从近到远排列。`flatten_ids` 记录排序后每个条目对应 `[C·N]`（或 `[nnz]`）中的哪个下标；`isect_offset_encode` 给出每个 tile 在列表中的起点。

注意：排序用的是每个 splat 唯一的中心深度，而不是每个像素各自的交点深度，所以同一个 tile 内所有像素的混合顺序相同。

### 6.2 Compact Box（`compact_box=True`）

在粗选的正方形范围内，再去掉椭圆碰不到的 tile。

- **阈值**：像素被保留需要 `opacity · exp(−ρ²/2) ≥ 1/255`，即 `ρ² ≤ 2 ln(255 · opacity)`。代码用

  ```text
  tau2 = compact_box_mult · 2 · ln(255 · opacity)      （或者用全局的 compact_box_tau2）
  ```

  `tau2 ≤ 0` 表示 opacity < 1/255，这个 splat 在任何像素都不可见，整个跳过。
- **椭圆**：`cb_derive_q_from_ray_transform` 按 5.10 节求出中心 `μ` 和 `Q = Σ⁻¹`，保留区域是 `(r − μ)ᵀ Q (r − μ) ≤ tau2`。如果推导中的分母接近 0（`|S_22|`、`|det A|` 或 `|κ|` 不超过 `1e-12`），或者 `Q` 不正定，就退回粗选的正方形范围。
- **实现**：`compact_box_impl="rect_min"` 对每个 tile 求二次型在矩形上的最小值（`tile_intersects_cb`）；`"sweep"`（默认）按行或按列扫描，直接求出每一条带覆盖的 tile 区间（`isect_tiles.cu` 中的 `cb_emit_or_count_sweep`）。
- **两处近似**：和 5.8 节一样，把 1σ 椭圆绕中心放大 `sqrt(tau2)` 倍，只是 `sqrt(tau2)`σ 圆投影的近似；另外它没有考虑光栅化中的屏幕空间低通项（7.2 节）。

---

## 7. 光栅化前向

`rasterize_to_pixels_2dgs` 的 CUDA kernel 按 tile 组织：每个 (相机, tile) 一个 block，block 里每个线程负责一个像素。这个 tile 的 splat 列表按批读进共享内存（`flatten_ids` 下标、`means2d` 和 opacity、`M_u`、`M_v`、`M_w`），每个线程再从近到远处理这些 splat。

### 7.1 像素射线与 splat 平面的交点

像素中心 `(px, py)` 是两条屏幕直线 `x = px` 和 `y = py` 的交点。和 5.5 节一样，用 `Mᵀ l` 把它们拉回 splat 平面，得到两个 3 维向量 `h_u`、`h_v`：

```text
x = px  即  l = (−1, 0, px)ᵀ      →      h_u = Mᵀ l = px·M_wᵀ − M_uᵀ
y = py  即  l = (0, −1, py)ᵀ      →      h_v = Mᵀ l = py·M_wᵀ − M_vᵀ
```

含义：`h_uᵀ q = px·(M_w · q) − M_u · q = px·z − x·z`，它等于 0 当且仅当 `q` 投影后的 x 坐标恰好是 `px`。`h_v` 同理。

要找的点 `q` 同时满足 `h_uᵀ q = 0` 和 `h_vᵀ q = 0`，也就是同时垂直于 `h_u` 和 `h_v`，所以它和两者的叉积 `ζ` 平行。记

```text
ζ = h_u × h_v                        （代码中的 ray_cross）
s = (ζ.x / ζ.z,  ζ.y / ζ.z)          像素射线与 splat 平面的交点 (u, v)
```

`ζ.z = 0` 表示射线与 splat 平面平行，跳过这个 splat。

这和 `q ∝ M⁻¹ p`（`p = (px, py, 1)ᵀ`）是一回事：展开 `h_u × h_v` 时 `M_w × M_w = 0`，结果是 `px·(M_v × M_w) + py·(M_w × M_u) + (M_u × M_v)`。以这三个叉积为列的矩阵正是 `M` 的伴随矩阵 `adj(M)`，而 `adj(M) = det(M) · M⁻¹`，所以 `ζ = adj(M) · p ∝ M⁻¹ p`。叉积相当于不显式求逆、直接算 `M⁻¹ p`。

可以看到，5.5 节和这里用的是同一个操作：**屏幕直线 `l` 拉回 splat 平面就是 `Mᵀ l`**。包围盒用它判断切线，光栅化用它求交点。

### 7.2 权重与 alpha（`raster_alpha_2dgs.cuh` 的 `surfel_alpha`）

```text
ρ²_3d = s.x² + s.y²                                    交点到 splat 中心的距离²（σ 单位）
Δp    = (px, py) − means2d                             像素到椭圆中心的偏移（像素单位）
ρ²_2d = FILTER_INV_SQUARE · |Δp|²                      屏幕空间低通项，FILTER_INV_SQUARE = 2
η     = 0.5 · min(ρ²_3d, ρ²_2d)
w     = exp(−η)                                        高斯权重
alpha = min(0.999, opacity · w)
```

`η < 0` 或 `alpha < 1/255` 时跳过。代码里 `ρ²_3d`、`ρ²_2d`、`η` 分别叫 `gauss_weight_3d`、`gauss_weight_2d`、`sigma`。

取 `min` 相当于权重取 `max(exp(−|s|²/2), exp(−|Δp|²))`：在 `means2d` 附近，即使 splat 很小或几乎侧对相机，也至少有一个标准差约 0.7 像素的二维高斯，起抗锯齿作用。

### 7.3 混合（`surfel_blend`）

按排好的顺序从近到远。`color_i`、`n_i` 是第 i 个 splat 的颜色和（相机系）法向，`T_i` 是混合它之前的透射率，`pix_out`、`normal_out` 是这个像素的累加结果（代码中同名）：

```text
vis_i    = T_i · alpha_i
T_{i+1}  = T_i · (1 − alpha_i),       T_0 = 1
pix_out    += vis_i · color_i
normal_out += vis_i · n_i
如果 T_{i+1} ≤ 1e-4：不混合这个 splat，像素结束
T_final 是最后一个被混合的 splat 之后的透射率

render_alphas = 1 − T_final
render_colors = pix_out + T_final · background      （有 backgrounds 时）
```

`render_normals` 是 splat 法向的加权和，没有归一化，长度不超过 alpha。

### 7.4 深度、中位深度与 distortion

深度模式（`"D"`、`"ED"`、`"RGB+D"`、`"RGB+ED"`）下，`rasterization_2dgs` 把 `depths`（每个 splat 的中心深度 `mean_c.z`，记作 `z_i`）拼到 `colors` 的最后一个通道。于是：

- **`"D"`**：最后一个通道是 `Σ vis_i · z_i`。**`"ED"`**：再除以 `render_alphas`（`clamp(min=1e-10)`）。
- **`render_median`**：混合某个 splat 时，如果它**之前**的透射率 `T_i > 0.5`，就把中位深度更新为它的 `z_i`。最终结果是使累计不透明度越过 0.5 的那个 splat 的深度；如果始终没有越过，就是最后一个被混合的 splat 的深度。
- **`render_distort`**（Mip-NeRF 360 的 distortion，nerfacc 的写法）：

  ```text
  distort += 2 · ( vis_i · z_i · (1 − T_i)  −  vis_i · Σ_{j<i} vis_j · z_j )
  ```

  因为 `Σ_{j<i} vis_j = 1 − T_i`，并且 splat 按深度排好了序，累加的结果就是 `Σ_{i,j} vis_i · vis_j · |z_i − z_j|`。

注意：

- 这里每个 splat 只有一个深度，即它的中心深度，不是像素射线与 splat 的交点深度。交点在相机系的深度是 `M_w · (s.x, s.y, 1)`，当前代码没有用到。
- `render_median` 和 `render_distort` 总是读 `colors` 的**最后一个通道**，只有在深度模式下才有意义。

### 7.5 subtile 前向（`rasterize_forward="subtile"`）

要求 `tile_size=16`。每个 splat 读进共享内存时，顺便算出它可能影响 tile 中的哪些 8×4 子块：把子块的四个角映射到 `(u, v)`，看映射后的四边形是否进入半径 `sqrt(2 ln(255 · opacity))` 的圆（6.2 节的阈值），再检查低通项能否够到这个子块。每个 warp 只处理会影响自己子块的 splat。被跳过的 splat 在该子块的每个像素上 alpha 都低于阈值，所以输出和 `"pixel"` kernel 完全相同。

### 7.6 tile 掩码（`masks`）

`rasterize_to_pixels_2dgs(masks=...)` 中值为 False 的 tile 不做混合，直接输出空像素的值：背景色（没有 backgrounds 时为 0）、alpha 0、法向 0、distortion 0、中位深度 0。

---

## 8. 反向传播

下面用 `v_X` 表示 `dL/dX`。

### 8.1 光栅化反向（`rasterize_to_pixels_2dgs_bwd.cu`）

**从后往前回放**：每个像素从 `T_final = 1 − render_alphas` 出发，只处理排序列表中 `last_ids` 及之前的条目，从远到近，用 `T_i = T_{i+1} / (1 − alpha_i)` 恢复每个 splat 之前的透射率（`T_i`、`vis_i` 的定义见 7.3 节）。回放时累加两个量，记录已经处理过的、更远的 splat 的贡献：

```text
buffer   = Σ_{j>i} vis_j · color_j
buffer_n = Σ_{j>i} vis_j · n_j
```

**颜色和 alpha**。记 `v_color`、`v_alpha_out`、`v_normal_out` 为这个像素的 `render_colors`、`render_alphas`、`render_normals` 收到的梯度，`k` 遍历颜色通道（法向那一项遍历 3 个分量）：

```text
v_color_i = vis_i · v_color
v_n_i     = vis_i · v_normal_out
v_alpha_i = Σ_k ( color_i[k] · T_i − buffer[k] / (1 − alpha_i) ) · v_color[k]
          + Σ_k ( n_i[k] · T_i − buffer_n[k] / (1 − alpha_i) ) · v_normal_out[k]
          + T_final / (1 − alpha_i) · v_alpha_out
          − T_final / (1 − alpha_i) · Σ_k background[k] · v_color[k]       （有 backgrounds 时）
          + distortion 项
```

distortion 项要先引入几个额外的累加量，形式较繁，本文从略，见 `rasterize_to_pixels_2dgs_bwd.cu` 中处理 `v_render_distort` 的一段。

`alpha_i` 没有被 0.999 截断时：`v_opacity = w · v_alpha_i`，`v_w = opacity · v_alpha_i`（`w` 是 7.2 节的高斯权重）。

**几何**：取决于前向的 `min` 选中了哪一项。

- `ρ²_3d ≤ ρ²_2d`（用了交点）：梯度经 `s → ζ → h_u, h_v → M_u, M_v, M_w` 传给射线变换（`s`、`ζ`、`h_u`、`h_v` 的定义见 7.1 节）：

  ```text
  v_s   = −w · s · v_w
  v_ζ   = ( v_s.x / ζ.z,  v_s.y / ζ.z,  −(v_s.x · s.x + v_s.y · s.y) / ζ.z )
  v_h_u = h_v × v_ζ,        v_h_v = v_ζ × h_u                          （叉积的 VJP）
  v_M_u = −v_h_u,   v_M_v = −v_h_v,   v_M_w = px · v_h_u + py · v_h_v
  ```

- `ρ²_3d > ρ²_2d`（用了低通项）：梯度只传给 `means2d`：

  ```text
  v_means2d = v_w · (−w) · FILTER_INV_SQUARE · (means2d − (px, py))
  ```

  所以光栅化传给 `means2d` 的梯度**只来自低通项**；`absgrad=True` 时的 `means2d.absgrad` 也一样。

**汇总**。每个像素算出的 `v_M_u`、`v_M_v`、`v_M_w` 对所有像素累加，作为每个 splat 的 3×3 梯度矩阵的三行输出，即代码中光栅化返回的 `v_ray_transforms`。下文把它记作 **`v_M_rast`**。

**其他**：中位深度的梯度加到中位 splat 颜色的最后一个通道（深度）上；distortion 的梯度同时作用于 alpha 和深度通道；background 的梯度在 Python 里计算（`Σ v_color · (1 − alpha)`）。每个 splat 的梯度先在 warp 内求和，再用 `atomicAdd` 写回。浮点加法的顺序每次运行都可能不同，所以梯度在约 1e-6 的相对量级上不能逐位复现。

### 8.2 致密化梯度 `gradient_2dgs`

由 4.1 节，splat 中心点的投影是 `(x_c', y_c') = (M[0][2] / M[2][2], M[1][2] / M[2][2])`。记 `z = M[2][2]`，则 `M` 的第三列是 `K · mean_c = (x_c'·z, y_c'·z, z)`。保持 `z` 不变时 `∂x_c' / ∂M[0][2] = 1/z`，所以 `dL/dx_c' = v_M_rast[0][2] · z`，y 方向同理。gsplat 把这两个量作为致密化梯度：

```text
v_densify = ( v_M_rast[0][2],  v_M_rast[1][2] ) · M[2][2]
```

也就是说，`v_densify` 是 **splat 中心点投影位置** 在屏幕上的梯度，汇总了所有 tile 经射线变换传回的贡献。

它借助 `rasterization_2dgs` 里一个形状和 `means2d` 相同的占位张量 `densify` 返回，存在 `meta["gradient_2dgs"].grad` 中。`simple_trainer_2dgs.py` 用 `DefaultStrategy(key_for_gradient="gradient_2dgs")` 拿它做致密化，因为 `means2d` 的梯度只来自低通项（8.1 节），不适合作为致密化的依据。

### 8.3 投影反向（`2dgs.cuh` 的 `surfel_center_vjp` 和 `ray_transforms_vjp`）

`means2d` 和 `depths` 由 `M` 算出（4.4 节），所以它们的梯度先换算成对 `M` 的梯度（第 1、2 步，`_SurfelCenters2DGS` 调用 `surfel_centers_bwd_2dgs`），autograd 再把它和 8.1 节的 `v_M_rast` 相加，得到返回的 `ray_transforms` 收到的总梯度 `v_M`。投影反向（第 3 步，`fully_fused_projection_bwd_2dgs`）拿到的就是这个总和，再把它和 `normals` 的梯度 `v_normal` 链式传回 splat 参数。

1. **深度**：`depths = M[2][2]`，所以 `v_M[2][2] += v_depth`。
2. **means2d**：由 5.2、5.3 节，`means2d = (S_02 / S_22, S_12 / S_22)`，其中 `S_ij = M_i C M_jᵀ = Σ_k d_k · M_i[k] · M_j[k]`。对它关于 `M_u`、`M_v`、`M_w` 求导，加到 `v_M` 上。`M_w` 同时出现在 `S_02`（或 `S_12`）和 `S_22` 中：

   ```text
   ∂(S_02 / S_22) / ∂M_w[k] = d_k · ( M_u[k] / S_22 − 2 · S_02 · M_w[k] / S_22² )
   ```

   （提交 `3131b22` 修正了这里：之前在 `S_02` 处只保留了 `M_u[k] · M_w[k]` 一项，对倾斜的 splat 误差约 10%。）
3. **链式法则回到 splat 参数**：由 4.1 节，`M = K · uv_to_cam`，`uv_to_cam = [R s_u t_u | R s_v t_v | R p_k + t]`。先得到 `uv_to_cam` 的梯度，再把它的三列转回世界系，记作 `g₀`、`g₁`、`g₂`（代码中这个矩阵叫 `v_RS`）：

   ```text
   v_uv_to_cam   = Kᵀ · v_M
   [g₀ | g₁ | g₂] = Rᵀ · v_uv_to_cam
   ```

   `g₀`、`g₁`、`g₂` 分别是 `s_u t_u`、`s_v t_v`、`p_k` 的梯度（世界系）。再由 `R_splat = [t_u | t_v | t_w]`（第 2 节）：

   ```text
   v_means  += g₂
   v_s_u     = g₀ · t_u,       v_s_v = g₁ · t_v
   v_R_splat = [ s_u · g₀  |  s_v · g₁  |  ±Rᵀ · v_normal ]
             → quat_to_rotmat_vjp → v_quat
   ```

   法向的符号沿用前向的翻转。`scales[2]` 不参与计算，梯度为 0。

### 8.4 相机梯度（`viewmats`、`Ks`）

先定义 4×3 矩阵

```text
P_h = [[s_u t_u,  s_v t_v,  p_k],
       [0,        0,        1  ]]
```

它把 `(u, v, 1)ᵀ` 映到 splat 点的世界系齐次坐标 `(P(u, v), 1)ᵀ`（第 3 节）。于是 `uv_to_cam = [R | t] · P_h`，`M = K · [R | t] · P_h`。下面的 `v_M` 指 8.3 节累加完成后的结果。

- **viewmats**（`_v_viewmats_2dgs_unpacked`）：`v_[R | t] = Kᵀ · v_M · P_hᵀ`，再加上 CUDA 里直接算出的法向项（法向 `R t_w` 对 `R` 的梯度）。
- **Ks**（`_grad_K_2dgs_*`）：记 `uv_to_cam[i]`、`v_M[i]` 为第 i 行。由 `uv_to_cam = K⁻¹ M`，`M` 的第 0 行是 `fx · uv_to_cam[0] + cx · uv_to_cam[2]`，第 1 行是 `fy · uv_to_cam[1] + cy · uv_to_cam[2]`，所以（`·` 是点积）

  ```text
  v_fx = uv_to_cam[0] · v_M[0],        v_cx = uv_to_cam[2] · v_M[0]
  v_fy = uv_to_cam[1] · v_M[1],        v_cy = uv_to_cam[2] · v_M[1]
  ```

  只对 `radii > 0` 的条目求和。具体实现由环境变量 `GSPLAT_GRAD_K_2DGS_IMPL` 选择：`reference`、`direct` 或 `visible_single_camera`（默认），测试保证它们和 `reference` 一致。
- **packed 模式**同样用 8.3 节的总梯度 `v_M`，但 `viewmats` 的梯度没有法向项（docstring 里有警告）。
- 两种模式都会把相机梯度中的 NaN 和 Inf 置为 0。

---

## 9. Python 接口速查

### 9.1 `rasterization_2dgs` 的主要参数

| 参数 | 说明 |
|---|---|
| `means [N, 3]`、`quats [N, 4]`、`scales [N, 3]`、`opacities [N]` | splat 参数；四元数是 wxyz，不必归一化；`scales[:, 2]` 不使用 |
| `colors` | `[N, D]`、`[C, N, D]`，或配合 `sh_degree` 使用的 `[N, K, 3]` 球谐系数 |
| `viewmats [C, 4, 4]`、`Ks [C, 3, 3]` | world-to-camera 矩阵；内参只用 fx、fy、cx、cy |
| `near_plane`、`far_plane`、`radius_clip` | 按中心深度和像素半径剔除 |
| `eps2d` | 兼容参数，2DGS 不使用 |
| `packed`、`sparse_grad` | packed 模式只保存可见的 (相机, splat) 对 |
| `tile_size` | 默认 16；`rasterize_forward="subtile"` 要求 16 |
| `compact_box`、`compact_box_mult`、`compact_box_tau2`、`compact_box_impl` | 见 6.2 节 |
| `backgrounds [C, D]` | 背景色 |
| `render_mode` | `"RGB"`、`"D"`、`"ED"`、`"RGB+D"`、`"RGB+ED"` |
| `distloss` | 只检查 `render_mode` 是深度模式；`render_distort` 总会被计算 |
| `depth_mode` | 计算 `surf_normals` 用哪个深度：`"expected"`（渲染出的深度通道）或 `"median"`（`render_median`） |
| `normals_coordinate` | `render_normals` 和 `surf_normals` 的坐标系：`"world"`（默认）或 `"camera"` |
| `absgrad` | 给 `meta["means2d"]` 加上 `.absgrad` |
| `rasterize_forward` | `"pixel"`（默认）或 `"subtile"`，输出相同 |

### 9.2 返回值

| 返回值 | 形状 | 说明 |
|---|---|---|
| `render_colors` | `[C, H, W, X]` | `"RGB"`：X = D；`"D"`、`"ED"`：X = 1；`"RGB+D"`、`"RGB+ED"`：X = D + 1，最后一个通道是深度 |
| `render_alphas` | `[C, H, W, 1]` | |
| `render_normals` | `[C, H, W, 3]` | splat 法向的加权和，未归一化 |
| `surf_normals` | `[C, H, W, 3]`；C = 1 时为 `[H, W, 3]` | 只在 `"RGB+D"`、`"RGB+ED"` 下计算，否则为 None。由 `depth_to_normal` 得到：把深度图反投影成 3D 点，用相邻像素的中心差分做叉积；最外一圈像素为 0 |
| `render_distort` | `[C, H, W, 1]` | 见 7.4 节 |
| `render_median` | `[C, H, W, 1]` | 见 7.4 节 |
| `meta` | dict | `radii`、`means2d`、`depths`、`ray_transforms`、`normals`、`isect_ids`、`flatten_ids`、`isect_offsets`、`tiles_per_gauss`、`gradient_2dgs` 等 |

### 9.3 训练中的用法（`examples/simple_trainer_2dgs.py`）

- **法向一致性损失**：`1 − Σ(render_normals · surf_normals · render_alphas.detach())`，求和沿法向的三个分量，从 `normal_start_iter` 开始启用。
- **distortion 损失**：`render_distort.mean()`，从 `dist_start_iter` 开始启用。
- **致密化**：`DefaultStrategy` 使用 `meta["gradient_2dgs"]`（8.2 节）。

### 9.4 其他函数

| 函数 | 作用 |
|---|---|
| `fully_fused_projection_2dgs` | 投影（第 4、5 节） |
| `rasterize_to_pixels_2dgs` | 光栅化（第 7 节），可以传 `masks` |
| `rasterize_to_indices_in_range_2dgs` | 按批光栅化，但只返回参与混合的 (splat, 像素, 相机) 下标；可以配合纯 PyTorch 的 `accumulate_2dgs`（依赖 nerfacc）重现混合 |
| `projected_surfel_radii` | 用局部线性近似估计长轴半径（5.9 节） |
| `rasterization_2dgs_inria_wrapper` | 调用外部的 `diff_surfel_rasterization`（原论文的实现），用于对比 |

---

## 10. 已知限制与注意事项

以下描述的是提交 `71c5908` 时的代码。

1. **深度用的是 splat 中心深度**：排序、`"D"`/`"ED"`、中位深度和 distortion 都用每个 splat 的 `mean_c.z`，不是像素的交点深度（7.4 节）。
2. **`means2d` 是椭圆中心**，不是 splat 中心点的投影（5.7 节）。低通项以它为中心，而致密化梯度对应的是中心点的投影（8.2 节）。
3. **`S_22 > 0` 的 splat 没有被剔除**（5.6 节）。
4. **tile 覆盖范围是近似的**（5.8 节）：3σ 范围由 1σ 椭圆放大得到，并且在 3σ 处截断。
5. **`"RGB+D"`、`"RGB+ED"` 目前必须传 `backgrounds`**：`rendering.py` 里直接执行 `torch.cat((backgrounds, ...))`，`backgrounds=None` 时会报 `TypeError`。
6. **中位深度和 distortion 读的是最后一个颜色通道**：只在深度模式下有意义。另外，如果 `D + 1` 不是支持的通道数（1、2、3、4、8、16、…、512），`rasterize_to_pixels_2dgs` 会在深度通道**之后**补上未初始化的通道（`torch.empty`），这时“最后一个通道”就不再是深度。
7. **非 packed 模式下，被剔除条目的 `ray_transforms`、`normals` 是未初始化的**，`means2d`、`depths` 为 0（4.4 节）。
8. **packed 模式下 `viewmats` 的梯度缺法向项**（8.4 节）。
9. **`absgrad` 只作用于 `means2d`**，而 `means2d` 的梯度只来自低通项；`gradient_2dgs` 没有 `.absgrad`。
10. **`K` 的 skew 被忽略**（4.2 节）。
11. **梯度不能逐位复现**（`atomicAdd`，8.1 节）。

截至 `71c5908`，有两个尚未合并的 PR 与上面的条目相关：#37（交点深度，对应第 1 条）和 #38（tile 覆盖范围，对应第 4 条）。

---

## 附录 A：GLM 列主序小抄

表中的 `A`、`B`、`m`、`M` 表示任意 `mat3`，`v` 表示任意 `vec3`，和正文中的同名记号无关。

| 写法 | GLM 中的含义 |
|---|---|
| `mat3(a, b, c,  d, e, f,  g, h, i)` | 按**列**填：第 0 列是 `(a, b, c)` |
| `m[i]`、`m[i][j]` | `m[i]` 是**第 i 列**；`m[i][j]` 是第 i 列第 j 行 |
| `A * B`、`A * v` | 标准的矩阵乘法、矩阵乘向量 |
| `vec3 * vec3` | **逐元素相乘**（点积要用 `glm::dot`） |
| `v * M` | 等于 `glm::transpose(M) * v`，即把 `v` 当成行向量 |
| `glm::row(m, i)`、`glm::column(m, i)` | 取第 i 行、第 i 列（`#include <glm/gtc/matrix_access.hpp>`） |

一句话：**乘法和纸上完全一样，只有“构造”和“取下标”是按列的。** 把一个 row-major 的数组（PyTorch 张量、`Ks`、`viewmats`）原样塞进 `mat3` 的构造函数，得到的是它的转置。

2DGS 代码的做法：

- 读入时立刻变成数学上的矩阵：`K = glm::transpose(mat3(按行写出的 K))`；`R` 则在构造时显式按列列出 `viewmats` 的元素。反向里从 row-major 缓冲区读入的 `_v_ray_transforms` 也会先 `glm::transpose`。
- 取行用 `glm::row`，不靠 `m[i]` 去推。
- 写回 row-major 输出时逐行写：`ray_transforms[idx * 9 + 0..2] = M_u`，依此类推。

拿不准时的自检：`A * vec3(1, 0, 0)` 一定等于 `A` 的第 0 列。

---

## 附录 B：与 2DGS 论文记号对照

正文没有使用论文中的 `W`、`H`。读论文时可以这样对应：

- 论文的 `H`（4×4）把 `(u, v, 1, 1)` 变到世界系齐次坐标，`H = [[s_u t_u, s_v t_v, 0, p_k], [0, 0, 0, 1]]`；`W`（4×4）是世界系到屏幕的变换。
- `(u, v, 1, 1)` 的第三个分量只和 `H` 的零列相乘，可以去掉；屏幕齐次坐标里重复的那个 z 也可以去掉。这样 `W H` 就化简成本文的 3×3 射线变换 `M = K · [R | t] · P_h`，其中 `P_h` 就是 `H` 去掉零列后剩下的 4×3 矩阵（8.4 节）。
- 论文用两个平面 `h_x = (−1, 0, 0, x)`、`h_y = (0, −1, 0, y)` 表示像素，并把它们变换到 splat 的局部坐标。对应本文 7.1 节的 `h_u = Mᵀ (−1, 0, px)` 和 `h_v = Mᵀ (0, −1, py)`。注意：点按 `p = M q` 变换时，平面（直线）按 `Mᵀ` 变换，用的是转置，而不是逆矩阵。
- 论文里用 `h_u`、`h_v` 的分量写出的 `u(x)`、`v(x)` 公式，就是叉积 `ζ = h_u × h_v` 的 `ζ.x / ζ.z` 和 `ζ.y / ζ.z`。

---

## 附录 C：自己动手验证

下面用 5.7 节的倾斜例子验证第 5 节的公式：沿 1σ 圆采样，投影到屏幕，再和 `S` 算出的中心、半宽、半轴对比。只需要 PyTorch，在 CPU 上运行即可。

```python
import math
import torch

# 5.7 节的倾斜例子：K = I，M 的三行依次是 M_u, M_v, M_w
M = torch.tensor([[0.5, 0.0, 0.0],
                  [0.0, 1.0, 0.0],
                  [math.sin(math.pi / 3), 0.0, 2.0]], dtype=torch.float64)
d = torch.tensor([1.0, 1.0, -1.0], dtype=torch.float64)
S = M @ torch.diag(d) @ M.T                          # 对偶二次曲线 S = M C M^T

c = S[:2, 2] / S[2, 2]                               # 椭圆中心 (S_02, S_12) / S_22
Sigma = torch.outer(c, c) - S[:2, :2] / S[2, 2]      # 屏幕“协方差”，对角线就是 half_extend

# 沿 1σ 圆 (cos θ, sin θ) 采样，投影到屏幕
th = torch.linspace(0, 2 * math.pi, 100001, dtype=torch.float64)
p = M @ torch.stack([th.cos(), th.sin(), torch.ones_like(th)])
xy = (p[:2] / p[2]).T
lo, hi = xy.min(0).values, xy.max(0).values
r = (xy - c).norm(dim=1)

print("中心      ", c.tolist(), ((lo + hi) / 2).tolist())
print("半宽²     ", torch.diagonal(Sigma).tolist(), (((hi - lo) / 2) ** 2).tolist())
print("半短/长轴 ", torch.linalg.eigvalsh(Sigma).sqrt().tolist(), [r.min().item(), r.max().item()])
print("中心点投影", (M[:2, 2] / M[2, 2]).tolist())
```

每行前后两组数应当一致（采样误差约 1e-9）；最后一行是中心点的投影 `(0, 0)`，和椭圆中心 `(−0.133, 0)` 不同。
