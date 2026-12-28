# osgb2gs — OSGB 航测模型转高斯泼溅工具

把无人机倾斜摄影的 OSGB 模型（ContextCapture / Smart3D 等产出的 PagedLOD 瓦片数据）
转换成 3D 高斯泼溅（3D Gaussian Splatting）的 **.ply** 和 **.sog** 文件，
并内置一个高斯模型查看器。最终形态是 Windows 桌面工具（`app.py`，tkinter 中文界面）。

## 转换管线

```
OSGB 数据集 (Production 文件夹)
  │  ① 扫描全部 .osgb，构建 PagedLOD 引用图，只取最细层 (leaf) 瓦片
  │     （中间层是同一表面的粗版本，全部采样会叠出多层重影）
  ▼
最细层 .osgb 瓦片
  │  ② 纯 Python 解析 .osgb（osgb_reader.py，默认后端，无需 osgconv）：
  │     顶点 / UV / 法线 / 索引 / 内嵌 JPEG·PNG 纹理 / 节点变换直接读出；
  │     --backend osgconv 为可选回退（osgconv 转 OBJ + 工具提取内嵌纹理）
  ▼
带纹理三角网格
  │  ③ 表面面积加权分层采样（Halton 低差异序列，确定性可复现）
  │     每个采样点：位置在表面上、颜色双线性采样自纹理、
  │     朝向贴合表面切平面（UV 导数切向 + 法线）、薄盘状各向异性尺度
  ▼
标准 3DGS 二进制 .ply ──④ @playcanvas/splat-transform──▶ .sog
  │                                                        （体积约为 PLY 的 1/20）
  └── sidecar .json（SRS / 坐标偏移 / 包围盒 / 高斯数 / 有效间距）
```

坐标处理：默认保持源坐标（航测 Z-up）。真实样例确认 ContextCapture 的 OSGB
几何坐标本身已是相对 `metadata.xml` 中 `SRSOrigin` 的本地坐标
（样例中 x≈2300、y≈-4050，SRSOrigin 为 583617, 3543582），**不能再减一遍**；
工具按包围盒量级自动判定：几何是本地坐标就不减，是绝对投影坐标才减。
`SRSOrigin` 写入 PLY 头注释和 sidecar JSON，
**真实坐标 = PLY 坐标 + origin_offset**。可选 `--y-up` 输出 Y-up。

## 输入怎么选（自动识别层级）

ContextCapture 的 Production 文件夹长这样，**直接选 Production 文件夹就行**：

```
D:\航测数据\Production_1\      ← 选这一层（推荐）
  metadata.xml
  Data\
    Tile_+000_+000\
      Tile_+000_+000.osgb
      Tile_+000_+000_L19_00000.osgb
      ...
    Tile_+001_+000\
      ...
```

以下选法都自动识别：

| 你选的 | 工具行为 |
|---|---|
| `Production_1` 文件夹 | 找到其下 `metadata.xml` + `Data/Tile_*/*.osgb`，转整个数据集 |
| `Production_1\Data` 文件夹 | 同上，`metadata.xml` 自动向上一级找 |
| 单个 `Tile_+000_+000` 文件夹 | 只转这一个瓦片（适合先小范围试效果），坐标偏移仍正确 |
| `metadata.xml` 文件 | 以其所在目录为数据集根目录 |
| Production 的上一层目录 | 向下找到 `metadata.xml` 并以其所在目录为根 |
| 单个 `.osgb` 文件 | 只转该文件（向上找 `metadata.xml` 取坐标偏移） |
| 带纹理 `.obj`（+`.mtl`） | 直接采样转换（测试 / 中间格式用） |

## Windows 使用

### 方式一：打包好的 exe（最终交付形态）

在 Windows 上运行一次 `build_windows.bat` 即得到 `dist\osgb2gs\osgb2gs.exe`，
双击打开中文界面：选 Production 文件夹 → 设输出目录和采样间距 →
勾选 `.ply`/`.sog` → 开始转换 → 完成后点「查看高斯模型」在浏览器里看效果。

打包前准备（脚本头部也有说明）：

1. 安装 Python 3.10+（勾选 Add to PATH）；
2. **不需要 osgconv**：OSGB 默认由纯 Python 解析器 `osgb_reader.py` 读取，
   PyInstaller 会把 `app.py` / `osgb2gs.py` / `osgb_reader.py` 一起打包。
   只有想用 osgconv 回退后端时，才需把 osgconv.exe 及依赖 DLL/插件
   放到 `bin\` 下（可选）；
3. `.sog` 转换目前仍依赖 `@playcanvas/splat-transform`，二选一：
   - 目标机器装 Node.js，并在程序目录执行 `npm install`；或
   - 把 splat-transform 打包成独立 exe 放到 `bin\splat-transform.exe`
     （如用 Node SEA / pkg），程序会自动找到它，用户无需装 Node。

> 说明：本工具在 Linux 环境开发验证，**无法在此产出可运行的 Windows .exe**。
> 交付的是可一键打包的源码 + 已验证的转换核心；最终 .exe 需在 Windows 上
> 运行 `build_windows.bat` 生成并实机验证（GUI、打包、SOG 依赖）。
>
> 关于把 splat-transform 一并打包进 exe 的评估：splat-transform 是 Node
> 程序（依赖 PlayCanvas 与 WebP 编码等），不能直接被 PyInstaller 吞进
> Python exe；可行方案是 (a) 用 Node SEA / pkg 把它打成
> `bin\splat-transform.exe` 随工具分发（程序已支持自动查找，体积约
> 增加数十 MB，需在 Windows 上构建并验证）；(b) 随包分发便携 Node +
> `node_modules`（体积更大）；(c) 长期用纯 Python 重写 SOG 编码
> （工作量大、需与 PlayCanvas 格式逐项对齐）。当前采用 (a) 的接口预留，
> 未在 Windows 实机构建验证。只输出 .ply 时完全不需要 Node。

### 方式二：开发版直接运行

```bat
pip install numpy Pillow
npm install            :: .sog 转换需要（装 @playcanvas/splat-transform）
双击 启动工具.bat       :: 或 python app.py
```

## 命令行用法

```bash
# 转整个数据集，同时出 .ply 和 .sog（间距 5cm）
python osgb2gs.py "D:\航测数据\Production_1" -o out\model.ply --spacing 0.05 --sog

# 先只扫描：确认最细层瓦片数和坐标偏移，不转换
python osgb2gs.py "D:\航测数据\Production_1" --scan-only

# 只转一个瓦片试效果
python osgb2gs.py "D:\航测数据\Production_1\Data\Tile_+000_+000" -o tile.ply --sog

# 纯解析是默认后端；只有纯解析不支持某文件时才用 osgconv 回退
python osgb2gs.py Production_1 --backend osgconv --osgconv bin\osgconv.exe --sog

# 带纹理 OBJ 直接转
python osgb2gs.py model.obj -o model.ply --spacing 0.1 --sog
```

主要参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--spacing` | 0.05 | 采样间距（米）。越小越接近原模型，文件越大 |
| `--max-gaussians` | 3000000 | 高斯数上限，超过自动放宽间距并提示（0=不限） |
| `--sog` | 关 | 同时输出 .sog |
| `--y-up` | 关 | 输出 Y-up 坐标；默认保持航测 Z-up |
| `--backend` | pure | OSGB 读取后端：pure=纯 Python 解析（默认）；osgconv=回退 |
| `--osgconv` | 自动找 | osgconv 路径（仅回退时用，程序目录 `bin/` → PATH） |
| `--overlap` | 0.65 | 切向 sigma = 间距 × overlap |
| `--opacity` | 0.99 | 高斯不透明度 |
| `--uv-wrap` | clamp | 纹理 UV 越界处理；图集用 clamp，平铺纹理用 repeat |
| `--scan-only` | 关 | 只报告瓦片扫描结果 |
| `--min-z` | 不裁 | 丢弃质心 z 低于此值（本地坐标）的三角形，裁瓦片裙边 |

## 查看器

- GUI 里点「查看高斯模型」：自动启动本地服务并在浏览器打开 `viewer.html`，
  自动加载刚生成的 .sog/.ply；
- 也可以单独打开 `viewer.html`，把 `.ply`/`.sog` 拖进窗口（需联网加载 PlayCanvas CDN）；
- 支持拖拽/文件选择、轨道旋转/缩放/平移、按包围盒自动构图、重置视角；
- Z-up 开关：osgb2gs 输出默认 Z-up，查看器默认勾选并把模型立正；
  若打开的是其它工具的 Y-up 模型（如 COLMAP 训练结果），取消勾选。
  查看器还会读 PLY 头注释自动设置该开关，并显示坐标原点偏移。

## 关于「和 OSGB 模型一致」——诚实说明

高斯泼溅不是网格的另一种编码，而是**对带纹理表面的重采样**。本工具能保证的是：

- **几何一致**：每个高斯中心都落在原模型表面上，坐标系与原模型相同
  （仅减去记录在案的原点偏移，可精确还原）；
- **颜色一致**：颜色直接双线性采样自原模型纹理图，不做风格化或重绘；
- **不重影**：只采样最细层 LOD，不会多层表面叠加。

做不到字面意义的「完全一致」，原因是表示方式本身不同：

- 采样间距决定细节上限：间距 5cm 时，小于约 5cm 的纹理细节和几何起伏会被抹平；
  间距越小越接近原模型，但高斯数按 1/间距² 增长
  （例：10,000 m² 表面，5cm 间距 ≈ 400 万高斯，PLY 约 270MB，SOG 约 15MB）；
- 锐利边缘（屋檐、墙角）和细杆状物（电线、栏杆、树枝）会变软、变粗或断续；
- 每个高斯是薄盘状色块，近距离斜视时表面不如网格光滑；
- 瓦片接缝处若原模型有裙边（skirt）或重叠面，采样后可能出现轻微重叠色块；
- 颜色是漫反射纹理色，没有原模型的光照/阴影烘焙之外的视角相关效果
  （不生成球谐高阶项，f_dc 只有 0 阶）。

经验建议：先用单个 Tile、间距 0.05~0.1m 试一版看效果和文件大小，
再决定全数据集的参数；建筑立面细节要求高时用 0.02~0.03m 并调大 `--max-gaussians`。

## 已验证 / 未验证

### 真实样例验证（2026-12-28，主校区36-38号楼部分数据）

样例：3 个 Tile（Tile_+082_-145 / +083_-145 / +082_-146），163 个 .osgb
（约 19 MB，层级 L16–L23，OSG version 91），`metadata.xml` 为 EPSG:4549、
SRSOrigin 583617, 3543582, 0，纹理内嵌在 .osgb 中。
环境：Ubuntu 24.04；对照用的 osgconv 来自 Ubuntu 包 openscenegraph 3.6.5
（因系统依赖冲突用 `apt-get download` 解包到临时目录运行，未正式安装）。
纯解析后端本身不依赖 osgconv。

- **leaf 判定正确**：163 个文件中判定最细层 68 个（L23 共 59 个 +
  自适应分支提前终止的 L22 共 9 个，含 1 个 62 字节空瓦片自动跳过）；
  引用图无缺失文件，3 个根文件与 3 个 Tile 一一对应。
- **发现并修复两个真实数据问题**：
  1. osgconv 转 OBJ 时只在 .mtl 里引用纹理文件名、**不写出内嵌纹理图**，
     直接采样会全丢颜色。工具已改为从 .osgb 二进制中提取内嵌 JPEG/PNG
     补齐（样例 67 张纹理全部补齐并通过解码验证）；
  2. OSGB 几何坐标已是相对 SRSOrigin 的本地坐标，再减 origin 会整体错位
     几十万米。已改为按包围盒量级自动判定（见上文坐标处理）。
- **转换结果**（67 个有效 leaf，192,585 三角形，总表面积 5,614 m²，
  范围约 56.4×56.4 m，本地坐标 x 2295.8–2352.2、y -4088.2–-4031.8、
  z -14.0–24.4，加回 SRSOrigin 即 EPSG:4549 真实坐标）：

  | 间距 | 高斯数 | PLY | SOG | 耗时（含 SOG） |
  |---|---|---|---|---|
  | 0.10 m | 561,447 | 38.2 MB | 3.43 MB | 纯解析约 6 s（osgconv 路线约 11 s） |
  | 0.05 m | 2,245,790 | 152.7 MB | 11.7 MB | 纯解析约 12 s（osgconv 路线约 18 s） |
  | 0.10 m + `--min-z 10` 裁裙边 | 495,815 | 33.7 MB | 3.24 MB | osgconv 路线约 10 s |

- **效果核对**：俯视/斜视预览图（`preview_ply.py` 生成）中道路、湖面、
  树木、步道、标线与阴影清晰对齐，无双层重影、无坐标翻转、无颜色错位；
  抽查 3,000 个高斯到源网格表面的距离，99.6% 在 1 mm 内
  （其余为水面大三角形上的点，质心近邻搜索未命中，构造上仍在表面上）；
  无一高斯退化为灰色兜底色；SOG 往返 PLY 高斯数、包围盒、平均色精确一致。
- **裙边**：瓦片边缘裙边垂到地面（约 z=13）以下至 z=-14，约占 5.4% 高斯；
  全量数据内部裙边被相邻瓦片遮挡，只有外边界可见。需要干净底边时用
  `--min-z <地面高程>` 裁剪（样例地面约 13，`--min-z 10` 效果干净）。
- **推荐间距**：样例纹理总量约 30 Mpx / 5,614 m²，纹理分辨率约 1–2 cm；
  0.05 m 已能保留道路标线与树冠细节，0.10 m 适合快速预览/网页加载，
  立面细节要求高可用 0.02–0.03 m（高斯数按 1/间距² 增长）。

### 纯 Python 解析器验证（2026-12-28，默认后端）

`osgb_reader.py` 只依赖 numpy + Pillow。字段布局参考 OpenSceneGraph
序列化格式的公开文档/serializer 字段顺序与 OSGB 格式说明，代码为原创实现，
并以样例逐字节逆向 + osgconv 写出的 version 161 文件对照校准。

- **覆盖类**：PagedLOD / LOD / Group / Geode / Geometry / MatrixTransform /
  PositionAttitudeTransform / Switch / Billboard / LightSource / Transform /
  Node / StateSet / Material / Texture1D·2D·3D·CubeMap / Image（内嵌
  JPEG·PNG 等 Pillow 可解码格式、外部引用自动加载同目录文件、原始像素
  RGB/RGBA/BGR/BGRA/RG/灰度、DXT1/DXT3/DXT5 压缩纹理、半浮点/浮点/
  16·32 位整数像素、行对齐 packing）/ TexEnv / CullFace / BlendFunc /
  BlendColor / BlendEquation / ShadeModel / Depth / AlphaFunc /
  PolygonMode / LineWidth / Point / FrontFace / PolygonOffset / ColorMask /
  LogicOp / LightModel / Hint / Scissor / Stencil / TexGen / ClipPlane /
  DefaultUserDataContainer / 各类 ValueObject / Vertex·ElementBufferObject /
  各类数组对象；DrawElements UByte/UShort/UInt/UInt64、DrawArrays、
  DrawArrayLengths，三角形/条带/扇形/多边形/四边形/四边形条带转索引三角形
  （点/线丢弃并计数）；共享对象 id、节点变换矩阵累乘、PagedLOD 子文件引用；
  Geometry 直接挂在 Group 下（154+ Drawable 成 Node）也可收集。
- **版本处理**：文件头 magic/type/version/attributes/compressor（无压缩、
  zlib，个别写入方的 gzip/lzma/bz2 封装按魔数尝试）；binary brackets
  （attributes bit 4）下未知类按块大小跳过并警告，已知类布局不符时也只
  跳过该对象而非整文件失败；无 brackets 时遇到不支持的类明确中文报错
  （类名+文件+偏移）；解析结束偏移必须与文件长度一致。
  version < 112 的内联数组/primitive 特殊格式与 version >= 112 的对象化
  数组/primitive 均已实现；纹理 swizzle（98+）、bracket 块大小 int64
  （149+）、Drawable 成为 Node（154+）已按版本分支。多个布局细节改为
  自适应探测而非按版本猜：Image 类名字段有无、对象列表 bool/count 两种
  布局、对象化数组/primitive 的附加字段对齐（用 bracket 块尾校验）、
  内联数组未知 type code（用 bracket 数据字节数推导分量/dtype）。
  **已实测（真实文件）**：version 91 ContextCapture 样例全量 163 文件；
  version 100 单瓦片（61 顶点/75 三角/512 纹理，brackets 布局）；
  version 80 单瓦片（134 顶点/173 三角/1024 纹理）；version 161
  （osgconv 写出，含 MatrixTransform、DrawArrays/DrawArrayLengths/
  DrawElementsUByte、法线/顶点色/UV、内嵌/原始/外部纹理）。
  **合成字节流验证**（tests/test_osgb_reader.py）：内联 DrawElements
  UByte/UShort/UInt64、DrawArrays 条带、DrawArrayLengths、
  PositionAttitudeTransform、Switch、Group 直挂 Geometry、DXT1/DXT5
  解码、原始像素行对齐、外部纹理同目录加载、Image 类名自适应、
  对象化数组/primitive 两种对齐、未知内联数组 type code 推导、
  version 131 风格对象化 Geometry、gzip 封装体。
  **未实测**：DJI Terra / 大疆智图（version 131、Block 布局）、Pix4D、
  Metashape、瞰景 Smart3D 等软件的真实文件（按 112+ 对象化布局 +
  brackets 自适应解析，**未经真实数据验证**）；version 92–99、101–160
  真实文件；ETC/ASTC/BC7 等其它压缩纹理不支持；version >= 112 且无
  brackets 的 Texture2D 尾部长度靠版本分支、可能明确报错而非猜测。
  遇到不支持文件请用 `--backend osgconv` 回退，或把报错文件提供给开发者
  以便扩展解析器。
- **163 文件逐个纯解析**：163/163 成功，耗时约 0.63 s；合计顶点 308,095、
  三角形 396,499、纹理 162 张（1 个空瓦片无几何/纹理）。
  逐文件明细在开发机 `sample-output/pure-parse-163.csv`（不随工具分发）。
- **与 osgconv 逐 leaf 对比**（67 个有效 leaf + 1 个空瓦片两边一致跳过）：
  顶点数合计 136,753 = 136,753，三角形 192,585 = 192,585，逐 leaf 均无差异；
  包围盒最大绝对差 0.0；表面积 5,614.474003079938 m² 两边完全相等；
  67/67 纹理尺寸一致，纹理像素均值最大绝对差 0.0。
  即纯解析与 osgconv 在该样例上几何/纹理逐项一致，无浮点/裙边/退化面差异
  需要解释（裙边是源几何的一部分，两边都保留，裁剪仍用 `--min-z`）。
- **纯解析重跑转换**：0.10 m → 561,447 高斯、PLY 38.18 MB、SOG 3.43 MB；
  0.05 m → 2,245,790 高斯、PLY 152.71 MB、SOG 11.71 MB。
  高斯数、包围盒、平均 RGB、文件大小与此前 osgconv 路线结果完全一致；
  新俯视/斜视预览图肉眼核对：道路、湖面、树木、步道、标线清晰，
  无重影、无翻转、无错色（斜视图下方碎片为未裁的瓦片裙边，与此前一致）。
- **性能**：纯解析全样例 163 文件约 0.63 s（numpy 向量化读数组）；
  转换时每个 leaf 解析两遍（面积统计 + 采样），仍比 osgconv 路线快。
  全量 400 MB 数据**估算**（按样例密度外推，非实测）：纯解析约
  0.63 s × (400/19) ≈ 13 s 量级；转换总耗时主要由采样与 SOG 编码决定，
  0.10 m 约数分钟、0.05 m 更久（见下全量估算），内存为逐瓦片加载、
  不常驻全数据集。

### 合成数据验证（此前）

- 合成带纹理建筑场景 OBJ → PLY：高斯数、包围盒、颜色命中率、
  scale/opacity/四元数全部校验通过；PLY → SOG → PLY 往返精确一致；
- 合成 OSGB 目录树：各层输入自动识别、leaf 判定、metadata.xml 解析；
- GUI 与查看器 JS 仅做语法检查（开发环境无显示/浏览器，未实测界面）。

**仍未验证**：Windows 上打包 exe 与 GUI 实机运行、splat-transform 独立 exe
的 Windows 构建、全量数据集（数百 MB 级）的内存/耗时表现（按样例比例估算见下）。

全量估算（按样例外推，仅供参考）：样例 19 MB OSGB（3 Tile）→ 表面积
5,614 m²。400 MB 数据若密度相近，表面积约 12 万 m²：0.10 m 间距约
1,200 万高斯（PLY 约 800 MB、SOG 约 75 MB），0.05 m 约 4,800 万高斯
（PLY 约 3.3 GB、SOG 约 300 MB），转换耗时量级约 4–10 分钟。
全量转换请调大 `--max-gaussians`（默认上限 300 万会把间距自动放宽），
并优先交付/查看 SOG。

## 文件清单

| 文件 | 说明 |
|---|---|
| `app.py` | Windows 桌面 GUI（tkinter） |
| `osgb2gs.py` | 转换核心 + 命令行（numpy/Pillow） |
| `osgb_reader.py` | 纯 Python OSGB 解析器（默认后端，无需 osgconv） |
| `viewer.html` | 高斯查看器（PlayCanvas，.ply/.sog，拖拽加载） |
| `preview_ply.py` | PLY 预览图生成（俯视+斜视 PNG，核对效果用） |
| `build_windows.bat` | Windows 一键打包（PyInstaller） |
| `启动工具.bat` | 开发版双击启动 |
| `requirements.txt` / `package.json` | Python / Node 依赖（splat-transform 3.13.1、playcanvas 2.25.0） |
| `tests/` | 合成场景生成 + PLY 校验 + 解析器基础回归 |
| `test-output/` | 合成测试的输入与输出（PLY/SOG/往返结果） |
