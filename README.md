# 平板图形语言的边界编译与路径保真

输入为合成平面纸样，坐标单位 mm。保留边表示模拟路径不得断开该段连接。各目标的尺寸和转角限制只用于本地演练。项目只做本地纸样与路径模拟，不驱动机床。

## 资料入口

`inputs` 保存独立的合成源文件与场景。文本使用 UTF-8，清单与文件内容绑定。JSON 文件给出本地目标能力、模拟事件、配置或请求。带标识的多条场景可分别读取。

本地使用 Python 3.11 与标准库。下面的命令清点资料完整性，并检查命令行入口及变更检测。

```sh
python3 inventory.py inputs
python3 -m unittest discover -s tests -v
```

## 图形语言

每行一条声明，`#` 之后为注释，`mm` 为唯一单位。

```
param shift : mm in [0,2]                              # 参数 + 声明范围
shape base = box(0,0,12,8) keep edge bottom range [4,8] # 矩形、保留边区间
shape brace = box(3,0,9,2) rotate 0 about (6,1)         # 90° 整数倍旋转
shape hex = poly (0,0),(4,0),(4,2),(2,2),(2,4),(0,4)    # 直角多边形
place base as plate at (0,0)                            # 可复用形状的放置实例
place base as other at (0,0) rotate 90 about (0,0)
layout tray = union(base,tab) difference opening         # 并 / 交 / 差
layout all  = tray intersect brace
```

坐标可以写成参数表达式（`9+shift`、`2*w+1`），但不能引用别的参数范围。旋转必须是 90° 的整数倍——这样布尔运算与网格始终精确；否则编译直接给出 `ROTATION_AXIS` 诊断。

`keep edge <边> range [a,b]` 标记拟保留边，范围沿形状自身的 +x / +y 轴从最小角点量起，并随放置与旋转一起变换。

## 命令行

```sh
# 轮廓预览（外环逆时针、孔环顺时针；每段都带来源与声明行）
python3 sheetc.py preview inputs/designs/tray.sheet --set shift=1

# 模拟路径 + 交付检查 + 失败时的判断建议
python3 sheetc.py path inputs/designs/tray.sheet --set shift=0 \
    --target rigid --targets inputs/mock-targets.json

# 追踪某一段路径由哪些源边贡献
python3 sheetc.py trace inputs/designs/tray.sheet --target loose \
    --targets inputs/mock-targets.json --segment 3
python3 sheetc.py trace inputs/designs/tray.sheet --target loose \
    --targets inputs/mock-targets.json --at 9 6.5

# 参数域拓扑：恒成立 / 开区域 / 退化 / 敏感尺寸
python3 sheetc.py topology inputs/designs/tray.sheet --layout reinforced

# 解释一个坐标：材料内 / 边界 / 顶点，经过的边界段与保留边
python3 sheetc.py point inputs/designs/tray.sheet --set shift=1 11 6.5

# 回答 requests.json 里的查询
python3 sheetc.py query inputs/designs/tray.sheet --layout reinforced keep bottom
python3 sheetc.py query inputs/designs/tray.sheet path 12 6
python3 sheetc.py query inputs/designs/point-only.sheet component_count

# 批量跑 trials + queries；不可交付的 trial 返回码 3
python3 sheetc.py trials inputs/designs/tray.sheet \
    --requests inputs/requests.json --targets inputs/mock-targets.json

# 换尺寸 / 换布局，对照拓扑与路径
python3 sheetc.py compare inputs/designs/tray.sheet \
    --params shift=0 --params shift=1 --params shift=1.5 \
    --target loose --targets inputs/mock-targets.json \
    --layouts tray reinforced
```

`preview` / `path` / `trace` / `compare` 都接受 `--set K=V`（可重复）、`--layout`、`--snap`；`path` 等还接受 `--target 名称 --targets 文件`或 `--min-segment/--max-turn`。`path` 不可交付时返回码为 3，预览仍然可用。

## 实现要点

**布尔与边界的精确性**（`sheetlib/geometry.py`）  
每个形状先按自身边界的横纵坐标切成网格，网格单元要么全在形状内、要么全在外；并、差、交都是逐格判断。结果里的两个区域要么共享一整段边，要么完全不相交，绝不会出现「差一点重叠」的模糊边。可见边界只保留被恰好一个单元占用的边——两侧都有单元的共享边、以及同位置方向相反的重合边都被抵消。

**边的四种关系**（`sheetlib/geometry.py: classify_overlaps`、`sheetlib/compiler.py: pair_relation`）  
点接触、共享边、同位置反向重合、真正穿越分别记为 `point-contact`、`share-edge`、`reversed-edge`、`overlap`，结论里用中文区分，不互相冒充。

**容差**（`compiled.snap`、`compiled.tol`）  
`tol` 是几何判等容差；`snap` 是模拟/报告的吸附距离。容差**不参与**连通性判定：两个矩形只有在共享一条正长度边时才算同一个区域，点接触永远不算。接触点会在诊断里被点名（`POINT_CONTACT`），必要时再给 `TOLERANCE_AXIS` 警告，但面积与连通区域数保持精确值，绝不因为吸附把互不连通的区域合成一个。

**边界归属**（`BoundaryPiece.tags`）  
最终边界按源边端点、保留边端点切开，每一段都带标签：

- `source`：源边以原方向成为边界；
- `reversed`：与源边同位置但方向相反（布局把方向翻转），仍属最终边界；
- `cut` / `cut-same`：由差集切出的新边；`cut-same` 表示切口恰好沿源边同向继续；
- `keep`：该段落在声明的保留边内。

`trace` 会把每段追到这些标签并解释含义；`preview` 的每一段也直接标出来源与声明行。

**拓扑分析**（`sheetlib/compiler.py: analyze_topology`）  
从所有线性坐标表达式出发，两两求「两条边对齐」的临界尺寸，再在临界点与相邻开区域上分别取快照：

- 所有样本（含临界）取值相同 → **参数域内恒成立**；
- 开区域里出现不同取值 → **只在部分尺寸成立**，列出代表尺寸；
- 只在临界样本上出现 → **拓扑退化**，并给出对齐的表达式与声明行；
- 另给**参数敏感**：只改一个参数时，哪个尺寸上结论发生变化。

参数多于两个时退化为规则网格采样并明确标注。

**路径模拟**（`sheetlib/pathing.py`）  
路径只沿最终边界行进，因此先切的段不会改变后续片段与纸样的连接。生成时：

- 闭合环按有向面积分成外环 / 孔环，并抽样确认材料在行进方向左侧；
- 保留边不进路径，直接把环断成开链（相当于桥接）；
- 每段边界最多用一次，共享边不重复经过；
- 目标容差内可做共线合并或倒角近似，近似段会标 `approximated`，且偏移不超过 `snap`；
- 交付检查逐项给出「保留连接 / 不重复经过 / 贴合边界 / 内外关系 / 先切不改变连接 / 轮廓覆盖」。

**不可交付时的定位**  
`Violation` 带 `kind`（`min_segment` / `max_turn`）、实际长度或转角、涉及实例、声明行与主责实例。`Remedy` 给出判断方向：

- `target`：转角超限由直角轮廓与目标上限共同决定；
- `resize`：短段来自差集切口、长度随参数变化；
- `tolerance`：接触点是否算连通取决于吸附。

**预览与路径的差异**  
`path` 末尾列出「未切保留边」「近似段」「未覆盖的轮廓段」；没有差异时明确说明。

## 示例对照

`inputs/designs/tray.sheet` 在 `shift` 从 0 增到 2 的过程中：

| shift | 拓扑 | 外环 / 孔环 | 路径（loose） |
|-------|------|-------------|---------------|
| 0 | 开口是内部孔 | 2 / 1 | ok，15 段 |
| 1 | 开口贴到 base 右边且与 tab 点接触（退化） | 1 / 0 | ok，14 段 |
| 1.5 | 开口穿出 tab 的左边 | 1 / 0 | ok，15 段 |

`inputs/designs/point-only.sheet` 中两个矩形只在角点相接：执行 `query ... component_count` 得到 2，而不是被吸附成 1。

`inputs/mock-targets.json` 的 `rigid`（最小线段 2.4 mm、最大转角 75°）对直角纸样必然不可交付，`trials` 里的 `unavailable` 会返回码 3，并指回 `opening`、`base`、`tab` 与具体声明行。
