# 参数与示例

在技能目录下使用 Python 3.10+，依赖见 `requirements.txt`。请将路径替换为本地文件。以下坐标均按原图像素计，左上角为原点。

```sh
python -X utf8 scripts/mosaic.py inspect sample.png --roi 12 96 132 132
python -X utf8 scripts/mosaic.py rank case.json --top 5 --detail
```

`inspect` 返回每个方向可能的周期和边界坐标除以周期的余数。ROI 为左、上、右、下，右下边界不含。仅有一条分界线时可借用其他行的周期。

## 示例配置

```json
{
  "image": "sample.png",
  "profile": {
    "engine": "pillow", "font": "local-font.ttf", "size": 24,
    "layout": "run", "scale": 1, "block": [12,12],
    "bg": 240, "fg": 24, "noise": 1
  },
  "lines": [
    {"id": "zh", "origin": [19,125], "grid": [12,96,10,3],
     "pattern": "周??展", "choices": {"1": "六日末", "2": "办逛看观"}},
    {"id": "en", "origin": [9,31], "grid": [0,0,20,4],
     "tokens": [["Meet","Meat","meet"], [" ","  "], "at ", ["West","East"], ["!","?"]], "jitter": 0.25},
    {"id": "mixed", "origin": [19,177], "grid": [12,148,14,3],
     "candidates": ["请到A厅集合","请到B厅集合","请到大厅集合"]}
  ]
}
```

- `image` 与字体文件相对配置文件定位。换字体或颜色时按样式分组。每行 `origin` 是首字排版起点 x、基线 y。`grid` 是首格左上 x、y、列数、行数。网格只框待测格子，仍按整句原始位置渲染。
- `pattern` 的问号代表全角字位。`choices` 用从 0 起的索引。未知位置可共用 `alphabet` 字符串，`"gb2312"` 选一级汉字。`--beam 64` 控制保留的路径数。搜索会剪枝，先用短片段和已知首尾缩小范围。
- `tokens` 依次拼接固定文本和备选列表，空格须明写，上限一万种组合。`candidates` 接受逐字准确的完整句子。`width` 与 `width_tol` 可按实际排版宽度过滤，容差默认 2 像素。
- Pillow 的 `run` 模式整行排版，字距和连字取决于本机排版库。`scale` 可取 1、2、4、8，1 使用原生灰度，4 使用 4×4 超采样。Windows 可试 `"engine":"directwrite","font":"Microsoft YaHei","layout":"glyph"`，使用本机常规字体。`glyph` 可用 `advances` 覆盖单字步进，用 `offsets` 调整特定字形的位置。
- `channel` 可选 `luma`、`r`、`g`、`b`。`bg`、`fg` 为相同通道的底色、字色。可按行提供实测的 `palette`，依次列出等间距覆盖率对应的亮度，含两端。`ignore` 用 `[[行,列]]` 排除污染格，`samples` 用 `[[行,列,x,y]]` 指定格内取样点。
- `block` 是显示格宽高。`pitch` 是实际取色间距，可用小数。`shift` 为首格取色偏移，`stride` 是取样步长，`phase` 是 x、y 采样坐标对步长取余的值。`bias` 是预测亮度的加性修正。各行有累积漂移时，按实测边界调整该行 `shift`。
- 校准时在顶层加入 `anchors`（清晰字，每项含 `text`、`origin`、`box`，框格式同 ROI），或 `calibration`（已知打码行，每项含 `text`、`origin`、`grid`）。用 `"trials":[{"stride":1},{"stride":2}]` 比较共用参数。仅清晰字无法区分取样步长。没有已知打码行时，单独运行不同假设并列明不确定性。

## 读结果

`rmse` 越低越贴近实测，`gap` 为前两名之差。`--detail` 展示实测与首选预测，实测 -1 表示排除。用 `worst_rc` 定位最大偏差。`jitter` 复测保留的候选，顺序为左、右、上、下。

`noise` 是亮度误差容限，参考独立校准行设定。最佳误差高于三倍容限时报告 `poor_fit`。差距不超过容限时报告 `ambiguous`。仅一个候选、采样不稳、纯色、格子不足等均单独标记。`separated_in_set` 只说明现有候选可以区分。若候选均差，回查字体、基线、相位和字符宽度。
