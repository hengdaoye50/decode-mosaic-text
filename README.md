# Decode Mosaic Text · 马赛克文字辨读

**目前推荐使用 GPT 6.3 Astra。** 支持中文、英文和中英混排。脚本在本地运行，只需 Python、NumPy、Pillow 和本机字体。

给模型一张有规则马赛克的文字截图。模型先量出网格和排版，再把候选句渲染到相同位置，比较重新打码后的每一格。中文可以逐字搜索，英文可以按词组合，混排行会按实际字宽计算。

## 使用

把 [skills/decode-mosaic-text](skills/decode-mosaic-text) 整个目录复制到支持 Agent Skills 的客户端技能目录。也可在仓库根目录运行下面的命令，使用合成图片体验完整流程。

```sh
python -m pip install -r skills/decode-mosaic-text/requirements.txt
python -X utf8 examples/make_demo.py
python -X utf8 skills/decode-mosaic-text/scripts/mosaic.py rank demo-local/case.json
```

没有找到中文字体时，给第二条命令加上 `--font` 和本机中文字体路径。运行 `python -X utf8 -m unittest discover -s tests` 可检查英文、中文、混排、歧义和纯色遮挡等场景。

> 用 $decode-mosaic-text 辨读这张截图。按原顺序给出最可能的文字，把读不准的字和备选单独标出。

> Use $decode-mosaic-text to compare plausible readings of this screenshot. Preserve spacing, case and punctuation. Mark uncertain words.

[工作流](skills/decode-mosaic-text/SKILL.md) · [参数与示例](skills/decode-mosaic-text/references/workflow.md)

## 适用范围

适合有权分析的截图和打码效果自测。一次八行中文聊天截图测试由提供者确认全部命中。后来将原文和干扰项一起回测时，八行原文都排第一，其中两行与次选差距较小。这是单例结果，无法推算其他截图的准确率。

输入图片、候选和配置由本地脚本读取。仓库仅提供合成示例生成器。请勿提交私人截图或分析记录。纯色覆盖没有可供比较的字形信息。

**English** · An Agent Skill for comparing possible readings of pixelated Chinese, English and mixed text. GPT 6.3 Astra is currently recommended. The model measures layout and proposes alternatives. Local scripts compare their rendered blocks. A top match is conditional on the candidates and rendering assumptions.
