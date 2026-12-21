# support 目录说明

`tinyimagenet_refined_labels.json` 和 `imagenet_refined_labels.json` 用于指定重新实现对抗微调（AFT）方法时的训练/验证划分。原论文在 tinyImageNet 上重新实现了 TeCoA、PMG-AFT 和 FARE 三种 AFT 方法。对每个类别，从训练集中随机抽取 10% 的样本用于微调阶段的评估。`.json` 文件中每个类别（用 synset id 标识）包含以下字段：

```json
{
  "n01443537": {
    "clean_name": "清洗后的文本名称，例如 goldfish",
    "wordnet_def": "WordNet 给出的定义",
    "eval_files": ["n01443537_266.JPEG", "n01443537_75.JPEG"]
  }
}
```

本目录还提供每个类别的清洗后文本名称及其 [WordNet](https://wordnet.princeton.edu/) 定义。
