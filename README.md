# VLA Research

按研究方向和具体方法管理 VLA 实验。当前使用 SmolVLA 基座、StarAI 机械臂和 Jetson Orin NX 16GB；这些信息记录在实验配置中。

## 当前目录

```text
vla-research/
├── README.md
├── .gitignore
├── .gitattributes
└── grounding_align/
    ├── README.md
    ├── train_partial_vlm_unfreeze.py
    └── partial_vlm_unfreeze/
        ├── README.md
        ├── pyproject.toml
        ├── configs/
        │   ├── common.json
        │   ├── baseline.json
        │   ├── b1.json
        │   └── b2.json
        ├── src/
        │   ├── lerobot_policy_partial_vlm_unfreeze/
        │   └── partial_vlm_unfreeze/
        ├── scripts/run.sh
        ├── tests/
        └── docs/4090.md
```

GitHub 仓库为 [ggggggxy111/vla-research](https://github.com/ggggggxy111/vla-research)。服务器代码目录建议为 `/mnt/nvme1n1p1/gxy/code/vla-research/`。本机提交、4090 克隆和拉取更新的步骤见 [Git 工作流](docs/git-workflow.md)。

## 方法命名

| 研究方向 | 方法目录 | 中文含义 | 当前状态 |
|---|---|---|---|
| grounding_align | partial_vlm_unfreeze | VLM 局部解冻 | 已有本地代码，待训练环境验证 |
| grounding_align | lang_vis_gating | 语言条件视觉门控 | 计划方法，后续实现 |
| grounding_align | lang_vis_contrastive | 语言与视觉批内对比对齐 | 计划方法，后续实现 |
| grounding_align | color_target_aux_cls | 目标颜色辅助分类监督 | 计划方法，后续实现 |

未来三个方法的入口命名分别采用 `grounding_align/train_lang_vis_gating.py`、`grounding_align/train_lang_vis_contrastive.py` 和 `grounding_align/train_color_target_aux_cls.py`。本次仅整理局部解冻代码。

每种方法的配置、模型实现、测试和运行说明保存在自己的目录中。共用官方训练、预处理和导出能力时优先调用 LeRobot。等第二个方法实际实现后，再提取确实相同的项目代码。

## 当前方法入口

进入 `grounding_align/partial_vlm_unfreeze/` 后，按该目录 README 安装 Python 包。之后可以从仓库根目录预览配置。

```bash
python grounding_align/train_partial_vlm_unfreeze.py \
  --common grounding_align/partial_vlm_unfreeze/configs/common.json \
  --variant grounding_align/partial_vlm_unfreeze/configs/b1.json \
  --dataset-root /path/to/dataset --gpu 1 --mode smoke --print-plan
```

`--print-plan` 仅输出实验配置。正式训练步骤见 [4090 操作说明](grounding_align/partial_vlm_unfreeze/docs/4090.md)。

## 实验身份

一轮实验由方向、方法、方法配置、基座版本、数据集、随机种子和训练步数共同描述。例如 `grounding_align / partial_vlm_unfreeze / b1 / smolvla_base / exp2_colors90 / seed1000 / 80k`。

运行结果建议放在 `/mnt/sda/gxy/vla_research/grounding_align/partial_vlm_unfreeze/exp2_colors90/`。数据、缓存和模型权重使用服务器原有的独立存储目录。

训练前需要在实际 LeRobot 环境运行测试及 100 步冒烟测试。本机已完成的配置测试与语法检查不代表 GPU 训练通过。
