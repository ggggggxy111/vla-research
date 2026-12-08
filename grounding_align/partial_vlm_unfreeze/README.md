# Partial VLM Unfreeze 局部解冻实验

在 LeRobot 0.6.1 的 SmolVLA 实现上，显式配置 VLM 局部解冻，比较实验二的颜色选择效果。

本方法位于 `vla-research/grounding_align/partial_vlm_unfreeze/`。`grounding_align` 是研究方向，`partial_vlm_unfreeze` 是具体方法，B1/B2 是该方法的两个解冻配置。SmolVLA、StarAI 及实验二数据分别表示当前使用的基座、硬件和任务。

本工程在本机整理。当前验证包括 Python 语法、实验配置解析和启动参数预览。真实 LeRobot 环境中的策略测试、GPU 冒烟训练和部署加载尚待执行。此前旧 Monkey Patch 入口的两次成功冒烟测试不能替代本工程的验证。

## 工程目录

```text
partial_vlm_unfreeze/
├── pyproject.toml                       Python 包与命令入口
├── configs/
│   ├── common.json                      官方权重版本、相机映射、共同训练参数
│   ├── baseline.json                    VLM 全冻结
│   ├── b1.json                          文本高层最后 2 层
│   └── b2.json                          文本最后 4 层、连接器、视觉最后 2 层
├── src/
│   ├── lerobot_policy_partial_vlm_unfreeze/    官方插件约定下的独立策略
│   │   ├── configuration_partial_vlm_unfreeze.py
│   │   ├── modeling_partial_vlm_unfreeze.py
│   │   └── processor_partial_vlm_unfreeze.py
│   └── partial_vlm_unfreeze/
│       ├── experiment.py                读取和检查实验配置
│       ├── train.py                     构建配置，调用官方训练函数
│       ├── resume.py                    恢复官方训练状态
│       ├── check_updates.py             对比训练前后权重
│       └── export.py                    导出普通 SmolVLA 推理目录
├── scripts/run.sh                       指定 GPU、记录日志和退出码
├── tests/                              配置与策略的局部检查
└── docs/4090.md                         由用户执行的服务器操作步骤
```

## 代码怎样调用

```text
configs/common.json + configs/b1.json
    → partial_vlm_unfreeze.train
    → TrainPipelineConfig + PartialVLMUnfreezeConfig
    → LeRobot train(cfg)
    → 官方策略工厂按 partial_vlm_unfreeze 类型找到 PartialVLMUnfreezePolicy
    → 官方 SmolVLA 前向、损失、数据处理、优化器、调度器和检查点保存
```

`PartialVLMUnfreezePolicy` 继承 `SmolVLAPolicy`，负责三件事。

1. 模型创建后显式设置 VLM 的可训练范围。先冻结整个 VLM，再解冻配置中的层和连接器，保留动作专家与状态投影原有训练方式。
2. 切换训练模式时，把选中的整个层设为 `train()`，其他 VLM 模块设为 `eval()`。这样层内的 dropout 等模块也具有一致的模式。
3. 返回明确的优化器参数组，并保存完整参数清单。

训练入口根据数据集元信息建立单相机输入配置，并把 `observation.images.front` 映射到 `observation.images.camera1`。预处理器按同一映射处理实际样本，使策略配置与输入批次一致。

代码通过官方配置注册接口使用独立类型 `partial_vlm_unfreeze`。没有修改已安装的 LeRobot 类方法。基线、B1、B2 的解冻字段会跟随权重写入 `config.json`。

## 训练配置

| 项目 | baseline | B1 | B2 |
|---|---|---|---|
| 文本模型解冻层数 | 0 | 保留的 16 层中最后 2 层 | 最后 4 层 |
| 多模态连接器 | 冻结 | 冻结 | 训练 |
| 视觉编码器解冻层数 | 0 | 0 | 最后 2 层 |
| 动作专家及状态投影峰值学习率 | 1e-4 | 1e-4 | 1e-4 |
| 解冻 VLM 峰值学习率 | — | 1e-5 | 1e-5 |

共同设置为 batch size 8、80,000 步、种子 1000、BF16 AMP、1,000 步预热、80,000 步余弦衰减和每 20,000 步保存。动作块长度为 50，策略执行步数为 10。使用官方 base 的固定修订版本，三个实验都从该版本初始化。

训练用的 90 段三色数据沿用全部参与训练的既有设置，未加入新的验证集。`local/starai_exp2_colors90` 是本地数据标识，数据来自命令行给定的 `--dataset-root`。

上游粗粒度标志由本工程的配置类推导。B1、B2 的 `train_expert_only=false`，B1 的 `freeze_vision_encoder=true`，B2 的 `freeze_vision_encoder=false`。具体可训练范围由本工程策略类设置成配置指定的子模块。

VLM 的语言输出头、文本最终归一化层及其他未选中模块保持冻结。允许参与训练不保证每个参数都获得梯度。最后一层的部分运算可能没有动作损失依赖，报告以实际权重对比为准。

沿用官方 AdamW 与余弦预热调度器。官方 0.6.1 调度器对两组基础学习率应用相同乘数，保留 0.1 比例。B1/B2 的末端 VLM 学习率对应 2.5e-7。100 步 smoke 会按官方行为缩短预热与衰减，用于检查流程。

## 环境与验证

4090 之前使用的环境为 Python 3.12 和 LeRobot 0.6.1。优先在该环境安装本工程，使用 `pip install --no-deps -e .`。该命令注册本地代码包；依赖沿用现有环境。全新环境请按 LeRobot 官方指南安装 0.6.1 的训练、SmolVLA 与视频依赖。

```bash
python -m unittest discover -s tests -v
python -m partial_vlm_unfreeze.train \
  --common configs/common.json --variant configs/b1.json \
  --gpu 1 --mode smoke --dataset-root /path/to/dataset --print-plan
```

`--print-plan` 仅打印合并后的配置，使用 Python 标准库即可运行。

`tests/test_policy.py` 使用微型 CPU 网络检查解冻范围、训练模式与两组学习率比例。它依赖实际 LeRobot/PyTorch 环境。它与真实 SmolVLA 100 步冒烟测试各有用途，后者用于验证完整数据和前向计算路径。

## 每次训练保存的材料

```text
OUTPUT_ROOT/
├── b1_train_<timestamp>_<pid>.log
├── b1_train_<timestamp>_<pid>.log.exit_code
└── b1_train_<timestamp>_<pid>/
    ├── experiment.json                 合并后的实验设置、起始权重版本和数据路径
    ├── environment.json                Python、Torch、LeRobot、Transformers 等版本
    ├── trainable_parameters.json       每个参数的名字、数量、精度与训练状态
    └── training/checkpoints/
        ├── 020000/pretrained_model/
        ├── 040000/pretrained_model/
        ├── 060000/pretrained_model/
        ├── 080000/pretrained_model/
        └── last/
```

检查点编号格式由安装的 LeRobot 决定。`trainable_parameters.json` 在优化器创建时写入，随后训练中的学习率由官方调度器决定。权重是否真正更新，可以使用 `python -m partial_vlm_unfreeze.check_updates --run RUN_DIR --checkpoint PRETRAINED_MODEL_DIR` 检查。

保存的训练检查点包含自定义策略类型，恢复训练时需要本插件。交给实机同学前使用导出命令，转换为普通 `smolvla` 配置并完整复制权重、预处理器、后处理器及统计文件。

```bash
partial-vlm-unfreeze-export \
  --checkpoint /path/to/run/training/checkpoints/last/pretrained_model \
  --output /path/to/export/b1_80k/pretrained_model
```

导出会逐字节复制权重，仅转换策略配置并保存来源信息。导出目录可由官方 `SmolVLAPolicy.from_pretrained(...)` 加载。完整实机输入处理仍需加载该目录的处理器，提供训练时的相机映射、关节与夹爪状态和任务指令。上机前先用离线样本验证预测与原检查点一致，再接入已有 StarAI 部署程序。

## 后续实机对照

以原实验二 54 次测试协议比较颜色选择，记录抓错色、抓取失败、放置失败与整体成功率。80k 检查点可作为主要对照，20k、40k、60k 用于观察训练时长影响。测试位置、任务指令、相机机位和部署执行设置应按同一协议记录。

若使用实机测试结果选择最佳检查点，请在报告中说明筛选方式，并单独进行最终评测。

## 官方接口来源

- [独立策略插件指南](https://huggingface.co/docs/lerobot/bring_your_own_policies)
- [LeRobot v0.6.1 策略工厂](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/policies/factory.py)
- [SmolVLA 策略](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/policies/smolvla/modeling_smolvla.py)
- [官方训练入口](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/scripts/lerobot_train.py)
- [官方学习率调度器](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/optim/schedulers.py)

工程复用已安装 LeRobot 的实现，源码版本升级时应重新验证插件接口。数据、权重、缓存和运行结果放在仓库外，仓库主要管理代码、配置及用户选择提交的实验统计。发布仓库前由作者确定项目许可证。
