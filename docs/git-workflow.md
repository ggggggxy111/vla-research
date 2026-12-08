# GitHub 与 4090 更新流程

仓库地址为 https://github.com/ggggggxy111/vla-research 。初始可见性设为私有，协作者通过 GitHub 账号授权访问。

GitHub 保存已经提交并推送的代码。修改文件后，先在本地检查，再创建提交并推送。4090 执行 `git pull --ff-only` 时获取远端版本。

## 本机提交更新

在 Windows PowerShell 中进入代码仓库。

```powershell
cd "$env:USERPROFILE\Desktop\8.27大创\SMOL_VLA_PROJECT\vla-research"
git status
git diff
git add grounding_align
git commit -m "Refine partial VLM unfreezing configuration"
git push origin main
```

`git add` 的路径按实际修改选择。例如修改仓库说明时可使用 `git add README.md docs`。`git commit -m` 的文字描述本次实际修改。

Windows Git 已安装 Git Credential Manager。本仓库使用它管理 GitHub 登录。首次需要登录时，按 Git 提示在浏览器完成认证。

进行独立方法开发时，可以先创建分支。

```powershell
git switch -c grounding-align/lang-vis-gating
# 修改并检查代码后提交
git add grounding_align
git commit -m "Add language-conditioned visual gating experiment"
git push -u origin grounding-align/lang-vis-gating
```

推送后在 GitHub 页面创建 Pull Request，检查通过并合并到 `main`。4090 更新 `main` 后即可使用合并的代码。分支名称和提交文字根据实际实现调整。

## 4090 首次克隆

在服务器终端中执行。这里沿用现有 GitHub CLI、认证和代理。

```bash
export HTTPS_PROXY=http://127.0.0.1:7897
export HTTP_PROXY=http://127.0.0.1:7897
cd /mnt/nvme1n1p1/gxy/code
git clone https://github.com/ggggggxy111/vla-research.git
cd vla-research
git status
git log -1 --oneline
```

代理需要本机转发实际可用。私有仓库需要服务器上的 GitHub 登录账号拥有仓库读取权限。

安装局部解冻方法的本地包。

```bash
ENV_PY=/mnt/nvme1n1p1/gxy/pkg/conda/envs/smolvla_libero/bin/python
"$ENV_PY" -m pip install --no-deps --no-build-isolation -e grounding_align/partial_vlm_unfreeze
```

## 4090 获取后续更新

```bash
cd /mnt/nvme1n1p1/gxy/code/vla-research
export HTTPS_PROXY=http://127.0.0.1:7897
export HTTP_PROXY=http://127.0.0.1:7897
git status --short
git pull --ff-only origin main
git log -1 --oneline
```

可编辑安装会直接使用该目录内更新的 Python 源文件。若新增包目录、命令入口或修改 `pyproject.toml`，重新执行安装命令。

服务器本地修改可能阻止拉取。先用 `git diff` 查看，按实际需求提交并推送自己的修改，再同步分支。`--ff-only` 在分支发生分叉时停止，便于检查双方提交。

正在运行的 Python 程序已加载部分代码，后续启动的数据进程可能读取新文件。为让一次实验对应清楚的版本，可在启动前完成更新，并把 `git rev-parse HEAD` 的结果记入实验记录。

## 自动检查与训练验证

GitHub Actions 检查 Python/Bash 语法、实验配置和配置预览入口。完整策略测试及 GPU 冒烟训练在安装了 LeRobot 的训练环境中执行，操作见方法目录的 `docs/4090.md`。

## 模型交付

源码提交记录与模型训练记录分别保留。源码版本用 Git commit 标识；模型训练目录保存实验配置、环境和检查点。模型按原流程导出后，再单独上传 Release，并在说明中填写数据集、变体、步数及对应源码提交。
