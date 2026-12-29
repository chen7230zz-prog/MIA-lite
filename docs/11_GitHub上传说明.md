# GitHub 上传说明

> 当前状态：**已上传**。仓库：https://github.com/chen7230zz-prog/MIA-lite（`main`）；Release：https://github.com/chen7230zz-prog/MIA-lite/releases/tag/v1.1.0（`MIA-lite.exe`、`MIA-lite-1.1.0-win64.zip`、`MIA-lite-1.1.0-source.zip`）；本地 Git `main` 与远端同步。

## 1. 一次上传所需

1. 一个 GitHub 账号/组织，以及目标仓库名（建议 `MIA-lite`，public 或 private 均可）。
2. 细粒度 PAT：
   - Repository access：目标仓库（或 All repositories）；
   - Permissions：**Contents: Read and write**（创建 Release 还需要 **Contents** 写权限；若 token 只给 Contents 即可）；
   - 若用 classic token：勾选 `repo`。
3. 仓库为空（不要预先初始化 README），或允许覆盖 `main`（首次推送建议空仓库）。

> 安全：token 仅用于本次推送；不要写进仓库/截图/日志；上传完成后在 GitHub Settings → Developer settings 里撤销（Revoke）。

## 2. 命令

```powershell
cd E:\毕业论文\程序
$env:GITHUB_TOKEN = "github_pat_..."          # 仅当前 shell 生效；不要提交到 git
.\.venv\Scripts\python.exe scripts\publish_github.py --repo <owner>/MIA-lite --create --visibility public
```

- 若仓库已存在且为空：`--repo <owner>/MIA-lite`（不加 `--create`）。
- 若只推源码、暂不传 exe：加 `--skip-release`。
- 预览（不联网、不打印 token）：`--dry-run`。
- 脚本会：创建仓库（可选）→ 推送 `refs/heads/main` → 创建 `v1.1.0` Release → 上传 `release/MIA-lite.exe` 与 `release/MIA-lite-1.1.0-win64.zip`。
- 推送地址只出现在脚本内存中；错误信息会脱敏 token。

## 3. 手工备选

如果不想在命令行使用 PAT：

1. 在 GitHub 新建空仓库 `MIA-lite`（不初始化 README/.gitignore）。
2. 用 GitHub Desktop / 网页上传/另一台已登录 git 的机器推送本目录（已含 `.git`，`main` 分支）。
3. 把 `release/MIA-lite.exe` 和 `release/MIA-lite-1.1.0-win64.zip` 拖到仓库 **Releases → Draft a new release → tag v1.1.0**。
4. 或者只运行 `scripts/publish_github.py --repo ... --create` 后按提示补 Release。

## 4. 上传内容与排除项

- **进入仓库（git 跟踪）**：`app/`、`src/`、`scripts/`、`tests/`、`docs/`、`configs/`、`data/processed/benchmark_primary.jsonl`、`benchmark_stats.json`、`composition.*`、`data/labels/`、`data/manifests/`、`data/samples/`、`data/raw/README.md`、`results/`（主/消融/全池/稠密分数/成本/统计/图/表/dashboard）、`reports/`（过程报告/样例/XLSX/6 张截图/README）、`README.md`、`FILE_INDEX.md`、`LICENSE`、`NOTICE_DATA.md`、`requirements.txt`、`pyproject.toml`、`.gitignore`。
- **不进入仓库（`.gitignore`）**：`.venv/`、`models/`、`data/raw/*`（保留 README）、`data/processed/benchmark_full.jsonl`（约 174MB）、`results/dense/cache/`、`dist/`、`dist_debug/`、`build/`、`logs/`、`.uv-cache/`、`release/*.exe` 与 `release/*.zip`（作为 Release 资产）。
- **Release 资产**：`release/MIA-lite.exe`（97.3MB）、`release/MIA-lite-1.1.0-win64.zip`（99.3MB）、`release/MIA-lite-1.1.0-source.zip`（16.2MB，全部 tracked 源文件/报告/结果的压缩包）。exe 接近 Git 单文件 100MB 限制，故不入 git 历史。
- 原始数据与模型可按 `README.md`/`data/raw/README.md` 的脚本重建；数据许可见 `NOTICE_DATA.md`。

## 5. 上传后建议

1. 打开仓库确认 `README.md`、`FILE_INDEX.md`、`release` 页签；
2. 下载 Release 的 `MIA-lite.exe`，在另一台 Windows 机器双击验证（或本机 `--smoke`）；
3. 在仓库 About 填写描述与 topics：`memory`, `observability`, `audit`, `llm-agents`, `desktop-app`, `pyside6`, `reproducible-research`；
4. 记录仓库 URL 到 `README.md` 与交付说明；
5. 撤销 PAT。
