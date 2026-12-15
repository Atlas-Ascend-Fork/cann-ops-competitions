# CANN 开源社区竞赛仓

## 🎯 仓库简介
本仓库用于 CANN 开源社区各类竞赛、开源课题、社区任务等课题发布、开发者作品提交和展示。

## 📁 目录结构

### 顶层目录
- `01_official/` - 官方赛事
- `02_enterprise/` - 行业/区域赛事
- `03_university/` - 高校赛事
- `04_tasks/` - 开源课题/社区任务
- `05_honor/` - 荣誉殿堂（赛事/任务获奖名单）
- `submit_code/` - 一键提交脚本（CANNJudge → Fork → PR → `/compile`）
- `tasklist/` - 社区任务设计文档（历史归档）
- `.gitcode/` - CI 流水线配置

> 各赛事、任务的具体目录结构见 [DIRECTORY_STRUCTURE.md](DIRECTORY_STRUCTURE.md)。

### 赛事类型说明
- **官方赛事**：如 CANN 全国挑战赛、算子天梯赛、算子挑战赛等
- **高校赛事**：各高校/赛区基于 CANN 平台举办的赛事
- **行业/区域赛事**：各行业/区域基于 CANN 平台举办的赛事
- **开源任务**：CANN 社区发起的开源课题/社区任务

## 🚀 如何参与

### 1. 选择赛事目录
根据您参与的赛事类型，选择对应的目录：
| 赛事类型 | 目录路径 |
| --- | --- |
| 官方赛事 | `01_official/{赛事名称}-{年份}/` |
| 算子挑战赛（按赛题组织） | `01_official/operator-challenge/{赛季}/submissions/{算子名}/{团队名}/` |
| 高校/赛区赛事 | `03_university/{赛事名称}-{年份}/{preliminary\|final}/submissions/{团队目录}/` |
| 行业/区域赛事 | `02_enterprise/regional/{赛事名称}-{年份}/`、`02_enterprise/industry/{赛事名称}-{年份}/` |
| 开源课题/社区任务 | `04_tasks/01_community-task-2026/tasklist/{编号-算子名}/{您的目录}/` |

### 2. 作品提交规范
在对应赛事的 `submissions/` 目录下创建您的团队目录。通用模板：

```
{团队目录}/
├── README.md          # 作品说明文档（必选）
├── code/              # 源代码（必选）
│   ├── src/           # 核心源码
│   ├── scripts/       # 脚本文件
│   └── requirements.txt  # 依赖说明
├── model/             # 模型文件（可选）
├── results/           # 实验结果（可选）
└── docs/              # 相关文档（可选）
```

**命名规则（通用模板）：**
- `team-id`: 团队ID，支持多种格式：
  - 数字编号：team01, team02（推荐用于团队赛）
  - 自定义名称：awesome-team, ai-experts（适合个人赛或已有团队名称）
  - 个人ID：user123, developer-name（个人赛使用）
- `school`: 学校/组织代码（如 nju, seu, regional）
- `work-title`: 作品标题（使用短横线分隔，如 image-classification）

> ⚠️ **算子类竞赛的团队目录通常直接使用 `{学校}_{队伍名}`（如 `nju_7NTplus1`、`NUAA_quanbudoudui`）。**
> 各类赛事/赛区的目录命名与提交要求可能不同，**请以对应赛事目录内的 `README.md` / `CONTRIBUTING.md` 为准**。

### 3. 提交方式
1. **Fork** 本仓库到您的账号；
2. 从 `upstream/master` 切出分支，分支名建议 `submit/{学校代码}_{队伍名}/{算子名}`；
3. 按上述规范添加文件并提交（commit 邮箱需与已签署 CLA 的邮箱一致）；
4. 提交 **Pull Request**，等待评审合入。

**算子挑战赛**可使用 `submit_code/submit_code.sh` 一键完成：
从 CANNJudge 下载已通过的算子代码 → 组织目录结构 → Fork → 建分支 → 提交 PR → 评论 `/compile` 触发编译流水线。
用法与前置条件见 [submit_code/README.md](submit_code/README.md)。

### 4. 提交要求
- 确保代码可运行、文档完整
- 提供清晰的 README.md 说明
- 遵循赛事特定的提交要求

## 📝 提交指南
详细的作品提交规范请参考 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 📄 许可证
本仓库采用 MIT 开源协议。

## 🤝 联系我们
- 竞赛论坛：https://gitcode.com/cann/cann-ops-competitions/discussions
- Issues：https://gitcode.com/cann/cann-ops-competitions/issues

## 🙏 致谢
感谢所有参与 CANN 开源社区竞赛的开发者和贡献者！
