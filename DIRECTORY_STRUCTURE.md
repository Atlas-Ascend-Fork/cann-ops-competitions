# CANN 开源社区竞赛作品仓库目录结构

## 📁 顶层目录结构
```text
cann-ops-competitions/
├── README.md               # 仓库说明、提交指南、目录导航
├── LICENSE                 # 开源协议
├── CONTRIBUTING.md         # 作品提交规范
├── DIRECTORY_STRUCTURE.md  # 目录结构说明（本文档）
├── 01_official/            # 官方赛事
├── 02_enterprise/          # 行业/区域赛事
├── 03_university/          # 高校赛事
├── 04_tasks/               # 开源课题/社区任务
├── 05_honor/               # 荣誉殿堂（赛事/任务获奖名单）
├── submit_code/            # 一键提交脚本（CANNJudge → Fork → PR → /compile）
├── tasklist/               # 社区任务设计文档（历史归档）
└── .gitcode/               # CI 流水线配置
```

## 🏛️ 官方赛事目录 (01_official/)
```text
01_official/
├── cann-challenge-2025/         # CANN 全国挑战赛 2025
│   ├── README.md                # 赛事说明文档
│   ├── resources/               # 开发资源
│   └── submissions/             # 作品提交目录（通用模板）
│       └── team01_zhangsan_convolution-optimization/
├── cann-ops-ladder-2026/        # 算子天梯赛 2026（按月组织赛题）
│   ├── README.md
│   ├── CONTRIBUTING.md
│   ├── June/{算子名}/README.md
│   └── July/{算子名}/README.md
└── operator-challenge/          # CANN 算子挑战赛（历届）
    ├── README.md
    ├── cann-ops-challenge-S8/           # S8 赛季
    │   ├── README.md
    │   ├── resources/                   # 赛题资源
    │   └── submissions/{算子名}/{团队名}/   # 按「算子名/团队名」两级组织
    └── operator-challenge-champ2/       # 冠军赛（Erfinv/GeluV2/IsNan/TensorEqual）
        ├── README.md
        ├── resources/
        └── submissions/{算子名}/{团队名}/
```

## 💼 行业/区域赛事目录 (02_enterprise/)
```text
02_enterprise/
├── regional/              # 区域赛
│   └── ai-optimization-contest-2025/   # AI 优化挑战赛 2025
│       └── README.md
└── industry/              # 行业赛
```

## 🎓 高校赛事目录 (03_university/)
```text
03_university/
├── CANN-HCCL-{赛区}-Competition-2026/   # HCCL 通信库创新大赛（各赛区，如 GHM/
│   ├── README.md                        #   NorthChina/Northeast/Western/YangtzeRiverDelta）
│   ├── images/                          # 赛事图片资源
│   ├── preliminary/                     # 初赛
│   │   └── submissions/{团队目录}/
│   └── final/                           # 决赛
│       └── submissions/{团队目录}/
├── CANN-ops-challenge-2026-jiangshan/   # CANN 算子挑战赛（江山赛区）
│   ├── README.md
│   ├── images/
│   ├── preliminary/
│   └── final/
│       ├── README.md
│       ├── CONTRIBUTING.md              # 本赛区提交规范（优先遵循）
│       ├── problems/{赛题}.md            # 赛题说明
│       └── submissions/{团队目录}/code/{算子名}/
├── CANN-ops-test-challenge-2026/        # 昇腾 CANN 算子测试赛
│   ├── README.md / CONTRIBUTING.md / training.md
│   ├── preliminary/
│   └── final/submissions/{团队目录}/
├── fdu/CANN-ops-fdu-challenge-2026/     # 复旦大学赛事
└── submission_example/                  # 提交示例（模板参考）
    ├── README.md
    └── submissions/README.md
```

## 💼 开源课题/社区任务目录 (04_tasks/)
```text
04_tasks/
└── 01_community-task-2026/      # 2026 年社区任务
    ├── README.md                # 任务介绍
    ├── docs/{年月}/              # 任务说明书（如 202604/Equal_task_doc.md）
    ├── resources/               # 任务相关资源（design_template.md、图片等）
    └── tasklist/                # 任务清单与提交
        └── {编号-算子名}/         # 如 09-41-torch_sparse_utils-950
            └── {提交者}/
                ├── docs/design.md
                └── code/
```

## 🏅 荣誉殿堂目录 (05_honor/)
```text
05_honor/
├── README.md
├── competitions/{赛事}-honor-list.md   # 赛事获奖名单
└── tasks/                              # 社区任务获奖记录
```

## 🛠️ 提交流程目录 (submit_code/)
```text
submit_code/
├── README.md          # 使用说明、前置条件、执行步骤
└── submit_code.sh     # 一键提交脚本（CANNJudge 下载 → Fork → 分支 → PR → /compile）
```

## 📝 作品提交目录结构

不同赛事类型的提交目录结构不同，请对号入座：

### 1) 通用模板（CONTRIBUTING.md）
```text
{submissions}/{team-id}_{school}_{work-title}/
├── README.md          # 作品详细说明文档
├── code/              # 源代码目录
│   ├── src/           # 核心源码
│   ├── scripts/       # 脚本文件
│   └── requirements.txt  # 依赖说明
├── model/             # 模型文件（可选）
├── results/           # 实验结果（可选）
└── docs/              # 相关文档（可选）
```

### 2) 算子挑战赛（算子名/团队名 两级）
```text
{submissions}/{算子名}/{团队名}/
├── README.md            # 作品说明
├── build.sh             # 编译脚本
├── CMakeLists.txt       # 顶层 CMake
├── CMakePresets.json    # CMake 预设
├── op_host/             # Host 侧实现
└── op_kernel/           # Kernel 侧实现
```

### 3) 高校/赛区赛事（学校_队伍名）
```text
{preliminary|final}/submissions/{学校代码}_{队伍名}/
├── README.md
└── code/{算子名}/
    ├── op_host/
    └── op_kernel/
```

### 4) 社区任务（按任务清单编号）
```text
tasklist/{编号-算子名}/{提交者}/
├── docs/design.md       # 设计文档
└── code/                # 实现代码（如任务要求）
```

> ⚠️ **命名优先级**：赛事/赛区目录内的 `README.md`、`CONTRIBUTING.md` 若规定了命名或目录要求，**以它为准**。
> 常见团队目录命名：`{学校代码}_{队伍名}`（如 `nju_7NTplus1`）、`{学校}+{队伍名}`、`{学校}-{队伍名}`。

## 🌟 示例作品展示（均取自本仓真实目录）

### 官方赛事示例
- **赛事**: CANN 全国挑战赛 2025
- **路径**: `01_official/cann-challenge-2025/submissions/team01_zhangsan_convolution-optimization/`

### 算子挑战赛示例
- **赛事**: CANN 算子挑战赛 冠军赛（Erfinv）
- **路径**: `01_official/operator-challenge/operator-challenge-champ2/submissions/Erfinv/{团队名}/`

### 高校赛区示例
- **赛事**: CANN 算子挑战赛（江山赛区）决赛
- **路径**: `03_university/CANN-ops-challenge-2026-jiangshan/final/submissions/nju_7NTplus1/code/batch_to_space/`

### 社区任务示例
- **任务**: torch_sparse 工具类接口开发（950）
- **路径**: `04_tasks/01_community-task-2026/tasklist/09-41-torch_sparse_utils-950/vanerin/docs/design.md`

## 🚀 使用指南

### 1. 查找赛事
根据赛事类型和年份在对应目录下查找：
- 官方赛事：`01_official/{赛事名称}-{年份}/`
- 算子挑战赛：`01_official/operator-challenge/{赛季}/`
- 高校赛事：`03_university/{赛事名称}-{年份}/`
- 行业/区域赛事：`02_enterprise/industry/{赛事名称}-{年份}/`、`02_enterprise/regional/{赛事名称}-{年份}/`
- 开源任务：`04_tasks/01_community-task-2026/`

### 2. 提交作品
在对应赛事的 `submissions/` 目录下创建团队目录，按照该赛事的命名规范和目录结构提交作品；
算子挑战赛推荐使用 `submit_code/submit_code.sh` 一键提交。

### 3. 查找资源
赛事相关的数据集、基准代码、工具等资源存放在各赛事目录下的 `resources/` 目录中；
社区任务的设计文档模板见 `04_tasks/01_community-task-2026/resources/design_template.md`。

## 🔧 维护说明
1. **新增赛事**: 在对应类型目录下创建新的赛事目录（保持 `NN_` 前缀编号连续）
2. **目录清理**: 定期清理过期或无效的目录和文件
3. **结构更新**: 根据实际需求动态调整目录结构
4. **文档同步**: 目录结构变化时，请同步更新本文件与 `README.md`
