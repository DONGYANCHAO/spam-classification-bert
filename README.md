# Spam Classifier BERT

[![CI/CD Pipeline](https://github.com/your-username/spam-classifier-bert/actions/workflows/ci.yml/badge.svg)](https://github.com/your-username/spam-classifier-bert/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

基于 PyTorch + HuggingFace Transformers 的二进制垃圾邮件分类 BERT 微调项目，包含完整的工程化落地方案。

## 功能特性

- **BERT 微调**: 基于 `bert-base-chinese` 的中文垃圾邮件分类
- **Docker 容器化**: 多阶段构建，最小化镜像体积
- **CI/CD 流水线**: GitHub Actions 自动化测试、构建、部署
- **MLflow 集成**: 完整的模型生命周期管理
- **代码质量**: Black、isort、mypy、flake8、pylint 代码检查
- **单元测试**: pytest 测试框架，覆盖率报告

## 项目结构

```
spam-classifier-bert/
├── .github/
│   └── workflows/
│       └── ci.yml              # GitHub Actions CI/CD 配置
├── scripts/
│   └── mlflow_utils.py         # MLflow 管理工具
├── src/
│   ├── __init__.py
│   ├── config.py               # 配置管理
│   ├── dataset.py              # 数据集处理
│   ├── model.py                # 模型定义
│   ├── train.py                # 训练脚本
│   └── predict.py              # 推理脚本
├── tests/                      # 单元测试
├── data/                       # 数据目录
├── models/                     # 模型保存目录
├── outputs/                    # 输出目录
├── logs/                       # 日志目录
├── Dockerfile                  # Docker 构建文件
├── docker-compose.yml          # Docker Compose 配置
├── mlflow_server.yml           # MLflow 服务配置
├── build.sh                    # Docker 构建脚本
├── run.sh                      # Docker 运行脚本
├── requirements.txt            # 依赖包
├── pyproject.toml              # 项目配置
└── README.md                   # 项目说明
```

## 快速开始

### 环境要求

- Python 3.9+
- Docker (可选)
- 8GB+ 内存 (推荐)

### 本地开发环境搭建

1. **克隆仓库**

```bash
git clone https://github.com/your-username/spam-classifier-bert.git
cd spam-classifier-bert
```

2. **创建虚拟环境**

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows
```

3. **安装依赖**

```bash
pip install -r requirements-dev.txt
```

4. **复制环境变量文件**

```bash
cp .env.example .env
# 根据需要修改 .env 文件
```

### 训练模型

#### 本地训练

```bash
# 基础训练
python -m src.train

# 使用自定义配置
MODEL_NAME=bert-base-chinese \
BATCH_SIZE=32 \
LEARNING_RATE=2e-5 \
NUM_EPOCHS=5 \
python -m src.train
```

#### Docker 训练

```bash
# 构建镜像
./build.sh

# 运行训练
./run.sh train

# 或直接使用 docker-compose
docker-compose --profile train up
```

### 模型推理

#### 单条文本预测

```bash
# 本地
python -m src.predict --text "恭喜您中奖了！"

# Docker
./run.sh predict --text "恭喜您中奖了！"
```

#### 批量预测

```bash
# 从 CSV 文件预测
python -m src.predict \
    --input-file data/test.csv \
    --output-file outputs/predictions.csv

# 从 JSON 文件预测
python -m src.predict \
    --input-file data/test.json \
    --output-file outputs/predictions.json
```

## Docker 使用指南

### 构建镜像

```bash
# 基础构建
./build.sh

# 指定标签
./build.sh -t v1.0.0

# 推送到 GitHub Container Registry
./build.sh -u your-username -p
```

### 运行容器

```bash
# 运行训练
./run.sh train

# 运行预测
./run.sh predict --text "测试消息"

# 交互式 shell
./run.sh bash

# 后台运行
./run.sh -d train
```

### Docker Compose

```bash
# 启动 MLflow 服务
docker-compose up -d mlflow

# 启动训练服务
docker-compose --profile train up

# 启动 Jupyter 开发环境
docker-compose --profile dev up -d

# 查看日志
docker-compose logs -f

# 停止所有服务
docker-compose down
```

## MLflow 模型管理

### 启动 MLflow 服务

```bash
# 使用 docker-compose
docker-compose up -d mlflow

# 或使用完整配置 (包含 PostgreSQL + MinIO)
docker-compose -f mlflow_server.yml up -d
```

访问 http://localhost:5000 查看 MLflow UI。

### MLflow 管理工具

```bash
# 列出实验
python scripts/mlflow_utils.py list-experiments

# 列出运行
python scripts/mlflow_utils.py list-runs --experiment spam-classifier-bert

# 列出注册模型
python scripts/mlflow_utils.py list-models

# 晋升模型版本
python scripts/mlflow_utils.py promote \
    --model spam-classifier \
    --version 1 \
    --stage Production

# 比较运行
python scripts/mlflow_utils.py compare \
    --run-ids abc123 def456

# 下载模型
python scripts/mlflow_utils.py download \
    --model spam-classifier \
    --stage Production \
    --output ./downloaded_model
```

## CI/CD 流水线

GitHub Actions 工作流包含以下任务：

1. **代码质量检查**
   - Black 代码格式化
   - isort 导入排序
   - flake8 代码检查
   - pylint 代码分析
   - mypy 类型检查

2. **自动化测试**
   - pytest 单元测试
   - 多 Python 版本 (3.9, 3.10)
   - 覆盖率报告

3. **Docker 构建**
   - 自动构建镜像
   - 推送到 GitHub Packages
   - 安全扫描

4. **模型训练** (手动触发)
   - 触发训练任务
   - 上传模型产物

### 触发训练任务

在 GitHub 仓库页面：
1. 进入 Actions 标签
2. 选择 CI/CD Pipeline
3. 点击 Run workflow
4. 勾选 "Trigger model training"
5. 点击 Run workflow

## 配置说明

### 环境变量

| 变量名 | 说明 | 默认值 |
|--------|------|--------|
| `MODEL_NAME` | 预训练模型名称 | bert-base-chinese |
| `MAX_SEQ_LENGTH` | 最大序列长度 | 128 |
| `BATCH_SIZE` | 批次大小 | 32 |
| `LEARNING_RATE` | 学习率 | 2e-5 |
| `NUM_EPOCHS` | 训练轮数 | 3 |
| `MLFLOW_TRACKING_URI` | MLflow 跟踪 URI | http://localhost:5000 |
| `USE_CUDA` | 是否使用 GPU | false |

### 配置文件

配置文件位于 `src/config.py`，支持从环境变量加载：

```python
from src.config import Config

config = Config()
print(config.model.name)
print(config.training.batch_size)
```

## 代码质量工具

```bash
# 代码格式化
black src/ tests/

# 导入排序
isort src/ tests/

# 类型检查
mypy src/

# 代码检查
flake8 src/ tests/
pylint src/

# 运行测试
pytest tests/ -v --cov=src --cov-report=html
```

## 测试

```bash
# 运行所有测试
pytest tests/

# 运行特定测试
pytest tests/test_model.py -v

# 运行快速测试 (排除慢测试)
pytest tests/ -m "not slow"

# 生成覆盖率报告
pytest tests/ --cov=src --cov-report=html
```

## 数据集格式

### CSV 格式

```csv
text,label
"这是一条正常消息",0
"恭喜您中奖了！",1
"明天下午开会",0
```

### JSON 格式

```json
[
  {"text": "这是一条正常消息", "label": 0},
  {"text": "恭喜您中奖了！", "label": 1}
]
```

## 模型输出

训练完成后，模型将保存在以下位置：

- **本地模型**: `./models/final_model/`
- **最佳模型**: `./outputs/best_model/`
- **MLflow**: 注册为 `spam-classifier`
- **混淆矩阵**: `./outputs/confusion_matrix.png`

## 性能指标

模型在测试集上的预期性能：

| 指标 | 值 |
|------|-----|
| Accuracy | > 0.95 |
| Precision | > 0.95 |
| Recall | > 0.95 |
| F1 Score | > 0.95 |

## 许可证

[MIT License](LICENSE)

## 贡献指南

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/amazing-feature`)
3. 提交更改 (`git commit -m 'Add amazing feature'`)
4. 推送分支 (`git push origin feature/amazing-feature`)
5. 创建 Pull Request

## 联系方式

如有问题或建议，欢迎提交 Issue 或 Pull Request。
