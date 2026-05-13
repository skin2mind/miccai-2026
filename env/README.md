# skin2mind 环境配置文件

本目录包含 `skin2mind` conda 环境的完整导出文件。

## 文件说明

- **skin2mind_requirements.txt**: pip 格式的依赖列表
- **skin2mind_environment.yml**: conda 格式的完整环境配置

## 环境信息

- **环境名称**: skin2mind
- **Python 版本**: 3.10.19
- **路径**: `/fs04/scratch2/he12/gracel/miniconda3/envs/skin2mind`

## 核心依赖

### 深度学习框架
- PyTorch: 2.10.0+cu128 (CUDA 12.8)
- Transformers: 5.1.0
- Accelerate: 1.12.0

### 数据处理
- NumPy: 1.26.4
- Pandas: 2.3.3
- Scikit-learn: 1.7.2
- SciPy: 1.15.3

## 使用方法

### 使用 conda 重建环境

```bash
conda env create -f env/skin2mind_environment.yml
conda activate skin2mind
```

### 使用 pip 安装依赖

```bash
pip install -r env/skin2mind_requirements.txt
```

**注意**: 如果使用 pip 安装，需要先创建 Python 3.10 环境，并且某些 CUDA 相关的包可能需要根据系统配置调整。

## 注意事项

1. 此环境配置了 CUDA 12.8 支持，适用于 GPU 计算节点
2. 在非 GPU 节点上检查时，`torch.cuda.is_available()` 可能返回 `False`，但在 GPU 节点上应该正常工作
3. 某些包（如 `packaging`）在 requirements.txt 中使用了标准版本号，但在实际环境中可能有本地构建路径

## 更新日期

2026-01-26

