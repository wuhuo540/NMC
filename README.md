# NeuMatC 论文复现（arXiv:2511.22934）

这是一个**从零实现**的 NeuMatC 复现工程，目标是复现论文提出的核心思想：

- 用低秩潜在张量 + MLP 参数映射学习 `p -> 矩阵运算结果`；
- 训练时结合监督点损失 + 代数结构一致性损失（无监督配点）；
- 用 failure-informed adaptive sampling 自适应扩充配点。

> 论文链接：https://arxiv.org/abs/2511.22934

## 1. 安装

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

如果你在 Windows (PowerShell)：

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

如果出现 `ModuleNotFoundError: No module named 'torch'`，请按 PyTorch 官方安装器选择你的系统并安装：  
https://pytorch.org/get-started/locally/

常见 Windows CPU 命令：

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

## 2. 复现实验

### 2.1 参数化矩阵求逆

```bash
python train_inversion.py --epochs 800 --device cpu
```

### 2.2 参数化矩阵 SVD

```bash
python train_svd.py --epochs 1000 --device cpu
```

## 3. 实现对应论文要点

- **低秩连续映射**：`Y(p) = C ×_3 phi_theta(p)`（实现中等价为 `vec(Y)=C@phi(p)`）。
- **结构感知损失**：
  - 求逆任务：`||A(p)X(p)-I||_F^2`
  - SVD 任务：重构误差 + 正交约束误差
- **失败驱动自适应采样**：在候选参数上按残差筛选高失败区域点加入配点集。

## 4. 说明

- 该仓库是工程复现版，不是论文作者官方代码。
- 默认使用合成参数化矩阵，便于快速验证方法正确性与速度收益。
