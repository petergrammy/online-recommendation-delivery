# 库存约束下的在线 Top-K 推荐

打开根目录的 `online_recommendation_report.pdf` 即可阅读最终报告。第 3、4 节回答题目中的前两问，第 5 节说明在线策略，附录 C.1 给出伪代码。附录表 B.2 汇总五组课程数据的收入、期末库存与遗憾，表中分别列出精确期望值和一次购买模拟的结果。

## 提交文件

| 路径 | 用途 |
| --- | --- |
| `online_recommendation_report.pdf` | 论文最终稿 |
| `code/recommendation.py` | 在线策略、库存更新、离线基准与精确求值 |
| `code/run_policy.py`、`code/instance.json` | 在指定到达序列上运行策略，可调整实例参数 |
| `code/tests.py`、`code/requirements.txt` | 自动化测试与 Python 依赖 |
| `online recommendation/data/` | 题目提供的五组到达序列 |
| `results/` | 实验数据及逐期决策记录，主策略的记录为 `traces/trace_D*_LP-Dual.csv` |
| `paper/` | 论文 LaTeX 源码、插图、表格与数值宏 |
| `code/experiments.py`、`code/make_assets.py` | 复现实验及生成论文图表 |

## 运行策略

在解压后的目录中打开终端。论文实验使用 Python 3.11.9 和 Gurobi 13.0.3。以下命令使用同版本求解器，便于复现论文选用的对偶解。

```bash
cd code
python -m pip install -r requirements.txt "gurobipy==13.0.3"
python tests.py
python run_policy.py "../online recommendation/data/arrivals_dataset_1.csv" --output trace_D1.csv
```

默认运行主策略 `LP-Dual`。按默认种子运行第一组数据，应得到收入 678、期末库存 `[0, 10, 12]`、离线 LP 上界 706、遗憾 28、缺货推荐 0 次。`trace_D1.csv` 逐期记录推荐集合、购买结果、累计收入和库存变化。五组论文实验各自使用独立随机流，详见 `experiments.py` 的 `run_simulation`。

自定义 CSV 使用 `t,i_t` 两列，期数从 1 连续编号，顾客类型取 1 到 m。可用 `--instance instance.json` 调整价格、购买概率、库存、到达率与推荐位数，用 `--reps 1000` 取多次购买模拟的平均值。命令行还支持 `LP-FD`、`Greedy` 和 `Alg1` 三种对照策略。

## 复现实验与编译论文

从 `code/` 运行以下命令。前两行分别生成常规实验和六个较大实例的压力测试结果。只需查看结果时，可直接打开包内的 CSV 和 PDF。生成中文图表需要 Matplotlib 可用的中文字体，如 Noto Sans CJK SC。

```bash
python experiments.py all --workers 4
python experiments.py stress --workers 3
python make_assets.py
```

从 `code/` 切换到 `paper/` 后，用带有 ctex 和 Fandol 字体的 XeLaTeX 编译。最后一步为 PDF 嵌入可检索的中文字符映射。

```bash
cd ../paper
mkdir -p build
xelatex -output-directory=build main.tex
xelatex -output-directory=build main.tex
xelatex -output-directory=build main.tex
python ../code/embed_cjk_map.py build/main.pdf ../online_recommendation_report.pdf
```

## 主要结果（五组数据，精确期望值）

| 策略 | 平均期望收入 | 平均遗憾 | 最大遗憾 |
|---|---|---|---|
| 算法 1（不检查库存） | 693.394 | 12.606 | 12.606 |
| 贪心算法 | 695.550 | 10.450 | 11.168 |
| LP 有限差分 | 695.490 | 10.510 | 11.058 |
| **LP 对偶价格（主策略）** | **695.894** | **10.106** | **10.740** |
| 预知类型序列的最优值 | 696.062 | 9.938 | 10.525 |

离线 LP 上界为 706。五组数据上，预知顾客顺序时最高期望收入平均为 696.062，和流体上界相差 9.938。主策略相对贪心算法平均多赚 0.344，与预知序列最优策略的差距缩小 67.1%。

按每组数据一次购买模拟的实现值计算，主策略的五条收入为 678、710、680、660、656，平均样本遗憾 29.2，最大样本遗憾 50。表中遗憾对所有购买路径取条件期望；两组数值对应不同的评价口径。
