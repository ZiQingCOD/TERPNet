# 实验手册（M1 Pro · 16 GB · MPS）

本目录是本机真实跑实验的工作区。目标：把三区（The Visual Computer）审稿最可能要求的四件事做出来，
并且**每一件都对应论文里的一张表**。

数据集已确认可用：

```
data/COD/
├── Train/{Imgs,GT,Edge}          4,040
└── Test/{CAMO 250, COD10K 2,026, NC4K 4,121, CHAMELEON 76}
```

The three releases are public; place them under `data/COD/` in the layout above. The
paths are set once, in the `data` block of `experiments/config_b4.json`.

---

## 1. 实测速率（不是估计值）

| 项 | 实测 |
|---|---|
| 训练一步（B4，352²，batch 8，MPS） | **0.60 s** |
| 一个 epoch（4,040 图 / batch 8 = 505 iter） | **5.0–5.3 min** |
| 60 epochs（本机默认协议） | **≈ 5.3 h / run** |
| 一次完整评测（三个测试集，6,397 图） | ≈ 10 min |
| 参数量 / 算力 / 速度 | **20.81 M / 11.3 GFLOPs / 49.0 ± 6.8 FPS**（352², batch 1） |

> 16 GB 统一内存下 batch 8 @352² 可用；batch 12 会开始换页（pageout），不建议。
> 首次运行时系统提示内存 29% 可用，属正常。

---

## 2. 正在跑什么

队列已启动（`caffeinate` 防休眠，后台运行）：

```bash
python experiments/queue.py --run --only prof main op
```

| 顺序 | 任务 | 对应论文项 | 时长 |
|---|---|---|---|
| ✅ 已完成 | `prof_b4` | ④ FPS / 参数量 / FLOPs | 4 min |
| 1 | `main_b4_s0` | ② 主表 seed 0 | 5.3 h |
| 2 | `op_multiply_s0` | ① 算子对照 seed 0 | 5.3 h |
| 3 | `main_b4_s1` | ② seed 1 | 5.3 h |
| 4 | `op_multiply_s1` | ① seed 1 | 5.3 h |
| 5 | `main_b4_s2` | ② seed 2 | 5.3 h |
| 6 | `op_multiply_s2` | ① seed 2 | 5.3 h |

**合计 ≈ 32 h**（≈ 1.5 天连续跑）。做完 2 之后就已经有**第一组配对对照**（seed 0），可以先看趋势。

剩下的（还没启动，随时可加）：

```bash
python experiments/queue.py --run --only fus    # 交错融合 vs concat，2 runs，10.6 h
python experiments/queue.py --run --only thr    # 梯度标签 4 个变体，4 runs，21 h
```

---

## 3. 随时可以做的三件事

```bash
# 看进度 / 剩余时间
python experiments/queue.py --list

# 中断（下次用同一条命令续跑，已完成的会自动跳过）
pkill -f "experiments/queue.py"; pkill -f "tools/train.py"

# 汇总成论文表格（随时可跑，只汇总已完成的）
python experiments/aggregate.py
python experiments/aggregate.py --table op
```

结果文件：`experiments/results/<job>.json`（每个任务的三个测试集指标）
日志：`experiments/logs/queue_*.log`、`experiments/runs/<job>/log.csv`

---

## 4. 结果怎么进论文

`aggregate.py` 直接输出可粘贴的 Markdown：

| 输出 | 替换论文里的 | 说明 |
|---|---|---|
| `--table main` | Table 2 的 TERPNet 行 | mean ± s.d. over seeds |
| `--table op` | Table 7 之后新增的"算子对照"表 | 同 seed 配对差 |
| `--table thr` | Table 6（现在是空的敏感性表） | 每个变体 1 seed，表注写明 |
| `--table prof` | §4.5 的 FPS 句 | 已可用：49.0 ± 6.8 FPS (M1 Pro) |

**写法要点（避免被审稿人挑）**：

- 这些 run **从随机初始化开始**、60 epochs、batch 8，与论文原表（ImageNet 预训练、100 epochs、batch 36）
  **不可直接比**。所以论文里要写成"re-run under a single protocol on one machine"，用于
  **seed 方差**与**算子对照**，而不是替换已报告的绝对精度。
- 换 seed 的实验必须报 **mean ± s.d.**，并说明"所有差值小于 2σ 的结论不作主张"。
- 算子对照要报**配对差**（同 seed 相减），这比两个平均值更能说明问题。
- FPS 必须写硬件：`49.0 ± 6.8 FPS on an Apple M1 Pro (MPS), batch 1, 352²`，
  并声明与 GPU 数字不可比。

---

## 5. 预期与判读

| 观察 | 含义 | 论文怎么写 |
|---|---|---|
| `op` 的 ΔS_α 三个 seed 同号且 > 2σ | 插入式确实更好 | 贡献 1 可以从"假设"升级为"发现"，标题站得住 |
| ΔS_α 同号但 < 2σ | 方向一致、幅度不显著 | 维持现在的写法（Appendix B + 主文"不作算子级主张"） |
| ΔS_α 符号不一致 | 算子无差别 | 明确写成负结果，贡献改为系统集成 + 效率 |
| 主表 3 seeds 的 s.d. ≈ 0.003–0.008 | 与文献一致 | 说明现有 0.002–0.009 的领先确实在噪声内，措辞保持克制 |
| 主表 s.d. 意外地小（< 0.002） | 说明这些领先可能是真的 | 可以在 §5.1 把"leads among"写得更强一档 |

---

## 6. 一条命令的完整复现（给审稿人）

```bash
pip install -r requirements.txt
python experiments/queue.py --run            # 全部 12 个训练任务 + 性能剖析
python experiments/aggregate.py              # 所有表格
```

数据路径写在 `experiments/config_b4.json` 的 `data` 段里，换机器只需改这一处。
