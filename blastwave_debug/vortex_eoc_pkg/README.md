# 涡收敛阶 (paper 2, Table 1) — AutoDL 一键跑

24 个算例(6 个 $\rho_0$ × 4 个网格),跑完直接输出可粘进 `paper.tex` 的 LaTeX 表。

## 1. 装依赖(只需一次)

```
apt-get update && apt-get install -y g++ libeigen3-dev
```

只要这两个。**不需要** Boost、CUDA、conda。本地验证环境:g++ 13.3、Eigen 3.4。
编译需要 C++17(`<filesystem>`)和 OpenMP,g++ 7 以上都行。

## 2. 跑

**务必放在 tmux 里**,SSH 一断前台任务就没了:

```
tmux new -s eoc
cd /root/autodl-tmp/vortex_eoc_pkg
bash run.sh
```

退出用 `Ctrl-B` 再按 `D`;回来用 `tmux attach -t eoc`。

`run.sh` 默认用 `nproc` 个并发、每个 1 线程。要自己指定并发数:`bash run.sh 16`。

## 3. 取结果

```
eoc_run/eoc_table.tex    <- 完整 table 环境,直接粘进 paper.tex 替换 tab:vortex_eoc_o3
eoc_run/eoc_table.md     <- 同样的表,Markdown,方便肉眼看
eoc_run/eoc_table.csv    <- 同样的数,六位有效数字
eoc_run/results.json     <- 原始结果,断点续跑用
```

## 4. 断了怎么办

**同一条命令再跑一遍就行。** 驱动每跑完一个算例就立刻把结果写进
`results.json`,重跑时已完成的算例会跳过,只补没跑完的。重新编译只花一分钟。

想从头来过就删掉 `eoc_run/results.json`。

## 5. 时间预算与核数

总计算量约 **11 CPU 小时**。关键是:**瓶颈是单个算例,不是总量。**
$\rho_0=10^{-5}$、$N=256$ 那一个单核要约 3.2 小时,所以正确做法是
**给每个算例多个线程**把这条关键路径压下去,而不是同时跑很多个算例。

`run.sh` 默认按 `nproc` 自动分成 4 条泳道:

| 核数 | 自动配置 | 预计墙钟 |
|---|---|---|
| 4 | jobs=4 threads=1 | ~4 小时 |
| 8 | jobs=4 threads=2 | ~2 小时 |
| 16 | jobs=4 threads=4 | ~1 小时 |
| **32** | **jobs=4 threads=8** | **~40 分钟** |

要自己定:`bash run.sh 4 8`(4 个并发 × 8 线程)。

## 6. 线程数与可复现性

实测(本机 4 核,$N=128$、$\rho_0=1$):

| 线程 | 墙钟 | 结果 |
|---|---|---|
| 1 | 251 s | rho=7.50572e-05 |
| 4 | 82 s | rho=7.50572e-05 |

**3.06 倍加速(76% 效率),打印出的每一位都相同。**

但在 $N=32$ 上,2 线程与 1 线程在**第 6 位有效数字**上差一位
(5.47326e-06 vs 5.47327e-06)。来源不是本代码的 OpenMP 归约 —— 那些全是
`max`/`min`,精确可交换 —— 而是 Eigen 在 GMRES 内部的并行求和。

表只打 3 位有效数字、EOC 只打 2 位小数,这个量级(相对 $2\times10^{-6}$)
**完全看不见**。所以多线程放心用。

唯一的例外:**如果要和单线程结果做逐位对比,两边必须用同样的线程数。**

## 7. 这版代码是什么

`Final_emb_omp_clean.cpp` = 干净版,即论文描述的算法本身:

- flattener 就是 `eq:flattener`/`eq:sp` 的 $\sigma=\max(s^p_i,s^p_{i+1})$,$\varsigma=1/2$
- $\delta_k$ **没有**那个 0.75 封顶(旧表就是被它影响的)
- 没有 $\chi$ 进 flattener,没有 J-guard,没有密度点值 guard

不需要任何运行时开关 —— 默认就是论文配置,这正是换用它的理由。

已验证:在 $\rho_0=10^{-5}$、$N=32$ 上,本版与"打补丁版 + `hllemflat=3 hllemcap=0`"
**逐位相同**(`rho=5.47326e-06 u=0.536908 p=0.00586489`)。

## 8. 想改参数

```
python3 run_vortex_eoc.py --src Final_emb_omp_clean.cpp --domain L5 \
    --cfl 0.2 --jobs 8 --threads 1 \
    --rho0 1,0.1,0.01,0.001,0.0001,0.00001 \
    --N 32,64,128,256 \
    --outdir $PWD/eoc_run
```

`--cfl` 会自动写进表的 caption。`--N 32,64,128` 可以先把便宜的 18 个跑出来,
再用完整 `--N` 补那 6 个 256²(同一个 outdir,会自动跳过已完成的)。
