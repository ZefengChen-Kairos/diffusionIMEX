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

## 5. 时间预算

总计算量约 **11 CPU 小时**。但 $\rho_0=10^{-5}$、$N=256$ 那一个算例单独就要
**约 3.2 小时**(11500 秒,单线程),它是串行的,再多核也压不下去。所以:

| 核数 | 预计墙钟 |
|---|---|
| 8 | ~3.5 小时 |
| 16 | ~3.2 小时 |
| 32 | ~3.2 小时 |

**超过 8 核收益很小**,瓶颈是那一个最长的算例。选机器按便宜来就行,8–16 核足够。

## 6. 为什么线程固定为 1

OpenMP 的归约次序随线程数变化,会改掉末几位。固定 `--threads 1` 保证结果
可复现、也和论文里其他数据同口径。**不要改成多线程。**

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
