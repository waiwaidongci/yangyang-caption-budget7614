# 两组共用字段预算 · two_team_budget

两个字幕组各自基于本组退修样本挑选对 `needs_recut` 互信息最高、且组内不冗余
的渲染检测字段，并在**下一班的共用字段预算**下完成独立审核、并发领用、退回
重选和交接。纯 Python 标准库实现，无第三方依赖。

## 规则到实现的对应

| 业务规则 | 实现位置 |
|---|---|
| 各组按本组退修样本的互信息排序选字段 | `statistics.field_profile`（分位数离散化后的离散互信息，单位 nats） |
| 避开组内冗余 | `planning.candidates_for_team`，按 MI 排名贪心，`|Pearson 相关| >= 0.86` 的字段被先到字段压掉（沿用主工程阈值） |
| 下一班共用字段预算，重合字段只算一次 | `planning.plan_joint`，约束为 `|S_a ∪ S_b| <= shared_budget` |
| 尽量抬高两组总互信息中的较小值 | `plan_joint` 穷举两组候选子集，按 maximin（再按总 MI、预算占用、字典序）取最优 |
| 两组分别审核，先获批的可以领用 | `lifecycle.TwoTeamCoordinator.review` / `.claim`，组状态机 `planning → approved → claimed` |
| 字段被退回：剔除后重选并重审，已领用名单照采，重选仍计入总预算 | `planning.replan_after_rejection` + `_replan_locked`，已领用联合集作为不可动占用，只对新增字段计费 |
| 凑不出可用名单就暂缓该组 | 候选为空时状态置 `suspended`，领用请求返回 `team_suspended` |
| 并发领用守住总预算，重试不重复占额 | 协调器单锁 + `(team, idempotency_key)` 去重表；重叠字段零成本，超额返回 `budget_exceeded` |
| 交接清单以实际领用为准 | `handoff()` 只汇总 `claimed` 字段，并再次校验预算不变量 |

## 目录

```
two_team_budget/
├── __init__.py
├── statistics.py        # 分位数分箱、离散互信息、Pearson 相关
├── planning.py          # 单组候选、联合 maximin 规划、退回重选
├── lifecycle.py         # 审核/领用状态机、并发与幂等、交接清单
├── demo/
│   ├── sample.py        # 确定性合成的两组退修样本（标准库 random）
│   └── run_demo.py      # 端到端走查
└── tests/
    └── test_workflow.py # 20 个 unittest 用例
```

## 运行

```bash
# 测试
python3 -m unittest two_team_budget.tests.test_workflow -v

# 端到端演示：联合规划 → a 组审核领用 → 幂等重试 → b 组退回一字段 → 重选重审 → 交接
python3 -m two_team_budget.demo.run_demo
```

## 状态机

```
planning ──approve──▶ approved ──claim（预算内）──▶ claimed
   │                     │
   │reject(带字段)       └─claim（超额）─▶ 拒绝占额，返回 budget_exceeded，可稍后重试
   ▼
resubmitting ──approve──▶ approved ──claim──▶ claimed
   │
   └─重选无可行名单──▶ suspended（暂缓，交接清单中列入 suspended_teams）

planning ──reject(不带字段)──▶ rejected（整单退回，不能领用）
```

## 关键设计说明

1. **maximin 穷举**：字段总数只有 5 个，候选子集数量很小，直接穷举保证全局
   最优，并用与主工程一致的字典序打破平分，重跑结果稳定。测试中用独立
   oracle 重新枚举全部可行组合校验最优性。
2. **预算计费口径**：任何时刻计费的是「实际已领用联合集 ∪ 本次新名单」的
   大小；与已领用字段重合的部分不重复计费。退回重选时他组已领用名单原样
   保留并继续占用预算。
3. **并发模型**：内存协调器用一把可重入锁包住所有状态变更，`claim` 的
   幂等键先查后写均在临界区内，因此 20 路并发重试只会产生一个领用请求，
   混合流量下预算不变量有测试守护。迁移到 PostgreSQL 时，对应做法是
   `SELECT ... FOR UPDATE` 事务行锁 + 领用请求唯一键，与主工程 `runs.claim`
   的 `SKIP LOCKED` 模式一致。
4. **零依赖**：互信息用频率法直接计算，连续字段先做等频分箱（并列值同箱），
   相关系数用 Pearson；因此在没有 numpy/sklearn 的环境中也能运行与验证。
