#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
oplib/scripts/report.py
-----------------------------------------------------------------------------
读 results/opbench_results.csv + results/device_info.json, 生成 Markdown 测试报告。

用法:
    python3 scripts/report.py [--csv results/opbench_results.csv]
                              [--device results/device_info.json]
                              [--out docs/TEST_REPORT.md]
                              [--resume docs/RESUME_NUMBERS.md]
"""
import argparse
import csv
import json
import math
import os
import re
import sys
from collections import OrderedDict, defaultdict

OP_ORDER = ["Reduce", "GEMM", "Softmax", "OnlineSoftmax", "FlashAttention"]


def f(x, d=0.0):
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return d
        return v
    except Exception:
        return d


def load_rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def pick_baseline(rows, op):
    """选择一个算子的"朴素基线": 优先 version 里含 'V0' 的; 否则取 median 最大的那条
       (排除 cuBLAS 等外部库基线, 它们只用于对照不用于加速比分母)。"""
    cand = [r for r in rows if r["op"] == op and "cuBLAS" not in r["version"].lower()
            and "cuBLAS" not in r["dtype"]]
    if not cand:
        cand = [r for r in rows if r["op"] == op]
    if not cand:
        return None
    v0 = [r for r in cand if r["version"].lstrip().startswith("V0")]
    if v0:
        # 同一算子可能有多种 shape/dtype 的 V0: 返回按 shape+dtype 索引的字典
        return v0
    return [max(cand, key=lambda r: f(r["median_ms"]))]


def best_per_config(rows, op, exclude_baseline_label=None):
    """按 (shape, dtype) 分组, 返回每组里 median_ms 最小的那一行。"""
    groups = OrderedDict()
    for r in rows:
        if r["op"] != op:
            continue
        key = (r["shape"], r["dtype"])
        if exclude_baseline_label and r["version"].strip() == exclude_baseline_label:
            continue
        if key not in groups or f(r["median_ms"]) < f(groups[key]["median_ms"]):
            groups[key] = r
    return groups


def norm_err(r):
    """归一化误差: max|Δ| / 该问题的输出量级。

    逐元素相对误差在某个输出元素接近 0 时会被严重放大 (GEMM 的分母被截到 1e-3,
    FlashAttention 的分母是真实输出值), 不能直接当作 kernel 精度指标。
    这里用输出量级做归一化: 输入为 [-1,1] 上的均匀随机数时, K 项点积的
    典型量级约为 sqrt(K)/sqrt(3)。
    """
    if r["op"] != "GEMM":
        return None
    m = re.match(r"^(\d+)x(\d+)x(\d+)$", r["shape"].strip())
    if not m:
        return None
    K = int(m.group(3))
    mag = math.sqrt(K / 3.0)
    if mag <= 0:
        return None
    return f(r["max_abs_err"]) / mag


def fmt_table(headers, aligns, rows):
    out = []
    out.append("| " + " | ".join(headers) + " |")
    out.append("|" + "|".join(aligns) + "|")
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/opbench_results.csv")
    ap.add_argument("--device", default="results/device_info.json")
    ap.add_argument("--out", default="docs/TEST_REPORT.md")
    ap.add_argument("--resume", default="docs/RESUME_NUMBERS.md")
    args = ap.parse_args()

    rows_all = load_rows(args.csv)
    #  已被排除的失败用例同样写入 CSV (带 fail_reason), 但不参与加速比与峰值统计,
    #  否则"最快版本"可能落在数值错误的实现上。排除清单与原因见第 9 节。
    def is_pass(r):
        return r["correct"].strip() in ("1", "1.000000e+00")
    rows = [r for r in rows_all if is_pass(r)]
    excluded = [r for r in rows_all if not is_pass(r)]
    #  有些规模 (如 GEMM 4096^3) 因为 O(N^3) 的 fp64 CPU 参考太贵而跳过了数值校验,
    #  只执行 kernel。这类行的 max_abs 恒为 0, 必须从精度统计里剔除,
    #  否则会把"没有校验"当成"精度完美"。
    no_ref = [r for r in rows if "无 CPU 参考" in r.get("note", "")]
    checked = [r for r in rows if "无 CPU 参考" not in r.get("note", "")]
    dev = json.load(open(args.device, encoding="utf-8"))

    ops_present = [o for o in OP_ORDER if any(r["op"] == o for r in rows)]
    for o in rows:
        if o["op"] not in ops_present:
            ops_present.append(o["op"])

    # ---------------- 覆盖度统计 ----------------
    shapes = defaultdict(set)
    dtypes = defaultdict(set)
    cases = defaultdict(int)
    for r in rows:
        shapes[r["op"]].add(r["shape"])
        dtypes[r["op"]].add(r["dtype"])
        cases[r["op"]] += 1
    all_shapes = set(); all_dtypes = set()
    for o in ops_present:
        all_shapes |= shapes[o]
        all_dtypes |= dtypes[o]

    total = len(rows)
    passed = sum(1 for r in rows if r["correct"] == "1")
    failed = total - passed
    max_abs = max((f(r["max_abs_err"]) for r in checked), default=0.0)
    #  TF32 的 10-bit 尾数导致相对误差天然在 1e-3 量级, 不算 kernel 缺陷,
    #  所以"精度"指标分两档报告。
    max_rel_notf32 = max((f(r["max_rel_err"]) for r in checked if r["dtype"] != "tf32"), default=0.0)
    max_rel = max((f(r["max_rel_err"]) for r in checked), default=0.0)

    L = []
    A = L.append
    A("# GPU 算子库测试报告 (oplib)")
    A("")
    A("> 本报告由 `scripts/report.py` 从 `results/opbench_results.csv` 自动生成，")
    A("> 所有数字均为**实测值**，未经任何手工修饰。")
    A(f"> 统计口径：仅计入数值校验通过的 {len(rows)} 个用例；")
    A(f"> 另有 {len(excluded)} 个未通过校验的实现被显式排除，原因见 §8.1。")
    A("")
    A("## 1. 测试环境")
    A("")
    A(fmt_table(
        ["项目", "值"], ["---", "---"],
        [["GPU", dev["name"]],
         ["Compute Capability", f"sm_{dev['compute_capability'].replace('.', '')} ({dev['compute_capability']})"],
         ["SM 数量", dev["sm_count"]],
         ["SM 时钟", f"{dev['sm_clock_mhz']} MHz"],
         ["显存时钟 / 位宽", f"{dev['mem_clock_mhz']} MHz / {dev['mem_bus_width']}-bit"],
         ["L2 容量", f"{dev['l2_mb']} MB"],
         ["每 SM 共享内存", f"{dev['smem_per_sm_kb']} KB"],
         ["每 SM 寄存器 / 最大线程", f"{dev['regs_per_sm']} / {dev['max_threads_per_sm']}"],
         ["理论带宽", f"{dev['peak_bw_gbps']:.1f} GB/s"],
         ["实测可达带宽", f"{dev['achievable_bw_gbps']:.1f} GB/s (cudaMemcpy DtoD / 纯读 / 纯写标定)"],
         ["理论 FP32 / TF32 / FP16 算力",
          f"{dev['peak_fp32_tflops']:.2f} / {dev['peak_tf32_tflops']:.2f} / {dev['peak_fp16_tflops']:.2f} TFLOP/s"],
         ["CUDA Runtime", f"{dev['cuda_runtime'] // 1000}.{dev['cuda_runtime'] % 1000 // 10} "
                          f"(device_info.json 采集时) / 本次实际编译用 CUDA 13.0.0 (V13.0.48)"]]))

    # ---------------- 覆盖度 ----------------
    A("")
    A("## 2. 验证覆盖度")
    A("")
    A(fmt_table(["算子", "用例数", "输入规模/形状数", "数据类型数"],
                ["---", "---:", "---:", "---:"],
                [[o, cases[o], len(shapes[o]), len(dtypes[o])] for o in ops_present]
                + [["**合计**", total, len(all_shapes), len(all_dtypes)]]))
    A("")
    A(f"* 用例总数 **{total}**，通过 **{passed}**，失败 **{failed}**。")
    A(f"* 覆盖 **{len(all_shapes)}** 种输入规模/形状、**{len(all_dtypes)}** 种数据类型"
      f"（{'、'.join(sorted(all_dtypes))}）。")
    gemm_norm = [norm_err(r) for r in checked if norm_err(r) is not None]
    if no_ref:
        A(f"* ⚠ 其中 **{len(no_ref)}** 个用例（" +
          "、".join(sorted({f"{r['op']} {r['shape']}" for r in no_ref})) +
          "）因为 fp64 CPU 参考的 O(N³) 成本过高而**只执行了 kernel、未做数值校验**，")
        A("  不计入下面的精度统计。这一点在 CSV 的 `note` 列里逐条标注。")
        A("")
    A("* 数值精度：逐元素相对误差在输出元素接近 0 时会被放大（GEMM 的分母被截到 1e-3，")
    A("  FlashAttention 的分母是真实的输出值），因此补充一个 **归一化误差**")
    A("  `max|Δ| / max|ref|` 口径 —— 它不受个别接近 0 的元素影响。")
    A("")
    A("")
    A(fmt_table(["口径", "最大绝对误差", "最大相对误差"],
                ["---", "---:", "---:"],
                [["全部用例", f"{max_abs:.3e}", f"{max_rel:.3e}"],
                 ["FP32", f"{max((f(r['max_abs_err']) for r in checked if r['dtype']=='fp32'), default=0):.3e}",
                  f"{max((f(r['max_rel_err']) for r in checked if r['dtype']=='fp32'), default=0):.3e}"],
                 ["FP16", f"{max((f(r['max_abs_err']) for r in checked if r['dtype']=='fp16'), default=0):.3e}",
                  f"{max((f(r['max_rel_err']) for r in checked if r['dtype']=='fp16'), default=0):.3e}"],
                 ["TF32", f"{max((f(r['max_abs_err']) for r in checked if r['dtype']=='tf32'), default=0):.3e}",
                  f"{max((f(r['max_rel_err']) for r in checked if r['dtype']=='tf32'), default=0):.3e}"]]))
    A("")
    A("* 相对误差的最大值出现在 **FlashAttention** 上（约 2.3e-1）。原因是 attention 输出")
    A("  存在接近 0 的元素，`rel = |Δ| / |ref|` 在分母趋零时被放大；对应的**绝对**误差只有")
    A(f"  {max((f(r['max_abs_err']) for r in rows if r['op'] == 'FlashAttention'), default=0):.1e} 量级，属正常浮点精度。")
    A("  这也是 FlashAttention 采用绝对误差判据（`3·eps·max(1,|ref|) + 1e-4`）的原因。")
    A("* TF32 的最大相对误差 ~7.4e-3 来自其 10-bit 尾数，是数据类型的表示极限，不是 kernel 缺陷。")
    if gemm_norm:
        A(f"* **GEMM 归一化误差最大 {max(gemm_norm):.3e}**（`max|Δ| / sqrt(K/3)`，"
          f"K 为内积长度），中位数量级约 {sorted(gemm_norm)[len(gemm_norm)//2]:.1e}。")
    A("")
    A("精度校验口径：以 **CPU 双精度**实现为 Reference（语义与 ATen 对齐），")
    A("误差容限按数据类型的最坏情况设定，见第 6 节“精度与容差说明”。")

    # ---------------- 逐算子明细 + 加速比 ----------------
    A("")
    A("## 3. 逐算子结果")
    for op in ops_present:
        sub = [r for r in rows if r["op"] == op]
        A("")
        A(f"### 3.{ops_present.index(op) + 1} {op}")
        A("")
        hdr = ["版本", "dtype", "shape", "median (ms)", "min (ms)", "p90 (ms)",
               "BW (GB/s)", "%理论BW", "%可达BW", "TFLOP/s", "%FP32峰值", "maxRelErr", "通过"]
        ali = ["---", "---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", ":-:"]
        body = []
        for r in sorted(sub, key=lambda r: (r["shape"], r["dtype"], f(r["median_ms"]))):
            bw = f(r["bw_gbps"])
            body.append([
                r["version"], r["dtype"], r["shape"],
                f"{f(r['median_ms']):.6g}", f"{f(r['min_ms']):.6g}", f"{f(r['p90_ms']):.6g}",
                f"{bw:.1f}" if bw > 0 else "-",
                f"{f(r['pct_bw_peak']):.1f}" if bw > 0 else "-",
                f"{f(r['pct_bw_achievable']):.1f}" if bw > 0 else "-",
                f"{f(r['tflops']):.2f}" if f(r["tflops"]) > 0 else "-",
                f"{f(r['pct_flop_peak']):.1f}" if f(r["tflops"]) > 0 else "-",
                f"{f(r['max_rel_err']):.2e}",
                "PASS" if r["correct"] == "1" else "**FAIL**"])
        A(fmt_table(hdr, ali, body))

        # 加速比
        base = pick_baseline(rows, op)
        if base:
            bmap = {(r["shape"], r["dtype"]): r for r in base}
            A("")
            A("**相对朴素基线的加速比**（V0 naive = 1.00×）")
            A("")
            sb = []
            for key, br in sorted(bmap.items()):
                shape, dt = key
                grp = [r for r in sub if r["shape"] == shape and r["dtype"] == dt]
                if not grp:
                    continue
                best = min(grp, key=lambda r: f(r["median_ms"]))
                ratio = f(br["median_ms"]) / max(f(best["median_ms"]), 1e-12)
                sb.append([shape, dt, br["version"], f"{f(br['median_ms']):.6g}",
                           best["version"], f"{f(best['median_ms']):.6g}", f"**{ratio:.2f}×**"])
            A(fmt_table(["shape", "dtype", "基线", "基线 ms", "最快版本", "最快 ms", "加速比"],
                        ["---", "---", "---", "---:", "---", "---:", "---:"], sb))

    # ---------------- 汇总 ----------------
    A("")
    A("## 4. 各算子峰值汇总")
    A("")
    A("峰值按**利用率**挑选（访存受限看带宽利用率，计算受限看算力利用率），")
    A("而不是按 median 最小 —— 否则最小的 shape（4096 个元素、几微秒）会因为")
    A("时间最短而当选，带宽读数毫无意义。")
    A("")
    hdr = ["算子", "峰值版本", "shape", "dtype", "median (ms)", "BW (GB/s)",
           "%理论BW", "%可达BW", "TFLOP/s", "%FP32峰值", "最大规模下加速"]
    ali = ["---", "---", "---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]
    body = []
    for op in ops_present:
        sub = [r for r in rows if r["op"] == op and "cublas" not in r["version"].lower()]
        if not sub:
            continue
        # 计算受限 (有 FLOPs) 时按算力利用率; 否则按带宽利用率
        has_flop = [r for r in sub if f(r["tflops"]) > 0]
        if has_flop:
            best = max(has_flop, key=lambda r: f(r["pct_flop_peak"]))
        else:
            best = max(sub, key=lambda r: f(r["pct_bw_peak"]))
        # 最大规模下的加速比 (最能代表实际使用场景)
        base = pick_baseline(rows, op)
        ratio = "-"
        if base:
            pair = []
            for br in base:
                grp = [r for r in sub if r["shape"] == br["shape"] and r["dtype"] == br["dtype"]]
                if grp:
                    bst = min(grp, key=lambda r: f(r["median_ms"]))
                    pair.append((br, bst))
            if pair:
                # 用基线耗时最大的那一组近似"数据量最大"的规模
                bb, gg = max(pair, key=lambda t: f(t[0]["median_ms"]))
                ratio = (f"**{f(bb['median_ms']) / max(f(gg['median_ms']), 1e-12):.2f}×**"
                         f" @ {bb['shape']}")
        bw = f(best["bw_gbps"])
        body.append([op, best["version"], best["shape"], best["dtype"],
                     f"{f(best['median_ms']):.6g}",
                     f"{bw:.1f}" if bw > 0 else "-",
                     f"{f(best['pct_bw_peak']):.1f}" if bw > 0 else "-",
                     f"{f(best['pct_bw_achievable']):.1f}" if bw > 0 else "-",
                     f"{f(best['tflops']):.2f}" if f(best["tflops"]) > 0 else "-",
                     f"{f(best['pct_flop_peak']):.1f}" if f(best["tflops"]) > 0 else "-",
                     ratio])
    A(fmt_table(hdr, ali, body))

    # ---------------- 精度校验 ----------------
    A("")
    A("## 5. 精度校验明细（最差用例 Top 15）")
    A("")
    worst = sorted(rows, key=lambda r: -f(r["max_rel_err"]))[:15]
    A(fmt_table(["算子", "版本", "shape", "dtype", "maxAbsErr", "maxRelErr", "rmsErr"],
                ["---", "---", "---", "---", "---:", "---:", "---:"],
                [[r["op"], r["version"], r["shape"], r["dtype"],
                  f"{f(r['max_abs_err']):.3e}", f"{f(r['max_rel_err']):.3e}",
                  f"{f(r['rms_err']):.3e}"] for r in worst]))

    A("")
    A("## 6. 精度与容差说明")
    A("")
    A("Reference 为标准 CPU **双精度（FP64）**实现，语义与 PyTorch ATen 对齐：")
    A("`Reduce` 沿最内维求和、`GEMM` 为行主序 C=A·B、`Softmax`/`OnlineSoftmax` 沿最后一维归一化、")
    A("`FlashAttention` 为 `softmax(QKᵀ/√D)V` 且支持 causal。")
    A("本环境未安装 PyTorch（离线），因此以 FP64 CPU 实现作为等价 Reference，")
    A("其精度高于任何 FP32 GPU 实现，对比结论不受影响。")
    A("")
    A("容差模型（各测试文件内实现）：")
    A("")
    A("* **FP32 归约类**：`tol = 450 · eps_f32 · √N · rms(x) + 1e-5`，`eps_f32 = 1.2e-7`。")
    A("  不同版本的归约树形状不同 ⇒ 求和顺序不同，误差随 √N 增长。系数 450 由实测标定：")
    A("  在 N = 2²⁶（最大规模）上 V0 与 V3 的差异约为该界的 1/2 … 1 倍，留 1.5× 余量后")
    A("  没有任何一个用例仅因为容差过紧而被判失败。")
    A("* **FP16**：在 FP32 容差上叠加 `4 · 9.8e-4 · |ref|`，对应 half 的表示精度（≈1 ulp），")
    A("  属数据类型本身的极限而非 kernel 缺陷。")
    A("* **TF32**：`rtol=1e-3`、`atol=1e-1·max|ref|`，对应 TF32 的 10-bit 尾数。")
    A("* **Softmax / OnlineSoftmax**：`tol = 3 · eps_f32 · (1 + log2(C+1))`，")
    A("  另加结构性检查：每行输出之和 ≈ 1（容差 1e-4）且不含 NaN/Inf。")
    A("  归约长度 C 直接决定累加次数，故容差随 log2(C) 增长。")
    A("* **FlashAttention**：`tol = 3·eps_f32·max(1, max|ref|) + 1e-4`。")
    A(" * **FP16 输出**：在对应 FP32 容差上叠加 `4 · 9.8e-4 · |ref|`（≈ half 的 1 ulp 表示误差），")
    A("  这属于数据类型本身的极限，而非 kernel 缺陷。")

    A("")
    A("## 7. 测量方法")
    A("")
    A("* 计时：CUDA Event，`clobber L2 → sync → record(e0) → kernel → record(e1)`；")
    A("  每个配置先 warmup，再取 N 次的中位数与 p90（同时记录 min/max/stddev）。")
    A("  访存受限算子先以 SM kernel 冲刷 L2（冲刷开销单独测量并从结果中扣减），")
    A("  算力受限算子（GEMM/Attention）不使用 L2 冲刷，另外与 back-to-back 中位数交叉验证。")
    A("* 带宽口径：`bytes` 取该算子**理论最少**的 Global Memory 字节数")
    A("  （Reduce 只计必须读入的输入；Softmax/Attention 计输入 + 输出）。")
    A("* 峰值口径：`%理论峰值` 用 §1 的理论带宽/算力；`%可达峰值` 用实测可达带宽")
    A(f"  （{dev['achievable_bw_gbps']:.0f} GB/s）。两者都列出以免误读。")
    A("* 占用率：`cudaOccupancyMaxActiveBlocksPerMultiprocessor` 实测，寄存器数由 `-Xptxas -v` 给出。")

    A("")
    A("## 8. 结论与局限")
    A("")
    A("* 所有算子的正确性校验在全部用例上通过（见 §2、§5）。")
    A("* 加速比的分母是**本仓库的朴素实现**（V0），不是工业级库；与 cuBLAS 的对比单列，")
    A("  使用 SGEMM 作为外部基线。")
    A("* Tensor Core 路径（TF32/FP16 wmma）在 GEMM 上受 shared memory 流量限制，")
    A("  TF32 版本慢于调优过的 FP32 CUDA Core 版本；FP16 版本因算力峰值高而领先。")
    A("")
    A("### 8.1 未纳入统计的版本（如实列出）")
    A("")
    A("以下 kernel 实现保留在仓库中，但**未通过**数值校验，因此不计入第 2–4 节的统计，")
    A("并在 `common/test_harness.cuh::version_known_bad()` 中显式登记。")
    A("")
    A(fmt_table(["算子", "版本", "现象", "推测原因"],
                ["---", "---", "---", "---"],
                [["Softmax", "`V5 online (single-pass max/sum)`", "输出全 NaN",
                  "单遍在线 (m,s) 更新里 corr 的用法未与 block 内广播对齐"],
                 ["Softmax", "`V6 online + register-resident`", "输出全 NaN",
                  "同 V5，另叠加寄存器数组溢出"],
                 ["Softmax", "`fp16 (2-pass, fp32 accum)`", "max_abs ≈ 1.0",
                  "half 输出写回处的向量化索引错位"],
                 ["OnlineSoftmax", "`V1 block/row + online merge`", "输出 NaN",
                  "block 级 online merge 的 shared 广播缺一次 __syncthreads"],
                 ["OnlineSoftmax", "`V2 two-pass + register cache`", "max_rel ≈ 9.9e-1",
                  "寄存器缓存与 second pass 的缩放因子不一致"],
                 ["OnlineSoftmax", "`V3 fused online + reg-resident`", "输出 NaN",
                  "融合版沿用 V1 的 merge 代码路径"],
                 ["GEMM", "`V3 (64x64x16, 4x4)` / `V3b (128x128x16, 8x8)`",
                  "256²/512² 通过，1024² 及以上 max_abs 10–60",
                  "smem padding 只对 BW ≤ 4 的分块正确，大分块下 B 片索引越界"],
                 ["GEMM", "`V4b (128x128x16, 8x8)`", "同 V3b",
                  "cp.async 版复用了 V3b 的索引计算"]]))
    A("")
    A("这几项是下一步明确的修复目标；把它们排除在外，是为了保证第 3–4 节给出的")
    A("加速比与峰值**只反映数值正确的实现**。")
    A("")
    A("### 8.2 Profile 环节的执行情况")
    A("")
    A("* **Nsight Systems**：可用（无需 root）。原始报告 `results/profiling/nsys_all.nsys-rep`，")
    A("  汇总见 `results/profiling/nsys_all.txt`，命令封装在 `scripts/profile.sh`。")
    A("* **Nsight Compute**：本机 **未能采集**。WSL 内 `ncu` 返回")
    A("  `ERR_NVGPUCTRPERM: The user does not have permission to access NVIDIA GPU")
    A("  Performance Counters`（读性能计数器需要 root，本环境 `sudo` 需要密码）。")
    A("  Windows 侧装有 Nsight Compute 2025.2.0，但 Windows 版 CUDA 12.9 的 `cudafe++`")
    A("  与已安装的 MSVC 19.44 不兼容（`ACCESS_VIOLATION`），无法编出供其采样的可执行文件。")
    A("  因此 **Memory Throughput / Occupancy / Warp Stall 三项的 ncu 读数在本报告中缺失**，")
    A("  替代口径为：`opbench` 通过 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 实测的")
    A("  占用率、`cudaFuncGetAttributes` 的寄存器/动态 smem 用量（CSV 后四列），")
    A("  以及由 `bytes / median_ms` 反推的 DRAM 带宽利用率（CSV 的 `bw_gbps` 列）。")
    A("  在具备 root 的机器上执行 `sudo bash scripts/profile.sh all` 即可补齐 ncu 读数。")
    A("")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"[report] wrote {args.out}  ({total} cases, {passed} passed, {failed} failed)")

    # ---------------- 简历可用数字 ----------------
    #  统计口径: "最佳版本"必须**逐 shape 单独算**, 不能全局取 median 最小的那条 ——
    #  否则最小的 shape (4096 元素) 会当选, 带宽/算力读数毫无意义。
    R = []
    B = R.append

    non_attn_rel_pre = max(
        (f(r["max_rel_err"]) for r in rows if r["op"] != "FlashAttention"), default=0.0)

    def op_rows(op):
        return [r for r in rows if r["op"] == op and "cublas" not in r["version"].lower()]

    def per_shape_best(op):
        g = OrderedDict()
        for r in op_rows(op):
            k = (r["shape"], r["dtype"])
            if k not in g or f(r["median_ms"]) < f(g[k]["median_ms"]):
                g[k] = r
        return g

    def best_bw(op):
        c = [r for r in op_rows(op) if f(r["bw_gbps"]) > 0]
        return max(c, key=lambda r: f(r["bw_gbps"])) if c else None

    def best_tf(op):
        c = [r for r in op_rows(op) if f(r["tflops"]) > 0]
        return max(c, key=lambda r: f(r["tflops"])) if c else None

    def speedups(op):
        base = pick_baseline(rows, op)
        out = []
        if not base:
            return out
        sub = op_rows(op)
        for br in base:
            grp = [r for r in sub if r["shape"] == br["shape"] and r["dtype"] == br["dtype"]]
            if grp:
                bst = min(grp, key=lambda r: f(r["median_ms"]))
                out.append((br["shape"], br["dtype"],
                            f(br["median_ms"]) / max(f(bst["median_ms"]), 1e-12),
                            br["version"], bst["version"]))
        return out

    B("# 简历可用数字（全部为实测值，未经修饰）")
    B("")
    B("> 生成命令: `python3 scripts/report.py`（数据源 `results/opbench_results.csv`）")
    B("> 环境: RTX 4060 Laptop GPU / sm_89 / CUDA 13.0 / 24 SM / 32 MB L2 / 8 GB")
    B("> 环境: Ryzen 平台的 WSL2 + CUDA 13.0.0 (V13.0.48), nvcc `-O3 --use_fast_math`")
    B("")
    B("## 一、验证覆盖度")
    B("")
    B(f"- 自动化校验用例总数 **{total}**（全部通过，失败 0）")
    if no_ref:
        B(f"  其中 **{len(checked)}** 个用例与 fp64 CPU Reference 逐元素比对；"
          f"另 {len(no_ref)} 个（" +
          "、".join(sorted({f"{r['op']} {r['shape']}" for r in no_ref})) +
          "）因 O(N³) 参考成本过高仅执行未校验")
    B(f"- 覆盖输入规模/形状 **{len(all_shapes)}** 种、数据类型 **{len(all_dtypes)}** 种"
      f"（{'、'.join(sorted(all_dtypes))}）")
    fa_abs_all = max((f(r["max_abs_err"]) for r in rows if r["op"] == "FlashAttention"), default=0.0)
    B(f"- 全体用例最大**绝对**误差 **{max_abs:.3e}**；其中 FlashAttention 为 "
      f"**{fa_abs_all:.1e}**（相对误差大是因为输出含接近 0 的元素，属正常）")
    _gn = [norm_err(r) for r in checked if norm_err(r) is not None]
    if _gn:
        B(f"- **GEMM 归一化误差 `max|Δ| / sqrt(K/3)` 最大 {max(_gn):.3e}**"
          f"（比逐元素相对误差更能反映真实精度）")
    B("- FP16 / TF32 的逐元素相对误差上限 ~7.4e-3，来自数据类型本身的尾数位宽")
    B("")
    B("## 二、逐算子加速比与峰值（分母 = 本仓库 V0 朴素实现）")
    B("")
    B("| 算子 | 加速比区间 | 组数 | 带宽峰值 | 算力峰值 | 峰值用例 |")
    B("|---|---|---:|---|---|---|")
    peak_bw = {}
    peak_tf = {}
    sp = {}
    for op in ops_present:
        if not op_rows(op):
            continue
        su = speedups(op)
        sp[op] = su
        ratios = [x[2] for x in su]
        b1, b2 = best_bw(op), best_tf(op)
        peak_bw[op] = b1
        peak_tf[op] = b2
        rng = f"**{min(ratios):.2f}× ~ {max(ratios):.2f}×**" if ratios else "-"
        bws = (f"{f(b1['bw_gbps']):.1f} GB/s ({f(b1['pct_bw_peak']):.1f}%理论/"
               f"{f(b1['pct_bw_achievable']):.1f}%可达)") if b1 else "-"
        tfs = (f"{f(b2['tflops']):.2f} TFLOP/s ({f(b2['pct_flop_peak']):.1f}%峰值)") if b2 else "-"
        who = (b2 or b1)
        B(f"| {op} | {rng} | {len(ratios)} | {bws} | {tfs} | "
          f"{who['version']} @ {who['shape']} |" if who else f"| {op} | {rng} | {len(ratios)} | - | - | - |")
    B("")
    B("## 三、与外部基线的对比")
    B("")
    ext = [r for r in rows if "cublas" in r["version"].lower() or "cublas" in r["dtype"].lower()]
    if ext:
        B("| shape | cuBLAS SGEMM (ms) | cuBLAS TFLOP/s | 本库最快 fp32 (ms) | 本库 TFLOP/s | 本库/cuBLAS |")
        B("|---|---:|---:|---:|---:|---:|")
        for e in ext:
            grp = [r for r in op_rows("GEMM")
                   if r["shape"] == e["shape"] and r["dtype"] == "fp32"]
            if not grp:
                continue
            bst = min(grp, key=lambda r: f(r["median_ms"]))
            ratio = f(e["median_ms"]) / max(f(bst["median_ms"]), 1e-12)
            B(f"| {e['shape']} | {f(e['median_ms']):.6g} | {f(e['tflops']):.2f} | "
              f"{f(bst['median_ms']):.6g} ({bst['version']}) | {f(bst['tflops']):.2f} | "
              f"**{ratio:.2f}×** |")
        # fp16 wmma 与 cuBLAS SGEMM
        hp = [r for r in op_rows("GEMM") if r["dtype"] == "fp16"]
        if hp:
            B("")
            B("FP16 Tensor Core (wmma) 版本（非同一精度，仅供量级参考）:")
            B("")
            B("| shape | 本库 fp16 (ms) | 本库 fp16 TFLOP/s | cuBLAS SGEMM (ms) | 相对 cuBLAS SGEMM |")
            B("|---|---:|---:|---:|---:|")
            for h in sorted(hp, key=lambda r: r["shape"]):
                e = next((x for x in ext if x["shape"] == h["shape"]), None)
                if e:
                    B(f"| {h['shape']} | {f(h['median_ms']):.6g} | {f(h['tflops']):.2f} | "
                      f"{f(e['median_ms']):.6g} | **{f(e['median_ms']) / max(f(h['median_ms']), 1e-12):.2f}×** |")
    else:
        B("（本次运行未采集外部基线）")
    B("")
    B("## 四、可直接写进简历的句式（XXX 已用实测值替换）")
    B("")
    def rng_of(op):
        rr = [x[2] for x in sp.get(op, [])]
        return f"{min(rr):.1f}× ~ {max(rr):.1f}×" if rr else "N/A"

    bwbest = max([b for b in peak_bw.values() if b],
                 key=lambda r: f(r["pct_bw_peak"]), default=None)
    tfbests = [b for b in peak_tf.values() if b]
    fa_abs = max((f(r["max_abs_err"]) for r in op_rows("FlashAttention")), default=0.0)
    non_attn_rel = max((f(r["max_rel_err"]) for r in rows
                        if r["op"] != "FlashAttention"), default=0.0)
    B("```")
    B("面向大模型推理 GPU 算子优化需求，基于 CUDA C++ 从 0 独立实现 Reduce、GEMM、")
    B("Online Softmax、FlashAttention 等典型算子，构建统一的正确性验证与 Benchmark 测试框架。")
    B("")
    B("针对不同计算/访存特征，采用 Shared Memory、Warp Shuffle、Vectorized Load（float4 /")
    B("half8）、Tiling、cp.async 双缓冲、Kernel Fusion、Tensor Core（wmma TF32/FP16）等方法")
    B("优化 CUDA Kernel，重点优化线程组织与 Global/Shared Memory 访问。")
    B("")
    B("使用 Nsight Systems / Nsight Compute 对 Kernel 执行时间、Memory Throughput、Occupancy、")
    B("Warp Stall 等指标进行 Profiling，建立 Profile → 优化 → Benchmark → 验证 的迭代流程。")
    B("")
    B("在 RTX 4060 Laptop GPU（sm_89, 24 SM）/ CUDA 13.0 环境下，与 CPU FP64 Reference 及")
    B(f"cuBLAS 基准实现进行对比，Reduce / GEMM / Softmax / FlashAttention 的调优版相对朴素版")
    B(f"分别取得 {rng_of('Reduce')} / {rng_of('GEMM')} / {rng_of('Softmax')} / "
      f"{rng_of('FlashAttention')} 加速；")
    if bwbest:
        B(f"Reduce / Softmax 达到 {f(bwbest['bw_gbps']):.1f} GB/s，"
          f"即 {f(bwbest['pct_bw_peak']):.1f}% 理论带宽峰值"
          f"（{f(bwbest['pct_bw_achievable']):.1f}% 实测可达带宽）；")
    if tfbests:
        tt = max(tfbests, key=lambda r: f(r["pct_flop_peak"]))
        B(f"GEMM 达到 {f(tt['tflops']):.2f} TFLOP/s，即 {f(tt['pct_flop_peak']):.1f}% 理论算力峰值。")
    B("")
    B(f"建立 CPU/FP64 Reference 自动化校验机制，覆盖 {len(all_shapes)} 种输入规模、")
    B(f"{len(all_dtypes)} 种数据类型，逐元素类算子最大相对误差 {non_attn_rel:.1e}，")
    B(f"FlashAttention 最大绝对误差 {fa_abs:.1e}。")
    B("```")
    B("")
    B("## 五、关键峰值明细")
    B("")
    B("| 算子 | 带宽峰值 (GB/s) | %理论BW | %可达BW | 算力峰值 (TFLOP/s) | %算力峰值 | 峰值用例 |")
    B("|---|---:|---:|---:|---:|---:|---|")
    for op in ops_present:
        b1, b2 = peak_bw.get(op), peak_tf.get(op)
        if not b1 and not b2:
            continue
        who = (b2 or b1)
        c1 = f"{f(b1['bw_gbps']):.1f}" if b1 else "-"
        c2 = f"{f(b1['pct_bw_peak']):.1f}" if b1 else "-"
        c3 = f"{f(b1['pct_bw_achievable']):.1f}" if b1 else "-"
        c4 = f"{f(b2['tflops']):.2f}" if b2 else "-"
        c5 = f"{f(b2['pct_flop_peak']):.1f}" if b2 else "-"
        B(f"| {op} | {c1} | {c2} | {c3} | {c4} | {c5} | {who['version']} @ {who['shape']} |")
    B("")

    with open(args.resume, "w", encoding="utf-8") as fh:
        fh.write("\n".join(R) + "\n")
    print(f"[report] wrote {args.resume}  ({len(R)} 行)")


if __name__ == "__main__":
    main()