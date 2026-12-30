# C4A16 DSL 翻译出的 AscendC 抓取结果

在 DV121_68 主机侧完成，只运行 `cannbotdsl` 的 DSL 前端与 AscendC 翻译（`CANNBOTDSL_PIPE_STAGE=translate`）。**没有设置 NPU 设备，没有运行 Metadata/MQSMLA 算子，也没有运行 bisheng。** 全部 12 个代表性变体返回 `so_path=''`，符合 translate 阶段提前返回的语义。

## 1. 环境和产物

- 主机：DV121_68（`/home/z00651799/`）；未触碰其 NPU。
- DSL 源码：`/home/z00651799/mqsmla_check_1229_Hlso4M/src/cann_ops_transformer/ops/attention/mixed_quant_sparse_flash_mla/op_dsl/`
  - arch35：SHA256 `570eb1234d3c2894b8b2d526733352b0342be488b013dc32d5aadb024d8687a7`
  - arch92：SHA256 `d51460a7580efc1cd5b6a6dfdb36a382b3ba66374db0ac4aee18bbf63b043e1b`
- `cannbotdsl`：0.8.5（`/home/z00651799/mqsmla_check_1229_Hlso4M/lib/cannbotdsl`）
- 运行时：venv 的 `torch-2.14.0+cpu`、`torch_npu-2.14.0`（仅用于导入 DSL，未调用 NPU）
- 远端抓取目录：
  - arch92：`/home/z00651799/mqsmla_c4a16_ascendc_20261230_1/dump`
  - arch35：`/home/z00651799/mqsmla_c4a16_ascendc_arch35_20261230_1/dump`

本地文件：

| 文件 | 说明 |
|---|---|
| `arch92_c4a16_cmp_sample.asc` | DV121/arch92 纯 CMP FP4（has_ori=False, consistent=False, has_sinks=False） |
| `arch92_c4a16_ori_cmp_sample.asc` | DV121/arch92 FP8 ORI + FP4 CMP（has_ori=True, consistent=False, has_sinks=False） |
| `arch35_c4a16_cmp_sample.asc` | DV120/arch35 纯 CMP FP4（has_ori=False, batch_consistency=False） |
| `arch35_c4a16_ori_cmp_sample.asc` | DV120/arch35 FP8 ORI + FP4 CMP（has_ori=True, batch_consistency=False） |
| `dv121_arch92_dump/` | 8 个 arch92 变体的 `kernel.asc` + `metadata.json`，以及 `run_mqsmla.asc` / `run_mqsmla.mlir` |
| `dv121_arch35_dump/` | 4 个 arch35 变体的 `kernel.asc` + `metadata.json`，以及 `run_mqsmla.asc` / `run_mqsmla.mlir` |
| `dv121_arch92_dump.tgz` / `dv121_arch35_dump.tgz` | 上述 dump 原始压缩包 |
| `capture_arch92.py` / `capture_arch35.py` / `run_capture_*.sh` | 本次抓取所用脚本 |

说明：`dump/run_mqsmla.asc` 是“最后一次翻译”的变体，会被后续变体覆盖；需要精确对应某个配置时，使用 `dump/asc/.../<variant>/kernel.asc` 并以其 `metadata.json` 的 contract 为准。

## 2. 本次抓取的变体

样本参数：Q TND `[128,64,512]` BF16，KV PA_BBND，CMP 行宽 320B、ORI 行宽 544B，`inline_pa=False`，`sinks=None`。`consistent` 对应运行时 `_batch_consistency_enabled()`（deterministic level == 3），抓取时把 False/True 都产出了。

arch92（target `dav-9201`，入口 `_run_mqsmla`）：

| variant_id 前缀 | has_ori | consistent | has_sinks |
|---|---|---|---|
| `c69fbe528476` | False | False | False |
| `a4bfbb57f758` | False | True | False |
| `d9a89b11840b` | False | False | True |
| `010198e09ca1` | False | True | True |
| `8e741b3977e9` | True | False | False |
| `5a3e1bbe2042` | True | True | False |
| `c03188a79766` | True | False | True |
| `3c696828a152` | True | True | True |

arch35（target `dav-3510`，入口 `_run_mqsmla`，`_compile_mqsmla` 的 `addr_mode=local`、`head_bucket=64`、mixed 时 `pa_fast=True`）：

| variant_id 前缀 | has_ori | batch_consistency |
|---|---|---|
| `9cbed6f3ee79` | False | False |
| `262e7ca500f4` | False | True |
| `f1ac9ad26e33` | True | False |
| `1644a99f0d06` | True | True |

## 3. 抓取原理与开关

- `CANNBOTDSL_PIPE_STAGE=translate`：只做 DSL 前端、MLIR 降级和 AscendC 翻译，返回 `ProviderCallable` stub（`so_path=''`），不走 `bisheng`。
- `CANNBOTDSL_DUMP_ASCENDC=1`：把翻译结果写入 `$CANNBOTDSL_DUMP_DIR/<安全化入口名>.asc`（这里是 `run_mqsmla.asc`），同时归档到 `asc/<operator>/<variant_label>--<variant_id>/kernel.asc` 并写 `metadata.json`。该开关与 `CANNBOTDSL_REUSE_ASCENDC` 互斥。
- `CANNBOTDSL_DUMP_MLIR=1`：同时写出 `run_mqsmla.mlir`（MLIR 降级产物）。
- `CANNBOTDSL_DUMP_DIR`：输出目录（默认 `<cwd>/.dump`）。
- `CANNBOTDSL_CACHE_DIR` + `CANNBOTDSL_CACHE_DISK_DISABLE=1`：用独立缓存并禁用磁盘缓存，避免命中旧编译缓存而跳过翻译。
- `CANNBOTDSL_NPU_ARCH`：目标架构，arch92 用 `dav-9201`，arch35 用 `dav-3510`；主机侧抓取不依赖实际 NPU。

`.asc` 文件头包含 `c_api/asc_simd.h` 等 include 和 Host ABI 版本，主体是 `MqsmlaKernel` 的 Cube/Vector 代码与 `_run_mqsmla_*__cannbot_invoke_*` 入口，由 cannbotdsl 生成的 `run_mqsmla.asc` 即交给 bisheng 的 AscendC。arch92 的样例约 17,741 行 / 1.5–1.9 MB，arch35 约更大（2.2–2.7 MB）。

## 4. 复现命令

在 DV121_68 上（不占用 NPU）设置环境后执行抓取脚本即可：

```bash
bash /home/z00651799/mqsmla_c4a16_ascendc_20261230_1/run_capture_arch92.sh
bash /home/z00651799/mqsmla_c4a16_ascendc_arch35_20261230_1/run_capture_arch35.sh
```

脚本加载 CANN `set_env.sh`，把 `$d/src:$d/compat:$d/lib` 放到 `PYTHONPATH`，并设置上述 dump/translate 环境变量。核心 Python 调用：

```python
# arch92, mode 4
from cann_ops_transformer.ops.attention.mixed_quant_sparse_flash_mla.op_dsl.arch92 import mixed_quant_sparse_flash_mla as m92
prog = m92._build_packed_variant(
    has_cmp=True, has_lse=False, layout_kv="PA_BBND",
    consistent=False, inline_pa=False, has_ori=False, layout_q="TND", has_sinks=False)

# arch35, mode 4
from cann_ops_transformer.ops.attention.mixed_quant_sparse_flash_mla.op_dsl.arch35 import mixed_quant_sparse_flash_mla as m35
prog = m35._compile_mqsmla(
    has_cmp=True, has_lse=False, addr_mode="local", layout_kv="PA_BBND",
    pa_fast=False, head_bucket=64, has_ori=False,
    batch_consistency=False, direct_tnd=False)
# prog.so_path == ''  # translate 阶段未跑 bisheng
```

如果只是在已有真正的编译/运行流程里顺便抓源码（允许运行 NPU 的场景），可以不设 `CANNBOTDSL_PIPE_STAGE`，只设 `CANNBOTDSL_DUMP_ASCENDC=1` 和 `CANNBOTDSL_DUMP_DIR`，翻译完成后 dump 会在 bisheng 之前写出，然后流程继续编译/执行。

