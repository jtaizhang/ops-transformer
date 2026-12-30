import os
import traceback

out = "/home/z00651799/mqsmla_c4a16_ascendc_arch35_20261230_1"
os.environ.setdefault("CANNBOTDSL_PIPE_STAGE", "translate")
os.environ.setdefault("CANNBOTDSL_DUMP_ASCENDC", "1")
os.environ.setdefault("CANNBOTDSL_DUMP_MLIR", "1")
os.environ.setdefault("CANNBOTDSL_DUMP_DIR", out + "/dump")
os.environ.setdefault("CANNBOTDSL_CACHE_DIR", out + "/cache")
os.environ.setdefault("CANNBOTDSL_CACHE_DISK_DISABLE", "1")
os.environ.setdefault("CANNBOTDSL_NPU_ARCH", "dav-3510")

import cannbotdsl
print("cannbotdsl", cannbotdsl.__file__, flush=True)
from cann_ops_transformer.ops.attention.mixed_quant_sparse_flash_mla.op_dsl.arch35 import (
    mixed_quant_sparse_flash_mla as m,
)
print("DSL module", m.__file__, flush=True)

results = []
for has_ori in (False, True):
    for consistent in (False, True):
        tag = "arch35_mode4_%s_consistent%d" % (
            "ori_cmp" if has_ori else "cmp",
            int(consistent),
        )
        try:
            prog = m._compile_mqsmla(
                has_cmp=True,
                has_lse=False,
                addr_mode="local",
                layout_kv="PA_BBND",
                pa_fast=has_ori,
                head_bucket=64,
                has_ori=has_ori,
                batch_consistency=consistent,
                direct_tnd=False,
            )
            print("OK", tag, "so_path=%r" % (prog.so_path,), flush=True)
            prog.close()
            results.append((tag, "OK"))
        except Exception as exc:
            print("FAIL", tag, type(exc).__name__, exc, flush=True)
            traceback.print_exc()
            results.append((tag, "FAIL"))

print("SUMMARY", results, flush=True)
