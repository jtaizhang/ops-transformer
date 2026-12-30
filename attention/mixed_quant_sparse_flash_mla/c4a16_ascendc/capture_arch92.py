import os
import sys
import traceback

out = "/home/z00651799/mqsmla_c4a16_ascendc_20261230_1"
os.environ.setdefault("CANNBOTDSL_PIPE_STAGE", "translate")
os.environ.setdefault("CANNBOTDSL_DUMP_ASCENDC", "1")
os.environ.setdefault("CANNBOTDSL_DUMP_MLIR", "1")
os.environ.setdefault("CANNBOTDSL_DUMP_DIR", out + "/dump")
os.environ.setdefault("CANNBOTDSL_CACHE_DIR", out + "/cache")
os.environ.setdefault("CANNBOTDSL_CACHE_DISK_DISABLE", "1")
os.environ.setdefault("CANNBOTDSL_NPU_ARCH", "dav-9201")

import cannbotdsl
print("cannbotdsl", cannbotdsl.__file__, flush=True)
from cann_ops_transformer.ops.attention.mixed_quant_sparse_flash_mla.op_dsl.arch92 import (
    mixed_quant_sparse_flash_mla as m,
)
print("DSL module", m.__file__, flush=True)

results = []
for has_ori in (False, True):
    for consistent in (False, True):
        for has_sinks in (False, True):
            tag = "arch92_mode4_%s_consistent%d_sinks%d" % (
                "ori_cmp" if has_ori else "cmp",
                int(consistent),
                int(has_sinks),
            )
            try:
                prog = m._build_packed_variant(
                    has_cmp=True,
                    has_lse=False,
                    layout_kv="PA_BBND",
                    consistent=consistent,
                    inline_pa=False,
                    has_ori=has_ori,
                    layout_q="TND",
                    has_sinks=has_sinks,
                )
                print("OK", tag, "so_path=%r" % (prog.so_path,), flush=True)
                prog.close()
                results.append((tag, "OK"))
            except Exception as exc:
                print("FAIL", tag, type(exc).__name__, exc, flush=True)
                traceback.print_exc()
                results.append((tag, "FAIL"))

print("SUMMARY", results, flush=True)
