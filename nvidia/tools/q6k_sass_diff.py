#!/usr/bin/env python3
"""Compares the SASS of the fused Q6 kernels of two cuobjdump -sass dumps (q6k_ptxas.sh writes logs/<dir>/dsx_sm<arch>.sass), instruction by instruction with the
addresses and encodings stripped: a kernel whose text is identical was not changed by an edit of the shared template.
usage: nvidia/tools/q6k_sass_diff.py <before.sass> <after.sass> [kernel-name-regex]   (default regex: q6k_)
exit 1 if a kernel present in both differs; kernels only in `after` are listed as new."""
import re, sys

def kernels(path, rx):
    out, cur = {}, None
    for line in open(path):
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            cur = m.group(1) if re.search(rx, m.group(1)) else None
            if cur:
                out[cur] = []
            continue
        if cur and "/*" in line and ";" in line:
            ins = re.sub(r"/\*[0-9a-fx]+\*/", "", line.split(";")[0]).strip()
            if ins:
                out[cur].append(re.sub(r"\s+", " ", ins))
    return out

before, after = kernels(sys.argv[1], sys.argv[3] if len(sys.argv) > 3 else "q6k_"), kernels(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "q6k_")
bad = 0
for name in sorted(set(before) | set(after)):
    if name not in before:
        print(f"NEW        {name}: {len(after[name])} instructions")
    elif name not in after:
        print(f"MISSING    {name}")
        bad += 1
    elif before[name] == after[name]:
        print(f"IDENTICAL  {name}: {len(after[name])} instructions")
    else:
        print(f"DIFFERENT  {name}: {len(before[name])} -> {len(after[name])} instructions")
        bad += 1
sys.exit(1 if bad else 0)
