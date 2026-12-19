#!/bin/sh
# Per fused-Q6 kernel SASS instruction counts from a cuobjdump -sass dump (q6k_ptxas.sh writes logs/q6k-ptxas/dsx_sm<arch>.sass):
# total, and the ones that matter for the dequant + HMMA loop (LDG by width, LDS / STS, barriers, HMMA, HFMA2, HADD2, HMUL2, PRMT, LOP3, I2F, F2F, SHF).
# usage: nvidia/tools/q6k_sass_count.sh <dsx_smNN.sass> [kernel-name-regex]
f=${1:?sass file}
re=${2:-q6k_gemm_hmma75}
awk -v re="$re" '
/Function : / { name = $3; on = (name ~ re); next }
on && /\/\*[0-9a-f][0-9a-f][0-9a-f][0-9a-f]\*\// {
  line = $0; sub(/^ *\/\*[0-9a-f]+\*\/ */, "", line); sub(/^@!?U?P[0-9T]+ +/, "", line)
  split(line, w, /[ ;]+/); op = w[1]; full = op
  if (op == "") next
  n[name]++
  split(op, parts, "."); base = parts[1]
  if (base == "LDG") { key = "LDG"; if (op ~ /\.128/) key = "LDG.128"; else if (op ~ /\.64/) key = "LDG.64"; else if (op ~ /U16|S16/) key = "LDG.U16"; else if (op ~ /U8|S8/) key = "LDG.U8"; else key = "LDG.32"; c[name, key]++; keys[key] = 1 }
  else if (base == "LDS") { key = "LDS"; if (op ~ /\.128/) key = "LDS.128"; else if (op ~ /\.64/) key = "LDS.64"; else if (op ~ /U8|S8/) key = "LDS.U8"; else if (op ~ /U16|S16/) key = "LDS.U16"; else key = "LDS.32"; c[name, key]++; keys[key] = 1 }
  else if (base == "STS" || base == "BAR" || base == "HMMA" || base == "HFMA2" || base == "HADD2" || base == "HMUL2" || base == "PRMT" || base == "LOP3" || base == "I2F" || base == "F2F" || base == "SHF" || base == "FFMA" || base == "STG" || base == "IMAD" || base == "IADD3" || base == "LEA") { c[name, base]++; keys[base] = 1 }
}
END {
  nk = split("LDG.128 LDG.64 LDG.32 LDG.U16 LDG.U8 LDS.128 LDS.64 LDS.32 LDS.U16 LDS.U8 STS BAR HMMA HFMA2 HADD2 HMUL2 PRMT LOP3 SHF I2F F2F FFMA IMAD IADD3 LEA STG", order, " ")
  printf "%-26s %6s", "kernel", "total"
  for (i = 1; i <= nk; i++) printf " %7s", order[i]
  printf "\n"
  for (nm in n) {
    printf "%-26s %6d", nm, n[nm]
    for (i = 1; i <= nk; i++) printf " %7d", c[nm, order[i]] + 0
    printf "\n"
  }
}' "$f" | sort
