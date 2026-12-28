#!/bin/bash
# 从 ModelScope 下载 gemma-4-26B-A4B-it-QAT-MLX-4bit（bash 3.2 兼容，无关联数组）
set -u
DEST="$HOME/.lmstudio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit"
BASE_URL="https://modelscope.cn/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit/resolve/master"
mkdir -p "$DEST"

FILES=".gitattributes 2289
README.md 2315
chat_template.jinja 18245
config.json 33376
configuration.json 76
generation_config.json 203
model-00001-of-00003.safetensors 5275612587
model-00002-of-00003.safetensors 5296718232
model-00003-of-00003.safetensors 5036507755
model.safetensors.index.json 176940
processor_config.json 902
tokenizer.json 32169626
tokenizer_config.json 21874"

while read f want; do
  [ -z "$f" ] && continue
  ok=0
  attempt=0
  while [ $attempt -lt 5 ]; do
    attempt=$((attempt+1))
    have=$(stat -f %z "$DEST/$f" 2>/dev/null || echo 0)
    if [ "$have" = "$want" ]; then
      echo "SKIP ok: $f"
      ok=1
      break
    fi
    echo "GET: $f (have $have / want $want, attempt $attempt)"
    curl -fSL --connect-timeout 20 --retry 3 -C - -o "$DEST/$f" "$BASE_URL/$f" || true
  done
  have=$(stat -f %z "$DEST/$f" 2>/dev/null || echo 0)
  if [ "$have" != "$want" ]; then
    echo "FAIL: $f size mismatch ($have != $want)"
    exit 1
  fi
done <<< "$FILES"
echo "ALL DONE"
du -sh "$DEST"
