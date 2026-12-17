#!/bin/sh
# Download the multilingual-e5-base embedding model into DATA/model.
# Usage: fetch-model.sh DATA_DIR
set -eu

[ $# -eq 1 ] || { echo "usage: $0 DATA_DIR" >&2; exit 2; }
dest="$1/model"
repo="https://huggingface.co/intfloat/multilingual-e5-base/resolve/main"
mkdir -p "$dest"

for f in config.json tokenizer.json model.safetensors; do
	if [ -s "$dest/$f" ]; then
		echo "$f: present"
		continue
	fi
	echo "$f: downloading"
	curl -fsSL --retry 3 -o "$dest/$f.part" "$repo/$f"
	mv "$dest/$f.part" "$dest/$f"
done

# A safetensors file starts with an 8-byte little-endian header length
# followed by a JSON header.
head -c 9 "$dest/model.safetensors" | tail -c 1 | grep -q '{' ||
	{ echo "model.safetensors does not look like safetensors" >&2; exit 1; }
echo "model ready in $dest"
