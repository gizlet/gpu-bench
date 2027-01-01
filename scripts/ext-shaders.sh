#!/usr/bin/env bash
# Compiles the shaders of shaders/ext, which use extensions that naga does not
# know: ext-shaders.sh [OUTPUT DIRECTORY]. Needs glslang and SPIRV-Tools, which
# is why the results are committed next to their source.
#
# A line that starts with "//# " in a shader has more options for glslang.
set -euo pipefail
dir="$(cd "$(dirname "$0")/../shaders/ext" && pwd)"
out="${1:-$dir}"
mkdir -p "$out"
bad=0
for source in "$dir"/*.vert "$dir"/*.frag "$dir"/*.comp "$dir"/*.spvasm; do
  [ -e "$source" ] || continue
  target="$out/$(basename "$source").spv"
  if [ "${source##*.}" = spvasm ]; then
    target="$out/$(basename "$source" .spvasm).spv"
    spirv-as --target-env spv1.0 "$source" -o "$target" || bad=1
  else
    read -ra more <<<"$(sed -n 's,^//# ,,p' "$source")"
    glslang --quiet --target-env vulkan1.0 "${more[@]}" -o "$target" "$source" || bad=1
  fi
done
# A test compares this with the sources, so that nobody forgets to run this script.
(cd "$dir" && cksum -- *.vert *.frag *.comp *.spvasm) >"$out/sources.cksum"
exit "$bad"
