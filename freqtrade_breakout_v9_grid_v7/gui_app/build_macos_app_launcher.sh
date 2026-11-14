#!/bin/zsh
set -eu

script_dir="${0:A:h}"
project_dir="${script_dir:h}"
runtime="$project_dir/.runtime/conda"
app="$project_dir/V16 Breakout MTF Max2 Trader.app"
executable="$app/Contents/MacOS/V16BreakoutMtfMax2Trader"

if [[ ! -x "$runtime/bin/python" ]]; then
  echo "缺少 .runtime/conda 运行环境，请先按 README 安装。"
  exit 1
fi
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp "$script_dir/Info.plist" "$app/Contents/Info.plist"
cp "$project_dir/assets/AppIcon.icns" "$app/Contents/Resources/AppIcon.icns"

/usr/bin/clang -fobjc-arc \
  -I "$runtime/include/python3.12" \
  -L "$runtime/lib" \
  -Wl,-rpath,@executable_path/../../../.runtime/conda/lib \
  -framework AppKit -lpython3.12 \
  "$script_dir/macos_app_launcher.m" \
  -o "$executable"
/bin/chmod 755 "$executable"
/usr/bin/codesign --force --sign - "$app"
echo "Built $executable"
