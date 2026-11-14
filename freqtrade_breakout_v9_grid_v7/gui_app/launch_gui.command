#!/bin/zsh
set -eu

script_dir="${0:A:h}"
project_dir="${script_dir:h}"
cd "$project_dir"

app_bundle="$project_dir/V16 Breakout MTF Max2 Trader.app"
app_executable="$app_bundle/Contents/MacOS/V16BreakoutMtfMax2Trader"
if [[ -d "$app_bundle" && -x "$app_executable" ]]; then
  if /usr/bin/open "$app_bundle"; then
    exit 0
  fi
  echo "macOS 无法登记 GUI 应用。请通过苹果菜单完整重新启动 Mac 后再试。"
  echo "如果重启后仍出现错误 -600，请把错误文字发给我。"
  read -r "?按回车关闭..."
  exit 1
fi

runtime_python="$project_dir/.runtime/conda/bin/python"
if [[ ! -x "$runtime_python" ]]; then
  echo "缺少 Freqtrade 独立 Python：$runtime_python"
  read -r "?按回车关闭..."
  exit 1
fi

exec "$runtime_python" "$project_dir/freqtrade_gui.py"
