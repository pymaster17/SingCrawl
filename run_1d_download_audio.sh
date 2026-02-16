#!/bin/bash
# ============================================================
# Stage 1d: 下载音频文件 (CloudMusicApiCrawler)
# ============================================================
# 批量下载音频文件，支持断点续传和VIP歌曲下载
#
# 配置文件: crawler/config/audioConfig.json
#
# 推荐流程:
#   1. mode="new"  下载所有免费歌曲
#   2. 配置 downloadCookie (VIP账号Cookie)
#   3. mode="retry" 下载之前失败的VIP歌曲
#
# 输出: <outputRoot>/<song_id>/audio.flac + metadata.json
#
# Usage: bash run_1d_download_audio.sh
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/CloudMusicApiCrawler"

echo "======================================================================"
echo "Stage 1d: 下载音频文件"
echo "======================================================================"

node crawler/getAudio.js

echo "======================================================================"
echo "Stage 1d 完成"
echo "======================================================================"
