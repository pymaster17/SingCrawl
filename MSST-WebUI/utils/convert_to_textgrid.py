#!/usr/bin/env python3
"""
将歌词文件转换为 TextGrid 格式，用于可视化检查时间戳准确性。

TextGrid 包含两个 tier：
1. 句级 tier (sentences): 来自 LRC 文件
2. 字级 tier (characters): 来自 YRC 文件（如果存在）

用法：
    python convert_to_textgrid.py                    # 转换 batch_downloads 下所有歌曲
    python convert_to_textgrid.py <songs_dir>        # 转换 songs_dir 下所有歌曲子目录
    python convert_to_textgrid.py <dir1> <dir2> ...  # 转换多个父目录下的所有歌曲
"""

import os
import re
import sys
import json
from textgrid import TextGrid, IntervalTier


def parse_lrc(lrc_path):
    """
    解析 LRC 句级歌词文件
    
    格式：[mm:ss.xx]歌词句子 或 [mm:ss.xx][mm:ss.xx]歌词句子 (多时间戳)
    
    返回：[(start_s, text), ...] 按时间排序的列表
    """
    entries = []
    
    with open(lrc_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            # 匹配所有时间戳 [mm:ss.xx] 或 [mm:ss.xxx]
            timestamps = re.findall(r'\[(\d{2}):(\d{2})\.(\d{2,3})\]', line)
            
            # 移除时间戳，获取纯文本
            text = re.sub(r'\[\d{2}:\d{2}\.\d{2,3}\]', '', line).strip()
            
            # 跳过空文本
            if not text:
                continue
            
            # 为每个时间戳创建一个条目
            for mm, ss, ms in timestamps:
                # 处理毫秒，可能是2位或3位
                if len(ms) == 2:
                    ms = ms + '0'  # 转换为毫秒
                time_s = int(mm) * 60 + int(ss) + int(ms) / 1000.0
                entries.append((time_s, text))
    
    # 按时间排序
    entries.sort(key=lambda x: x[0])
    return entries


def parse_yrc(yrc_path):
    """
    解析 YRC 逐字歌词文件
    
    格式：[start_ms,duration_ms](char_start_ms,char_duration_ms,tag)char(...)char...
    
    返回：{
        'sentences': [(start_s, end_s, text), ...],  # 句级信息
        'characters': [(start_s, end_s, char), ...]  # 字级信息
    }
    """
    sentences = []
    characters = []
    
    with open(yrc_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            # 匹配句子级时间戳 [start_ms,duration_ms]
            sentence_match = re.match(r'\[(\d+),(\d+)\]', line)
            if not sentence_match:
                continue
            
            sentence_start_ms = int(sentence_match.group(1))
            sentence_duration_ms = int(sentence_match.group(2))
            sentence_end_ms = sentence_start_ms + sentence_duration_ms
            
            # 移除句子时间戳
            rest = line[sentence_match.end():]
            
            # 匹配所有字符: (char_start_ms,char_duration_ms,tag)char
            # 字符可能是中文、英文、空格等
            char_pattern = r'\((\d+),(\d+),(\d+)\)([^\(]*)'
            char_matches = re.findall(char_pattern, rest)
            
            sentence_text = ""
            for char_start, char_duration, tag, char_text in char_matches:
                char_start_ms = int(char_start)
                char_duration_ms = int(char_duration)
                char_end_ms = char_start_ms + char_duration_ms
                
                # 添加字级信息（每个字符单独一个条目）
                # 跳过空字符
                if char_text.strip():
                    characters.append((
                        char_start_ms / 1000.0,
                        char_end_ms / 1000.0,
                        char_text
                    ))
                
                sentence_text += char_text
            
            # 添加句级信息
            if sentence_text.strip():
                sentences.append((
                    sentence_start_ms / 1000.0,
                    sentence_end_ms / 1000.0,
                    sentence_text.strip()
                ))
    
    return {
        'sentences': sentences,
        'characters': characters
    }


def create_textgrid(lrc_entries, yrc_data, total_duration):
    """
    创建 TextGrid 对象
    
    Args:
        lrc_entries: LRC 解析结果 [(start_s, text), ...]
        yrc_data: YRC 解析结果 {'sentences': [...], 'characters': [...]} 或 None
        total_duration: 歌曲总时长（秒）
    
    Returns:
        TextGrid 对象
    """
    tg = TextGrid()
    
    # 1. 创建句级 tier（来自 LRC）
    sentence_tier = IntervalTier(name='sentences', minTime=0, maxTime=total_duration)
    
    if lrc_entries:
        # 为每个句子创建 interval
        for i, (start, text) in enumerate(lrc_entries):
            # 确定结束时间：下一个句子的开始，或者歌曲结束
            if i + 1 < len(lrc_entries):
                end = lrc_entries[i + 1][0]
            else:
                end = total_duration
            
            # 确保时间合理
            start = max(0, min(start, total_duration))
            end = max(start + 0.001, min(end, total_duration))  # 至少有0.001秒间隔
            
            sentence_tier.add(start, end, text)
    
    tg.append(sentence_tier)
    
    # 2. 创建字级 tier（来自 YRC，如果有的话）
    char_tier = IntervalTier(name='characters', minTime=0, maxTime=total_duration)
    
    if yrc_data and yrc_data.get('characters'):
        # 去重并按时间排序（可能有重复的时间戳）
        chars = yrc_data['characters']
        
        # 过滤有效的字符条目
        valid_chars = []
        for start, end, char in chars:
            # 确保时间合理
            start = max(0, min(start, total_duration))
            end = max(start + 0.001, min(end, total_duration))
            valid_chars.append((start, end, char))
        
        # 按开始时间排序
        valid_chars.sort(key=lambda x: x[0])
        
        # 添加到 tier（处理可能的重叠）
        last_end = 0
        for start, end, char in valid_chars:
            # 如果开始时间小于上一个结束时间，跳过或调整
            if start < last_end:
                start = last_end
            if end <= start:
                end = start + 0.001
            
            if start < total_duration:
                char_tier.add(start, min(end, total_duration), char)
                last_end = min(end, total_duration)
    
    tg.append(char_tier)
    
    return tg


def get_song_duration(song_dir):
    """
    获取歌曲时长（秒）
    
    优先从 metadata.json 读取，如果失败则估算
    """
    metadata_path = os.path.join(song_dir, 'metadata.json')
    
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
                duration_ms = metadata.get('dt', 0)
                if duration_ms > 0:
                    return duration_ms / 1000.0
        except Exception:
            pass
    
    # 如果读取失败，返回一个默认值（5分钟）
    return 300.0


def convert_song_to_textgrid(song_dir):
    """
    将单首歌曲的歌词转换为 TextGrid
    
    Args:
        song_dir: 歌曲目录路径
    
    Returns:
        (success: bool, message: str)
    """
    lrc_path = os.path.join(song_dir, 'lyric.lrc')
    yrc_path = os.path.join(song_dir, 'lyric.yrc')
    output_path = os.path.join(song_dir, 'lyric.TextGrid')
    
    # 检查 LRC 文件是否存在（必需）
    if not os.path.exists(lrc_path):
        return (False, "缺少 LRC 文件")
    
    # 获取歌曲时长
    total_duration = get_song_duration(song_dir)
    
    # 解析 LRC
    try:
        lrc_entries = parse_lrc(lrc_path)
    except Exception as e:
        return (False, f"解析 LRC 失败: {e}")
    
    # 解析 YRC（如果存在）
    yrc_data = None
    if os.path.exists(yrc_path):
        try:
            yrc_data = parse_yrc(yrc_path)
        except Exception as e:
            print(f"  ⚠ 解析 YRC 警告: {e}（字级 tier 将为空）")
    
    # 根据歌词内容调整时长
    max_time = total_duration
    if lrc_entries:
        max_time = max(max_time, max(e[0] for e in lrc_entries) + 1)
    if yrc_data and yrc_data.get('characters'):
        max_time = max(max_time, max(e[1] for e in yrc_data['characters']))
    
    # 创建 TextGrid
    try:
        tg = create_textgrid(lrc_entries, yrc_data, max_time)
        tg.write(output_path)
    except Exception as e:
        return (False, f"创建 TextGrid 失败: {e}")
    
    # 统计信息
    sentence_count = len(lrc_entries)
    char_count = len(yrc_data['characters']) if yrc_data and yrc_data.get('characters') else 0
    
    return (True, f"成功 - {sentence_count} 句, {char_count} 字")


def main():
    """主函数"""
    # 确定要处理的目录
    if len(sys.argv) > 1:
        # 使用命令行参数指定的目录（作为歌曲集合的父目录）
        song_dirs = []
        for parent_dir in sys.argv[1:]:
            if not os.path.isdir(parent_dir):
                print(f"警告: {parent_dir} 不是有效目录，跳过")
                continue
            # 扫描父目录下的所有子目录作为歌曲目录
            for d in os.listdir(parent_dir):
                subdir = os.path.join(parent_dir, d)
                if os.path.isdir(subdir):
                    song_dirs.append(subdir)
    else:
        # 默认处理 batch_downloads 下的所有子目录
        base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'batch_downloads')
        if not os.path.exists(base_dir):
            print(f"错误: 找不到目录 {base_dir}")
            sys.exit(1)
        
        song_dirs = [
            os.path.join(base_dir, d) 
            for d in os.listdir(base_dir) 
            if os.path.isdir(os.path.join(base_dir, d))
        ]
    
    if not song_dirs:
        print("没有找到要处理的歌曲目录")
        sys.exit(1)
    
    print(f"🎵 开始转换歌词为 TextGrid 格式...")
    print(f"   共 {len(song_dirs)} 个目录待处理")
    print("-" * 60)
    
    success_count = 0
    fail_count = 0
    skip_count = 0
    
    for song_dir in sorted(song_dirs):
        song_name = os.path.basename(song_dir)
        
        # 检查是否已有 TextGrid 文件
        tg_path = os.path.join(song_dir, 'lyric.TextGrid')
        if os.path.exists(tg_path):
            print(f"  ⊘ {song_name}: 已存在，跳过")
            skip_count += 1
            continue
        
        success, msg = convert_song_to_textgrid(song_dir)
        
        if success:
            print(f"  ✓ {song_name}: {msg}")
            success_count += 1
        else:
            print(f"  ✗ {song_name}: {msg}")
            fail_count += 1
    
    print("-" * 60)
    print(f"🎵 转换完成!")
    print(f"   ✓ 成功: {success_count}")
    print(f"   ✗ 失败: {fail_count}")
    print(f"   ⊘ 跳过: {skip_count}")


if __name__ == "__main__":
    main()
