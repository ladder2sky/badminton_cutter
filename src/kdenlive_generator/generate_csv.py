#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 Kenburnia 使用的 CSV 文件。

用法示例:
    python generate_kdenlive_csv.py --video asia_2026_final_shi_ayush --bgm Delirium.mp3 --output asia_2026_final.csv
"""

import argparse
import csv
import os
import sys


def main():
    parser = argparse.ArgumentParser(description="生成 Kenburnia 使用的 CSV 文件")
    parser.add_argument("--video", required=True, help="output 下视频子目录的名称，例如: asia_2026_final_shi_ayush")
    parser.add_argument("--bgm", required=True, help="output/bgm 下的 mp3 文件名，例如: Delirium.mp3")
    parser.add_argument("--output", required=True, help="生成的 CSV 文件名称（不含路径），默认保存到 kdenlive_scripts 目录下")
    args = parser.parse_args()

    # 项目根目录
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    # 视频目录路径
    video_dir = os.path.join(project_root, "output", args.video)
    if not os.path.isdir(video_dir):
        print(f"错误: 视频目录不存在: {video_dir}")
        sys.exit(1)

    # BGM 文件路径
    bgm_file = os.path.join(project_root, "output", "bgm", args.bgm)
    if not os.path.isfile(bgm_file):
        print(f"错误: BGM 文件不存在: {bgm_file}")
        sys.exit(1)

    # 输出 CSV 文件路径
    output_dir = os.path.join(project_root, "kdenlive_scripts")
    os.makedirs(output_dir, exist_ok=True)
    output_csv = os.path.join(output_dir, args.output)

    # 收集视频文件并按名称排序
    video_files = sorted([f for f in os.listdir(video_dir) if f.lower().endswith(".mp4")])
    if not video_files:
        print(f"错误: 在目录 {video_dir} 中未找到 .mp4 文件")
        sys.exit(1)

    # 构建绝对路径
    bgm_abs_path = os.path.abspath(bgm_file)

    # 写入 CSV
    with open(output_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "type", "track", "path"])

        # 写入视频行
        for idx, vid in enumerate(video_files, start=1):
            video_abs_path = os.path.abspath(os.path.join(video_dir, vid))
            writer.writerow([idx, "video", "V1", video_abs_path])

        # 写入音频行
        writer.writerow([100, "audio", "A1", bgm_abs_path])

    print(f"CSV 文件已生成: {output_csv}")
    print(f"  视频文件数: {len(video_files)}")
    print(f"  BGM: {args.bgm}")


if __name__ == "__main__":
    main()