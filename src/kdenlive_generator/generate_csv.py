#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 Kenburnia 使用的 CSV 文件。

用法示例:
    python generate_kdenlive_csv.py --video asia_2026_final_shi_ayush --bgm Delirium.mp3 --output asia_2026_final.csv

也提供 generate_csv() 函数，供 GUI/流水线按“勾选片段”直接生成，而无需扫描整个目录。
"""

import argparse
import csv
import os
import sys


def generate_csv(clip_paths, bgm_path, output_csv):
    """
    根据显式的片段列表与 BGM 路径写出 KDEnLive 所需的 CSV。

    :param clip_paths: 视频片段绝对(或相对)路径列表，按播放顺序排列
    :param bgm_path: BGM 音频文件路径
    :param output_csv: 输出 CSV 文件路径
    :return: 输出的 CSV 路径
    """
    if not clip_paths:
        raise ValueError("clip_paths 不能为空")
    if not os.path.isfile(bgm_path):
        raise FileNotFoundError(f"BGM 文件不存在: {bgm_path}")

    out_dir = os.path.dirname(os.path.abspath(output_csv))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(output_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "type", "track", "path"])

        # 视频行
        for idx, clip in enumerate(clip_paths, start=1):
            writer.writerow([idx, "video", "V1", os.path.abspath(clip)])

        # 音频行
        writer.writerow([100, "audio", "A1", os.path.abspath(bgm_path)])

    return output_csv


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
    output_csv = os.path.join(output_dir, args.output)

    # 收集视频文件并按名称排序
    video_files = sorted([f for f in os.listdir(video_dir) if f.lower().endswith(".mp4")])
    if not video_files:
        print(f"错误: 在目录 {video_dir} 中未找到 .mp4 文件")
        sys.exit(1)

    clip_paths = [os.path.join(video_dir, v) for v in video_files]
    generate_csv(clip_paths, bgm_file, output_csv)

    print(f"CSV 文件已生成: {output_csv}")
    print(f"  视频文件数: {len(clip_paths)}")
    print(f"  BGM: {args.bgm}")


if __name__ == "__main__":
    main()
