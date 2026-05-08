#!/usr/bin/env python3
"""
测试 KDenlive 项目生成器
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from kdenlive_generator import KDenliveProjectGenerator


def test_generator():
    """测试生成器"""
    
    # 使用现有的输出目录进行测试
    # 假设 output/asia_2026_final_shi_ayush 目录存在
    input_dir = "output/asia_2026_final_shi_ayush"
    output_file = "kdenlive_script/test_project.kdenlive"
    
    # 检查输入目录是否存在
    if not Path(input_dir).exists():
        print(f"输入目录不存在: {input_dir}")
        print("正在创建测试目录...")
        Path(input_dir).mkdir(parents=True, exist_ok=True)
        print(f"已创建目录: {input_dir}")
        print("请在此目录中放置一些 rally_*.mp4 文件后重新运行测试")
        return
    
    # 创建生成器
    generator = KDenliveProjectGenerator(
        input_dir=input_dir,
        output_file=output_file,
        project_name="Test Project",
        width=1920,
        height=1080,
        fps=25.0,
        transition_duration=1.5,
        transition_type="wipe"
    )
    
    # 扫描文件
    print("正在扫描视频文件...")
    files = generator.scan_rally_files()
    
    if not files:
        print("未找到匹配的视频文件")
        return
    
    print(f"找到 {len(files)} 个视频文件:")
    for f in files:
        print(f"  - {f['file_name']} ({f['duration']:.2f} 秒)")
    
    # 生成项目文件
    print()
    print("正在生成 KDenlive 项目文件...")
    output_path = generator.generate()
    
    print()
    print(f"成功! 项目文件已保存到: {output_path}")


if __name__ == "__main__":
    test_generator()