#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
# 输出文件名称
output_file = "pyfiles.txt"

# 获取当前工作目录
root_dir = os.getcwd()

# 打开输出文件准备写入
with open(output_file, "w", encoding="utf-8") as outfile:
    for dirpath, dirnames, filenames in os.walk(root_dir):
        # 排除指定目录：__pycache__、datasets、output
        excluded_dirs = {"__pycache__", "datasets", "output","unsloth_compiled_cache"}
        dirnames[:] = [d for d in dirnames if d not in excluded_dirs]

        # 只保留 .py 文件，并排除 .pyc
        filenames = [f for f in filenames if f.endswith(".py")]

        for filename in filenames:
            file_path = os.path.join(dirpath, filename)
            relative_path = os.path.relpath(file_path, root_dir)

            # 尝试读取文件内容
            try:
                with open(file_path, "r", encoding="utf-8") as infile:
                    content = infile.read()
                    outfile.write(f"===== {relative_path} =====\n")
                    outfile.write(content + "\n\n")
            except UnicodeDecodeError as ude:
                print(f"无法解码文件：{relative_path}，错误：{ude}")
            except Exception as e:
                print(f"读取文件出错：{relative_path}，错误：{e}")

print(f"文件内容已合并到 {os.path.join(root_dir, output_file)}")