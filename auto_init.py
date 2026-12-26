# auto_init.py
import os
import subprocess
import sys

# 定义需要跳过的目录（如虚拟环境、缓存、隐藏文件夹等）
EXCLUDE_DIRS = {
    ".venv",
    "venv",
    "__pycache__",
    ".git",
    ".vscode",
    "dist",
    "build",
    ".idea",
    "data",
}


def find_and_generate_modules(root_dir):
    """
    遍历项目目录，找到所有包含 .py 文件的文件夹，
    并调用 mkinit 生成/更新 __init__.py
    """
    print(f"🔍 开始扫描项目目录: {root_dir}")
    generated_count = 0

    # 使用 os.walk 递归遍历
    for dir_path, dir_names, file_names in os.walk(root_dir):
        # 动态修改 dir_names 以跳过不需要的目录（提升性能）
        dir_names[:] = [
            d for d in dir_names if d not in EXCLUDE_DIRS and not d.startswith(".")
        ]

        # 判断当前目录下是否包含 Python 文件
        has_python_file = any(
            f.endswith(".py") and f != "__init__.py" for f in file_names
        )

        if has_python_file:
            # 执行 mkinit 命令
            # --inplace 表示直接覆盖写入 __init__.py
            # --recursive 确保处理子模块
            cmd = ["mkinit", dir_path, "--inplace", "--recursive"]

            try:
                # 静默执行命令
                subprocess.run(cmd, check=True, capture_output=True, text=True)
                print(f"✅ 已更新: {dir_path}")
                generated_count += 1
            except subprocess.CalledProcessError as e:
                print(f"❌ 生成失败 {dir_path}: {e.stderr}")
            except FileNotFoundError:
                print("❌ 未找到 mkinit 命令，请先执行: pip install mkinit")
                sys.exit(1)

    print(f"🎉 扫描完成！共处理了 {generated_count} 个模块。")


if __name__ == "__main__":
    # 获取当前项目根目录
    project_root = os.path.dirname(os.path.abspath(__file__))
    find_and_generate_modules(project_root)
