import platform
import sys
from pathlib import Path

print("=" * 45)
print("QUINNIPIAC WOMEN'S SOCCER")
print("AI Performance Analytics System")
print("Developed by Mac Steininger")
print("Project Version: 0.1.0")
print("=" * 45)

print()

print("Operating System:", platform.system())
print("Processor Architecture:", platform.machine())
print("Python Version:", platform.python_version())
print("Python Location:", sys.executable)

print()

project_folder = Path(__file__).resolve().parent.parent
video_folder = project_folder / "videos"
output_folder = project_folder / "outputs"

print("Project Folder:", project_folder)
print("Video Folder Found:", video_folder.is_dir())
print("Output Folder Found:", output_folder.is_dir())

print()

print("System check complete.")

print("=" * 45)