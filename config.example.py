# 本机配置模板。setup.bat / Start.bat 在 config.py 缺失时会自动复制本文件。
# 留空时 app.py 会探测常见安装路径；探测不到就在这里填绝对路径。
# 改完保存、重启 Start.bat 即可生效。

# Blender 2.90.1+：预览模型=默认时导出 SMPL GLB（需要装 smpl_blender_addon）
BLENDER_EXE = ''

# 3ds Max 2016+：BIP 导出，以及预览模型=男/女时的角色 GLB
MAX_EXE = ''
