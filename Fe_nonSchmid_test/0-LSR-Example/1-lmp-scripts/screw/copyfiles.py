import os 
import shutil

def getName(src):
    idx = src.index("screw")
    return src[:idx-1]

cur_path = os.getcwd()
structure_path = os.path.join(cur_path, "..", "..", "0-structures", "screw")

structure_list = os.listdir(structure_path)
structure_list = [i for i in structure_list if "lmp" in i]

for structure in structure_list:
    src = os.path.join(structure_path, structure)
    name = getName(structure)
    try:
        os.mkdir(name)
    except:
        pass
    dst = os.path.join(cur_path, name, "input.lmp")
    shutil.copyfile(src, dst)