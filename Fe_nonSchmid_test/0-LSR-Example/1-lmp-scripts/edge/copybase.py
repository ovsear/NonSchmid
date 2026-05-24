import os 
import shutil

def copybase(base, comp):
    doc_list = ["anvilPython.sh", "LSR.py", "part_1.in", "part_2.in", "part_3.in"]
    for doc in doc_list:
        src = os.path.join(base, doc)
        dst = os.path.join(comp, doc)
        shutil.copyfile(src, dst)


cur_path = os.getcwd()
base_path = os.path.join(cur_path, "base")

comp_list = os.listdir(cur_path)
comp_list = [i for i in comp_list if "_" in i]

for comp in comp_list:
    comp = os.path.join(cur_path, comp)
    copybase(base_path, comp)
