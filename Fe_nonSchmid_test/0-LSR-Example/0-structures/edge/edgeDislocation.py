import os
import math
import pandas as pd
import random
import re
import shutil
import numpy as np

class edgeDis:
    def __init__(self, comp: list[int], lc=3.2, orientation=["[1-11]", "[-101]", "[121]"] , size=[91, 55, 4]) -> None:
        self.num_comp = comp.copy()
        self.comp               = "_".join([str(i) for i in comp])
        self.lc                 = lc
        self.burger             = self.lc*(math.sqrt(3)/2)
        self.pr                 = 0.3
        self.output_path        = f"{self.comp}_edge.lmp"
        self.size               = size
        self.orien              = orientation
    
    def toRandom(self):
        self.toPerfectBCC()
        self.insertEdge()
        self.changeComp()
    
    def toPerfectBCC(self) -> None:
        powerShell_Input = f"atomsk --create bcc {self.lc} Mo orient {self.orien[0]} {self.orien[1]} {self.orien[2]} -duplicate {self.size[0]} {self.size[1]} {self.size[2]} single.lmp"
        os.system("powershell.exe {}".format(powerShell_Input))

    def insertEdge(self) -> None:
        toEdge = f"atomsk single.lmp -disloc 0.501*box 0.501*box edge_add z y {self.burger} {self.pr} edge_random.lmp"
        os.system(f"powershell.exe {toEdge}")
        os.remove("single.lmp")
    
    def changeComp(self) -> None:
        s = open("edge_random.lmp", 'r')
        First_Part = ""
        while True:
            line = s.readline()
            if ("atom types" in line):
                First_Part = First_Part + line.replace('1', '4')
            elif ("Masses" in line) or ("1   95.96000000             # Mo" in line):
                continue
            else:
                First_Part = First_Part + line
            if "zhi" in line:
                First_Part += "0 0 0 xy xz yz\n"
            if ('atoms' in line):
                totalNum = int(re.findall("[0-9]+", line)[0])
            if ("Atoms # atomic" in line):
                First_Part = First_Part + '\n'
                break
        [Mo, Nb, Ta, _] = self.num_comp
        Mo, Nb, Ta = round(Mo*totalNum/100), round(Nb*totalNum/100), round(Ta*totalNum/100)
        df = pd.read_csv(s, header=None, delimiter=' +', engine='python')
        s.close()
        L_elements = df.index.tolist()
        random.shuffle(L_elements)
        L_Mo, L_Ta, L_Nb, L_W = L_elements[0:Mo], L_elements[Mo:(Mo+Ta)], L_elements[(Mo+Ta):(Mo+Ta+Nb)], L_elements[(Mo+Ta+Nb):]
        df.iloc[L_Mo, 1] = 1
        df.iloc[L_Nb, 1] = 2
        df.iloc[L_Ta, 1] = 3
        df.iloc[L_W,  1] = 4
        df.to_csv("tmp.lmp", header=None, index=None, sep=' ', mode='a')
        f_tmp = open("tmp.lmp", 'r')
        text_Second_part = f_tmp.read()
        f_tmp.close()
        f_write = open(self.output_path, 'w')
        text = First_Part + text_Second_part
        f_write.write(text)
        f_write.close()
        os.remove("tmp.lmp")
        os.remove("edge_random.lmp")

comp_list = [[100, 0, 0, 0]] # only contains pure Mo

for alloy in comp_list:
    cur_alloy = [int(i) for i in alloy]
    edge = edgeDis(cur_alloy)
    edge.toRandom()