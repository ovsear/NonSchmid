from lammps import lammps
from mpi4py import MPI
from ovito.io import import_file, export_file
from ovito.modifiers import DislocationAnalysisModifier, ReplicateModifier
import re
import os
import numpy as np

######################## define function ########################
def process_file(file_path):
    # Load the dump file
    pipeline = import_file(file_path)

    # Apply the DislocationAnalysisModifier
    pipeline.modifiers.append(ReplicateModifier(num_z=1))
    modifier = DislocationAnalysisModifier()
    modifier.input_crystal_structure = DislocationAnalysisModifier.Lattice.BCC
    pipeline.modifiers.append(modifier)

    data = pipeline.compute()

    filename_parts = re.split(r'[_.]', file_path)
    i = int(re.search(r'\d+', filename_parts[-2]).group())
    # export_file(data, 'disl.%d.ca'%(i), 'ca')

    L = data.cell[...][np.array([0,1,2],dtype=int),     # Select elements at positions (0, 0), (1, 1), and (2, 2)
                       np.array([0,1,2],dtype=int)]     # L is a numpy array: L = [Lxx Lyy Lzz], Shape of L: (3,)

    point_list = [[], [], []]  # A list of lists, similar to a 2D array; the points in all segments
    p = [None, None, None]     # a list containing three None values
    for j in range(3):         # x, y and z
        for segment in data.dislocations.segments:
            for k in range(len(segment.points)):
                point_list[j].append(segment.points[k][j])

        # point_list[j] is a list with the j positions for all the segment points
        # point_list[j][0] represents the first segment point
        # use point_list[j][0] as the reference 
        # if the rest of segment point positions are more than point_list[j][0] by one half of box length, it is subtracted by L
        # if the rest of segment positions are smaller than point_list[j][0] by one half of box length, it is increased by L.
        p[j] = np.array(point_list[j]) - np.round(np.subtract(point_list[j], point_list[j][0])/L[j])*L[j]   

    p_array = np.stack(p)
    pos = np.mean(p_array, axis=1)
    return pos


def runLammps(input_file: str = "input.lmp"):
    with open("part_1.in", 'r') as f:
        script_1 = f.read().format(input_file)


    with open("part_2.in", 'r') as f:
        script_2 = f.read()

    with open("part_3.in", 'r') as f:
        script_3 = f.read()

    me = MPI.COMM_WORLD.Get_rank()
    nprocs = MPI.COMM_WORLD.Get_size()

    lmp = lammps()

    lmp.commands_string(script_1)
    lmp.commands_string(script_2)
    dump_file = "dump.0.load"
    initial_pos = process_file(dump_file)
    criteria = 10

    try:
        os.remove("dislocation.txt")
    except:
        pass

    for i in range(1, 3001, 15):
        res = lmp.set_internal_variable("a", i)
        cur_sigma = lmp.extract_variable("a")
        lmp.commands_string(script_3)
        output_file = f"dump.{i}.load"
        pos = process_file(output_file)
    
        glide_dis = abs(pos[0] - initial_pos[0])
        with open("dislocation.txt", "w") as f:
            f.write(str(glide_dis))

        # If the movement along x direction exceeds 3 nm, stop the running
        if glide_dis > criteria:
            break


runLammps()
