"""
Extract raw RGB traces from facial videos.
"""
import os
import sys
import argparse
from tqdm import tqdm
dir_crt = os.getcwd()
sys.path.append(os.path.join(dir_crt, 'util'))
import util_analysis
import util_pyVHR


# Argument parser.
def parse_args():
    p = argparse.ArgumentParser(description="Extract RGB signals from facial videos.")
    p.add_argument("--dataset", "-d", type=str, default=None, help="Dataset name.")
    # Global parameters.
    p.add_argument("--max_num_faces", type=int, default=1, help="Maximum number of faces to detect.")
    p.add_argument("--minDetectionCon", type=float, default=3.5e-1, help="Minimum detection confidence for face detection.")
    p.add_argument("--minTrackingCon", type=float, default=3.5e-1, help="Minimum tracking confidence for face detection.")
    p.add_argument("--list_roi_num", type=list, default=[[10, 109, 108, 151, 337, 338], # 0
                                                         [67, 103, 104, 105, 66, 107, 108, 109], # 1
                                                         [297, 338, 337, 336, 296, 334, 333, 332], # 2
                                                         [151, 108, 107, 55, 8, 285, 336, 337], # 3
                                                         [8, 55, 193, 122, 196, 3, 195, 248, 419, 351, 417, 285], # 4
                                                         [2, 97, 98, 203, 186, 185, 40, 39, 37, 0, 267, 269, 270, 409, 410, 423, 327, 326], # 5
                                                         [103, 54, 21, 162, 127, 116, 143, 156, 70, 63, 105, 104], # 6
                                                         [332, 333, 334, 293, 300, 383, 372, 345, 356, 389, 251, 284], # 7
                                                         [126, 100, 118, 117, 116, 123, 147, 187, 205, 203, 129, 209], # 8
                                                         [355, 429, 358, 423, 425, 411, 376, 352, 345, 346, 347, 329], # 9
                                                         [203, 205, 187, 147, 177, 215, 138, 172, 136, 135, 212, 186], # 10
                                                         [423, 410, 432, 364, 365, 397, 367, 435, 401, 376, 411, 425], # 11
                                                         [18, 83, 182, 194, 32, 140, 176, 148, 152, 377, 400, 369, 262, 418, 406, 313], # 12
                                                         [186, 43, 204, 194, 32, 140, 176, 149, 150, 136, 135, 212], # 13
                                                         [410, 273, 424, 418, 262, 369, 400, 378, 379, 365, 364, 432], # 14
                                                         [70, 63, 105, 66, 107, 55, 65, 52, 53, 46], # 15
                                                         [300, 293, 334, 296, 336, 285, 295, 282, 283, 276], # 16
                                                         [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7], # 17
                                                         [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249], # 18
                                                         [0, 37, 39, 40, 185, 61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 306, 409, 270, 269, 267], # 19
                                                         [10, 109, 67, 103, 54, 21, 162, 127, 234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454, 356, 389, 251, 284, 332, 297, 338]], # 20
                                                         help="List of all ROI locations.")
    p.add_argument("--list_roi_name", type=list, default=['lower medial forehead', # 0
                                                          'left lower lateral forehead', # 1
                                                          'right lower lateral forehead', # 2
                                                          'glabella', # 3
                                                          'nasal dorsum', # 4
                                                          'upper lip', # 5
                                                          'left temporal', # 6
                                                          'right temporal', # 7
                                                          'left malar', # 8
                                                          'right malar', # 9
                                                          'left submalar', # 10
                                                          'right submalar', # 11
                                                          'mentum', # 12
                                                          'left mandibular', # 13
                                                          'right mandibular', # 14
                                                          'left eyebrow', # 15
                                                          'right eyebrow', # 16
                                                          'left eye', # 17
                                                          'right eye', # 18
                                                          'mouth', # 19
                                                          'whole face' # 20
                                                          ],
                                                          help="List of all ROI names.")
    p.add_argument("--list_roi_selected", type=list, default=['lower medial forehead', # 0
                                                              'left lower lateral forehead', # 1
                                                              'right lower lateral forehead', # 2
                                                              'glabella', # 3
                                                              'nasal dorsum', # 4
                                                              'upper lip', # 5
                                                              'left temporal', # 6
                                                              'right temporal', # 7
                                                              'left malar', # 8
                                                              'right malar', # 9
                                                              'left submalar', # 10
                                                              'right submalar', # 11
                                                              'mentum', # 12
                                                              'left mandibular', # 13
                                                              'right mandibular', # 14
                                                              ], 
                                                              help="List of selected ROIs.")
    # Local parameters.
    p.add_argument("--dir_dataset", type=str, default=None, help="Path to dataset directory.")
    p.add_argument("--fps", type=float, default=None, help="Dataset video FPS.")

    return p.parse_args()


def adjust_params_for_dataset(args):
    """
    Adjust default parameters based on the selected dataset.
    """

    if args.dataset == "MMPD":
        args.dir_dataset = 'D:/dataset/MMPD'
        args.fps = 30.00

    elif args.dataset == "BUAA-MIHR":
        args.dir_dataset = 'D:/dataset/BUAA-MIHR'
        args.fps = 30.00

    elif args.dataset == 'test':
        args.dir_dataset = 'D:/dataset/test'
        args.fps = 30.00

    return args


def main_vid2rgb(name_dataset):
    """Main function for face detection of videos.
    Parameters
    ----------
    name_dataset: Name of the selected dataset.
                  [BUAA-MIHR, MMPD].
    
    Returns
    -------

    """
    global dir_crt
    # Parse arguments.
    args = parse_args()
    # Adjust parameters for the selected dataset.
    args.dataset = name_dataset
    args = adjust_params_for_dataset(args)
    # Video -> RGB signal.
    if name_dataset == 'BUAA-MIHR':  # BUAA-MIHR dataset.
        # Sequnce num of attendants.
        list_attendant = list(range(1, 14)) # [1, 14]
        # Illumination levels.
        list_lux = ['lux 6.3', 'lux 10.0', 'lux 15.8', 'lux 25.1', 'lux 39.8', 'lux 63.1', 'lux 100.0']
        # Attendant names.
        list_name = ['APH', 'GDB', 'HB', 'KLK', 'LW', 'LXR', 'LY', 'LZY', 'LMX', 'MXZ', 'PYC', 'QSH', 'WQT']
        # Loop over attendants and illumination levels.
        for num_attendant in tqdm(list_attendant, desc='Extracting RGB signals from BUAA-MIHR videos'):
            for lux in list_lux:
                name = list_name[num_attendant-1]
                print([num_attendant, name, lux])
                # Video directory.
                dir_vid = os.path.join(args.dir_dataset, 'Sub '+str(num_attendant).zfill(2), lux, lux.replace(' ', '')+'_'+name+'.avi')
                # Video fps.
                args.fps = util_pyVHR.get_fps(dir_vid)
                # RGB signal extraction.
                df_rgb = util_analysis.vid2rgb(dir_vid=dir_vid, args=args)
                # Save RGB signals.
                dir_save_data = os.path.join(dir_crt, 'data', name_dataset, 'rgb', str(num_attendant).zfill(2)+'_'+str(lux).replace(' ', '')+'.parquet')
                df_rgb.to_parquet(dir_save_data, index=False, compression='zstd')
    
    elif name_dataset == 'MMPD':  # MMPD dataset.
        # Sequnce num of attendants.
        list_attendant = list(range(1, 34))  # list(range(1, 34))
        # Sequence num of measurement conditions.
        list_condition = list(range(0, 20))  # list(range(0, 20))
        # Loop over attendants and measurement conditions.
        for num_attendant in tqdm(list_attendant, desc='Extracting RGB signals from MMPD videos'):
            for num_condition in list_condition:
                print([num_attendant, num_condition])
                # Video directory.
                dir_vid = os.path.join(args.dir_dataset, 'subject'+str(num_attendant), 
                                       'p'+str(num_attendant)+'_'+str(num_condition)+'.mat')
                # RGB signal extraction.
                df_rgb = util_analysis.vid2rgb(dir_vid=dir_vid, args=args)
                # Save RGB signals.
                dir_save_data = os.path.join(dir_crt, 'data', name_dataset, 'rgb', 
                                             str(num_attendant)+'_'+str(num_condition)+'.parquet')
                df_rgb.to_parquet(dir_save_data, index=False, compression='zstd')
    
    elif name_dataset == 'test':
        pass

    else:
        raise NotImplementedError


if __name__ == "__main__":
    # Available datasets.
    list_dataset = ['BUAA-MIHR', 'MMPD']  # ['MMPD', 'BUAA-MIHR', 'test'].
    # Extract RGB signal.
    for name_dataset in list_dataset:
        main_vid2rgb(name_dataset=name_dataset)