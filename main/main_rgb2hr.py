"""
Transform raw RGB traces to BVP and HR signals.
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
dir_crt = os.getcwd()
sys.path.append(os.path.join(dir_crt, 'util'))
import util_analysis


# Argument parser.
def parse_args():
    p = argparse.ArgumentParser(description="Extract BVP and HR signals from RGB signals.")
    p.add_argument("--dataset", "-d", type=str, default=None, help="Dataset name.")
    # Global parameters.
    p.add_argument("--len_win", type=float, default=6.0, help="Length of the sliding window in seconds.")
    p.add_argument("--stride_win", type=float, default=1.0, help="Stride of the sliding window in seconds.")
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

    if args.dataset == 'MMPD':
        args.dir_dataset = 'D:/dataset/MMPD'
        args.fps = 30.00

    elif args.dataset == 'BUAA-MIHR':
        args.dir_dataset = 'D:/dataset/BUAA-MIHR'
        args.fps = 30.00
    
    elif args.dataset == 'test':
        args.dir_dataset = 'D:/dataset/test'
        args.fps = 30.00

    return args


def main_rgb2hr(name_dataset, algorithm):
    """Main function for transforming RGB traces to BVP and HR signals.
    Parameters
    ----------
    name_dataset: Name of the selected dataset.
                  ['BUAA-MIHR', 'MMPD'].
    algorithm: Selected rPPG algorithm. ['CHROM', 'LGI', 'OMIT', 'POS'].
    
    Returns
    -------

    """
    # Get current directory.
    global dir_crt
    # Parse arguments.
    args = parse_args()
    # Adjust parameters for the selected dataset.
    args.dataset = name_dataset
    args = adjust_params_for_dataset(args)
    list_roi_analysis = args.list_roi_selected + ['whole face', 'whole face (only skin)']
    # RGB signal -> BVP signal.
    if name_dataset == 'BUAA-MIHR':
        # Sequnce num of attendants.
        list_attendant = list(range(1, 14))
        # Lux levels.
        list_lux = ['lux 6.3', 'lux 10.0', 'lux 15.8', 'lux 25.1', 'lux 39.8', 'lux 63.1', 'lux 100.0']
        # Loop over all attendants.
        for num_attendant in tqdm(list_attendant):
            # Loop over all illumination levels.
            for lux in list_lux:
                # Parse the RGB signal from the RGB dataframe. Size = [num_frames, num_ROI, rgb_channels(3)].
                dir_sig_rgb = os.path.join(dir_crt, 'data', name_dataset, 'rgb', str(num_attendant).zfill(2)+'_'+lux.replace(' ', '')+'.parquet')
                df_rgb = pd.read_parquet(dir_sig_rgb)
                # RGB signal initialization.
                sig_rgb = np.zeros([df_rgb['frame'].max(), len(np.unique(df_rgb['ROI'].values)), 3])
                # Loop over all ROIs.
                for i_roi in range(len(list_roi_analysis)):
                    sig_rgb[:, i_roi, 0] = df_rgb.loc[df_rgb['ROI'].values == list_roi_analysis[i_roi], 'R']  # Red channel.
                    sig_rgb[:, i_roi, 1] = df_rgb.loc[df_rgb['ROI'].values == list_roi_analysis[i_roi], 'G']  # Green channel.
                    sig_rgb[:, i_roi, 2] = df_rgb.loc[df_rgb['ROI'].values == list_roi_analysis[i_roi], 'B']  # Blue channel.
                # RGB signal -> bvp signal & bpm signal.
                sig_bvp, time_bvp, sig_hr, time_hr = util_analysis.rgb2hr(sig_rgb=sig_rgb, method=algorithm, args=args)
                # Data saving.
                dir_save_data = os.path.join(dir_crt, 'data', name_dataset, 'hr', str(num_attendant).zfill(2) + \
                                             '_' + str(lux).replace(' ', '') + '_' + algorithm+'.npz')
                np.savez_compressed(dir_save_data, sig_bvp=sig_bvp, time_bvp=time_bvp, sig_hr=sig_hr, time_hr=time_hr, list_roi_analysis=list_roi_analysis)

    elif name_dataset == 'MMPD':  # MMPD dataset.
        # Sequnce num of attendants.
        list_attendant = list(range(1, 34))
        # Sequence num of measurement conditions.
        list_condition = list(range(0, 20))
        # Loop over all attendants.
        for num_attendant in tqdm(list_attendant):
            # Loop over all measurement conditions.
            for num_condition in list_condition:
                # Parse the RGB signal from the RGB dataframe. Size = [num_frames, num_ROI, rgb_channels(3)].
                dir_sig_rgb = os.path.join(dir_crt, 'data', name_dataset, 'rgb', str(num_attendant)+'_'+str(num_condition)+'.parquet')
                df_rgb = pd.read_parquet(dir_sig_rgb)
                # RGB signal initialization.
                sig_rgb = np.zeros([df_rgb['frame'].max(), len(np.unique(df_rgb['ROI'].values)), 3])
                # Loop over all ROIs.
                for i_roi in range(len(list_roi_analysis)):
                    sig_rgb[:, i_roi, 0] = df_rgb.loc[df_rgb['ROI'].values == list_roi_analysis[i_roi], 'R']  # Red channel.
                    sig_rgb[:, i_roi, 1] = df_rgb.loc[df_rgb['ROI'].values == list_roi_analysis[i_roi], 'G']  # Green channel.
                    sig_rgb[:, i_roi, 2] = df_rgb.loc[df_rgb['ROI'].values == list_roi_analysis[i_roi], 'B']  # Blue channel.
                # RGB signal -> bvp signal & bpm signal.
                sig_bvp, time_bvp, sig_hr, time_hr = util_analysis.rgb2hr(sig_rgb=sig_rgb, method=algorithm, args=args)
                # Data saving.
                dir_save_data = os.path.join(dir_crt, 'data', name_dataset, 'hr', str(num_attendant)+'_'+str(num_condition)+'_'+algorithm+'.npz')
                np.savez_compressed(dir_save_data, sig_bvp=sig_bvp, time_bvp=time_bvp, sig_hr=sig_hr, time_hr=time_hr, list_roi_analysis=list_roi_analysis)
    
    elif name_dataset == 'test':
        pass

    else:
        raise NotImplementedError


if __name__ == "__main__":
    # Available datasets.
    list_dataset = ['BUAA-MIHR', 'MMPD']  # ['BUAA-MIHR', 'MMPD', 'test'].
    # Selected rPPG algorithms.
    list_algorithm = ['LGI', 'OMIT', 'CHROM', 'POS']   # ['LGI', 'OMIT', 'CHROM', 'POS'].
    for name_dataset in list_dataset:
        for algorithm in list_algorithm:
            print([name_dataset, algorithm])
            main_rgb2hr(name_dataset=name_dataset, algorithm=algorithm)