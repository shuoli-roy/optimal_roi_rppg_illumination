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
    # MMPD ranking: 
    # [['glabella'], 
    #  ['glabella', 'nasal dorsum'], 
    #  ['glabella', 'nasal dorsum', 'right malar'], 
    #  ['glabella', 'nasal dorsum', 'right malar', 'lower medial forehead'], 
    #  ['glabella', 'nasal dorsum', 'right malar', 'lower medial forehead', 'left malar'], 
    #  ['glabella', 'nasal dorsum', 'right malar', 'lower medial forehead', 'left malar', 'upper lip'], 
    #  ['glabella', 'nasal dorsum', 'right malar', 'lower medial forehead', 'left malar', 'upper lip', 'right lower lateral forehead'], 
    #  ['glabella', 'nasal dorsum', 'right malar', 'lower medial forehead', 'left malar', 'upper lip', 'right lower lateral forehead', 'left lower lateral forehead'], 
    #  ['glabella', 'nasal dorsum', 'right malar', 'lower medial forehead', 'left malar', 'upper lip', 'right lower lateral forehead', 'left lower lateral forehead', 'left submalar'], 
    #  ['glabella', 'nasal dorsum', 'right malar', 'lower medial forehead', 'left malar', 'upper lip', 'right lower lateral forehead', 'left lower lateral forehead', 'left submalar', 'right submalar'], 
    #  ['glabella', 'nasal dorsum', 'right malar', 'lower medial forehead', 'left malar', 'upper lip', 'right lower lateral forehead', 'left lower lateral forehead', 'left submalar', 'right submalar', 'mentum'], 
    #  ['glabella', 'nasal dorsum', 'right malar', 'lower medial forehead', 'left malar', 'upper lip', 'right lower lateral forehead', 'left lower lateral forehead', 'left submalar', 'right submalar', 'mentum', 'left mandibular'], 
    #  ['glabella', 'nasal dorsum', 'right malar', 'lower medial forehead', 'left malar', 'upper lip', 'right lower lateral forehead', 'left lower lateral forehead', 'left submalar', 'right submalar', 'mentum', 'left mandibular', 'right mandibular'], 
    #  ['glabella', 'nasal dorsum', 'right malar', 'lower medial forehead', 'left malar', 'upper lip', 'right lower lateral forehead', 'left lower lateral forehead', 'left submalar', 'right submalar', 'mentum', 'left mandibular', 'right mandibular', 'left temporal'], 
    #  ['glabella', 'nasal dorsum', 'right malar', 'lower medial forehead', 'left malar', 'upper lip', 'right lower lateral forehead', 'left lower lateral forehead', 'left submalar', 'right submalar', 'mentum', 'left mandibular', 'right mandibular', 'left temporal', 'right temporal']
    #  ]
    
    # BUAA-MIHR ranking:
    # [['glabella'], 
    #  ['glabella', 'left malar'], 
    #  ['glabella', 'left malar', 'right malar'], 
    #  ['glabella', 'left malar', 'right malar', 'nasal dorsum'], 
    #  ['glabella', 'left malar', 'right malar', 'nasal dorsum', 'upper lip'], 
    #  ['glabella', 'left malar', 'right malar', 'nasal dorsum', 'upper lip', 'lower medial forehead'], 
    #  ['glabella', 'left malar', 'right malar', 'nasal dorsum', 'upper lip', 'lower medial forehead', 'mentum'], 
    #  ['glabella', 'left malar', 'right malar', 'nasal dorsum', 'upper lip', 'lower medial forehead', 'mentum', 'left submalar'], 
    #  ['glabella', 'left malar', 'right malar', 'nasal dorsum', 'upper lip', 'lower medial forehead', 'mentum', 'left submalar', 'right submalar'], 
    #  ['glabella', 'left malar', 'right malar', 'nasal dorsum', 'upper lip', 'lower medial forehead', 'mentum', 'left submalar', 'right submalar', 'left lower lateral forehead'], 
    #  ['glabella', 'left malar', 'right malar', 'nasal dorsum', 'upper lip', 'lower medial forehead', 'mentum', 'left submalar', 'right submalar', 'left lower lateral forehead', 'left mandibular'], 
    #  ['glabella', 'left malar', 'right malar', 'nasal dorsum', 'upper lip', 'lower medial forehead', 'mentum', 'left submalar', 'right submalar', 'left lower lateral forehead', 'left mandibular', 'right lower lateral forehead'], 
    #  ['glabella', 'left malar', 'right malar', 'nasal dorsum', 'upper lip', 'lower medial forehead', 'mentum', 'left submalar', 'right submalar', 'left lower lateral forehead', 'left mandibular', 'right lower lateral forehead', 'right mandibular'], 
    #  ['glabella', 'left malar', 'right malar', 'nasal dorsum', 'upper lip', 'lower medial forehead', 'mentum', 'left submalar', 'right submalar', 'left lower lateral forehead', 'left mandibular', 'right lower lateral forehead', 'right mandibular', 'left temporal'], 
    #  ['glabella', 'left malar', 'right malar', 'nasal dorsum', 'upper lip', 'lower medial forehead', 'mentum', 'left submalar', 'right submalar', 'left lower lateral forehead', 'left mandibular', 'right lower lateral forehead', 'right mandibular', 'left temporal', 'right temporal']
    #  ]
    p.add_argument("--list_roi_multi", type=list, default=[['glabella'], 
                                                           ['glabella', 'left malar'], 
                                                           ['glabella', 'left malar', 'right malar'], 
                                                           ['glabella', 'left malar', 'right malar', 'nasal dorsum'], 
                                                           ['glabella', 'left malar', 'right malar', 'nasal dorsum', 'upper lip'], 
                                                           ['glabella', 'left malar', 'right malar', 'nasal dorsum', 'upper lip', 'lower medial forehead'], 
                                                           ['glabella', 'left malar', 'right malar', 'nasal dorsum', 'upper lip', 'lower medial forehead', 'mentum'], 
                                                           ['glabella', 'left malar', 'right malar', 'nasal dorsum', 'upper lip', 'lower medial forehead', 'mentum', 'left submalar'], 
                                                           ['glabella', 'left malar', 'right malar', 'nasal dorsum', 'upper lip', 'lower medial forehead', 'mentum', 'left submalar', 'right submalar'], 
                                                           ['glabella', 'left malar', 'right malar', 'nasal dorsum', 'upper lip', 'lower medial forehead', 'mentum', 'left submalar', 'right submalar', 'left lower lateral forehead'], 
                                                           ['glabella', 'left malar', 'right malar', 'nasal dorsum', 'upper lip', 'lower medial forehead', 'mentum', 'left submalar', 'right submalar', 'left lower lateral forehead', 'left mandibular'], 
                                                           ['glabella', 'left malar', 'right malar', 'nasal dorsum', 'upper lip', 'lower medial forehead', 'mentum', 'left submalar', 'right submalar', 'left lower lateral forehead', 'left mandibular', 'right lower lateral forehead'], 
                                                           ['glabella', 'left malar', 'right malar', 'nasal dorsum', 'upper lip', 'lower medial forehead', 'mentum', 'left submalar', 'right submalar', 'left lower lateral forehead', 'left mandibular', 'right lower lateral forehead', 'right mandibular'], 
                                                           ['glabella', 'left malar', 'right malar', 'nasal dorsum', 'upper lip', 'lower medial forehead', 'mentum', 'left submalar', 'right submalar', 'left lower lateral forehead', 'left mandibular', 'right lower lateral forehead', 'right mandibular', 'left temporal'], 
                                                           ['glabella', 'left malar', 'right malar', 'nasal dorsum', 'upper lip', 'lower medial forehead', 'mentum', 'left submalar', 'right submalar', 'left lower lateral forehead', 'left mandibular', 'right lower lateral forehead', 'right mandibular', 'left temporal', 'right temporal']
                                                           ], 
                                                           help="List of selected ROI combination.")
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


def main_rgb2hr_multiroi(name_dataset, algorithm):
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
                sig_rgb = np.zeros([df_rgb['frame'].max(), len(args.list_roi_multi), 3])
                # Loop over all ROI combinations.
                for i_comb in range(len(args.list_roi_multi)):
                    # Loop over all ROIs in the combination.
                    sig_r = np.zeros([df_rgb['frame'].max()])
                    sig_g = np.zeros([df_rgb['frame'].max()])
                    sig_b = np.zeros([df_rgb['frame'].max()])
                    num_pixel = np.zeros([df_rgb['frame'].max()])
                    for i_roi_comb in range(len(args.list_roi_multi[i_comb])):
                        sig_r = sig_r + \
                                np.multiply(
                                    df_rgb.loc[df_rgb['ROI'].values == args.list_roi_multi[i_comb][i_roi_comb], 'R'].values, 
                                    df_rgb.loc[df_rgb['ROI'].values == args.list_roi_multi[i_comb][i_roi_comb], 'num_pixel'].values
                                )
                        sig_g = sig_g + \
                                np.multiply(
                                    df_rgb.loc[df_rgb['ROI'].values == args.list_roi_multi[i_comb][i_roi_comb], 'G'].values, 
                                    df_rgb.loc[df_rgb['ROI'].values == args.list_roi_multi[i_comb][i_roi_comb], 'num_pixel'].values
                                )
                        sig_b = sig_b + \
                                np.multiply(
                                    df_rgb.loc[df_rgb['ROI'].values == args.list_roi_multi[i_comb][i_roi_comb], 'B'].values, 
                                    df_rgb.loc[df_rgb['ROI'].values == args.list_roi_multi[i_comb][i_roi_comb], 'num_pixel'].values
                                )
                        num_pixel = num_pixel + df_rgb.loc[df_rgb['ROI'].values == args.list_roi_multi[i_comb][i_roi_comb], 'num_pixel'].values
                    # Save the RGB signal of the combination.
                    sig_rgb[:, i_comb, 0] = np.divide(sig_r, num_pixel)  # Red channel.
                    sig_rgb[:, i_comb, 1] = np.divide(sig_g, num_pixel)  # Green channel.
                    sig_rgb[:, i_comb, 2] = np.divide(sig_b, num_pixel)  # Blue channel.
                # RGB signal -> bvp signal & bpm signal.
                sig_bvp, time_bvp, sig_hr, time_hr = util_analysis.rgb2hr(sig_rgb=sig_rgb, method=algorithm, args=args)
                # Data saving.
                dir_save_data = os.path.join(dir_crt, 'data', name_dataset, 'hr_multi', str(num_attendant).zfill(2) + \
                                             '_' + str(lux).replace(' ', '') + '_' + algorithm+'.npz')
                np.savez_compressed(dir_save_data, sig_bvp=sig_bvp, time_bvp=time_bvp, sig_hr=sig_hr, time_hr=time_hr)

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
                sig_rgb = np.zeros([df_rgb['frame'].max(), len(args.list_roi_multi), 3])
                # Loop over all ROI combinations.
                for i_comb in range(len(args.list_roi_multi)):
                    # Loop over all ROIs in the combination.
                    sig_r = np.zeros([df_rgb['frame'].max()])
                    sig_g = np.zeros([df_rgb['frame'].max()])
                    sig_b = np.zeros([df_rgb['frame'].max()])
                    num_pixel = np.zeros([df_rgb['frame'].max()])
                    for i_roi_comb in range(len(args.list_roi_multi[i_comb])):
                        sig_r = sig_r + \
                                np.multiply(
                                    df_rgb.loc[df_rgb['ROI'].values == args.list_roi_multi[i_comb][i_roi_comb], 'R'].values, 
                                    df_rgb.loc[df_rgb['ROI'].values == args.list_roi_multi[i_comb][i_roi_comb], 'num_pixel'].values
                                )
                        sig_g = sig_g + \
                                np.multiply(
                                    df_rgb.loc[df_rgb['ROI'].values == args.list_roi_multi[i_comb][i_roi_comb], 'G'].values, 
                                    df_rgb.loc[df_rgb['ROI'].values == args.list_roi_multi[i_comb][i_roi_comb], 'num_pixel'].values
                                )
                        sig_b = sig_b + \
                                np.multiply(
                                    df_rgb.loc[df_rgb['ROI'].values == args.list_roi_multi[i_comb][i_roi_comb], 'B'].values, 
                                    df_rgb.loc[df_rgb['ROI'].values == args.list_roi_multi[i_comb][i_roi_comb], 'num_pixel'].values
                                )
                        num_pixel = num_pixel + df_rgb.loc[df_rgb['ROI'].values == args.list_roi_multi[i_comb][i_roi_comb], 'num_pixel'].values
                    # Save the RGB signal of the combination.
                    sig_rgb[:, i_comb, 0] = np.divide(sig_r, num_pixel)  # Red channel.
                    sig_rgb[:, i_comb, 1] = np.divide(sig_g, num_pixel)  # Green channel.
                    sig_rgb[:, i_comb, 2] = np.divide(sig_b, num_pixel)  # Blue channel.
                # RGB signal -> bvp signal & bpm signal.
                sig_bvp, time_bvp, sig_hr, time_hr = util_analysis.rgb2hr(sig_rgb=sig_rgb, method=algorithm, args=args)
                # Data saving.
                dir_save_data = os.path.join(dir_crt, 'data', name_dataset, 'hr_multi', str(num_attendant)+'_'+str(num_condition)+'_'+algorithm+'.npz')
                np.savez_compressed(dir_save_data, sig_bvp=sig_bvp, time_bvp=time_bvp, sig_hr=sig_hr, time_hr=time_hr)
    
    elif name_dataset == 'test':
        pass

    else:
        raise NotImplementedError


if __name__ == "__main__":
    # Available datasets.
    list_dataset = ['BUAA-MIHR', 'MMPD']   # ['BUAA-MIHR', 'MMPD', 'test'].
    # Selected rPPG algorithms.
    list_algorithm = ['LGI', 'OMIT', 'CHROM', 'POS']   # ['LGI', 'OMIT', 'CHROM', 'POS', 'PBV].
    for name_dataset in list_dataset:
        for algorithm in list_algorithm:
            print([name_dataset, algorithm])
            main_rgb2hr_multiroi(name_dataset=name_dataset, algorithm=algorithm)