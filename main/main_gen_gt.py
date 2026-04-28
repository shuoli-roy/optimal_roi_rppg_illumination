"""
Generate ground truth BPM data using existing BVP data for BUAA-MIHR and MMPD dataset.
"""

import os
import sys
import cv2
import argparse
import numpy as np
from tqdm import tqdm
import scipy.io as sio
from scipy.interpolate import interp1d
dir_crt = os.getcwd()
sys.path.append(os.path.join(dir_crt, 'util'))
import util_pyVHR


# Argument parser.
def parse_args():
    p = argparse.ArgumentParser(description="Extract BVP and HR signals from RGB signals.")
    p.add_argument("--dataset", "-d", type=str, default=None, help="Dataset name.")
    # Global parameters.
    p.add_argument("--len_win", type=float, default=6.0, help="Length of the sliding window in seconds.")
    p.add_argument("--stride_win", type=float, default=1.0, help="Stride of the sliding window in seconds.")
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


def main_gen_gt(name_dataset):
    """Main function for generating ground truth BPM data for MMPD/BUAA-MIHR dataset.
    Parameters
    ----------
    name_dataset: Name of datasets. ['BUAA-MIHR', 'MMPD']
    
    Returns
    -------

    """

    # Detect the existence of hr_gt directory.
    global dir_crt
    # Parse arguments.
    args = parse_args()
    # Adjust parameters for the selected dataset.
    args.dataset = name_dataset
    args = adjust_params_for_dataset(args)

    if name_dataset == 'BUAA-MIHR':  # BUAA-MIHR dataset.
        # Sequnce num of attendants.
        list_attendant = list(range(1, 14))
        # Attendant names.
        list_name = ['APH', 'GDB', 'HB', 'KLK', 'LW', 'LXR', 'LY', 'LZY', 'LMX', 'MXZ', 'PYC', 'QSH', 'WQT']
        # Lux levels.
        list_lux = ['lux 4.0', 'lux 6.3', 'lux 10.0', 'lux 15.8', 'lux 25.1', 'lux 39.8', 'lux 63.1', 'lux 100.0']
        # Loop over all attendants.
        for i_attendant in tqdm(range(0, len(list_attendant))):
            num_attendant = list_attendant[i_attendant]
            name_attendant = list_name[i_attendant]
            # Loop over all illumination levels.
            for lux in list_lux:
                dir_gt_data = os.path.join(args.dir_dataset, 'Sub '+str(num_attendant).zfill(2), lux)
                # Time stamp.
                # RGB video information.
                dir_vid = os.path.join(dir_gt_data, lux.replace(' ', '')+'_'+name_attendant+'.avi')
                # Get video fps.
                capture = cv2.VideoCapture(dir_vid)
                num_frame = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                duration = num_frame/args.fps
                time_bvp = np.linspace(start=0, stop=duration, num=num_frame)
                # BVP trace wave.
                gt_bvp = np.loadtxt(os.path.join(dir_gt_data, lux.replace(' ', '')+'_'+name_attendant+'_wave.csv'))  # fs=60Hz.
                if len(gt_bvp) > 2*num_frame:
                    # Only slice the middle.
                    gt_bvp = gt_bvp[int((len(gt_bvp)-2*num_frame)/2):int((len(gt_bvp)-2*num_frame)/2)+2*num_frame]
                # Interpolation.
                func_interp = interp1d(x=np.linspace(start=0, stop=duration, num=2*num_frame), y=gt_bvp, kind='cubic')
                time_bvp = np.linspace(start=0, stop=duration, num=num_frame)
                gt_bvp = func_interp(time_bvp)
                # Windowing and filtering.
                # BPM data.
                gt_bvp_win, time_hr = util_pyVHR.sig_windowing(gt_bvp[:, np.newaxis, np.newaxis], args.len_win, args.stride_win, args.fps)
                for i_win in range(0, len(gt_bvp_win)):
                    gt_bvp_win[i_win] = np.squeeze(gt_bvp_win[i_win], axis=0)
                gt_bvp_win_filtered = util_pyVHR.apply_filter(gt_bvp_win, util_pyVHR.BPfilter, params={'order':6, 'minHz':0.65, 'maxHz':4.0, 'fps':args.fps})
                # Windowed filtered bvp signal -> bpm(Beats Per Minute) signal.
                gt_hr = np.array(util_pyVHR.BVP_to_BPM(bvps=gt_bvp_win_filtered, fps=args.fps, minHz=1.0, maxHz=2.0))
                # Save ground truth data.
                dir_save = os.path.join(dir_crt, 'data', name_dataset, 'hr_gt', str(num_attendant).zfill(2) + '_' + str(lux).replace(' ', '') + '.npz')
                np.savez_compressed(dir_save, gt_bvp=gt_bvp, time_bvp=time_bvp, gt_hr=gt_hr, time_hr=time_hr)
    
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
                dir_mat = os.path.join(args.dir_dataset, 'subject'+str(num_attendant), 'p'+str(num_attendant)+'_'+str(num_condition)+'.mat')
                # Load MAT file.
                mat = sio.loadmat(dir_mat)
                # BVP trace wave.
                gt_bvp = mat['GT_ppg'][0, :]  # fs=30Hz.
                # Normalization.
                gt_bvp = (gt_bvp - np.min(gt_bvp)) / (np.max(gt_bvp) - np.min(gt_bvp))
                # Time stamp.
                num_frame = mat['video'].shape[0]
                duration = num_frame/args.fps
                time_bvp = np.linspace(start=0, stop=duration, num=num_frame)
                # BPM data.
                gt_bvp_win, time_hr = util_pyVHR.sig_windowing(gt_bvp[:, np.newaxis, np.newaxis], args.len_win, args.stride_win, args.fps)
                for i_win in range(0, len(gt_bvp_win)):
                    gt_bvp_win[i_win] = np.squeeze(gt_bvp_win[i_win], axis=0)
                gt_bvp_win_filtered = util_pyVHR.apply_filter(gt_bvp_win, util_pyVHR.BPfilter, params={'order':6, 'minHz':0.65, 'maxHz':4.0, 'fps':args.fps})
                # Windowed filtered bvp signal -> bpm(Beats Per Minute) signal.
                gt_hr = np.array(util_pyVHR.BVP_to_BPM(bvps=gt_bvp_win_filtered, fps=args.fps, minHz=1.0, maxHz=2.0))
                # Save ground truth data.
                dir_save = os.path.join(dir_crt, 'data', name_dataset, 'hr_gt', str(num_attendant) + '_' + str(num_condition) + '.npz')
                np.savez_compressed(dir_save, gt_bvp=gt_bvp, time_bvp=time_bvp, gt_hr=gt_hr, time_hr=time_hr)
        
    elif name_dataset == 'test':
        pass

    else:
        raise Exception('The selected dataset is not supported.')


if __name__ == "__main__":
    # Generate ground truth HR for MMPD.
    list_dataset = ['BUAA-MIHR', 'MMPD']  # ['BUAA-MIHR', 'MMPD']
    # Loop over all datasets.
    for name_dataset in list_dataset:
        main_gen_gt(name_dataset=name_dataset)