"""
Performance evaluation of different rPPG methods.
"""

# Author: Shuo Li
# Date: 2023/08/05

import os
import sys
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
dir_crt = os.getcwd()
sys.path.append(os.path.join(dir_crt, 'util'))
import util_analysis


def parse_args():
    p = argparse.ArgumentParser(description="Extract RGB signals from facial videos.")
    p.add_argument("--dataset", "-d", type=str, default=None, help="Dataset name.")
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

    if args.dataset == "MMPD":
        args.dir_dataset = 'D:/dataset/MMPD'
        args.fps = 30.00

    elif args.dataset == "BUAA-MIHR":
        args.dir_dataset = 'D:/dataset/BUAA-MIHR'
        args.fps = 30.00

    return args


def main_evaluation_multiroi(name_dataset='BUAA-MIHR', algorithm='CHROM'):
    """Evaluation pipeline for a given dataset using a given algorithm.
    Parameters
    ----------
    name_dataset: Name of the selected rPPG dataset. 
                  ['UBFC-rPPG', 'UBFC-Phys', 'LGI-PPGI', 'BUAA-MIHR'].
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
    # Structures for different datasets.      
    if name_dataset == 'BUAA-MIHR':   # BUAA-MIHR dataset.
        # Sequnce num of attendants.
        list_attendant = list(range(1, 14))
        # Illumination levels.
        list_lux = ['lux 6.3', 'lux 10.0', 'lux 15.8', 'lux 25.1', 'lux 39.8', 'lux 63.1', 'lux 100.0']
        # Dataframe initialization.
        df_eval = pd.DataFrame(columns=['attendant', 'lux', 'ROI', 'DTW', 'PCC', 'CCC', 'MAE', 'MAPE'])
        # Loop over all attendants.
        for num_attendant in tqdm(list_attendant):
            # Loop over all illumination levels.
            for i_lux in range(0, len(list_lux)):
                lux = list_lux[i_lux]
                print([name_dataset, algorithm, num_attendant, lux])
                # Load estimated signals.
                dir_estimated = os.path.join(dir_crt, 'data', 
                                                 name_dataset, 'hr_multi', 
                                                 str(num_attendant).zfill(2) + '_' + \
                                                 str(lux).replace(' ', '') + '_' + \
                                                 algorithm+'.npz')
                data_estimated = np.load(dir_estimated, allow_pickle=True)
                sig_bvp = data_estimated['sig_bvp']
                time_bvp = data_estimated['time_bvp']
                sig_hr = data_estimated['sig_hr']
                # Load groundtruth.
                dir_gt = os.path.join(dir_crt, 'data', name_dataset, 'hr_gt', str(num_attendant).zfill(2)+'_'+str(lux).replace(' ', '')+'.npz')
                data_gt = np.load(dir_gt, allow_pickle=True)
                gt_bvp = data_gt['gt_bvp']
                gt_hr = data_gt['gt_hr']
                # Align BVP signals.
                if sig_bvp.shape[0] > gt_bvp.shape[0]:
                    sig_bvp = sig_bvp[:gt_bvp.shape[0]]
                    time_bvp = time_bvp[:gt_bvp.shape[0]]
                elif sig_bvp.shape[0] < gt_bvp.shape[0]:
                    gt_bvp = gt_bvp[:sig_bvp.shape[0]]
                # Align HR signals.
                if sig_hr.shape[0] > gt_hr.shape[0]:
                    sig_hr = sig_hr[:gt_hr.shape[0]]
                elif sig_hr.shape[0] < gt_hr.shape[0]:
                    gt_hr = gt_hr[:sig_hr.shape[0]]
                # Metrics calculation.
                df_metric = util_analysis.eval_pipe(sig_bvp, sig_hr, time_bvp, gt_bvp, gt_hr, args.list_roi_multi)
                df_eval = pd.concat([df_eval, df_metric.drop(columns='RMSE')])
                df_eval.reset_index(drop=True, inplace=True)
                # Assign data point information.
                df_eval.loc[len(df_eval)-len(args.list_roi_multi):, 'attendant'] = num_attendant
                df_eval.loc[len(df_eval)-len(args.list_roi_multi):, 'lux'] = lux.replace('lux ', '')
                # Dataframe saving.
                df_eval.to_csv(os.path.join(dir_crt, 'result', name_dataset, 'evaluation_multiroi_'+algorithm+'.csv'))
    
    elif name_dataset == 'MMPD':   # MMPD dataset.
        # Sequnce num of attendants.
        list_attendant = list(range(1, 34))
        # Sequence num of measurement conditions.
        list_condition = list(range(0, 20))
        # Dataframe initialization.
        df_eval = pd.DataFrame(columns=['attendant', 'condition', 'ROI', 'DTW', 'PCC', 'CCC', 'MAE', 'MAPE'])
        # Loop over all attendants.
        for num_attendant in tqdm(list_attendant):
            # Loop over all measurement conditions.
            for num_condition in list_condition:
                print([name_dataset, algorithm, num_attendant, num_condition])
                # Load estimated signals.
                dir_estimated = os.path.join(dir_crt, 'data', 
                                                 name_dataset, 'hr_multi', 
                                                 str(num_attendant) + '_' + \
                                                 str(num_condition) + '_' + \
                                                 algorithm+'.npz')
                data_estimated = np.load(dir_estimated, allow_pickle=True)
                sig_bvp = data_estimated['sig_bvp']
                time_bvp = data_estimated['time_bvp']
                sig_hr = data_estimated['sig_hr']
                # Load groundtruth.
                dir_gt = os.path.join(dir_crt, 'data', name_dataset, 'hr_gt', str(num_attendant)+'_'+str(num_condition)+'.npz')
                data_gt = np.load(dir_gt, allow_pickle=True)
                gt_bvp = data_gt['gt_bvp']
                gt_hr = data_gt['gt_hr']
                # Align BVP signals.
                if sig_bvp.shape[0] > gt_bvp.shape[0]:
                    sig_bvp = sig_bvp[:gt_bvp.shape[0]]
                    time_bvp = time_bvp[:gt_bvp.shape[0]]
                elif sig_bvp.shape[0] < gt_bvp.shape[0]:
                    gt_bvp = gt_bvp[:sig_bvp.shape[0]]
                # Align HR signals.
                if sig_hr.shape[0] > gt_hr.shape[0]:
                    sig_hr = sig_hr[:gt_hr.shape[0]]
                elif sig_hr.shape[0] < gt_hr.shape[0]:
                    gt_hr = gt_hr[:sig_hr.shape[0]]
                # Metrics calculation.
                df_metric = util_analysis.eval_pipe(sig_bvp, sig_hr, time_bvp, gt_bvp, gt_hr, args.list_roi_multi)
                df_eval = pd.concat([df_eval, df_metric.drop(columns='RMSE')])
                df_eval.reset_index(drop=True, inplace=True)
                # Assign data point information.
                df_eval.loc[len(df_eval)-len(args.list_roi_multi):, 'attendant'] = num_attendant
                df_eval.loc[len(df_eval)-len(args.list_roi_multi):, 'condition'] = num_condition
                # Dataframe saving.
                df_eval.to_csv(os.path.join(dir_crt, 'result', name_dataset, 'evaluation_multiroi_'+algorithm+'.csv'))
        
    elif name_dataset == 'test':
        pass

    else:
        raise NotImplementedError


if __name__ == "__main__":
    list_dataset = ['BUAA-MIHR']  # ['MMPD', 'BUAA-MIHR'].
    list_algorithm = ['LGI']  # ['CHROM', 'LGI', 'OMIT', 'POS', 'PBV'].
    # Loop over all selected rPPG datasets. 'B
    for name_dataset in list_dataset:
        # Loop over all selected rPPG algorithms.
        for algorithm in list_algorithm:
            print([name_dataset, algorithm])
            main_evaluation_multiroi(name_dataset=name_dataset, algorithm=algorithm)