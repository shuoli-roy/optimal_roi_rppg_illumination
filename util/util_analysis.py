"""
Utils for the analysis of the optimal ROI selection under different conditions.
"""

import os
import cv2
import util_pyVHR
import numpy as np
import pandas as pd
import scipy.io as sio
import mediapipe as mp
from tqdm import tqdm
from sklearn import metrics
from dtaidistance import dtw
from scipy.interpolate import interp1d
from scipy.signal import resample


class GroundTruth():
    """Load the groundtruth data. (time, PPG waveform, PPG HR). 
       Create a class.
    """

    def __init__(self, dir_dataset, name_dataset) -> None:
        """Groundtruth class initialization.

        Parameters
        ----------
        dir_option: Directory of the YAML file.
        name_dataset: Name of datasets. ['UBFC-rPPG', 'UBFC-Phys', 'LGI-PPGI', 'BUAA-MIHR']

        Returns
        -------

        """

        # Directory of the dataset.
        self.dir_dataset = dir_dataset
        # Dataset name. ['BUAA-MIHR', 'MMPD'].
        self.name_dataset = name_dataset
    
    def get_GT(self, 
               specification: list = None, 
               slice: list = [0, 1], 
               num_frame_interp: int = None
               ):
        """Get the ground truth data.

        Parameters
        ----------
        specification: Specificy the dataset.
                       BUAA-MIHR: [num_attendant, lux, name].
                                  num_attendant: [1-14].
                                  lux: ['lux 1.0', 'lux 1.6', 'lux 2.5', 'lux 4.0', 'lux 6.3', 'lux 10.0', 
                                        'lux 15.8', 'lux 25.1', 'lux 39.8', 'lux 63.1', 'lux 100.0'].
                                  name: ['APH', 'GDB', 'HB', 'KLK', 'LW', 'LXR', 'LY', 'LZY', 'LMX', 'MXZ', 'PYC', 'QSH', 'WQT'].
                       MMPD: [num_attendant, condition].
                             num_attendant: [1-33].
                             condition: [0-19].
        slice: Select a time window of the signal. [start time, end time]. The time is normalized into [0, 1].
        num_frame_interp: Total number of frames after interpolation.

        Returns
        -------
        gtTime: Ground truth time in numpy array. Size = [num_frames].
        gtTrace: Ground truth PPG waveform data in numpy array. Size = [num_frames].
        gtHR: Ground truth HR data in numpy array. Size = [num_frames].
        """

        if self.name_dataset == 'MMPD':  # MMPD dataset.

            # Internal functions from MMPD dataset HR ground truth calculation.
            #def _next_power_of_2(x):
            #    """Calculate the nearest power of 2."""
                
            #    return 1 if x == 0 else 2 ** (x - 1).bit_length()
            
            #def _calculate_fft_hr(ppg_signal, fs=30, low_pass=0.85, high_pass=2.5):
            #    """Calculate heart rate based on PPG using Fast Fourier transform (FFT)."""
            #    ppg_signal = np.expand_dims(ppg_signal, 0)
            #    N = _next_power_of_2(ppg_signal.shape[1])
            #    f_ppg, pxx_ppg = periodogram(ppg_signal, fs=fs, nfft=N, detrend=False)
            #    fmask_ppg = np.argwhere((f_ppg >= low_pass) & (f_ppg <= high_pass))
            #    mask_ppg = np.take(f_ppg, fmask_ppg)
            #    mask_pxx = np.take(pxx_ppg, fmask_ppg)
            #    fft_hr = np.take(mask_ppg, np.argmax(mask_pxx, 0))[0] * 60
                
            #    return fft_hr

            # Directory of MMPD MAT file.
            num_attendant = specification[0]
            condition = specification[1]
            dir_mat = os.path.join(self.dir_dataset, 'subject'+str(num_attendant), 'p'+str(num_attendant)+'_'+str(condition)+'.mat')
            # Load MAT file.
            mat = sio.loadmat(dir_mat)
            # PPG trace wave.
            gtPPG = mat['GT_ppg'][0, :]
            # Time stamp.
            # FPS.
            fps = 30  # Fixed fps = 30 for MMPD dataset.
            num_frame = mat['video'].shape[0]
            duration = num_frame/fps
            gtTime = np.linspace(start=0, stop=duration, num=int(num_frame))
            # HR data.
            dir_gt_hr = os.path.join(self.dir_dataset, 'mmpd_hr_results.csv')
            df_gt_hr = pd.read_csv(dir_gt_hr)
            gtHR = df_gt_hr.loc[(df_gt_hr['subject'] == num_attendant) & 
                                (df_gt_hr['condition'] == condition), 'HR'].values[0]
            gtHR = np.repeat(gtHR, num_frame)
        
        elif self.name_dataset == 'BUAA-MIHR':  # BUAA-MIHR dataset.
            dir_crt = os.path.join(self.dir_dataset, 'Sub '+str(specification[0]).zfill(2), specification[1])
            # PPG trace wave.
            gtPPG = np.loadtxt(os.path.join(dir_crt, specification[1].replace(' ', '')+'_'+specification[2]+'_wave.csv'))
            # Time stamp.
            # RGB video information.
            dir_vid = os.path.join(dir_crt, specification[1].replace(' ', '')+'_'+specification[2]+'.avi')
            # Get video fps.
            capture = cv2.VideoCapture(dir_vid)
            fps = capture.get(cv2.CAP_PROP_FPS)
            num_frame = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            duration = num_frame/fps
            gtTime = np.linspace(start=0, stop=duration, num=int(num_frame))
            # HR data.
            df_HR = pd.read_csv(os.path.join(dir_crt, specification[1].replace(' ', '')+'_'+specification[2]+'.csv'))
            gtHR = df_HR['PULSE'].values
            
        else:
            raise ValueError("The selected dataset is not supported yet.")
        
        # Resampling according to gtTime.
        if num_frame_interp is None:
            num_frame_interp = num_frame
        gtPPG = resample(x=gtPPG, num=int(num_frame_interp))
        gtHR = resample(x=gtHR, num=int(num_frame_interp))
        # Time windowing.
        frame_start = round(slice[0] * len(gtTime))
        frame_end = round(slice[1] * len(gtTime))
        gtTime = gtTime[frame_start:frame_end]
        gtPPG = gtPPG[frame_start:frame_end]
        gtPPG = (gtPPG - np.min(gtPPG))/(np.max(gtPPG) - np.min(gtPPG))  # Normalize into [0, 1].
        gtHR = gtHR[frame_start:frame_end]

        return gtTime, gtPPG, gtHR


class FaceDetector():
    """A class for face detection, segmentation and RGB signal extraction."""

    def __init__(self, args):
        """Class initialization.
        Parameters
        ----------
        args: Arguments containing the pre-defined parameters for the preliminary analysis.

        Returns
        -------

        """

        # Confidence.
        self.minDetectionCon = args.minDetectionCon  # Minimal detection confidence.
        self.minTrackingCon = args.minTrackingCon  # Minimal tracking confidence.
        # Mediapipe utils.
        self.mpFaceDetection = mp.solutions.face_detection
        self.faceDetection = self.mpFaceDetection.FaceDetection(self.minDetectionCon)  # Face detection.
        self.mpDraw = mp.solutions.drawing_utils  # Drawing utils.
        self.faceMesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=args.max_num_faces,
            min_detection_confidence=self.minDetectionCon,
            min_tracking_confidence=self.minTrackingCon
            )  # Face mesh.
        # ROI args.
        # The list containing sequence numbers of selected keypoints of all ROIs.
        self.list_roi_num = np.array(args.list_roi_num, dtype=object)
        # The list containing names of all ROIs.
        self.list_roi_name = np.array(args.list_roi_name, dtype=object)
        # The list containing selected ROIs.
        self.list_roi_selected = np.array(args.list_roi_selected, dtype=object)


    def extract_landmark(self, img):
        """Extract 2D keypoint locations.
        Parameters
        ----------
        img: The input image of the current frame. Channel = [B, G, R].

        Returns
        -------
        loc_landmark: Detected normalized 3D landmarks. Size=[468, 3].
        """
        
        img_RGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # BGR -> RGB.
        results = self.faceMesh.process(img_RGB)  # Apply face mesh.
        # Draw landmarks on the image.
        if results.multi_face_landmarks:
            # If the face is detected.
            # Loop over all detected faces.
            # In this experiment, we only detect one face in one video.
            for face_landmark in results.multi_face_landmarks:
                # Decompose the 3D face landmarks without resizing into the image size.
                loc_landmark = np.zeros([len(face_landmark.landmark), 3], dtype=np.float32)  # Coordinates of 3D landmarks.
                for i in range(len(face_landmark.landmark)):
                    loc_landmark[i, 0] = face_landmark.landmark[i].x
                    loc_landmark[i, 1] = face_landmark.landmark[i].y
                    loc_landmark[i, 2] = face_landmark.landmark[i].z
        else:
            # If no face is detected.
            loc_landmark = np.nan
        
        return loc_landmark


    def extract_RGB(self, img, loc_landmark):
        """Extract RGB signals from the given image and ROI definitions..
        Parameters
        ----------
        img: 2D image. Default in BGR style. Size=[height, width, 3]
        loc_landmark: Detected normalized (0-1) 3D landmarks. Size=[468, 3].

        Returns
        -------
        sig_rgb: RGB signal of the current frame as a numpy array. Size=[num_roi, 3].
                 num_roi = number of selected ROIs + 1 (the whole face) + 1 (the whole facial skin region).
        """

        if (np.isnan(loc_landmark)).any() == True:
            # If no face is detected.
            sig_rgb = np.nan
            list_num_pixel = np.nan
        else:
            # If the face is detected.
            # BGR -> RGB.
            img_RGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            # Rescale the input landmarks location.
            height_img = img.shape[0]
            width_img = img.shape[1]
            loc_landmark[:, 0] = loc_landmark[:, 0] * width_img
            loc_landmark[:, 1] = loc_landmark[:, 1] * height_img
            # RGB signal initialization.
            sig_rgb = np.zeros(shape=[self.list_roi_selected.shape[0]+2, 3])
            list_num_pixel = np.zeros(shape=[self.list_roi_selected.shape[0]+2])
            # Loop over all ROIs.
            zeros = np.zeros(img.shape, dtype=np.uint8)
            img_zeros = np.zeros(img.shape, dtype=np.uint8)
            for i_roi in range(0, self.list_roi_selected.shape[0]):
                # Create the current ROI mask.
                roi_name = self.list_roi_selected[i_roi]
                mask = cv2.fillPoly(zeros.copy(), [loc_landmark[self.list_roi_num[self.list_roi_name==roi_name][0], :2].astype(int)], color=(1, 1, 1))
                # Only compute on a specific ROI.
                img_masked = np.multiply(img_RGB, mask)
                img_zeros = img_zeros + img_masked
                # Compute the RGB signal.
                sig_rgb[i_roi, :] = 3*img_masked.sum(0).sum(0)/mask.sum()
                list_num_pixel[i_roi] = mask.sum()
                # plt.cla()
                # plt.title(roi_name)
                # plt.imshow(img_zeros)
                # plt.show()
                # pass
            # Holistic face.
            mask_whole_face = cv2.fillPoly(zeros.copy(), [loc_landmark[self.list_roi_num[self.list_roi_name=='whole face'][0], :2].astype(int)], color=(1, 1, 1))
            img_whole_face = np.multiply(img_RGB, mask_whole_face)
            sig_rgb[-2, :] = 3*img_whole_face.sum(0).sum(0)/mask_whole_face.sum()
            list_num_pixel[-2] = mask_whole_face.sum()
            # Holistic face without eyes, eyebrows, and mouth.
            mask_non_skin = np.zeros(img.shape, dtype=np.uint8)
            for roi_name in ['left eyebrow', 'right eyebrow', 'left eye', 'right eye', 'mouth']:
                mask = cv2.fillPoly(zeros.copy(), [loc_landmark[self.list_roi_num[self.list_roi_name==roi_name][0], :2].astype(int)], color=(1, 1, 1))
                mask_non_skin = mask_non_skin + mask
            mask_non_skin = np.multiply((mask_non_skin == 0).astype(np.uint8), mask_whole_face)
            img_non_skin = np.multiply(img_RGB, mask_non_skin)
            sig_rgb[-1, :] = 3*img_non_skin.sum(0).sum(0)/mask_non_skin.sum()
            list_num_pixel[-1] = mask_non_skin.sum()           

        return sig_rgb, list_num_pixel


    def faceMeshDraw(self, img, roi_name):
        """Draw a face mesh annotations on the input image.
        Parameters
        ----------
        img: The input image of the current frame.
        roi_name: Name of the roi. The name should be in the name list.

        Returns
        -------
        img_draw: The output image after drawing the ROI of the current frame. 
        """
        
        img_RGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # BGR -> RGB.
        results = self.faceMesh.process(img_RGB)  # Apply face mesh.
        mp_face_mesh = mp.solutions.face_mesh_connections
        # Draw landmarks on the image.
        if results.multi_face_landmarks:
            # Loop over all detected faces.
            # In this experiment, we only detect one face in one video.
            for face_landmark in results.multi_face_landmarks:
                # Landmark points.
                #self.mpDraw.draw_landmarks(
                #    image=img,
                #    landmark_list=face_landmark,
                #    connections=mp_face_mesh.FACEMESH_TESSELATION,
                #    landmark_drawing_spec=self.mpDraw.DrawingSpec(thickness=1, circle_radius=1),
                #    connection_drawing_spec=self.mpDraw.DrawingSpec(thickness=1, circle_radius=1)
                #)
                # Decompose the 3D face landmarks.
                height_img = img.shape[0]
                width_img = img.shape[1]
                loc_landmark = np.zeros([len(face_landmark.landmark), 2], dtype=np.int32)  # Coordinates of 2D landmarks.
                for i in range(len(face_landmark.landmark)):
                    loc_landmark[i, 0] = face_landmark.landmark[i].x * width_img
                    loc_landmark[i, 1] = face_landmark.landmark[i].y * height_img
                # Create a zero vector for mask construction.
                zeros = np.zeros(img.shape, dtype=np.uint8)
                # ROI-forehead-nose-leftcheek-rightcheek-underlip. Colorization.
                if roi_name == 'whole face (only skin)':
                    mask_whole_face = cv2.fillPoly(zeros.copy(), [loc_landmark[self.list_roi_num[self.list_roi_name=='whole face'][0], :2].astype(int)], color=(1, 1, 1))
                    # Holistic face without eyes, eyebrows, and mouth.
                    mask_non_skin = np.zeros(img.shape, dtype=np.uint8)
                    for roi_name in ['left eyebrow', 'right eyebrow', 'left eye', 'right eye', 'mouth']:
                        mask = cv2.fillPoly(zeros.copy(), [loc_landmark[self.list_roi_num[self.list_roi_name==roi_name][0], :2].astype(int)], color=(1, 1, 1))
                        mask_non_skin = mask_non_skin + mask
                    mask_non_skin = np.multiply((mask_non_skin == 0).astype(np.uint8), mask_whole_face)
                    img_draw = np.multiply(img, mask_non_skin)
                else:
                    mask = cv2.fillPoly(zeros.copy(), [loc_landmark[self.list_roi_num[self.list_roi_name==roi_name][0], :]], color=(1, 1, 1))
                    img_draw = np.multiply(img, mask)
            
        return img_draw

    def faceMeshDrawContours(self, img, roi_name, color=(0, 255, 0), thickness=2):
        """
        Draw the contour lines of a selected face ROI on the input image.

        Parameters
        ----------
        img : numpy.ndarray
            The input BGR image of the current frame.
        roi_name : str
            Name of the ROI to draw. Should be one of the names in self.list_roi_name.
        color : tuple, optional
            BGR color of the contour lines (default is green (0,255,0)).
        thickness : int, optional
            Thickness of the contour lines (default is 2).

        Returns
        -------
        img_draw : numpy.ndarray
            The output image with the ROI contour lines drawn.
        """
        # Convert BGR to RGB for MediaPipe
        img_RGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self.faceMesh.process(img_RGB)

        # If no face detected, return original image
        if not results.multi_face_landmarks:
            return img.copy()

        # Prepare drawing canvas (copy of input image)
        img_draw = img.copy()

        # Get image dimensions
        h, w = img.shape[:2]

        # Process only the first detected face (as in original code)
        face_landmark = results.multi_face_landmarks[0]

        # Extract 2D landmark coordinates
        loc_landmark = np.zeros((len(face_landmark.landmark), 2), dtype=np.int32)
        for i, lm in enumerate(face_landmark.landmark):
            loc_landmark[i, 0] = int(lm.x * w)
            loc_landmark[i, 1] = int(lm.y * h)

        # Helper function to get polygon points for a given ROI name
        def get_roi_points(roi):
            idx = self.list_roi_num[self.list_roi_name == roi][0]
            pts = loc_landmark[idx, :2].astype(np.int32)
            # Reshape to (n,1,2) as required by polylines/fillPoly
            return pts.reshape((-1, 1, 2))

        # Special handling for 'whole face (only skin)'
        if roi_name == 'whole face (only skin)':
            # 1. Create mask for the whole face (including eyes, eyebrows, mouth)
            whole_face_pts = get_roi_points('whole face')
            zeros = np.zeros(img.shape, dtype=np.uint8)
            mask_whole_face = cv2.fillPoly(zeros.copy(), [whole_face_pts], (1, 1, 1))

            # 2. Create mask for non-skin parts (eyes, eyebrows, mouth)
            mask_non_skin = np.zeros_like(zeros)
            sub_rois = ['left eyebrow', 'right eyebrow', 'left eye', 'right eye', 'mouth']
            for sub_roi in sub_rois:
                sub_pts = get_roi_points(sub_roi)
                mask_sub = cv2.fillPoly(zeros.copy(), [sub_pts], (1, 1, 1))
                mask_non_skin += mask_sub

            # 3. Combine: skin region = whole face AND (non-skin == 0)
            mask_skin = np.multiply((mask_non_skin == 0).astype(np.uint8), mask_whole_face)

            # 4. Extract contours from the skin mask (use first channel, all channels identical)
            mask_single = mask_skin[:, :, 0]
            contours, _ = cv2.findContours(mask_single, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

            # 5. Draw all contours (both external and internal holes)
            cv2.drawContours(img_draw, contours, -1, color, thickness)

        else:
            # For a single ROI, simply draw its polygon outline
            pts = get_roi_points(roi_name)
            cv2.polylines(img_draw, [pts], isClosed=True, color=color, thickness=thickness)

        return img_draw


def vid2rgb(dir_vid, args):
    """Transform the input video into RGB signals. 
       Return the signals as pandas dataframe.

    Parameters
    ----------
    dir_vid: Directory of the input video.
    args: Arguments containing the pre-defined parameters for the preliminary analysis.

    Returns
    -------
    df_rgb: Dataframe containing the RGB signal of the input video.
    num_nan: Number of nan values of the extracted RGB signal.
    """

    # Create the face detection object.
    Detector_crt = FaceDetector(args=args)
    # Create the dataframe containing the RGB signals and other necessary data.
    df_rgb = pd.DataFrame(columns=['frame', 'time', 'ROI', 'R', 'G', 'B'])
    # Input video.
    _, ext = os.path.splitext(dir_vid)
    # ROIs for analysis.
    list_roi_analysis = args.list_roi_selected + ['whole face', 'whole face (only skin)']
    if ext.lower() == '.mat':  # MAT file.
        mat = sio.loadmat(dir_vid)
        video_crt = mat["video"]
        for num_frame in range(0, video_crt.shape[0]):
            img_frame = video_crt[num_frame, :, :, :]
            # Transform into uint8.
            img_frame = (np.round(img_frame * 255)).astype(np.uint8)
            img_frame = cv2.cvtColor(img_frame, cv2.COLOR_RGB2BGR)  # RGB -> BGR.
            # Detect facial landmark keypoints. The locations are normalized into [0, 1].
            loc_landmark = Detector_crt.extract_landmark(img=img_frame)  # Size = [468, 3]
            # Extract RGB signal.
            sig_rgb, list_num_pixel = Detector_crt.extract_RGB(img=img_frame, loc_landmark=loc_landmark)  # Size = [num_roi, 3].
            # Loop over all ROIs and save the RGB data.
            df_rgb_tmp = pd.DataFrame(columns=['frame', 'time', 'ROI', 'R', 'G', 'B', 'num_pixel'], index=list(range(0, len(list_roi_analysis))))
            for i_roi in range(len(list_roi_analysis)):
                # ROI name.
                df_rgb_tmp.loc[i_roi, 'ROI'] = list_roi_analysis[i_roi]
                if (np.isnan(sig_rgb)).any() == True:
                    # If no face is detected.
                    df_rgb_tmp.loc[i_roi, ['R', 'G', 'B']] = np.nan
                    df_rgb_tmp.loc[i_roi, 'num_pixel'] = np.nan
                else:
                    # If the face is detected.
                    # RGB channels.
                    df_rgb_tmp.loc[i_roi, ['R', 'G', 'B']] = sig_rgb[i_roi, :]
                    # Number of pixels.
                    df_rgb_tmp.loc[i_roi, 'num_pixel'] = list_num_pixel[i_roi]
            # Sequence number of frame.
            df_rgb_tmp.loc[:, 'frame'] = num_frame+1
            # Time of the current frame.
            df_rgb_tmp.loc[:, 'time'] = (num_frame+1) / args.fps
            # Change data format into numeric.
            df_rgb_tmp[['frame']] = df_rgb_tmp[['frame']].astype('int')
            df_rgb_tmp[['time', 'R', 'G', 'B']] = df_rgb_tmp[['time', 'R', 'G', 'B']].astype('float')
            # Attach to the main dataframe.
            df_rgb = pd.concat([df_rgb, df_rgb_tmp])
    else:  # Video file.
        video_crt = cv2.VideoCapture(dir_vid)
        # Start processing each frame.
        num_frame = 0
        while(video_crt.isOpened()):
            ret, img_frame = video_crt.read()
            if (ret == False) or (cv2.waitKey(1) & 0xFF == ord('q')):
                # Terminate in the end.
                break
            # Detect facial landmark keypoints. The locations are normalized into [0, 1].
            loc_landmark = Detector_crt.extract_landmark(img=img_frame)  # Size = [468, 3]
            # Extract RGB signal.
            sig_rgb, list_num_pixel = Detector_crt.extract_RGB(img=img_frame, loc_landmark=loc_landmark)  # Size = [num_roi, 3].
            # Loop over all ROIs and save the RGB data.
            df_rgb_tmp = pd.DataFrame(columns=['frame', 'time', 'ROI', 'R', 'G', 'B'], index=list(range(0, len(list_roi_analysis))))
            for i_roi in range(len(list_roi_analysis)):
                # ROI name.
                df_rgb_tmp.loc[i_roi, 'ROI'] = list_roi_analysis[i_roi]
                if (np.isnan(sig_rgb)).any() == True:
                    # If no face is detected.
                    df_rgb_tmp.loc[i_roi, ['R', 'G', 'B']] = np.nan
                    df_rgb_tmp.loc[i_roi, 'num_pixel'] = np.nan
                else:
                    # If the face is detected.
                    # RGB channels.
                    df_rgb_tmp.loc[i_roi, ['R', 'G', 'B']] = sig_rgb[i_roi, :]
                    # Number of pixels.
                    df_rgb_tmp.loc[i_roi, 'num_pixel'] = list_num_pixel[i_roi]
            # Sequence number of frame.
            num_frame = num_frame + 1
            df_rgb_tmp.loc[:, 'frame'] = num_frame
            # Time of the current frame.
            df_rgb_tmp.loc[:, 'time'] = num_frame / args.fps
            # Change data format into numeric.
            df_rgb_tmp[['frame']] = df_rgb_tmp[['frame']].astype('int')
            df_rgb_tmp[['time', 'R', 'G', 'B']] = df_rgb_tmp[['time', 'R', 'G', 'B']].astype('float')
            # Attach to the main dataframe.
            df_rgb = pd.concat([df_rgb, df_rgb_tmp])
    
    # Fill NaN values.
    # Loop over all ROIs.
    for i_roi in range(len(list_roi_analysis)):
        # ROI name.
        roi_name = list_roi_analysis[i_roi]
        # Loop over all columns.
        for col in ['R', 'G', 'B', 'num_pixel']:
            # Fill NaN values.
            if df_rgb.loc[df_rgb['ROI'] == roi_name, col].isnull().any() == True:
                y = df_rgb.loc[df_rgb['ROI'] == roi_name, col].values.astype('float')
                x = np.arange(len(y))
                # Valid points.
                mask = ~np.isnan(y)
                x_valid = x[mask]
                y_valid = y[mask]
                # Interpolation.
                f = interp1d(x_valid, y_valid, kind='cubic', fill_value="extrapolate", bounds_error=False)
                df_rgb.loc[df_rgb['ROI'] == roi_name, col] = f(x)
    # Dataframe reindex.
    df_rgb = df_rgb.reset_index(drop=True)

    return df_rgb


def rgb_win2bvp_win(sig_rgb_win, method, args):
    """Transform the windowed RGB signals into windowed blood volume pulse (BVP) signals.

    Parameters
    ----------
    sig_rgb_win: The windowed rgb signals. Size: [num_estimators, rgb_channels, window_frames].
    method: Selected rPPG algorithm. ['CHROM', 'GREEN', 'ICA', 'LGI', 'OMIT', 'PBV', 'POS', 'OMIT'].
    args: Arguments containing the pre-defined parameters for the preliminary analysis.

    Returns
    -------
    sig_bvp_win: The windowed bvp(Blood Volume Pulse) signal.
    """

    # Selected rPPG algorithms. Windowed signal -> bvp signal.
    if method == 'CHROM':
        sig_bvp_win = util_pyVHR.RGB_sig_to_BVP(windowed_sig=sig_rgb_win, fps=args.fps, method=util_pyVHR.cpu_CHROM)
    elif method == 'GREEN':
        sig_bvp_win = util_pyVHR.RGB_sig_to_BVP(windowed_sig=sig_rgb_win, fps=args.fps, method=util_pyVHR.cpu_GREEN)
    elif method == 'ICA':
        sig_bvp_win = util_pyVHR.RGB_sig_to_BVP(windowed_sig=sig_rgb_win, fps=args.fps, method=util_pyVHR.cpu_ICA, params={'component': 'second_comp'})
    elif method == 'LGI':
        sig_bvp_win = util_pyVHR.RGB_sig_to_BVP(windowed_sig=sig_rgb_win, fps=args.fps, method=util_pyVHR.cpu_LGI)
    elif method == 'OMIT':
        sig_bvp_win = util_pyVHR.RGB_sig_to_BVP(windowed_sig=sig_rgb_win, fps=args.fps, method=util_pyVHR.cpu_OMIT)
    elif method == 'PBV':
        sig_bvp_win = util_pyVHR.RGB_sig_to_BVP(windowed_sig=sig_rgb_win, fps=args.fps, method=util_pyVHR.cpu_PBV)
    elif method == 'PCA':
        sig_bvp_win = util_pyVHR.RGB_sig_to_BVP(windowed_sig=sig_rgb_win, fps=args.fps, method=util_pyVHR.cpu_PCA, params={'component': 'second_comp'})
    elif method == 'POS':
        sig_bvp_win = util_pyVHR.RGB_sig_to_BVP(windowed_sig=sig_rgb_win, fps=args.fps, method=util_pyVHR.cpu_POS, params={'fps':args.fps})
    
    return sig_bvp_win


def rgb2hr(sig_rgb, method, args):
    """The complete pipeline of transforming raw RGB traces into BVP & HR signals.

    Parameters
    ----------
    sig_rgb: The extracted RGB signal of different ROIs. Size: [num_frames, num_ROI, rgb_channels].
    method: Selected rPPG algorithm. ['CHROM', 'GREEN', 'ICA', 'LGI', 'OMIT', 'PBV', 'POS', 'OMIT'].
    args: Arguments containing the pre-defined parameters for the preliminary analysis.

    Returns
    -------
    sig_bvp: Blood volume pulse (BVP) signal of different ROI without windowing. Size=[num_frames, num_ROI].
    time_bvp: Time of BVP signal. Size=[num_frames].
    sig_hr: Beats per minute (BPM) signal of different ROI. Size=[num_windows, num_ROI].
    time_hr: Time of BPM signal. Size=[num_windows].
    """

    # RGB signal -> windowed RGB signal.
    sig_rgb_win, time_hr = util_pyVHR.sig_windowing(sig_rgb, args.len_win, args.stride_win, args.fps)
    # Windowed RGB signal -> windowed raw bvp signal.
    sig_bvp_win = rgb_win2bvp_win(sig_rgb_win=sig_rgb_win, method=method, args=args)
    # Windowed raw bvp signal -> windowed filtered bvp signal.
    sig_bvp_win_filtered = util_pyVHR.apply_filter(sig_bvp_win, util_pyVHR.BPfilter, params={'order':6, 'minHz':0.65, 'maxHz':4.0, 'fps':args.fps})
    # ROIs for analysis.
    # Fill nan values.
    for i_window in range(len(sig_bvp_win_filtered)):
        is_nan = np.any(np.isnan(sig_bvp_win_filtered[i_window]))
        if is_nan == False:
            continue
        elif i_window == 0:
            sig_bvp_win_filtered[i_window] = np.ones(sig_rgb.shape[1], np.shape(sig_bvp_win_filtered[i_window])[1])
        else:
            sig_bvp_win_filtered[i_window] = sig_bvp_win_filtered[i_window-1]
    # De-windowing bvp signal.
    for i in range(len(sig_bvp_win_filtered)):
        if i == 0:
            sig_bvp = (sig_bvp_win_filtered[i])[:, :round(args.fps*args.stride_win)]
        else:
            sig_bvp = np.concatenate((sig_bvp, (sig_bvp_win_filtered[i])[:, :round(args.fps*args.stride_win)]), axis=1)
    sig_bvp = np.concatenate((sig_bvp, (sig_bvp_win_filtered[i])[:, round(args.fps*args.stride_win):]), axis=1)
    # Windowed filtered bvp signal -> bpm(Beats Per Minute) signal.
    multi_sig_hr = util_pyVHR.BVP_to_BPM(bvps=sig_bvp_win_filtered, fps=args.fps, minHz=1.0, maxHz=2.0)
    # Remove nan values.
    for i in range(len(multi_sig_hr)):
        if len(multi_sig_hr[i]) != sig_rgb.shape[1]:
            multi_sig_hr[i] = multi_sig_hr[i-1]
    # List -> numpy array.
    sig_hr = np.array(multi_sig_hr)
    # Reshaping.
    sig_bvp = np.transpose(sig_bvp, [1, 0])
    time_bvp = np.arange(0, sig_bvp.shape[0]/args.fps, 1/args.fps)
    
    return sig_bvp, time_bvp, sig_hr, time_hr


# SNR metric calculation.
def snr_self(sig_ppg: np.ndarray = None, 
             fs: float = 30, 
             hr_ref: float = None, 
             band_min_hz=0.65, 
             band_max_hz=4.0, 
             delta_bpm=12, 
             nfft=512
             ):
    """
    Reference: 
      - Boccignone, Giuseppe, et al. "pyVHR: a Python framework for remote photoplethysmography." PeerJ Computer Science 8 (2022): e929.
      - De Haan, Gerard, and Vincent Jeanne. "Robust pulse rate from chrominance-based rPPG." IEEE transactions on biomedical engineering 60.10 (2013): 2878-2886.
    Compute SNR using:
      - FFT (not Welch)
      - ±12 BPM around HR_ref and its first harmonic (2×HR_ref)
      - Noise band = 0.65–4 Hz (≈39–240 BPM)

    Parameters
    ----------
    sig_ppg : 1D array
        Input estimated rPPG signal.
    fs : float
        Sampling frequency (Hz).
    hr_ref : float
        Reference heart rate (BPM).
    band_min_hz, band_max_hz : float
        Frequency band to consider as (signal + noise).
    delta_bpm : float
        Half-width of template around the HR peak (±12 BPM).
    nfft : int
        FFT size.

    Returns
    -------
    snr_db : float
        SNR in dB.
    """

    # FFT
    x = np.asarray(sig_ppg, float)
    if len(x) < nfft:
        x = np.pad(x, (0, nfft - len(x)))
    else:
        x = x[:nfft]

    X = np.fft.rfft(x, n=nfft)
    P = np.abs(X)**2

    # Frequency axis (Hz → BPM)
    freqs_hz = np.fft.rfftfreq(nfft, d=1/fs)
    freqs_bpm = freqs_hz * 60.0

    # Consider only 0.65–4 Hz → 39–240 BPM
    mask_band = (freqs_hz >= band_min_hz) & (freqs_hz <= band_max_hz)
    P_band = P[mask_band]
    bpm_band = freqs_bpm[mask_band]

    # Build signal masks for HR and 1st harmonic (±12 BPM each)
    # HR fundamental
    sig_mask1 = np.abs(bpm_band - hr_ref) <= delta_bpm
    # First harmonic (2×HR)
    sig_mask2 = np.abs(bpm_band - 2*hr_ref) <= delta_bpm

    sig_mask = np.logical_or(sig_mask1, sig_mask2)
    noise_mask = np.logical_not(sig_mask)

    # Compute SNR
    SP = np.sum(P_band[sig_mask])
    NP = np.sum(P_band[noise_mask])

    snr = SP / NP
    snr_db = 10 * np.log10(snr)

    return snr_db


def eval_pipe(sig_bvp, sig_hr, time_gt, gt_bvp, gt_hr, list_roi_analysis):
    """The complete pipeline for rPPG algorithm evaluation.
       This evaluation is based on BVP & BPM signals.
       The selected metrics are: [PCC, CCC, RMSE, MAE, DTW].

    Parameters
    ----------
    sig_bvp: BVP signal of different ROIs after de-windowing. Size=[num_frames, num_ROI].
    sig_hr: HR (BPM) signal of different ROI. Size=[num_win, num_ROI].
    time_gt: Ground truth time in numpy array. Size = [num_frames].
    gt_bvp: Ground truth PPG waveform data in numpy array. Size = [num_frames].
    gt_hr: Ground truth HR (BPM) data in numpy array. Size = [num_win].
    list_roi_analysis: List of ROIs or ROI combinations for analysis.

    Returns
    -------
    list_DTW: DTW metric. Size = [num_roi].
    list_PCC = Pearson's Correlation Coefficient (PCC). Size = [num_roi].
    list_CCC = Concordance Correlation Coefficient (CCC). Size = [num_roi].
    list_RMSE = Root Mean Square Error (RMSE). Size = [num_roi].
    list_MAE = Mean Absolute Error (MAE). Size = [num_roi].
    list_MAPE = Mean Absolute Percentage Error (MAPE). Size = [num_roi].
    """


    # Metrics initialization of different ROIs.
    list_DTW = np.zeros(len(list_roi_analysis))
    list_PCC = np.zeros(len(list_roi_analysis))
    list_CCC = np.zeros(len(list_roi_analysis))
    list_RMSE = np.zeros(len(list_roi_analysis))
    list_MAE = np.zeros(len(list_roi_analysis))
    list_MAPE = np.zeros(len(list_roi_analysis))
    # Process different ROI respectively.
    for i_roi in tqdm(range(len(sig_hr[0, :]))):
        # BVP signal of each ROI.
        sig_bvp_crt = sig_bvp[:, i_roi]
        # BPM signal of each ROI.
        sig_hr_crt = sig_hr[:, i_roi]

        # RMSE.
        list_RMSE[i_roi] = np.sqrt(metrics.mean_absolute_error(gt_hr, sig_hr_crt))
        # MAE.
        list_MAE[i_roi] = metrics.mean_absolute_error(gt_hr, sig_hr_crt)
        # MAPE.
        list_MAPE[i_roi] = metrics.mean_absolute_percentage_error(gt_hr, sig_hr_crt)


        # Windowing. This process helps stabilize the evaluation results. Len_win = 10s.
        for slice_start in np.arange(0, len(gt_bvp), round(len(gt_bvp)*10/np.max(time_gt))):
            if slice_start+round(len(gt_bvp)*10/np.max(time_gt)) >= len(gt_bvp):
                gt_bvp_crt = gt_bvp[len(gt_bvp)-round(len(gt_bvp)*10/np.max(time_gt)):]
                sig_bvp_crt_slice = sig_bvp_crt[len(gt_bvp)-round(len(gt_bvp)*10/np.max(time_gt)):]
            else:
                gt_bvp_crt = gt_bvp[slice_start:slice_start+round(len(gt_bvp)*10/np.max(time_gt))]
                sig_bvp_crt_slice = sig_bvp_crt[slice_start:slice_start+round(len(gt_bvp)*10/np.max(time_gt))]
            # BVP signal normalization. 
            sig_bvp_crt_slice = (sig_bvp_crt_slice-np.min(sig_bvp_crt_slice))/(np.max(sig_bvp_crt_slice)-np.min(sig_bvp_crt_slice))
            gt_bvp_crt = (gt_bvp_crt-np.min(gt_bvp_crt))/(np.max(gt_bvp_crt)-np.min(gt_bvp_crt))
            # DTW.
            dist_dtw = dtw.distance(gt_bvp_crt, sig_bvp_crt_slice)
            # PCC.
            PCC = np.abs(np.corrcoef(gt_bvp_crt, sig_bvp_crt_slice)[0, 1])
            # CCC.
            CCC = np.abs(util_pyVHR.concordance_correlation_coefficient(bpm_true=gt_bvp_crt, bpm_pred=sig_bvp_crt_slice))

            list_DTW[i_roi] = list_DTW[i_roi] + dist_dtw
            list_PCC[i_roi] = list_PCC[i_roi] + PCC
            list_CCC[i_roi] = list_CCC[i_roi] + CCC

    # Averaging.
    num_win = len(np.arange(0, len(gt_bvp), round(len(gt_bvp)*10/np.max(time_gt))+1))
    list_DTW = list_DTW/num_win
    list_PCC = list_PCC/num_win
    list_CCC = list_CCC/num_win
    # Dataframe initialization.
    df_metric = pd.DataFrame(columns=['ROI', 'DTW', 'PCC', 'CCC', 'RMSE', 'MAE'])
    df_metric.loc[:, 'ROI'] = list_roi_analysis
    df_metric.loc[:, 'DTW'] = list_DTW
    df_metric.loc[:, 'PCC'] = list_PCC
    df_metric.loc[:, 'CCC'] = list_CCC
    df_metric.loc[:, 'RMSE'] = list_RMSE
    df_metric.loc[:, 'MAE'] = list_MAE
    df_metric.loc[:, 'MAPE'] = list_MAPE

    return df_metric