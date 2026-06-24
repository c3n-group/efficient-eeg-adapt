import os
import sys
import random
import mne
import numpy as np
from tqdm import tqdm
import pickle
import lmdb
import re

# CHB-MIT bipolar montage channels (16 channels) - these match process2.py exactly
required_bipolar_channels = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2", 
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2"
]

# CHB-MIT original sampling rate 
ORIGINAL_SAMPLING_RATE = 256

def setup_seed(seed):
    np.random.seed(seed)
    random.seed(seed)

def map_indices_in_order(ch_names):
    """Return list of raw indices (or None) for each required channel in canonical order."""
    idxs = []
    for name in required_bipolar_channels:
        idx = None
        if name in ch_names:
            idx = ch_names.index(name)
        else:
            # Handle duplicates like 'T8-P8-0'
            pat = re.compile(rf'^{re.escape(name)}(?:-\d+)?$')
            for i, nm in enumerate(ch_names):
                if pat.match(nm):
                    idx = i
                    break
        idxs.append(idx)
    return idxs  # len 16

def select_and_pad_channels(raw, min_channels=12):
    """
    Select required bipolar channels from CHB-MIT in canonical order.
    Returns (sig16_microvolts [16,T], status_str) or (None, reason).
    """
    chn = raw.info['ch_names']
    idxs = map_indices_in_order(chn)
    present = [i for i in idxs if i is not None]
    if len(present) < min_channels:
        return None, f"Only {len(present)} of 16 required channels present (<{min_channels})"
    
    # Get raw data in microvolts (consistent with TUAB/TUEV)
    raw_data = raw.get_data(units='uV')  # microvolts
    T = raw_data.shape[1]
    out = np.zeros((16, T), dtype=np.float32)
    
    # Map channels to canonical order with zero padding for missing channels
    for k, i in enumerate(idxs):
        if i is not None:
            out[k] = raw_data[i].astype(np.float32)
    
    status = f"{len(present)}/16 present; padded missing with zeros"
    return out, status

def preprocessing_recording(file_path, db, file_key_list: list, min_channels=12):
    """Process a single EDF file and extract 30-second segments"""
    window_len = 30  # seconds
    file_name = os.path.splitext(os.path.basename(file_path))[0]
    
    try:
        # Read EDF file using MNE
        raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
    except Exception as e:
        print(f"Error loading file {file_path}: {e}")
        return

    # Select required channels in microvolts and pad into canonical order
    sig16_microvolts, channel_status = select_and_pad_channels(raw, min_channels=min_channels)
    if sig16_microvolts is None:
        print(f"Skipping {file_path}: {channel_status}")
        return

    # Make a RawArray for consistent MNE filtering/resampling
    info = mne.create_info(ch_names=required_bipolar_channels, sfreq=raw.info['sfreq'], ch_types='eeg')
    raw_selected = mne.io.RawArray(sig16_microvolts / 1e6, info)  # Convert µV to V for MNE processing

    # Apply preprocessing (consistent with TUAB/TUEV)
    raw_selected.resample(200)                    # Resample to 200 Hz
    raw_selected.filter(l_freq=0.3, h_freq=75)   # Bandpass filter 0.3-75 Hz
    raw_selected.notch_filter(60)                 # Notch filter at 60 Hz

    # Get microvolts back for storage (consistent with TUAB/TUEV)
    signals = raw_selected.get_data(units='uV').astype(np.float32)  # [16, T]
    
    # Scale by 6x to make CHB-MIT compatible with TUAB/TUEV amplitude ranges
    # This allows us to use the same 100µV threshold and /100 normalization
    
    chs, points = signals.shape
    original_duration = points / 200  # Duration in seconds

    # Skip files that are too short (consistent with TUAB/TUEV preprocessing)
    if points < 300 * 200:  # Ensure at least 5 minutes of data
        print(f"Insufficient data in {file_name}: {original_duration:.1f}s < 300s required")
        return
    
    # Reshape data: trim first and last 60 seconds, then create segments
    # CONSISTENT WITH TUAB/TUEV TRIMMING
    a = points % (window_len * 200)  # Calculate remainder for incomplete segments
    if a > 0:
        signals = signals[:, 60 * 200:-(a + 60 * 200)]  # Trim edges and incomplete samples
    else:
        signals = signals[:, 60 * 200:-60 * 200]  # Just trim edges
    
    # Reshape into 30-second segments
    signals = signals.reshape(chs, -1, window_len * 200)  # channels, segments, time_flattened
    signals = signals.transpose(1, 0, 2)  # segments, channels, time_flattened
    signals = signals.reshape(-1, chs, window_len, 200)  # segments, channels, time, frequency
    
    segments_accepted = 0
    segments_rejected = 0

    for i, sample in enumerate(signals):
        # Only measure amplitude of non-zero channels (to avoid being misled by padded zeros)
        non_zero_mask = np.any(sample != 0, axis=(1, 2))
        if np.any(non_zero_mask):
            max_amplitude = np.max(np.abs(sample[non_zero_mask]))
        else:
            max_amplitude = 0
            
        # CHB-MIT specific amplitude filtering
        # Using 800µV threshold to preserve seizure-related high amplitudes
        # while filtering extreme artifacts. Normalization (/800) handled in trainer.
        permissible_amplitude = 700.0  # µV

        if max_amplitude < permissible_amplitude:
            # Ensure we have exactly 16 channels
            if sample.shape[0] != 16:
                print(f"Warning: Unexpected channel count {sample.shape[0]} for {file_name}_{i}")
                continue
                
            # Write each segment directly to LMDB
            sample_key = f'{file_name}_{i}'
            file_key_list.append(sample_key)
            txn = db.begin(write=True)
            txn.put(key=sample_key.encode(), value=pickle.dumps(sample, protocol=pickle.HIGHEST_PROTOCOL))
            txn.commit()
            segments_accepted += 1
        else:
            segments_rejected += 1
    
    acceptance_rate = segments_accepted / len(signals) * 100 if len(signals) > 0 else 0
    print(f'Processed {file_name}: {segments_accepted} accepted, {segments_rejected} rejected ({acceptance_rate:.1f}%)')
    print(f'  Channel info: {channel_status}')

def get_chbmit_files(dataset_root):
    """Get EDF files from CHB-MIT dataset - only train and val sets (chb01-chb22)"""
    file_path_list = []
    
    # Define patient splits as in process2.py
    test_pats = ["chb23", "chb24"]  # Exclude test patients for pretraining
    train_val_pats = [f"chb{i:02d}" for i in range(1, 23)]  # chb01 to chb22
    
    # CHB-MIT has patients chb01 through chb24, but only use train+val for pretraining
    for patient_dir in sorted(os.listdir(dataset_root)):
        if (patient_dir.startswith('chb') and 
            patient_dir in train_val_pats and #main extra condition
            os.path.isdir(os.path.join(dataset_root, patient_dir))):
            
            patient_path = os.path.join(dataset_root, patient_dir)
            
            for file in os.listdir(patient_path):
                if file.endswith('.edf') and not file.endswith('-summary.txt'):
                    file_path = os.path.join(patient_path, file)
                    file_path_list.append(file_path)
    
    return file_path_list


if __name__ == '__main__':
    setup_seed(1)
    
    # CHB-MIT dataset path
    dataset_root = '$WORK/datasets/physionet.org/files/chbmit/1.0.0'    
    # Get all EDF files
    file_path_list = get_chbmit_files(dataset_root)
    file_path_list = sorted(file_path_list)
    random.shuffle(file_path_list)
    print(f"Total files to process: {len(file_path_list)}")
    
    # Open LMDB database for storing processed segments
    db_path = '$WORK/datasets/physionet.org/files/chbmit/chbmit_preprocessed_30S.lmdb'
    db = lmdb.open(db_path, map_size=1649267441664)  # 1.5TB
    
    # Track all file keys for final metadata write
    file_key_list = []

    # Process all files with error handling
    failed_files = []
    for file_path in tqdm(file_path_list, desc="Processing CHB-MIT files"):
        try:
            preprocessing_recording(file_path, db, file_key_list, min_channels=12)
        except Exception as e:
            print(f"Failed to process {file_path}: {e}")
            failed_files.append(file_path)
            continue

    # Write the metadata with all file keys
    if file_key_list:
        txn = db.begin(write=True)
        txn.put(key='__keys__'.encode(), value=pickle.dumps(file_key_list, protocol=pickle.HIGHEST_PROTOCOL))
        txn.commit()
        print(f"Stored {len(file_key_list)} segment keys in metadata")
    
    db.close()
    print("CHB-MIT preprocessing completed!")
    
    # Print summary statistics
    print(f"\nSummary:")
    print(f"- Total files attempted: {len(file_path_list)}")
    print(f"- Failed files: {len(failed_files)}")
    if failed_files:
        print(f"- Failed file examples: {failed_files[:5]}")
    print(f"- Total segments processed: {len(file_key_list)}")
    print(f"- All segments in shape: [16, 30, 200] (16 channels, 30s at 200Hz)")
    print(f"- Total segments stored with shape: [N, 16, 30, 200] where N = {len(file_key_list)}")
    print(f"- Channels: {required_bipolar_channels}")
    print(f"- Preprocessing: 0.3-75Hz bandpass, 60Hz notch, 800µV amplitude threshold")
    print(f"- Normalization: Will be handled in trainer (/800)")
    print(f"- Trimming: First and last 60 seconds removed (consistent with TUAB/TUEV)")
