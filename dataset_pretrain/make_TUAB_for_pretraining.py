import os
import sys
import random
import mne
import numpy as np
from tqdm import tqdm
import pickle
import lmdb

# Required channels for TUAB dataset (reference montage)
# These are the same channels used in the original TUAB preprocessing
required_channels = [
    'EEG FP1-REF', 'EEG FP2-REF', 'EEG F3-REF', 'EEG F4-REF', 'EEG C3-REF', 'EEG C4-REF', 'EEG P3-REF',
    'EEG P4-REF', 'EEG O1-REF', 'EEG O2-REF', 'EEG F7-REF', 'EEG F8-REF', 'EEG T3-REF', 'EEG T4-REF',
    'EEG T5-REF', 'EEG T6-REF', 'EEG FZ-REF', 'EEG CZ-REF', 'EEG PZ-REF'
]

def setup_seed(seed):
    np.random.seed(seed)    # Sets the seed for NumPy's random number generator
    random.seed(seed)       # Sets the seed for Python's built-in random module

def iter_files(rootDir):
    """Iterate through all EDF files in the TUAB dataset structure"""
    file_path_list = []
    for root, dirs, files in os.walk(rootDir):
        for file in files:
            if file.endswith('.edf'):
                file_name = os.path.join(root, file)
                file_path_list.append(file_name)
    return file_path_list


def convert_signals_to_bipolar(signals, signal_names):
    """
    Convert reference montage to bipolar montage as used in TUAB finetuning
    This creates a 16-channel bipolar montage from the 19-channel reference montage
    """
    new_signals = np.vstack(
        (
            signals[signal_names["EEG FP1-REF"]] - signals[signal_names["EEG F7-REF"]],  # 0
            signals[signal_names["EEG F7-REF"]] - signals[signal_names["EEG T3-REF"]],   # 1
            signals[signal_names["EEG T3-REF"]] - signals[signal_names["EEG T5-REF"]],   # 2
            signals[signal_names["EEG T5-REF"]] - signals[signal_names["EEG O1-REF"]],   # 3
            signals[signal_names["EEG FP2-REF"]] - signals[signal_names["EEG F8-REF"]],  # 4
            signals[signal_names["EEG F8-REF"]] - signals[signal_names["EEG T4-REF"]],   # 5
            signals[signal_names["EEG T4-REF"]] - signals[signal_names["EEG T6-REF"]],   # 6
            signals[signal_names["EEG T6-REF"]] - signals[signal_names["EEG O2-REF"]],   # 7
            signals[signal_names["EEG FP1-REF"]] - signals[signal_names["EEG F3-REF"]],  # 8
            signals[signal_names["EEG F3-REF"]] - signals[signal_names["EEG C3-REF"]],   # 9
            signals[signal_names["EEG C3-REF"]] - signals[signal_names["EEG P3-REF"]],   # 10
            signals[signal_names["EEG P3-REF"]] - signals[signal_names["EEG O1-REF"]],   # 11
            signals[signal_names["EEG FP2-REF"]] - signals[signal_names["EEG F4-REF"]],  # 12
            signals[signal_names["EEG F4-REF"]] - signals[signal_names["EEG C4-REF"]],   # 13
            signals[signal_names["EEG C4-REF"]] - signals[signal_names["EEG P4-REF"]],   # 14
            signals[signal_names["EEG P4-REF"]] - signals[signal_names["EEG O2-REF"]],   # 15
        )
    )
    return new_signals

def preprocessing_recording(file_path, db: lmdb.open, file_key_list: list):
    """Process a single EDF file and extract 30-second segments"""
    window_len = 30  # seconds
    file_name = os.path.splitext(os.path.basename(file_path))[0]
    
    try:
        raw = mne.io.read_raw_edf(file_path, preload=True)
    except Exception as e:
        print(f"Error loading file {file_path}: {e}")
        return

    # Check if all required channels are present
    available_channels = set(raw.info['ch_names'])
    missing_channels = set(required_channels) - available_channels
    if missing_channels:
        print(f"Missing required channels in file {file_path}: {missing_channels}")
        return
    
    # Select only the required channels
    raw.pick_channels(required_channels, ordered=True)
    
    # Apply preprocessing (same as TUAB finetuning)
    raw.resample(200)
    raw.filter(l_freq=0.3, h_freq=75)
    raw.notch_filter((60))
    
    # Get the data
    signals = raw.get_data(units='uV')  # Get data in microvolts
    
    # Create channel name mapping
    signal_names = {
        ch_name: idx for idx, ch_name in enumerate(raw.info['ch_names'])
    }
    
    # Convert to bipolar montage (16 channels)
    try:
        signals = convert_signals_to_bipolar(signals, signal_names)
    except KeyError as e:
        print(f"Error converting to bipolar montage for {file_path}: {e}")
        return
    
    chs, points = signals.shape  # channels, time points
    original_duration = points / 200  # Duration in seconds

    if points < 300 * 200:  # Ensure at least 5 minutes of data (300 seconds)
        print(f"Insufficient data: {original_duration:.1f}s < 300s required")
        return
    
    # Reshape data: trim first and last 60 seconds, then create segments
    a = points % (window_len * 200)  # Calculate remainder for incomplete segments
    signals = signals[:, 60 * 200:-(a + 60 * 200)]  # Trim edges and incomplete samples

    # Reshape into 30-second segments
    signals = signals.reshape(chs, -1, window_len * 200)  # channels, segments, time_flattened
    signals = signals.transpose(1, 0, 2)  # segments, channels, time_flattened
    signals = signals.reshape(-1, chs, window_len, 200)  # segments, channels, time, frequency
    
    segments_accepted = 0

    for i, sample in enumerate(signals):
        max_amplitude = np.max(np.abs(sample))
        permissible_amplitude = 100.0  # µV

        if max_amplitude < permissible_amplitude:  # Remove samples exceeding 100µV
            # Write each segment directly to LMDB (following TUEV approach)
            sample_key = f'{file_name}_{i}'
            print(sample_key)
            file_key_list.append(sample_key)
            txn = db.begin(write=True)
            txn.put(key=sample_key.encode(), value=pickle.dumps(sample))
            txn.commit()
            segments_accepted += 1
    
    print(f'Processed {file_name}: {segments_accepted} segments accepted') 

if __name__ == '__main__':
    setup_seed(1)
    
    # Note: Update this path to point to your TUAB dataset
    dataset_root = '$WORK/datasets/TUAB/v3.0.1/edf'
    
    # Get all EDF files from train and eval directories (both normal and abnormal)
    file_path_list = []
    
    # Train set - normal and abnormal
    for category in ['normal', 'abnormal']:
        for subset in ['train', 'eval']:
            subset_path = os.path.join(dataset_root, subset, category, '01_tcp_ar')
            if os.path.exists(subset_path):
                subset_files = iter_files(subset_path)
                file_path_list.extend(subset_files)
                print(f"Found {len(subset_files)} files in {subset}/{category} set")
    
    file_path_list = sorted(file_path_list)
    random.shuffle(file_path_list)
    print(f"Total files to process: {len(file_path_list)}")
    
    # Open LMDB database for storing processed segments
    db_path = '$WORK/datasets/TUAB/tuab_preprocessed_30S.lmdb'
    db = lmdb.open(db_path, map_size=1649267441664)  # 1.5TB = 1.5 * 1024^4
    
    # Track all file keys for final metadata write
    file_key_list = []

    # Process all files
    for file_path in tqdm(file_path_list, desc="Processing TUAB files"):
        file_name = os.path.splitext(os.path.basename(file_path))[0]
        preprocessing_recording(file_path, db, file_key_list)

    # Write the metadata with all file keys
    if file_key_list:
        txn = db.begin(write=True)
        txn.put(key='__keys__'.encode(), value=pickle.dumps(file_key_list))
        txn.commit()
        print(f"Stored {len(file_key_list)} segment keys in metadata")
    
    db.close()
    print("Processing completed!")

