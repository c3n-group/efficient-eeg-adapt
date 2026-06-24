import numpy as np
import pickle
import lmdb
from collections import defaultdict

def get_experiment_subset(cfg, N=21632):
    data_seed = cfg.data_seed
    batch_size = cfg.training.batch_size
    np.random.seed(data_seed)
    P_list = [cfg.dataset.compute_P]
    dataset = cfg.dataset.name
    
    #get subject and segment info
    if dataset == 'chbmit':
        subjects_map = get_subjects_and_segments_chbmit(cfg.dataset.pretrain_datasets_dir)
    else:
        print(f'Dataset {dataset} not supported for compute_P ablation yet')
    W=[]
    
    diversity_dataset = {}
    for P in P_list:
        selected_segments = []
        #W = N // P
        W = int(((N // P) / batch_size)*batch_size)
        #add W as a key to the diversity dataset
        
        # Define eligible subjects based on the grid above
        if P == 3:
            selected_patients = ['chb04', 'chb09', 'chb07']
            #take all segments for these patients together and choose total N segments from them
            all_segments = []
            for patient in selected_patients:
                segments = subjects_map[patient]
                all_segments.extend(segments)
            selected_segments = np.random.choice(all_segments, N, replace=False)

        else:
        # Filter your subject list where segments >= W
            eligible = [s for s, segments in subjects_map.items() if len(segments) >= W]
            selected_patients = np.random.choice(eligible, P, replace=False)
            #also select W segments for each patient
            for patient in selected_patients:
                segments = subjects_map[patient]
                selected_segments.extend(np.random.choice(segments, W, replace=False))  
            #add selected segments to the diversity dataset
        diversity_dataset[W] = selected_segments
        print(f"Selected segments for {patient}: {selected_segments}")
            
    return diversity_dataset

def get_stratified_segments(cfg):
    """
    function to get stratified segments from the subjects map, ensuring that we get a representative sample of segments across all subjects.
    this code assumes that subject map we get is sorted by number of segments in descending order
    and we use 
    sample size f strata = (size of samples needed(N) / total number of segment in all P patients) * number of segments in that strata i.e segments of that patient

    this gives us exact W sements for each patient, but we need to ensure that we are not sampling more segments than available for any patient 
    and total is N which is varied by P
    """
    batch_size = cfg.training.batch_size
    P = cfg.dataset.compute_P
    N = cfg.dataset.compute_N
    data_seed = cfg.data_seed
    diversity_dataset = {}

    if cfg.dataset.name == 'chbmit':
        subjects_map = get_subjects_and_segments_chbmit(cfg.dataset.pretrain_datasets_dir)
    elif cfg.dataset.name == 'tuab' or cfg.dataset.name == 'tuev':
        subjects_map = get_subjects_and_segments_tuab(cfg.dataset.pretrain_datasets_dir)
    else:
        raise ValueError(f"Dataset {cfg.dataset.name} not supported for stratified sampling yet")
      
    #compute W and randomly select P patients that have at least W segments
    #selected_patients = list(subjects_map.keys())[:P]
    W = int(((N // P) / batch_size)*batch_size)

    eligible = [s for s, segments in subjects_map.items() if len(segments) >= W]

    #random patients from eligible list with seed for reproducibility
    np.random.seed(data_seed)
    if len(eligible) >= P:
        selected_patients = list(np.random.choice(eligible, P, replace=False))
    else:
        selected_patients = list(eligible)
        print(f"Not enough eligible patients with >= {W} segments (needed {P}, found {len(eligible)})")
        lower_segment_patients = sorted(
            [s for s in subjects_map.keys() if s not in selected_patients],
            key=lambda s: len(subjects_map[s]),
            reverse=True,
        )
        for patient in lower_segment_patients:
            selected_patients.append(patient)
            if len(selected_patients) == P:
                break
        print(f"After adding patients with fewer segments, selected patients: {selected_patients}")

    if len(selected_patients) < P:
        raise ValueError(f"Could not select {P} patients (found only {len(selected_patients)})")

    # Stage 1:
    # - eligible patients contribute initial W
    # - fallback (lower-segment) patients contribute all segments
    per_patient_target = {}
    for patient in selected_patients:
        segment_count = len(subjects_map[patient])
        if segment_count >= W:
            per_patient_target[patient] = W
        else:
            per_patient_target[patient] = segment_count

    total_initial = sum(per_patient_target.values())
    if total_initial > N:
        raise ValueError(f"Initial allocation exceeds N (initial={total_initial}, N={N})")

    selected_segments = []
    patient_selected = {}
    for patient in selected_patients:
        segments = subjects_map[patient]
        num_segments_to_sample = per_patient_target[patient]
        sampled = list(np.random.choice(segments, num_segments_to_sample, replace=False)) if num_segments_to_sample > 0 else []
        patient_selected[patient] = set(sampled)
        selected_segments.extend(sampled)

    # Stage 2: stratify only remaining quota with per-patient capacity limits
    remaining_needed = N - len(selected_segments)
    additional_target = {patient: 0 for patient in selected_patients}
    if remaining_needed > 0:
        remaining_capacity = {
            patient: len(subjects_map[patient]) - len(patient_selected[patient])
            for patient in selected_patients
        }

        total_remaining_capacity = sum(remaining_capacity.values())
        if total_remaining_capacity < remaining_needed:
            raise ValueError(
                f"Not enough remaining segments to reach N (need {remaining_needed}, have {total_remaining_capacity})"
            )

        # proportional allocation with exact remainder fill
        for patient in selected_patients:
            if total_remaining_capacity > 0:
                additional_target[patient] = int(
                    (remaining_needed / total_remaining_capacity) * remaining_capacity[patient]
                )
            additional_target[patient] = min(additional_target[patient], remaining_capacity[patient])

        assigned = sum(additional_target.values())
        remainder = remaining_needed - assigned
        if remainder > 0:
            ranked_patients = sorted(
                selected_patients,
                key=lambda s: (remaining_capacity[s] - additional_target[s]),
                #reverse=True,
            )
            for patient in ranked_patients:
                if remainder == 0:
                    break
                free_slots = remaining_capacity[patient] - additional_target[patient]
                if free_slots <= 0:
                    continue
                take = min(free_slots, remainder)
                additional_target[patient] += take
                remainder -= take

        for patient in selected_patients:
            take = additional_target[patient]
            if take <= 0:
                continue
            already_selected = patient_selected[patient]
            remaining_pool = [seg for seg in subjects_map[patient] if seg not in already_selected]
            sampled_extra = list(np.random.choice(remaining_pool, take, replace=False))
            selected_segments.extend(sampled_extra)
            patient_selected[patient].update(sampled_extra)

    print("Per-patient allocation summary:")
    for patient in selected_patients:
        available = len(subjects_map[patient])
        stage1_count = per_patient_target[patient]
        stage2_count = additional_target[patient]
        final_count = len(patient_selected[patient])
        print(
            f"{patient}: available={available}, stage1={stage1_count}, stage2={stage2_count}, final={final_count}"
        )
    print(f"Total selected segments: {len(selected_segments)} (target N={N})")

    diversity_dataset[W] = selected_segments
    return diversity_dataset
    

def get_subjects_and_segments_chbmit(db_path):
    db = lmdb.open(db_path, readonly=True, lock=False)
    with db.begin() as txn:
        # Get the list of keys you already created
        all_keys = pickle.loads(txn.get('__keys__'.encode()))

    # Create a mapping: SubjectID -> [List of segment keys]
    subject_map = defaultdict(list)
    #sort all_keys to ensure consistent order
    all_keys.sort()
    for key in all_keys:
        print(key)
        # Assuming TUEV format: 00001234_s001_t000_0
        # The first part (split by '_') is the Subject ID
        #ignore subject chb23, chb24 
        if key.startswith('chb23') or key.startswith('chb24'):
            continue
        subject_id = key.split('_')[0] 
        subject_map[subject_id].append(key)
    #merge chb17a and chb17b and chb17c into chb17
    if 'chb17a' in subject_map and 'chb17b' in subject_map and 'chb17c' in subject_map:
        subject_map['chb17'] = subject_map.pop('chb17a') + subject_map.pop('chb17b') + subject_map.pop('chb17c')

    print(f"Total Subjects found: {len(subject_map)}")
    return subject_map

def get_subjects_and_segments_tuab(db_path):
    db = lmdb.open(db_path, readonly=True, lock=False)
    with db.begin() as txn:
        # Get the list of keys you already created
        all_keys = pickle.loads(txn.get('__keys__'.encode()))

    # Create a mapping: SubjectID -> [List of segment keys]
    subject_map = defaultdict(list)
    #sort all_keys to ensure consistent order
    all_keys.sort()
    for key in all_keys:
        print(key)
        # Assuming TUEV format: 00001234_s001_t000_0
        # The first part (split by '_') is the Subject ID
        subject_id = key.split('_')[0] 
        subject_map[subject_id].append(key)

    print(f"Total Subjects found: {len(subject_map)}")

    #sort the subject_map dictionary
    sorted_subject_map = dict(sorted(subject_map.items(), key=lambda item: len(item[1]), reverse=True))
    return sorted_subject_map

if __name__ == "__main__":
    class Config:
        def __init__(self, dataset, data_seed):
            self.dataset = dataset
            self.data_seed = data_seed
            self.batch_size = 128

    cfg = Config(dataset='chbmit', data_seed=1)
    diversity_dataset = get_experiment_subset(cfg)