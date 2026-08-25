import pandas as pd
import numpy as np
from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

CLINICAL_PATH = DATA_DIR / "vitaldb_clinical.csv"
LABS_PATH = DATA_DIR / "vitaldb_labs.csv"
FEATURES_PATH = DATA_DIR / "patient_features.csv"
LABELS_PATH = DATA_DIR / "aki_labels.csv"

def download_data():
    print("Downloading VitalDB cases (clinical data)...")
    df_cases = pd.read_csv("https://api.vitaldb.net/cases")
    print(f"Loaded {len(df_cases)} cases.")
    
    print("Downloading VitalDB lab data...")
    df_labs = pd.read_csv("https://api.vitaldb.net/labs")
    print(f"Loaded {len(df_labs)} lab results.")
    
    df_cases.to_csv(CLINICAL_PATH, index=False)
    df_labs.to_csv(LABS_PATH, index=False)
    print("Saved raw datasets to data/ directory.")
    return df_cases, df_labs

def extract_features_and_labels(df_cases, df_labs):
    print("Processing features and computing AKI labels...")
    # Get all creatinine labs (name might be 'cr', 'creatinine')
    df_cr = df_labs[df_labs['name'].str.lower() == 'cr'].copy()
    
    # Find max post-op creatinine within 7 days (7 * 24 * 3600 = 604800 seconds)
    postop_cr = df_cr[(df_cr['dt'] > 0) & (df_cr['dt'] <= 604800)].groupby('caseid')['result'].max().rename('postop_max_cr')
    
    # Merge into cases
    df_cases = df_cases.join(postop_cr, on='caseid')
    
    # Define AKI Label (KDIGO Stage 1: Increase by >= 0.3 mg/dl or >= 1.5x baseline)
    df_cases['aki_label'] = 0
    # Drop rows without preop or postop cr just for clean evaluation cohort
    df_valid = df_cases.dropna(subset=['preop_cr', 'postop_max_cr']).copy()
    
    df_valid.loc[(df_valid['postop_max_cr'] - df_valid['preop_cr'] >= 0.3) | 
                 (df_valid['postop_max_cr'] >= 1.5 * df_valid['preop_cr']), 'aki_label'] = 1
    
    print(f"Total valid patients with Cr labs: {len(df_valid)}")
    print(f"AKI Positive: {df_valid['aki_label'].sum()} ({(df_valid['aki_label'].sum() / len(df_valid) * 100):.2f}%)")
    
    # Prepare patient_features.csv for GraphAKI
    features = []
    labels = []
    
    for _, row in df_valid.iterrows():
        # Map vitaldb variables to what GraphAKI extract_features produced
        
        # Sex: M/F
        sex_male = 1 if row['sex'] == 'M' else 0
        
        # Department mapping
        # VitalDB 'department' column (e.g. 'General surgery', 'Cardiothoracic')
        dept = str(row['department']).upper()
        service_surgery = 1 if 'SURGERY' in dept and 'CARDIOTHORACIC' not in dept and 'NEURO' not in dept else 0
        service_cardiothoracic = 1 if 'CARDIOTHORACIC' in dept or 'THORACIC' in dept else 0
        service_orthopaedics = 1 if 'ORTHO' in dept else 0
        is_surgical = 1 # All are surgical
        
        feat = {
            "patient_id": int(row['caseid']),
            "sex_male": sex_male,
            "is_surgical_service": is_surgical,
            "has_procedure": 1, 
            "has_allergy": 0,
            "creatinine": float(row['preop_cr']),
            "creatinine_missing": 0,
            "note_length": 500, # Mock length
            
            # Service flags
            "service_surgery": service_surgery,
            "service_cardiothoracic": service_cardiothoracic,
            "service_orthopaedics": service_orthopaedics,
            "service_medicine": 0,
            "service_neurology": 0,
            "service_neurosurgery": 1 if 'NEURO' in dept else 0,
            "service_obstetrics": 1 if 'OBSTETRICS' in dept or 'GYNECOLOGY' in dept else 0,
            "service_psychiatry": 0,
            "service_plastic": 1 if 'PLASTIC' in dept else 0,
            "service_urology": 1 if 'UROLOGY' in dept else 0,
            "service_other": 1 if (service_surgery == 0 and service_cardiothoracic == 0 and service_orthopaedics == 0 and 'NEURO' not in dept and 'OBSTETRICS' not in dept and 'GYNECOLOGY' not in dept and 'PLASTIC' not in dept and 'UROLOGY' not in dept) else 0,
            
            # Comorbidities from preop_htn, preop_dm
            "diabetes": int(row['preop_dm']) if not pd.isna(row['preop_dm']) else 0, 
            "hypertension": int(row['preop_htn']) if not pd.isna(row['preop_htn']) else 0, 
            "ckd": 1 if float(row['preop_cr']) > 1.5 else 0, # rough approximation
            "chf": 0, "copd": 0, 
            "cad": 0, "atrial_fib": 0, 
            "obesity": 1 if (not pd.isna(row['bmi']) and row['bmi'] > 30) else 0, 
            "cancer": 0, "liver_disease": 0,
            
            # Laboratory features
            "hemoglobin": float(row['preop_hb']) if not pd.isna(row['preop_hb']) else np.nan,
            "platelets": float(row['preop_plt']) if not pd.isna(row['preop_plt']) else np.nan,
            "sodium": float(row['preop_na']) if not pd.isna(row['preop_na']) else np.nan,
            "potassium": float(row['preop_k']) if not pd.isna(row['preop_k']) else np.nan,
            "glucose": float(row['preop_gluc']) if not pd.isna(row['preop_gluc']) else np.nan,
            "bun": float(row['preop_bun']) if not pd.isna(row['preop_bun']) else np.nan,
            "albumin": float(row['preop_alb']) if not pd.isna(row['preop_alb']) else np.nan,
            "ast": float(row['preop_ast']) if not pd.isna(row['preop_ast']) else np.nan,
            "alt": float(row['preop_alt']) if not pd.isna(row['preop_alt']) else np.nan,
        }
        
        features.append(feat)
        labels.append(row['aki_label'])

    # Write features
    pd.DataFrame(features).to_csv(FEATURES_PATH, index=False)
    
    # Write labels
    pd.DataFrame({
        'patient_id': [f['patient_id'] for f in features],
        'aki_label': labels
    }).to_csv(LABELS_PATH, index=False)
    
    print(f"Features saved to {FEATURES_PATH}")
    print(f"Labels saved to {LABELS_PATH}")
    return df_valid

if __name__ == "__main__":
    df_c, df_l = download_data()
    extract_features_and_labels(df_c, df_l)
