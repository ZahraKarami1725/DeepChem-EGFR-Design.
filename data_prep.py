import pandas as pd
import numpy as np
import os
from chembl_webresource_client.new_client import new_client
import deepchem as dc

# --- Configuration ---
# ChEMBL ID for Epidermal Growth Factor Receptor (EGFR)
EGFR_TARGET_ID = 'CHEMBL203' 
OUTPUT_DATA_PATH = 'data/egfr_activity_curated.csv'
RANDOM_SEED = 42

def fetch_and_prepare_egfr_data():
    """
    Fetches IC50 activity data for EGFR from ChEMBL API, cleans it, 
    and calculates the pIC50 value for QSAR modeling.
    """
    print(f"1. Connecting to ChEMBL API and fetching data for {EGFR_TARGET_ID}...")
    
    # Initialize ChEMBL client and apply filters for clean IC50 data
    activities = new_client.activity
    
    # Fetch data without strictly filtering standard_relation='=' to maximize hits
    res = activities.filter(
        target_chembl_id=EGFR_TARGET_ID, 
        standard_type="IC50",
        standard_value__isnull=False,
    ).only([
        'molecule_chembl_id', 
        'canonical_smiles', 
        'standard_value', 
        'standard_units',
        'standard_relation'
    ])
    
    df = pd.DataFrame(res)
    
    if df.empty:
        raise ValueError("Error: No data found after initial filtering. Check ChEMBL connectivity or Target ID.")

    print(f"2. Data Fetched: {len(df)} raw entries.")

    # 3. Data Cleaning and Standardization
    df['standard_value'] = pd.to_numeric(df['standard_value'], errors='coerce')
    df = df.dropna(subset=['standard_value', 'canonical_smiles'])
    df = df[df['standard_units'] == 'nM'] # Keep only Nanomolar units
    
    # Handle approximate values for QSAR modeling
    df['standard_relation'] = df['standard_relation'].fillna('=')
    df.loc[df['standard_relation'].isin(['<', '>']), 'standard_relation'] = '='

    # Keep unique molecules (first entry)
    df.drop_duplicates(subset=['canonical_smiles'], keep='first', inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    print(f"3. Data Cleaned: {len(df)} unique molecules (SMILES) retained.")

    # 4. Calculate pIC50 = -log10(IC50 in Molar)
    def calculate_pIC50(ic50_nM):
        ic50_M = ic50_nM * 1e-9 
        return -np.log10(ic50_M) if ic50_M > 0 else np.nan

    df['pIC50'] = df['standard_value'].apply(calculate_pIC50)
    df.dropna(subset=['pIC50'], inplace=True)
    
    print(f"4. pIC50 calculated. Final dataset size: {len(df)} samples.")

    # 5. Save the final curated dataset
    os.makedirs(os.path.dirname(OUTPUT_DATA_PATH), exist_ok=True)
    
    # ***    SettingWithCopyWarning:  use of .copy() ***
    final_df = df[['canonical_smiles', 'pIC50']].copy()
    final_df.rename(columns={'canonical_smiles': 'SMILES'}, inplace=True)
    final_df.to_csv(OUTPUT_DATA_PATH, index=False)
    
    print(f"Curated EGFR dataset saved to: {OUTPUT_DATA_PATH}")
    return final_df

def load_featurize_and_split(data_path):
    """Loads the prepared CSV, featurizes it using GraphConvFeaturizer, and splits the data."""
    
    df = pd.read_csv(data_path)
    tasks = ['pIC50']
    
    # Featurization: Graph Convolutional Networks (GCN) requires ConvMolFeaturizer
    featurizer = dc.feat.ConvMolFeaturizer()
    
    # *** تغییر برای رفع TypeError: حذف smiles_field از DataLoader.__init__ ***
    loader = dc.data.DataLoader(
        tasks=tasks, 
        featurizer=featurizer, 
        verbose=False
    )
    
    # *** تغییر: انتقال smiles_field به create_dataset ***
    dataset = loader.create_dataset(
        data_path, 
        data_dir='data',
        smiles_field="SMILES"
    )
    
    # Splitting: ScaffoldSplitter ensures chemically distinct splits, crucial for QSAR.
    splitter = dc.splits.ScaffoldSplitter()
    train_dataset, valid_dataset, test_dataset = splitter.train_valid_test_split(
        dataset, seed=RANDOM_SEED, frac_train=0.8, frac_valid=0.1, frac_test=0.1
    )
    
    # Transformer: Normalization of the target variable (pIC50)
    transformers = [
        dc.trans.NormalizationTransformer(transform_y=True, dataset=train_dataset)
    ]
    for t in transformers:
        t.transform(train_dataset)
        t.transform(valid_dataset)
        t.transform(test_dataset)

    print("\n--- DeepChem Data Split Summary ---")
    print(f"Train samples: {len(train_dataset)}, Valid samples: {len(valid_dataset)}, Test samples: {len(test_dataset)}")
    
    return tasks, train_dataset, valid_dataset, test_dataset, transformers

if __name__ == '__main__':
    try:
        curated_df = fetch_and_prepare_egfr_data()
        
        if curated_df is not None and not curated_df.empty:
            load_featurize_and_split(OUTPUT_DATA_PATH)
        else:
            print("Process stopped because no valid data was obtained.")

    except Exception as e:
        print(f"An unexpected error occurred: {e}")