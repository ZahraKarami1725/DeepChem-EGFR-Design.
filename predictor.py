import deepchem as dc
import pandas as pd
from deepchem.feat import ConvMolFeaturizer
from deepchem.models import GraphConvModel
from rdkit import Chem
from rdkit.Chem import Descriptors
import joblib
import os

# --- Configuration ---
MODEL_DIR = './egfr_model_checkpoint'
TRANSFORMERS_PATH = 'data/transformers.joblib'
N_TASKS = 1 # We only predict pIC50

def load_artifacts():
    """Loads the trained model and normalization transformers."""
    
    # 1. Load Transformers
    if not os.path.exists(TRANSFORMERS_PATH):
        raise FileNotFoundError("Transformers not found. Run model_trainer.py first.")
    transformers = joblib.load(TRANSFORMERS_PATH)
    
    # 2. Load Model (Architecture must match the training script)
    model = GraphConvModel(n_tasks=N_TASKS, mode='regression') 
    model.restore(model_dir=MODEL_DIR)
    
    return model, transformers

def generate_new_molecules(num_mols=10):
    """
    Simulates the generation of novel molecules (e.g., based on known EGFR scaffolds).
    These are placeholder SMILES for demonstration.
    """
    print(f"\n--- Generating {num_mols} Hypothetical Inhibitors ---")
    novel_smiles = [
        "CN(C)C(=O)c1cc(Cl)c(n2ccnc2)cc1",  # Known scaffold variant
        "CC(C)Oc1ccc(Cl)c(n2ccnc2)c1",      # Potential drug candidate
        "COC1=CC=C(C=C1)C2=NC=NC=C2N",      # Quinazoline scaffold example
        "CCC(=O)Nc1ccc(N2CCOCC2)cc1",       # Random drug-like molecule
        "Fc1ccc(c2ncnn2)cc1",
        "CC(=O)NCCC1=CC=C(C=C1)C(=O)O"
    ]
    return novel_smiles[:num_mols]

def predict_properties(novel_smiles, model, transformers):
    """
    Featurizes novel molecules, predicts pIC50, and calculates ADMET properties.
    """
    # 1. Featurization (must match training featurizer)
    featurizer = ConvMolFeaturizer()
    
    # Create a dummy dataset structure for DeepChem
    test_df = pd.DataFrame({'SMILES': novel_smiles, 'task': [0.0] * len(novel_smiles)})
    loader = dc.data.DataLoader(
        tasks=['task'], 
        smiles_field="SMILES",
        featurizer=featurizer,
        verbose=False
    )
    predict_dataset = loader.create_dataset(test_df)
    
    # 2. Predict pIC50 (Normalized)
    predictions_norm = model.predict(predict_dataset)
    
    # 3. Inverse Transform (Denormalize pIC50)
    predictions_pIC50 = transformers[0].untransform(predictions_norm)
        
    # 4. Calculate Key ADMET Descriptors (using RDKit)
    results = []
    for i, smiles in enumerate(novel_smiles):
        mol = Chem.MolFromSmiles(smiles)
        
        # Calculate Lipinski's Rule of Five properties (key for ADMET)
        mw = Descriptors.MolWt(mol) # Molecular Weight
        logp = Descriptors.MolLogP(mol) # Lipophilicity (Absorption/Distribution)
        hbd = Descriptors.NumHDonors(mol) # H-Bond Donors (Absorption)
        hba = Descriptors.NumHAcceptors(mol) # H-Bond Acceptors (Absorption)
        
        # Check Lipinski's Rule of Five compliance (for Drug-Likeness)
        # Note: True ADMET prediction requires separate, dedicated models (Toxicity, CYP450, etc.)
        lipinski_pass = (mw < 500) and (logp <= 5) and (hbd <= 5) and (hba <= 10)
        
        predicted_pIC50 = predictions_pIC50[i][0]

        results.append({
            'SMILES': smiles,
            'Predicted_pIC50 (EGFR)': f"{predicted_pIC50:.3f}",
            'MW': f"{mw:.2f}",
            'LogP': f"{logp:.2f}",
            'Rule_of_Five_Pass': lipinski_pass,
            'Recommendation': 'HIGH' if predicted_pIC50 >= 7.0 and lipinski_pass else 'MEDIUM'
        })
        
    return pd.DataFrame(results)


if __name__ == '__main__':
    # Ensure the model is trained before running prediction
    if not os.path.exists(MODEL_DIR):
        print("Please run 'python model_trainer.py' first to train the model.")
    else:
        try:
            model, transformers = load_artifacts()
            novel_mols = generate_new_molecules(num_mols=5)
            
            final_results_df = predict_properties(novel_mols, model, transformers)
            
            print("\n--- FINAL PROPOSED EGFR INHIBITORS (Ranked) ---")
            # Sort by predicted pIC50 and display
            final_results_df = final_results_df.sort_values(
                by='Predicted_pIC50 (EGFR)', ascending=False
            )
            print(final_results_df.to_markdown(index=False))
            
        except Exception as e:
            print(f"An error occurred during prediction: {e}")