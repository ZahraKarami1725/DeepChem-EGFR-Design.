import deepchem as dc
from data_prep import load_featurize_and_split, OUTPUT_DATA_PATH
from deepchem.models import GraphConvModel
from deepchem.metrics import r2_score
import numpy as np
import os
import joblib # Used for saving transformers (critical for untransforming predictions)

# --- Configuration ---
N_EPOCHS = 20
MODEL_DIR = './egfr_model_checkpoint'
TRANSFORMERS_PATH = 'data/transformers.joblib'

def train_egfr_predictor():
    """Builds and trains the Graph Convolutional Network (GCN) model."""
    
    # 1. Load Preprocessed Data
    if not os.path.exists(OUTPUT_DATA_PATH):
        print("FATAL: Curated data file not found. Please run data_prep.py first.")
        return None, None, None
        
    tasks, train_dataset, valid_dataset, test_dataset, transformers = load_featurize_and_split(OUTPUT_DATA_PATH)
    n_tasks = len(tasks)
    
    # 2. Model Setup (Regression for pIC50)
    model_type = 'regression'
    metric = dc.metrics.Metric(r2_score, np.mean, mode=model_type) 
    loss_function = dc.models.losses.L2Loss() # MSE loss
    
    # 3. Build the GraphConv Model (GCN)
    model = GraphConvModel(
        n_tasks=n_tasks, 
        graph_conv_layers=[64, 64],  
        dense_layer_size=128,        
        dropout=0.5,                 
        mode=model_type,
        # Get the input size from the featurized dataset
        number_of_features=train_dataset.get_data_shape()[0], 
        output_nonlinearity=False,
        loss=loss_function
    )
    
    # 4. Training
    print(f"\nTraining {model_type.capitalize()} model for {N_EPOCHS} epochs...")
    model.fit(train_dataset, nb_epoch=N_EPOCHS)

    # 5. Evaluation
    print("\n--- Model Evaluation ---")
    valid_scores = model.evaluate(valid_dataset, [metric], transformers)
    print(f"Validation R2 Score: {valid_scores['mean-r2_score']:.4f}")
    
    # 6. Save Model and Transformers
    model.save_checkpoint(MODEL_DIR)
    joblib.dump(transformers, TRANSFORMERS_PATH)
    print(f"\nModel saved successfully to {MODEL_DIR}!")
    print(f"Transformers saved to {TRANSFORMERS_PATH}")
    
    return model, transformers, tasks

if __name__ == '__main__':
    train_egfr_predictor()