import os
import numpy as np
import medmnist
from medmnist import INFO
import urllib.request

def download_and_split(data_flag="pneumoniamnist", num_clients=3):
    print(f"Downloading and splitting {data_flag} for {num_clients} clients...")
    
    # Create base data directory
    base_dir = "data"
    os.makedirs(base_dir, exist_ok=True)
    
    # Get info
    info = INFO[data_flag]
    npz_file = f"{data_flag}.npz"
    download_url = info["url"]
    
    # Download the full dataset if it doesn't exist
    if not os.path.exists(npz_file):
        print(f"Downloading {npz_file} from {download_url}...")
        urllib.request.urlretrieve(download_url, npz_file)
    
    # Load dataset
    data = np.load(npz_file)
    
    train_images = data['train_images']
    train_labels = data['train_labels']
    val_images = data['val_images']
    val_labels = data['val_labels']
    test_images = data['test_images']
    test_labels = data['test_labels']
    
    # We will split the train and val sets among clients. Test set can be identical for local evaluation if needed, 
    # but strictly speaking, in FL, server evaluates on a held-out set or clients evaluate locally.
    # We will just split train and leave val/test as they are (or split them too).
    # Let's split train data equally.
    
    num_train = len(train_images)
    indices = np.random.permutation(num_train)
    
    split_size = num_train // num_clients
    
    for i in range(num_clients):
        client_dir = os.path.join(base_dir, f"hospital_{i+1}")
        os.makedirs(client_dir, exist_ok=True)
        
        start_idx = i * split_size
        end_idx = (i + 1) * split_size if i < num_clients - 1 else num_train
        
        client_indices = indices[start_idx:end_idx]
        
        client_train_images = train_images[client_indices]
        client_train_labels = train_labels[client_indices]
        
        # Save client specific data
        client_file = os.path.join(client_dir, f"{data_flag}.npz")
        np.savez(
            client_file,
            train_images=client_train_images,
            train_labels=client_train_labels,
            val_images=val_images,      # Give each client the full val set for local eval (or split it too)
            val_labels=val_labels,
            test_images=test_images,    # Give each client full test set
            test_labels=test_labels
        )
        print(f"Hospital {i+1} data saved to {client_file} with {len(client_train_images)} training samples.")

if __name__ == "__main__":
    download_and_split()
