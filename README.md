# Decentralized Clinical ML Engine 🏥🔐

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![Flower](https://img.shields.io/badge/Flower-Federated_Learning-yellow.svg)](https://flower.ai/)
[![Opacus](https://img.shields.io/badge/Opacus-Differential_Privacy-00b0ff.svg)](https://opacus.ai/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED.svg)](https://www.docker.com/)

A completely containerized, privacy-preserving **Federated Learning** architecture designed for clinical and medical environments. This engine allows multiple hospitals (or data silos) to collaboratively train deep learning models on highly sensitive medical images (e.g., X-rays, MRI scans) *without* patient data ever leaving their respective local servers.

---

## 📖 The Problem & Solution

**The Problem:** Healthcare data is strictly protected by privacy laws (e.g., HIPAA). Building robust, highly accurate AI diagnostic tools requires massive amounts of data from diverse demographics, but hospitals cannot legally pool their patient data into a centralized database.

**The Solution:** This project implements **Federated Learning** augmented with **Differential Privacy**. 
Instead of bringing the *data* to the *model*, we bring the *model* to the *data*. 
- A central server coordinates the training.
- Independent hospital nodes train the model locally on their private data.
- Hospitals inject mathematical noise (Differential Privacy) into the resulting AI weights to mathematically guarantee that no single patient can be reverse-engineered.
- Only the "lessons learned" (secure gradients) are sent back to the central server for aggregation.

---

## 🏗️ Architecture

The entire infrastructure is defined as a multi-container Docker network simulating a real-world decentralized topology:

1. **Flower Server (`flower-server`)**: The central aggregation node. Orchestrates the federated learning rounds and computes the weighted average of the incoming gradients.
2. **Hospital Clients (`hospital-1`, `hospital-2`, `hospital-3`)**: Isolated client nodes running PyTorch. They download their partitioned data, train locally using the `Opacus` Privacy Engine, and communicate with the server via gRPC.
3. **MLflow Tracking Server (`mlflow-server`)**: A centralized dashboard that monitors the global metrics (Loss, Accuracy) across the federated rounds to evaluate the model's improvement over time.

---

## 🚀 Getting Started

### Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running.
- (Optional) Python 3.10+ if you wish to run scripts locally outside of containers.

### 1. Prepare the Data
First, download and partition the [MedMNIST (PneumoniaMNIST)](https://medmnist.com/) dataset across the three isolated hospital silos.
You can run this using a temporary Docker container to avoid installing Python dependencies globally:
```bash
docker run --rm -v "${PWD}:/app" decentralized_clinical_ml_engine-flower-server python prepare_data.py
```
*Note: This creates three distinct, isolated folders in `./data/hospital_x/` representing the local databases of each hospital.*

### 2. Launch the Federated Network
Start the entire decentralized network using Docker Compose:
```bash
docker-compose up --build
```

### 3. Monitor the Training
As the Flower Server orchestrates the rounds of training, you can watch the model's intelligence grow in real-time. 

Open a web browser and navigate to the **MLflow Dashboard**:
👉 **[http://localhost:5000](http://localhost:5000)**

Under the **`Privacy_Preserving_FL`** experiment, you can click on the active run, expand the `> Metrics` dropdown, and view the interactive graphs for Global Loss and Global Accuracy!

---

## 📂 Project Structure

```text
├── client.py           # Client-side training logic, data loading, and Differential Privacy (Opacus)
├── server.py           # Flower server aggregation logic and MLflow metric logging
├── model.py            # Convolutional Neural Network (CNN) architecture defined in PyTorch
├── prepare_data.py     # Script to download and cryptographically partition MedMNIST data
├── docker-compose.yml  # Topology definition for the 5 isolated containers
├── Dockerfile          # Base image configuration using optimized manylinux wheels
├── requirements.txt    # Python dependencies
└── data/               # Local data volumes mapped to the respective hospital containers
```

---

## 🔒 Privacy Guarantees

This engine utilizes the [Opacus](https://opacus.ai/) library to compute the **Privacy Budget (ε)** spent during local training. 
By clipping gradients and injecting Gaussian noise, the system bounds the maximum amount of information that can be leaked from any single patient's X-ray, providing a mathematical guarantee of privacy (ε, δ).

---

## 🤝 Contributing
Contributions are welcome! If you'd like to scale this up to more clients, experiment with different datasets, or deploy to Kubernetes, feel free to submit a Pull Request.

## 📝 License
This project is licensed under the MIT License.
