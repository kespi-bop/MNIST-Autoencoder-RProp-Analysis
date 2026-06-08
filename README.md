# MNIST-Autoencoder-RProp-Analysis

This repository explores the impact of dimensionality reduction on handwritten digit classification (MNIST) by comparing multiple **Autoencoder** architectures and utilizing the **Resilient Backpropagation (RProp)** algorithm for weight updates. 

Recently, it was extended with an **interactive end-to-end digit drawing interface** and a **C++ inference API server**.

---

## 📌 Project Overview
The core objective is to analyze how the size of the latent representation ($m_h$) affects learning dynamics and final classification accuracy. The project implements $k=5$ independent Autoencoders, each with a single hidden layer of size $m_h \in \{25, 50, 75, 100, 125\}$.

The latent features extracted by these encoders ($E_h$) serve as inputs for a neural classifier with sigmoid activation functions, trained using **Batch RProp**.

---

## 🛠️ Technical Specifications
*   **Dataset:** MNIST (N input–label pairs, split into ≥10,000 training and ≥2,500 test samples).
*   **Feature Extraction:** $k$ single-hidden-layer Autoencoders.
*   **Classifier:** Single-hidden-layer Neural Network with Sigmoid activations.
*   **Optimization:** Resilient Backpropagation (RProp) in strict **Batch Mode**.
*   **Metrics:** Evaluation of convergence speed (epochs) and top-1 accuracy on the test set.

---

## 📊 Learning Dynamics Analysis
The project evaluates performance across five different latent space dimensions:

| Model | Latent Size ($m_h$) | Epochs to Converge (P=10) | Reconstruction Error | Test Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| Encoder 1 | 25 | 198 | 0.0351417 | 88.21% |
| Encoder 2 | 50 | 231 | 0.0276789 | 93.32% |
| Encoder 3 | 75 | 241 | 0.0203881 | 95.31% |
| Encoder 4 | 100 | 183 | 0.0163986 | 95.69% |
| Encoder 5 | 125 | 188 | 0.0146692 | 96.34% |

---

## 🎨 Interactive Digit Drawer & C++ Inference Server

You can draw digits in a web browser and classify them in real-time using the trained $h=125$ Autoencoder + FeedForward model.

```mermaid
graph LR
    Draw[Angular Web Client] -- "POST /classify (784 floats)" --> Server[C++ socket server]
    Server -- "Autoencoder h=125 encode" --> Latent[Latent vector h=125]
    Latent -- "FeedForward classification" --> Output[Softmax probabilities]
    Output -- "JSON response" --> Draw
```

### 1. C++ Backend Server
A zero-dependency HTTP server written from scratch using C++ socket APIs (`HttpServer.hpp`/`HttpServer.cpp`).
- **Cross-Platform Compatibility**: Automatically detects OS at compile-time to use **Winsock2** on Windows (`-lws2_32`) and standard **POSIX sockets** on Linux/WSL/macOS.
- **CLI Control**: Start the server directly from the main program menu (option `5`). It operates in a background thread while waiting for a single `[ENTER]` keystroke in the terminal to stop and cleanly clean up socket resources.
- **Safety Pre-Check**: Checks that both the $h=125$ weights files exist and are not empty before letting the server launch.
- **CORS Handling**: Properly manages preflight `OPTIONS` requests and serves headers to support cross-origin HTTP calls from local frontends.

### 2. Angular Drawing Interface
A responsive, dark-themed dashboard written in Angular (v18) standalone components located in the `/frontend` directory.
- **Canvas Drawing**: Interactive chalkboard painting using mouse or touch events (tablet/laptop support).
- **MNIST-Aligned Grayscale Pre-processing**:
  1. **Bounding Box Crop**: Isolates the drawn digit region, ignoring empty margins.
  2. **Resize to 20x20**: Scales the digit down to a $20\times20$ boundary box while preserving the original aspect ratio.
  3. **Center of Mass Centering**: Computes the centroid (center of mass) of the $20\times20$ pixel densities and shifts the digit so that the centroid resides exactly at coordinate $(14.0, 14.0)$ within a $28\times28$ grid.
  4. **3x3 Gaussian Blur Smoothing**: Filters the shifted grid to smooth edges, matching the anti-aliased grayscale characteristics of the original MNIST dataset.
- **Insights & Visualizer**: Displays a preview of "What the network sees" (the processed $28\times28$ grid) and shows relative horizontal bar charts for all 10 Softmax output probabilities (0-9).

---

## 🚀 Running the Project

### Start the C++ Server
1. Navigate to the `src` directory:
   ```bash
   cd src
   ```
2. Build the project:
   ```bash
   make
   ```
3. Run the executable and start the server:
   ```bash
   ./main
   # Select 'h = 125' (Option 5 in H-selection)
   # Select 'Avvia Server' (Option 5 in Main Menu)
   ```

### Start the Angular Client
1. Open a new terminal and go to the `frontend` folder:
   ```bash
   cd frontend
   ```
2. Install dependencies:
   ```bash
   npm install
   ```
3. Boot the development server:
   ```bash
   npm start
   ```
4. Access the web app at [http://localhost:4200](http://localhost:4200).
