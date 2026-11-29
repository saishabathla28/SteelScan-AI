# SteelScan AI diagrams

## Inspection workflow

```mermaid
flowchart TD
    A[Acquire labeled sheet-metal images] --> B[Explore source classes and component views]
    B --> C[Decode and validate images]
    C --> D[Exclude corrupt and duplicate views]
    D --> E[Letterbox RGB images and encode labels]
    E --> F[Stratified component split: 70 train / 15 validation / 15 test]
    F --> G[Visualize source images, prepared inputs and split counts]
    F -->|Training components| H[Normalize and augment training batches]
    H --> I[Custom CNN architecture]
    I --> J[Train with Adam and binary cross-entropy]
    F -->|Validation components| K[Normalize validation batches]
    J --> L[Validate and select best checkpoint]
    K --> L
    F -->|Test components| M[Normalize held-out batches]
    L --> N[Evaluate held-out predictions]
    M --> N
    N --> O[Visualize metrics, learning curves and prediction examples]
    L --> P[Predict class for an uploaded image]
    P --> Q[Generate Grad-CAM for single-image inspection]
    Q --> R[Display and export in Streamlit]
    O --> R
    R --> S[Store inspection metadata in SQLite]
```

## CNN architecture

```mermaid
flowchart LR
    A["224 × 224 × 3 RGB"] --> B["Training-only augmentation"]
    B --> C["Conv 32, stride 2 → ReLU → BN → MaxPool: 56 × 56 × 32"]
    C --> D["Conv 64 → ReLU → BN → MaxPool: 28 × 28 × 64"]
    D --> E["Conv 128 → ReLU → BN → MaxPool: 14 × 14 × 128"]
    E --> F["Global average pooling: 128"]
    F --> G["Dense 64 → ReLU → Dropout 0.35"]
    G --> H["Dense 1 logit → Sigmoid P(crack)"]
    E -.-> I["Grad-CAM taps conv_128 before BN and pooling"]
    H -.-> I
```

