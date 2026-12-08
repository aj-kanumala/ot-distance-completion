# Data

| File | Shape | Contents |
|---|---|---|
| `Wass_distance_medmnist_organc_2000points.npy` | 2000 × 2000, float64 | Pre-computed squared Wasserstein-2 distance matrix between 2,000 OrganCMNIST images (MedMNIST, 28×28). Symmetric with zero diagonal. |

Load with `np.load('data/Wass_distance_medmnist_organc_2000points.npy')`. Used as the
full matrix `D` by the scripts in `research/theorem5_2/`.

OrganCMNIST is part of MedMNIST (Yang et al., 2023), distributed under CC BY 4.0.
