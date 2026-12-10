# Third-party material

## UnifyingTrussDesignSpace (Zheng, Karapiperis, Kumar & Kochmann, 2023)

Source: https://github.com/li-zhengz/UnifyingTrussDesignSpace (MIT licence; full text in
`third_party/UnifyingTrussDesignSpace-LICENSE`).
Paper: L. Zheng, K. Karapiperis, S. Kumar, D. M. Kochmann, "Unifying the design space and optimizing linear and
nonlinear truss metamaterials by generative modeling", Nat. Commun. 14, 7563 (2023).

Used here:
- `trussthermo/base_lattices/` and `trussthermo/nodesInit.csv`: base lattice adjacencies and node layout, copied.
- `trussthermo/generate.py`: port of the authors' dataset generator.
- `trussthermo/zheng_vae.py`: their VAE architecture, re-implemented to load their weights.
- `vae_weights/`: their pretrained weights (see `vae_weights/SOURCE.txt`).

Dataset (not redistributed here): ETH Zurich Research Collection, https://doi.org/10.3929/ethz-b-000618078.
