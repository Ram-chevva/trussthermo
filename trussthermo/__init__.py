"""trussthermo: thermal conductivity and stiffness of periodic 3D truss metamaterials.

Modules
    geometry   periodic truss from the Zheng et al. octant encoding, strut areas for a target density
    thermal    resistor-network conductivity tensor (exact) and its affine bound
    stiffness  rigid-jointed Timoshenko frame homogenization (6x6 stiffness)
    voxel      voxel finite elements of the solid lattice (3D check)
    bounds     the stiffness-conductivity tensor bound
    lattices   classic reference lattices (SC, BCC, octet, diamond)
    features   graph packing and descriptors for the surrogates
    topology   3D-spanning and interpenetration checks
    generate   port of the Zheng et al. dataset generator
    zheng_vae  loader for the pretrained Zheng et al. VAE
    models     MLP and GNN surrogates (Q2)
    steer      latent-space steering methods and objectives (Q3)
"""
