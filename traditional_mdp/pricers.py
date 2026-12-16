import numpy as np
from scipy.sparse import coo_matrix, lil_matrix
from scipy.spatial import cKDTree
from mdptoolbox.mdp import FiniteHorizon
from typing import Dict, Literal

def american_option_mdp(
    S0: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    N_steps: int,
    option_type: Literal["put", "call"] = "put",
    S_min_factor: float = 0.2,
    S_max_factor: float = 3.0,
    N_states: int = 200,
) -> Dict:
    """
    1D MDP Pricer with Constant Volatility.
    Uses reflecting boundaries to prevent absorbing states at grid edges.
    """
    if option_type not in ("put", "call"):
        raise ValueError("option_type must be 'put' or 'call'")
        
    S_min = S0 * S_min_factor
    S_max = S0 * S_max_factor
    price_grid = np.linspace(S_min, S_max, N_states)
    s0_idx = np.argmin(np.abs(price_grid - S0))
    
    dt = T / N_steps
    discount = np.exp(-r * dt)
    mu = r - q
    
    # Trinomial parameters
    dx = sigma * np.sqrt(3 * dt)
    u = np.exp(dx)
    d = np.exp(-dx)
    
    # FIX 3: Corrected syntax (sigma**2 and dx**2)
    p_u = ((sigma**2 * dt + (mu * dt)**2) / (2 * dx**2)) + (mu * dt) / (2 * dx)
    p_d = ((sigma**2 * dt + (mu * dt)**2) / (2 * dx**2)) - (mu * dt) / (2 * dx)
    p_m = 1 - p_u - p_d
    
    if not (0 <= p_u <= 1 and 0 <= p_m <= 1 and 0 <= p_d <= 1):
        raise ValueError("Invalid trinomial probabilities — reduce dt.")
        
    A = 2
    P = [lil_matrix((N_states, N_states), dtype=np.float32) for _ in range(A)]
    
    for s in range(N_states):
        S = price_grid[s]
        Su, Sm, Sd = S * u, S, S * d
        iu = np.argmin(np.abs(price_grid - Su))
        im = np.argmin(np.abs(price_grid - Sm))
        id_ = np.argmin(np.abs(price_grid - Sd))
        
        # FIX 1: Reflecting Boundaries (Prevents absorbing states at edges)
        if s == 0:
            P[0][s, iu] += p_u + p_d  # Reflect downward moves to upward
            P[0][s, im] += p_m
        elif s == N_states - 1:
            P[0][s, id_] += p_d + p_u  # Reflect upward moves to downward
            P[0][s, im] += p_m
        else:
            P[0][s, iu] += p_u
            P[0][s, im] += p_m
            P[0][s, id_] += p_d
            
    P[1].setdiag(1.0)
    P = [p.tocsr() for p in P]
    
    R = [np.zeros(N_states, dtype=np.float32), np.zeros(N_states, dtype=np.float32)]
    if option_type == "call":
        R[1][:] = np.maximum(price_grid - K, 0.0)
    else:
        R[1][:] = np.maximum(K - price_grid, 0.0)
        
    fh = FiniteHorizon(P, R, discount, N_steps, skip_check=True)
    fh.run()
    
    return {
        "price": float(fh.V[s0_idx, 0]),
        "V": fh.V,
        "policy": fh.policy,
        "grid": price_grid,
        "dt": dt,
        "T": T,
        "type": option_type,
        "vol_type": "constant"
    }


def american_option_mdp_stoch_vol(
    S0: float,
    K: float,
    T: float,
    r: float,
    q: float,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    N_steps: int,
    option_type: Literal["put", "call"] = "put",
    S_min_factor: float = 0.2,
    S_max_factor: float = 3.0,
    N_S: int = 50,
    v_min: float = 0.01,
    v_max: float = 0.5,
    N_v: int = 20,
) -> Dict:
    """
    High-Performance 2D MDP Pricer with Stochastic Volatility (Heston-like).
    PHASE 3 OPTIMIZED: Vectorized math, Manual 2D Gaussian PDF, and cKDTree.
    """
    if option_type not in ("put", "call"):
        raise ValueError("option_type must be 'put' or 'call'")
        
    S_grid = np.linspace(S0 * S_min_factor, S0 * S_max_factor, N_S)
    v_grid = np.linspace(v_min, v_max, N_v)
    SS, VV = np.meshgrid(S_grid, v_grid, indexing='ij')
    states = np.stack([SS.ravel(), VV.ravel()], axis=1)
    N_states = len(states)
    
    s0_idx = np.argmin(np.linalg.norm(states - [S0, v0], axis=1))
    
    dt = T / N_steps
    discount = np.exp(-r * dt)
    
    # Extract S and v arrays for vectorized math
    S = states[:, 0]
    v = np.maximum(states[:, 1], 1e-6) # Prevent negative/zero volatility
    
    # 1. Vectorized Drift and Diffusion
    mu_S = np.log(S) + (r - q - 0.5 * v) * dt
    sigma_S = np.sqrt(v * dt)
    
    mu_v = v + kappa * (theta - v) * dt
    sigma_v = xi * np.sqrt(v * dt)
    
    # 2. Manual 2D Gaussian PDF (Bypasses slow scipy.stats loops)
    a = sigma_S**2
    b = sigma_v**2
    c = rho * sigma_S * sigma_v
    det = np.maximum(a * b - c**2, 1e-12) # Ensure positive definite
    
    inv_a = b / det
    inv_b = a / det
    inv_c = -c / det
    norm_const = 1.0 / (2 * np.pi * np.sqrt(det))
    
    # Generate 3x3 local grid steps
    dS_vals = np.column_stack([mu_S - sigma_S, mu_S, mu_S + sigma_S]) # (N, 3)
    dv_vals = np.column_stack([mu_v - sigma_v, mu_v, mu_v + sigma_v]) # (N, 3)
    
    # Broadcast to all 9 combinations: shape (N_states, 9)
    log_S_next = np.repeat(dS_vals, 3, axis=1) 
    v_next_raw = np.tile(dv_vals, 3)
    
    # Calculate Mahalanobis distance for all 9 points across all states
    dx_logS = log_S_next - mu_S[:, None]
    dx_v = v_next_raw - mu_v[:, None]
    
    mahal_sq = inv_a[:, None]*dx_logS**2 + 2*inv_c[:, None]*dx_logS*dx_v + inv_b[:, None]*dx_v**2
    
    # Calculate PDF and normalize rows
    pdf_vals = norm_const[:, None] * np.exp(-0.5 * mahal_sq)
    pdf_vals = np.maximum(pdf_vals, 0)
    pdf_vals /= pdf_vals.sum(axis=1, keepdims=True)
    
    # 3. Spatial Mapping with cKDTree (Instant Nearest-Neighbor)
    S_next_spatial = np.exp(log_S_next)
    v_next_spatial = np.clip(v_next_raw, v_min, v_max)
    
    targets = np.column_stack([S_next_spatial.ravel(), v_next_spatial.ravel()])
    tree = cKDTree(states)
    _, nearest_indices = tree.query(targets)
    nearest_indices = nearest_indices.reshape(N_states, 9)
    
    # 4. Sparse Matrix Construction (One-shot COO format)
    rows = np.repeat(np.arange(N_states), 9)
    cols = nearest_indices.ravel()
    data = pdf_vals.ravel()
    
    P_0 = coo_matrix((data, (rows, cols)), shape=(N_states, N_states)).tocsr()
    
    # Actions: 0 = continue, 1 = exercise
    P_1 = lil_matrix((N_states, N_states), dtype=np.float32)
    P_1.setdiag(1.0)
    P = [P_0, P_1.tocsr()]
    
    # Reward for exercise
    R = [np.zeros(N_states, dtype=np.float32), np.zeros(N_states, dtype=np.float32)]
    if option_type == "call":
        R[1][:] = np.maximum(states[:, 0] - K, 0.0)
    else:
        R[1][:] = np.maximum(K - states[:, 0], 0.0)
        
    # Solve MDP
    fh = FiniteHorizon(P, R, discount, N_steps, skip_check=True)
    fh.run()
    
    return {
        "price": float(fh.V[s0_idx, 0]),
        "V": fh.V,
        "policy": fh.policy,
        "states": states,
        "S_grid": S_grid,
        "v_grid": v_grid,
        "dt": dt,
        "T": T,
        "type": option_type,
        "vol_type": "stochastic"
    }