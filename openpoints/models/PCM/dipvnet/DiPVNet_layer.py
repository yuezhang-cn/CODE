import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import rearrange

class DASFTModule(nn.Module):
    """
    Direction-Aware Spherical Fourier Transform (DASFT) module.
    Corresponds to Section 3.4 and the global branch in Figure 2.
    Computes the global directional response spectrum $f_{DASFT}(\mathcal{P})$.

    Args:
        in_channels (int): Input feature channels C.
        spec_dim (int): Spectrum dimension M.
        f_min (float): Minimum frequency.
        f_max (float): Maximum frequency.
        N_dir (int): Number of spherical sampling directions $N_{dir}$.
        mode (str): Frequency sampling mode ('linear' or 'log').
        chunk_size (int): Chunk size for memory-efficient computation.
    """
    def __init__(self, in_channels, spec_dim, f_min=0.0, f_max=12.0, N_dir=36, mode='linear', chunk_size=6):
        super(DASFTModule, self).__init__()
        self.spec_dim = spec_dim
        self.N_dir = N_dir
        self.chunk_size = chunk_size

        self.norm = nn.LayerNorm(in_channels)

        # 1. Init frequency bins (r in Eq. 19)
        if mode == 'linear':
            freq_bins = torch.linspace(f_min, f_max, spec_dim)
        elif mode == 'log':
            freq_bins = torch.exp(torch.linspace(math.log(f_min + 1e-6), math.log(f_max + 1e-6), spec_dim))
        else:
            raise ValueError("DASFT mode must be 'linear' or 'log'")
        self.register_buffer('freq_bins', freq_bins)

        # 2. Init spherical directions (omega in Eq. 17) using Fibonacci sampling
        directions = self.sample_directions(N_dir)
        self.register_buffer('directions', directions)

    @staticmethod
    def sample_directions(N_dir, dtype=torch.float32):
        """Sample N_dir directions uniformly on a sphere using Fibonacci spiral."""
        indices = torch.arange(0, N_dir, dtype=dtype) + 0.5
        phi = torch.acos(1 - 2 * indices / N_dir)
        theta = math.pi * (1 + 5 ** 0.5) * indices

        x = torch.sin(phi) * torch.cos(theta)
        y = torch.sin(phi) * torch.sin(theta)
        z = torch.cos(phi)
        return torch.stack([x, y, z], dim=1) # [N_dir, 3]

    def forward(self, x):
        """
        Args:
            x: (B, C, 3, N) Input point cloud features (P in Figure 2).
        Returns:
            G: (B, M, C) Global directional energy spectrum.
        """
        b, c, _, n = x.shape
        m = self.spec_dim
        N_dir = self.N_dir

        # Init output spectrum G: (B, C, M)
        G = torch.zeros((b, c, m), device=x.device, dtype=x.dtype)

        num_chunks = (N_dir + self.chunk_size - 1) // self.chunk_size

        # Reshape for batch matmul: (B, C, 3, N) -> (B*C, N, 3)
        x_reshaped = x.reshape(b * c, 3, n).permute(0, 2, 1).contiguous()

        for i in range(num_chunks):
            start_idx = i * self.chunk_size
            end_idx = min((i + 1) * self.chunk_size, N_dir)
            # Chunk of directions: (chunk, 3) -> (3, chunk)
            dirs_chunk = self.directions[start_idx:end_idx].transpose(0, 1)
            
            # Dot product <P, Omega>: (B*C, N, 3) @ (3, chunk) -> (B*C, N, chunk)
            dots = torch.matmul(x_reshaped, dirs_chunk)
            dots = dots.view(b, c, n, -1) # (B, C, N, chunk)

            # Phase term: exp(-i * r * <P, Omega>) (Eq. 18)
            # freq_bins: (M) -> (1, 1, M, 1, 1)
            # dots: (B, C, N, chunk) -> (B, C, 1, N, chunk)
            # phase: (B, C, M, N, chunk)
            phase = self.freq_bins.view(1, 1, m, 1, 1) * dots.unsqueeze(2)
            
            # Energy spectrum E = |sum(exp(ix))|^2 = (sum_cos)^2 + (sum_sin)^2 (Eq. 19)
            # Sum over N points (dim=3)
            E = torch.cos(phase).sum(dim=3).pow(2) + torch.sin(phase).sum(dim=3).pow(2)

            # Accumulate energy over direction chunks
            G += E.sum(dim=-1) 

        # Spherical average (Eq. 21)
        G = G / N_dir

        # (B, C, M) -> (B, M, C) and normalize
        G = G.transpose(1, 2)
        G = self.norm(G)
        
        return G


class L2DPOperator(nn.Module):
    """
    Learnable Local Dot Product (L2DP) operator.
    Corresponds to Section 3.3 and Figure 3.
    Captures local rotation-invariant features via relative position dot products.
    
    Args:
        in_channels (int): Input channels (half of VNN features).
        out_channels (int): Output channels.
        k (int): Number of nearest neighbors K.
        aggregation_mode (str): 'dlp' or 'sap'.
    """
    def __init__(self, in_channels, out_channels, k, aggregation_mode='dlp', dropout=0.1):
        super(L2DPOperator, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.k = k
        self.aggregation_mode = aggregation_mode

        # FFN_L: Processes concatenated invariants (Eq. 12)
        # Input dim is 2 * in_channels due to concatenation of relative and absolute terms.
        self.ffn_l = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels * 2),
            nn.GELU()
        )

        # Aggregation mapping phi (Eq. 13 & 14)
        if aggregation_mode == 'dlp':
            # Direct Linear Projection (Eq. 13)
            self.agg_linear = nn.Linear(in_channels * 2 * k, out_channels, bias=False)
            self.agg_norm = nn.LayerNorm(out_channels)
        elif aggregation_mode == 'sap':
            # Statistic-Aware Projection (Eq. 14)
            # Concatenates max, avg, var statistics.
            self.agg_linear = nn.Linear(in_channels * 2 * 3, out_channels, bias=False)
            self.agg_dropout = nn.Dropout(dropout)
        else:
            raise ValueError(f"Unknown aggregation mode: {aggregation_mode}")

    def forward(self, x_graph):
        """
        Args:
            x_graph: (B, 2*C_in, 3, N, K) VNN graph features.
                     First half is (x_k - x_j), second half is x_j.
        """
        batch_size, _, _, num_points, _ = x_graph.shape

        # 1. Decompose VNN graph features
        # feature_diff: v_k - v_j (g_jk - v_j in paper)
        # feature_center: v_j (v_j in paper)
        feature_diff, feature_center = torch.chunk(x_graph, 2, dim=1)

        # 2. Compute atomic dot-product invariants (Figure 3)
        # Relative geometric feature (Eq. 11): <v_j, g_jk - v_j>
        dot_rel = (feature_center * feature_diff).sum(dim=2) # (B, C_in, N, K)
        # Positional encoding: <v_j, v_j>
        dot_pos = (feature_center * feature_center).sum(dim=2) # (B, C_in, N, K)

        # 3. Concatenate and pass through FFN_L (Eq. 12)
        invariants = torch.cat([dot_rel, dot_pos], dim=1) # (B, 2*C_in, N, K)
        x = self.ffn_l(invariants) # (B, 2*C_in, N, K)

        # 4. Feature aggregation phi (Eq. 15)
        if self.aggregation_mode == 'dlp':
            # DLP: Flatten K dimension and linearly project
            # (B, 2*C_in, N, K) -> (B, N, 2*C_in*K)
            x = x.permute(0, 2, 1, 3).contiguous().view(batch_size, num_points, -1)
            x = self.agg_linear(x)
            x = self.agg_norm(x) # (B, N, C_out)
        else:
            # SAP: Compute statistics (max, avg, var)
            # All have shape (B, 2*C_in, N)
            x_max = x.max(dim=-1)[0]
            x_avg = x.mean(dim=-1)
            x_var = x.var(dim=-1, unbiased=False)
            
            # Concatenate statistics: (B, 2*C_in*3, N)
            x_sap = torch.cat([x_max, x_avg, x_var], dim=1)
            x = x_sap.transpose(1, 2) # (B, N, 2*C_in*3)
            x = self.agg_linear(x)
            x = self.agg_dropout(x) # (B, N, C_out)

        return x


class CrossAttention(nn.Module):
    """
    Standard Cross-Attention module for fusing local (Q) and global (K, V) features.
    """
    def __init__(self, q_dim, kv_dim, inner_dim, out_dim, num_heads=8, dropout=0.1):
        super(CrossAttention, self).__init__()
        self.num_heads = num_heads
        self.scale = (inner_dim // num_heads) ** -0.5

        self.to_q = nn.Linear(q_dim, inner_dim, bias=False)
        # K, V are projected from the same global features
        self.to_kv = nn.Linear(kv_dim, inner_dim * 2, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, out_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x_q, x_kv):
        """
        Args:
            x_q: (B, N, q_dim) Local features as Query.
            x_kv: (B, M, kv_dim) Global features as Key/Value.
        """
        H = self.num_heads

        # 1. Project and split heads
        q = self.to_q(x_q) # (B, N, inner_dim)
        k, v = self.to_kv(x_kv).chunk(2, dim=-1) # (B, M, inner_dim)

        # (B, N/M, inner_dim) -> (B, H, N/M, head_dim)
        q = rearrange(q, 'b n (h d) -> b h n d', h=H)
        k = rearrange(k, 'b m (h d) -> b h m d', h=H)
        v = rearrange(v, 'b m (h d) -> b h m d', h=H)

        # 2. Compute attention scores
        # (B, H, N, head_dim) @ (B, H, head_dim, M) -> (B, H, N, M)
        attn = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = attn.softmax(dim=-1)

        # 3. Aggregate values
        # (B, H, N, M) @ (B, H, M, head_dim) -> (B, H, N, head_dim)
        out = torch.matmul(attn, v)
        
        # 4. Merge heads and project output
        # (B, H, N, head_dim) -> (B, N, inner_dim)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class DiPVNet(nn.Module):
    """
    DiPVNet Layer (corresponds to Figure 2).
    Integrates L2DP operator and DASFT module via cross-attention.
    """
    def __init__(self, in_channels, out_channels, k, spec_dim=32, N_dir=36, aggregation_mode='dlp', dropout=0.1):
        super(DiPVNet, self).__init__()
        self.in_channels = in_channels
        
        # 1. L2DP operator (Local branch)
        self.l2dp = L2DPOperator(in_channels, out_channels, k, aggregation_mode, dropout)
        
        # 2. DASFT module (Global branch)
        self.dasft = DASFTModule(in_channels, spec_dim, N_dir=N_dir, mode='linear')

        # 3. Cross Attention (Fusion)
        inner_dim = out_channels * 2
        
        num_heads = 8
        while inner_dim % num_heads != 0 and num_heads > 1:
            num_heads -= 1

        self.cross_attn = CrossAttention(
            q_dim=out_channels,    # Query from L2DP
            kv_dim=in_channels,    # Key/Value from DASFT
            inner_dim=inner_dim,
            out_dim=out_channels,
            num_heads=num_heads,
            dropout=dropout
        )

        # FFN for fused features
        self.ffn = nn.Sequential(
            nn.Linear(out_channels, out_channels * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_channels * 4, out_channels),
            nn.Dropout(dropout)
        )

        self.norm_local = nn.LayerNorm(out_channels)
        self.norm_fused = nn.LayerNorm(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x_graph):
        """
        Args:
            x_graph: (B, 2*C_in, 3, N, K) VNN graph features.
        """
        # --- 1. L2DP branch ---
        local_feat = self.l2dp(x_graph) # (B, N, C_out)
        q_feat = self.norm_local(self.relu(local_feat))

        # --- 2. DASFT branch ---
        # Extract center point features: (B, 2*C_in, 3, N, K) -> (B, C_in, 3, N)
        center_point_feats = x_graph[:, self.in_channels:, :, :, 0]
        
        # Compute global spectrum: (B, C_in, 3, N) -> (B, M, C_in)
        # Note: DASFT output is (B, M, C), used as KV here.
        global_spec = self.dasft(center_point_feats)
        kv_feat = global_spec

        # --- 3. Fusion via Cross-Attention ---
        # Q: (B, N, C_out), KV: (B, M, C_in) -> (B, N, C_out)
        fused_feat = self.cross_attn(q_feat, kv_feat)

        # Residual connection + FFN
        fused_feat = fused_feat + local_feat
        fused_feat = fused_feat + self.ffn(self.norm_fused(fused_feat))
        
        # Transpose for downstream tasks: (B, N, C_out) -> (B, C_out, N)
        return fused_feat.transpose(1, 2), local_feat.transpose(1, 2)