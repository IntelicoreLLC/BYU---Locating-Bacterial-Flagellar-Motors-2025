import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from models.architectures.building_blocks import Conv3DBlock

class PatchEmbed3D(nn.Module):
    """
    3D Patch Embedding for ViT - converts a 3D volume into a sequence of tokens
    """
    def __init__(self, input_size=(64, 64, 64), patch_size=8, in_channels=1, embed_dim=768):
        super().__init__()
        
        # Calculate number of patches
        self.input_size = input_size
        self.patch_size = patch_size
        self.num_patches = (input_size[0] // patch_size) * (input_size[1] // patch_size) * (input_size[2] // patch_size)
        
        # Patch embedding via convolution
        self.proj = nn.Conv3d(in_channels, embed_dim, 
                              kernel_size=patch_size, stride=patch_size)
    
    def forward(self, x):
        # B, C, D, H, W -> B, embed_dim, D//patch, H//patch, W//patch
        x = self.proj(x)
        
        # Flatten spatial dimensions: B, embed_dim, D', H', W' -> B, embed_dim, D'*H'*W'
        x = x.flatten(2)
        
        # Transpose: B, embed_dim, D'*H'*W' -> B, D'*H'*W', embed_dim
        x = x.transpose(1, 2)
        
        return x

class MultiHeadAttention3D(nn.Module):
    """Multi-head self-attention for sequence data"""
    
    def __init__(self, embed_dim, num_heads, dropout=0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        # Linear projections
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        
        # Linear projections and reshape to multi-head format
        q = self.q_proj(x).reshape(batch_size, seq_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(x).reshape(batch_size, seq_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(x).reshape(batch_size, seq_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        attn_output = torch.matmul(attn_weights, v)
        
        # Reshape and project output
        attn_output = attn_output.permute(0, 2, 1, 3).reshape(batch_size, seq_len, self.embed_dim)
        output = self.out_proj(attn_output)
        
        return output

class TransformerBlock(nn.Module):
    """Transformer encoder block with pre-norm architecture"""
    
    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        # Multi-head attention
        self.attn = MultiHeadAttention3D(embed_dim, num_heads, dropout)
        
        # MLP
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, embed_dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x):
        # Self-attention with residual connection
        x = x + self.attn(self.norm1(x))
        
        # MLP with residual connection
        x = x + self.mlp(self.norm2(x))
        
        return x

class VisionTransformer3D(nn.Module):
    """
    Vision Transformer for 3D tomogram data analysis
    """
    
    def __init__(self, input_shape=(64, 64, 64), patch_size=8, in_channels=1, 
                 embed_dim=512, depth=8, num_heads=8, mlp_ratio=4.0, 
                 dropout=0.0, emb_dropout=0.0, dropout_rate=0.3):
        super().__init__()
        
        # Patch embedding
        self.patch_embed = PatchEmbed3D(
            input_size=input_shape, 
            patch_size=patch_size, 
            in_channels=in_channels, 
            embed_dim=embed_dim
        )
        num_patches = self.patch_embed.num_patches
        
        # Positional embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        
        # Class token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        self.dropout = nn.Dropout(emb_dropout)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        
        # Layer normalization
        self.norm = nn.LayerNorm(embed_dim)
        
        # Classification head
        self.fc_class = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        # Regression head
        self.fc_reg = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 3)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        # Initialize positional embedding
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        # Apply to all layers
        self.apply(self._init_weights_layer)
    
    def _init_weights_layer(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)
    
    def forward(self, x):
        # Add channel dimension if needed
        if x.dim() == 4:
            x = x.unsqueeze(1)
        
        # Create patch embeddings
        x = self.patch_embed(x)  # B, num_patches, embed_dim
        
        # Add cls token
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)  # B, 1, embed_dim
        x = torch.cat((cls_token, x), dim=1)  # B, num_patches + 1, embed_dim
        
        # Add positional embedding
        x = x + self.pos_embed
        x = self.dropout(x)
        
        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # Get CLS token output
        x = self.norm(x)[:, 0]  # Use class token for prediction
        
        # Classification head
        has_motor = self.fc_class(x).squeeze(-1)
        
        # Regression head
        motor_loc = self.fc_reg(x)
        
        return has_motor, motor_loc