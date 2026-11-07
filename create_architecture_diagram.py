import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# Set high DPI and professional font
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['text.antialiased'] = True

fig, ax = plt.subplots(figsize=(18, 9), dpi=300)
ax.set_xlim(0, 18)
ax.set_ylim(0, 9)
ax.axis('off')

# Background canvas
canvas = patches.Rectangle((0, 0), 18, 9, facecolor='#f8fafc', edgecolor='none')
ax.add_patch(canvas)

# Title Header Banner
title_banner = patches.FancyBboxPatch((0.5, 8.0), 17.0, 0.8, boxstyle="round,pad=0.1",
                                      facecolor='#0f172a', edgecolor='none')
ax.add_patch(title_banner)
ax.text(9.0, 8.4, "Multimodal FiLM-Modulated Dual-Stream Architecture for Shelf-Life Intelligence",
        ha='center', va='center', fontsize=16, fontweight='bold', color='#ffffff')

# Helper function for card containers
def draw_card(ax, x, y, w, h, title, subtitle, tag, bg_color, border_color, title_color='#0f172a'):
    card = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2",
                                  facecolor=bg_color, edgecolor=border_color, linewidth=2, zorder=2)
    ax.add_patch(card)
    # Header tag badge
    badge = patches.FancyBboxPatch((x + 0.2, y + h - 0.45), len(tag)*0.16 + 0.4, 0.35,
                                  boxstyle="round,pad=0.08", facecolor=border_color, edgecolor='none', zorder=3)
    ax.add_patch(badge)
    ax.text(x + 0.2 + (len(tag)*0.16 + 0.4)/2, y + h - 0.28, tag,
            ha='center', va='center', fontsize=8, fontweight='bold', color='#ffffff', zorder=4)
    
    # Title & Subtitle
    ax.text(x + w/2, y + h*0.55, title, ha='center', va='center', fontsize=12, fontweight='bold', color=title_color, zorder=3)
    if subtitle:
        ax.text(x + w/2, y + h*0.25, subtitle, ha='center', va='center', fontsize=9.5, color='#475569', zorder=3)
    return (x + w, y + h/2)

# Connector line with arrow
def draw_connection(ax, x1, y1, x2, y2, label="", color='#64748b', style='->', lw=2.2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, mutation_scale=18,
                                shrinkA=3, shrinkB=3), zorder=5)
    if label:
        mx, my = (x1 + x2)/2, (y1 + y2)/2 + 0.22
        ax.text(mx, my, label, ha='center', va='bottom', fontsize=9, fontweight='bold', color=color,
                bbox=dict(boxstyle="round,pad=0.15", facecolor='#ffffff', edgecolor='#cbd5e1', lw=1), zorder=6)

# ----------------- 1. INPUT STREAM -----------------
# Input 1: Vision
draw_card(ax, 0.8, 4.6, 2.6, 2.7, "RGB Mushroom Image", "224 × 224 × 3 Tensor\n(LAB-CLAHE Preprocessed)", "VISION INPUT", "#f0fdf4", "#16a34a")
# Input 2: Metadata
draw_card(ax, 0.8, 1.0, 2.6, 2.5, "Packaging Formulation", "One-Hot Vector [3]\n(Control, 1SK.2C, 2SK.1C)", "TABULAR INPUT", "#eff6ff", "#2563eb")

# ----------------- 2. FEATURE EXTRACTION -----------------
# Vision Backbone
draw_card(ax, 4.2, 4.6, 3.2, 2.7, "Deep Vision Backbone", "ResNet-50 / Swin-T\nPretrained on Spoilage\nFeature Map: [B, 2048 / 768]", "FEATURE EXTRACTOR", "#f8fafc", "#0284c7")
# Treatment MLP
draw_card(ax, 4.2, 1.0, 3.2, 2.5, "Formulation Encoder", "Linear(3 -> 32) + GELU\nLayerNorm(32)\nCondition Vector z ∈ ℝ³²", "EMBEDDING MLP", "#f8fafc", "#4f46e5")

draw_connection(ax, 3.4, 5.95, 4.2, 5.95, "Tensor [B,3,224,224]", '#16a34a')
draw_connection(ax, 3.4, 2.25, 4.2, 2.25, "One-Hot [B,3]", '#2563eb')

# ----------------- 3. FiLM CONDITIONING MODULE -----------------
# FiLM Generator
film_box = patches.FancyBboxPatch((8.4, 2.5), 4.2, 4.8, boxstyle="round,pad=0.3",
                                 facecolor='#faf5ff', edgecolor='#9333ea', linewidth=2.5, zorder=2)
ax.add_patch(film_box)

# FiLM Title
badge_film = patches.FancyBboxPatch((8.7, 6.75), 3.6, 0.42, boxstyle="round,pad=0.08",
                                   facecolor='#9333ea', edgecolor='none', zorder=3)
ax.add_patch(badge_film)
ax.text(10.5, 6.96, "FiLM MULTIMODAL MODULATION", ha='center', va='center', fontsize=9.5, fontweight='bold', color='#ffffff', zorder=4)

ax.text(10.5, 6.2, "Affine Parameter Generator", ha='center', va='center', fontsize=11, fontweight='bold', color='#581c87', zorder=3)
ax.text(10.5, 5.7, "Linear(32 -> 64) -> GELU -> Linear(64 -> 2×D)\nGenerates:  Scaling γ(z)  &  Shifting β(z)", ha='center', va='center', fontsize=9, color='#475569', zorder=3)

# Mathematical Equation Banner
eq_box = patches.FancyBboxPatch((8.8, 3.2), 3.4, 1.8, boxstyle="round,pad=0.2",
                                facecolor='#ffffff', edgecolor='#d8b4fe', linewidth=1.5, zorder=3)
ax.add_patch(eq_box)
ax.text(10.5, 4.5, "FiLM Modulation Formula:", ha='center', va='center', fontsize=10, fontweight='bold', color='#7e22ce', zorder=4)
ax.text(10.5, 3.9, r"$\mathbf{v}_{mod} = (1 + \gamma(\mathbf{z})) \odot \mathbf{v} + \beta(\mathbf{z})$",
        ha='center', va='center', fontsize=13, fontweight='bold', color='#0f172a', zorder=4)
ax.text(10.5, 3.45, "Identity Init: γ=0, β=0 (Zero Degradation Jump)", ha='center', va='center', fontsize=8.5, color='#6b21a8', zorder=4)

# Connectors to FiLM
draw_connection(ax, 7.4, 5.95, 8.4, 5.95, "Visual Vector v", '#0284c7')
draw_connection(ax, 7.4, 2.25, 9.2, 2.5, "Condition z ∈ ℝ³²", '#4f46e5')

# ----------------- 4. FUSION & MULTI-HEAD PREDICTION -----------------
draw_card(ax, 13.5, 5.0, 3.7, 2.3, "Phase 1: Spoilage Classification", "Dense(D -> 4) + Label Smoothing\nClasses: Very Healthy, Healthy,\nSpoiled, Very Spoiled (95.3% Acc)", "STAGE 1 HEAD", "#fffbeb", "#d97706")
draw_card(ax, 13.5, 1.2, 3.7, 2.5, "Phase 2: Shelf-Life Regression", "Dense(D+32 -> 512 -> 128 -> 1) + ReLU\nHuber Loss + FiLM Gating\nRemaining Shelf Life (MAE = 0.86 d)", "STAGE 2 HEAD", "#fdf2f8", "#db2777")

# Connectors from FiLM to Heads
draw_connection(ax, 12.6, 5.8, 13.5, 6.15, "Modulated v_mod", '#9333ea')
draw_connection(ax, 12.6, 3.8, 13.5, 2.45, "Concat [v_mod, z]", '#9333ea')

# Save Output
fig_path = 'assets/figure4_architecture_schematic.png'
plt.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='#f8fafc')
plt.close()
print(f'Stunning architecture schematic saved to: {fig_path}')
