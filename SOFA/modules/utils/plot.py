import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


def plot_for_valid(
    melspec,
    ph_seq,
    ph_intervals,
    frame_confidence,
    ph_frame_prob,
    ph_frame_id_gt,
    edge_prob,
    gt_ph_seq=None,
    gt_ph_intervals=None,
):
    """
    Validation plot with mel spectrogram, phoneme probability, and GT vs Pred comparison.
    
    Args:
        melspec: Mel spectrogram (C, T)
        ph_seq: Predicted phoneme sequence (list of phoneme names)
        ph_intervals: Predicted phoneme intervals (N, 2) in frames
        frame_confidence: Per-frame confidence scores
        ph_frame_prob: Phoneme frame probability matrix
        ph_frame_id_gt: Ground truth phoneme ID per frame
        edge_prob: Edge probability per frame
        gt_ph_seq: Ground truth phoneme sequence (optional)
        gt_ph_intervals: Ground truth phoneme intervals in frames (optional)
    """
    ph_seq = [i.split("/")[-1] for i in ph_seq]
    x = np.arange(melspec.shape[-1])
    T = melspec.shape[-1]

    # Determine number of subplots based on whether GT is available
    has_gt = gt_ph_seq is not None and gt_ph_intervals is not None and len(gt_ph_seq) > 0
    n_plots = 3 if has_gt else 2
    
    fig, axes = plt.subplots(n_plots, 1, gridspec_kw={'height_ratios': [3, 2, 1] if has_gt else [3, 2]})
    
    if n_plots == 2:
        ax1, ax2 = axes
        ax3 = None
    else:
        ax1, ax2, ax3 = axes

    # ===== Plot 1: Mel spectrogram with predicted boundaries =====
    ax1.imshow(melspec[0], origin="lower", aspect="auto")

    for i, interval in enumerate(ph_intervals):
        # Draw background shading for intervals (alternating)
        if i % 2 == 0:
            ax1.axvspan(interval[0], interval[1], color="white", alpha=0.1)
        else:
            ax1.axvspan(interval[0], interval[1], color="yellow", alpha=0.1)

        # Draw boundary lines
        if interval[0] > 0:
            ax1.axvline(interval[0], color="white", linewidth=0.5, alpha=0.8, linestyle="--")

        # Draw text labels
        if ph_seq[i] != "SP":
            mid_point = (interval[0] + interval[1]) / 2
            # Stagger text height to avoid overlap
            y_pos = melspec.shape[-2] - 10 if i % 2 == 0 else melspec.shape[-2] - 25
            
            ax1.text(
                mid_point,
                y_pos,
                ph_seq[i],
                fontsize=10,
                color="white",
                horizontalalignment="center",
                fontweight="bold",
                bbox=dict(facecolor='black', alpha=0.5, edgecolor='none', pad=1)
            )

    ax1.plot(
        x, frame_confidence * melspec.shape[-2], color="black", linewidth=1, alpha=0.6
    )
    ax1.fill_between(x, frame_confidence * melspec.shape[-2], color="black", alpha=0.3)
    ax1.set_xlim(0, T)
    ax1.set_ylabel("Mel + Pred")

    # ===== Plot 2: Phoneme probability matrix =====
    ax2.imshow(
        ph_frame_prob.T,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
    )

    ax2.plot(x, ph_frame_id_gt, color="red", linewidth=1.5)
    ax2.plot(x, edge_prob * ph_frame_prob.shape[-1], color="black", linewidth=1)
    ax2.fill_between(x, edge_prob * ph_frame_prob.shape[-1], color="black", alpha=0.3)
    ax2.set_xlim(0, T)
    ax2.set_ylabel("Ph Prob")

    # ===== Plot 3: GT vs Pred comparison bar chart =====
    if has_gt and ax3 is not None:
        gt_ph_seq = [i.split("/")[-1] for i in gt_ph_seq]
        
        bar_height = 0.35
        gt_y = 0.6  # GT bar position
        pred_y = 0.1  # Pred bar position
        
        # Color palette for phonemes
        colors = plt.cm.tab20(np.linspace(0, 1, 20))
        
        # Draw GT intervals (top bar)
        for i, (ph, interval) in enumerate(zip(gt_ph_seq, gt_ph_intervals)):
            color = colors[hash(ph) % 20] if ph != "SP" else (0.9, 0.9, 0.9, 1.0)
            width = interval[1] - interval[0]
            rect = mpatches.FancyBboxPatch(
                (interval[0], gt_y), width, bar_height,
                boxstyle="round,pad=0,rounding_size=0",
                facecolor=color, edgecolor='blue', linewidth=1.5
            )
            ax3.add_patch(rect)
            
            # Draw boundary line
            if interval[0] > 0:
                ax3.axvline(interval[0], color='blue', linewidth=1, ymin=0.5, ymax=1.0)
            
            # Add phoneme label
            if ph != "SP" and width > 5:
                mid_point = (interval[0] + interval[1]) / 2
                ax3.text(mid_point, gt_y + bar_height/2, ph, 
                        fontsize=8, ha='center', va='center', 
                        color='black', fontweight='bold')
        
        # Draw Pred intervals (bottom bar)
        for i, (ph, interval) in enumerate(zip(ph_seq, ph_intervals)):
            color = colors[hash(ph) % 20] if ph != "SP" else (0.9, 0.9, 0.9, 1.0)
            width = interval[1] - interval[0]
            rect = mpatches.FancyBboxPatch(
                (interval[0], pred_y), width, bar_height,
                boxstyle="round,pad=0,rounding_size=0",
                facecolor=color, edgecolor='green', linewidth=1.5
            )
            ax3.add_patch(rect)
            
            # Draw boundary line
            if interval[0] > 0:
                ax3.axvline(interval[0], color='green', linewidth=1, ymin=0, ymax=0.5)
            
            # Add phoneme label
            if ph != "SP" and width > 5:
                mid_point = (interval[0] + interval[1]) / 2
                ax3.text(mid_point, pred_y + bar_height/2, ph, 
                        fontsize=8, ha='center', va='center', 
                        color='black', fontweight='bold')
        
        ax3.set_xlim(0, T)
        ax3.set_ylim(0, 1.0)
        ax3.set_yticks([pred_y + bar_height/2, gt_y + bar_height/2])
        ax3.set_yticklabels(['Pred', 'GT'])
        ax3.set_ylabel("Alignment")
        
        # Add legend
        gt_patch = mpatches.Patch(edgecolor='blue', facecolor='lightblue', linewidth=2, label='GT')
        pred_patch = mpatches.Patch(edgecolor='green', facecolor='lightgreen', linewidth=2, label='Pred')
        ax3.legend(handles=[gt_patch, pred_patch], loc='upper right', fontsize=8)

    fig.set_size_inches(15, 9 if has_gt else 7)
    plt.subplots_adjust(hspace=0.1)
    plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)

    return fig

