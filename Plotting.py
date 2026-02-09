import matplotlib.pyplot as plt

def plot_history(history):

    # ---------------------------------------------------------
    # 4. Plotting
    # ---------------------------------------------------------
    plt.style.use('seaborn-v0_8-whitegrid') # formatting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # --- Graph 1: Fitness Evolution (Convergence) ---
    # 'best_fitness': Best score in the population
    # 'average_fitness': Average score of the whole population
    # 'best_oob_fitness': Score on the validation data (left out 10%)

    ax1.plot(history['generation'], history['best_fitness'],
             label='Best Fitness (Train)', color='green', linewidth=2)
    ax1.plot(history['generation'], history['average_fitness'],
             label='Average Fitness', color='orange', linestyle='--')

    # OOB (Out of Bag) acts as validation. If this diverges from Train, you are overfitting.
    if 'best_oob_fitness' in history.columns:
        ax1.plot(history['generation'], history['best_oob_fitness'],
                 label='Best OOB (Validation)', color='blue', linewidth=2, linestyle='-.')

    ax1.set_title('Fitness Evolution (Correlation)', fontsize=14)
    ax1.set_xlabel('Generation')
    ax1.set_ylabel('Fitness Score (Pearson)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # --- Graph 2: Complexity Evolution ---
    # 'best_length': Number of nodes (complexity) of the best program
    # 'average_length': Average size of programs in the population

    ax2.plot(history['generation'], history['best_length'],
             label='Best Program Length', color='purple', linewidth=2)
    ax2.plot(history['generation'], history['average_length'],
             label='Average Program Length', color='gray', linestyle='--')

    ax2.set_title('Complexity Evolution (Bloat Control)', fontsize=14)
    ax2.set_xlabel('Generation')
    ax2.set_ylabel('Program Length (Nodes)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()