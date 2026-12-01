import numpy as np
import matplotlib.pyplot as plt
from scipy.special import digamma

def haar_theoretical_entropies(L, L_A=None):
    # Calcula los valores teóricos de Haar en base 10 para Von Neumann (ec. 7) y Rényi-2.
    if L_A is None:
        L_A = L // 2
    L_B = L - L_A

    if L_A == 0 or L_B == 0:
        return 0.0, 0.0

    # La ec. (7) exige d_A <= d_B; por simetría S(A) = S(B) en estados puros
    d_A = 2**min(L_A, L_B)
    d_B = 2**max(L_A, L_B)

    # 1. Entropía teórica de Von Neumann (Page, ec. 7 en base 10)
    s_vn_ln = digamma(d_A * d_B + 1) - digamma(d_B + 1) - (d_A - 1) / (2.0 * d_B)
    theo_vn = s_vn_ln / np.log(10)

    # 2. Entropía teórica de Rényi-2 a partir de la pureza media de Haar
    theo_purity = (d_A + d_B) / (d_A * d_B + 1)
    theo_s2 = -np.log10(theo_purity)

    return theo_vn, theo_s2

def main():
    # Parámetros del sistema (deben coincidir con los de la simulación)
    L = 6
    N = 100
    L_A = L // 2

    # 1. Cargamos los datos del fichero CSV generado por la simulación
    data = np.loadtxt("entropy_results_N.csv", delimiter=",", skiprows=1)
    times, mean_vn, error_vn, mean_s2, error_s2 = data.T

    # 2. Calculamos ambos valores teóricos de saturación de Haar en base 10
    theo_vn, theo_s2 = haar_theoretical_entropies(L, L_A)

    # 3. Configuramos y dibujamos la gráfica
    plt.figure(figsize=(8.5, 5.5))

    # Curvas simuladas con barras de error
    plt.errorbar(
        times, mean_vn, yerr=error_vn,
        fmt='o-', color='tab:blue', capsize=3, markersize=5,
        label='Simulated Von Neumann ($\\overline{S_{vN}}$)'
    )
    plt.errorbar(
        times, mean_s2, yerr=error_s2,
        fmt='s-', color='tab:orange', capsize=3, markersize=5,
        label='Simulated Rényi-2 ($\\overline{S_2}$)'
    )

    # Líneas horizontales con los valores teóricos (mismo color, estilo discontinuo)
    plt.axhline(
        y=theo_vn, color='tab:blue', linestyle='--', linewidth=1.5, alpha=0.8,
        label=f'Theoretical Page $S_{{vN}}$ ({theo_vn:.4f})'
    )
    plt.axhline(
        y=theo_s2, color='tab:orange', linestyle=':', linewidth=1.5, alpha=0.8,
        label=f'Theoretical Haar $S_2$ ({theo_s2:.4f})'
    )

    # Etiquetas y formato
    plt.xlabel('Time / Layer ($t$)')
    plt.ylabel('Average Entanglement Entropy ($\\log_{10}$)')
    plt.title(f'Entanglement Dynamics - Haar PBC Circuit ($L={L}$, $N={N}$)')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()