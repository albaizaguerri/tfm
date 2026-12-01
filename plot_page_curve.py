import qutip as qt
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import digamma

# Definición de funciones auxiliares 
def random_gate():
    # Genera una matriz unitaria aleatoria de Haar 4x4 para 2 qubits.
    U = qt.rand_unitary(4)
    U.dims = [[2, 2], [2, 2]]
    return U

def build_odd_layer(L):
    # Construye la capa de puertas para los tiempos impares (t = 1, 3, 5...).
    gates = [random_gate() for _ in range(L // 2)]
    return qt.tensor(*gates)

def build_periodic_even_layer(L):
    # Capa t = 2, 4, 6... actúa sobre (1,2), (3,4)... y envuelve (L-1, 0).
    layer = qt.tensor([qt.qeye(2)] * L)
    
    for i in range(1, L, 2):
        j = (i + 1) % L  
        U = random_gate()
        U_expanded = qt.expand_operator(U, dims=[2] * L, targets=[i, j])
        layer = U_expanded * layer
        
    return layer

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

# Función main para ejecutar el programa
def main():
    # Parámetros (puedes subir L = 8 para ver una pirámide con más puntos)
    L = 6       # Número de qubits
    T = 3 * L   # Número de capas para asegurar saturación
    N = 100     # Número de trayectorias a promediar

    # Comprobación inicial silenciosa de unitariedad de ambas capas
    id_total = qt.qeye([2] * L)
    for build_layer in (build_odd_layer, build_periodic_even_layer):
        U_test = build_layer(L)
        assert (U_test.dag() * U_test - id_total).norm() < 1e-12, "Layer is not unitary"

    # Creamos el estado inicial |\psi_0> = |000000>
    qubit_0 = qt.basis(2, 0)
    initial_psi = qt.tensor([qubit_0] * L)

    # Matrices para guardar todas las trayectorias: filas = trayectoria n, columnas = tamaño L_A
    # (Las columnas L_A=0 y L_A=L quedan automáticamente en 0.0)
    all_vn = np.zeros((N, L + 1))
    all_s2 = np.zeros((N, L + 1))

    for n in range(N):
        # Reiniciamos el estado al inicial en cada nueva trayectoria
        psi = initial_psi.copy()

        # 1. Evolucionamos el estado hasta el tiempo final T (saturación)
        for t in range(1, T + 1):
            if t % 2 != 0:
                layer = build_odd_layer(L)
            else:
                layer = build_periodic_even_layer(L)
            
            psi = layer * psi

        # 2. Matriz densidad global en el estado final saturado
        rho_total = qt.ket2dm(psi)
        assert np.isclose(np.real(rho_total.tr()), 1.0), f"Error at n={n}: Tr(rho_total) != 1"

        # 3. Calculamos las entropías para cada tamaño de subsistema L_A = 1 ... L-1
        for L_A in range(1, L):
            subsystem_A = list(range(L_A))
            rho_A = rho_total.ptrace(subsystem_A)

            # Comprobación silenciosa de que Tr(rho_A) = 1
            assert np.isclose(np.real(rho_A.tr()), 1.0), f"Error at n={n}, L_A={L_A}: Tr(rho_A) != 1"

            # Cálculo de entropías (en base 10)
            s_vn = qt.entropy_vn(rho_A, base=np.e) / np.log(10)
            purity_A = np.clip(np.real((rho_A * rho_A).tr()), 1e-15, 1.0)
            s_2 = -np.log10(purity_A)  # S_2 = -log10(Tr(rho_A^2))

            all_vn[n, L_A] = s_vn
            all_s2[n, L_A] = s_2

            # Comprobación silenciosa de simetría S(A) = S(B) para el mismo corte (solo trayectoria 0)
            if n == 0:
                subsystem_B = [q for q in range(L) if q not in subsystem_A]
                rho_B = rho_total.ptrace(subsystem_B)
                s_vn_B = qt.entropy_vn(rho_B, base=np.e) / np.log(10)
                assert np.isclose(s_vn, s_vn_B), f"Bipartition symmetry broken at L_A={L_A}: S_A != S_B"

    # Promedio de las N trayectorias y error estándar
    mean_vn = np.mean(all_vn, axis=0)
    error_vn = np.std(all_vn, axis=0) / np.sqrt(N)

    mean_s2 = np.mean(all_s2, axis=0)
    error_s2 = np.std(all_s2, axis=0) / np.sqrt(N)

    # Calculamos las curvas teóricas completas de Page para L_A = 0 ... L
    sizes_LA = np.arange(0, L + 1)
    theo_results = [haar_theoretical_entropies(L, int(la)) for la in sizes_LA]
    theo_vn = np.array([res[0] for res in theo_results])
    theo_s2 = np.array([res[1] for res in theo_results])

    # Comprobaciones físicas silenciosas
    assert np.all(mean_vn >= mean_s2 - 1e-12), "Error: S_vN >= S_2 violated"
    assert np.all(all_s2 >= -1e-12), "Error: negative entropy detected"

    # Guardamos los datos en CSV por si los necesitas más adelante
    data = np.column_stack((sizes_LA, mean_vn, error_vn, mean_s2, error_s2, theo_vn, theo_s2))
    np.savetxt(
        "page_curve_results.csv",
        data,
        delimiter=",",
        header="L_A,mean_vn,error_vn,mean_s2,error_s2,theo_vn,theo_s2",
        comments=""
    )
    print("Data saved to page_curve_results.csv")

    # --- Representación gráfica directa ---
    plt.figure(figsize=(8.5, 5.5))

    # Curvas teóricas
    plt.plot(sizes_LA, theo_vn, '--', color='tab:blue', linewidth=1.8, label='Theoretical Page $S_{vN}(L_A)$')
    plt.plot(sizes_LA, theo_s2, ':', color='tab:orange', linewidth=1.8, label='Theoretical Haar $S_2(L_A)$')

    # Puntos simulados con barras de error
    plt.errorbar(
        sizes_LA, mean_vn, yerr=error_vn,
        fmt='o', color='tab:blue', capsize=4, markersize=6,
        label='Simulated Von Neumann ($\\overline{S_{vN}}$)'
    )
    plt.errorbar(
        sizes_LA, mean_s2, yerr=error_s2,
        fmt='s', color='tab:orange', capsize=4, markersize=6,
        label='Simulated Rényi-2 ($\\overline{S_2}$)'
    )

    # Límite triangular máximo (Ley de Volumen pura sin corrección de Page)
    max_bound = np.minimum(sizes_LA, L - sizes_LA) * np.log10(2)
    plt.plot(sizes_LA, max_bound, color='gray', linestyle='-.', alpha=0.6, label='Max bound $\\min(L_A, L-L_A)\\log_{10}2$')

    plt.xlabel('Subsystem size $L_A$ (qubits)')
    plt.ylabel('Average Entanglement Entropy ($\\log_{10}$)')
    plt.title(f'Page Curve - Random Haar PBC Circuit ($L={L}$, $N={N}$)')
    plt.xticks(sizes_LA)
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# Punto de entrada del programa
if __name__ == "__main__":
    main()