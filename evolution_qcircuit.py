import qutip as qt
import numpy as np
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

    # Empezamos con el operador identidad global del sistema de L qubits
    layer = qt.tensor([qt.qeye(2)] * L)
    
    # Recorremos los índices impares: 1, 3, ..., L-1
    for i in range(1, L, 2):
        # El operador módulo (% L) hace que si i = L-1 (ej. 5), j sea 0
        j = (i + 1) % L  
        
        U = random_gate()
        # Expandimos la puerta 4x4 al espacio de L qubits apuntando a [i, j]
        U_expanded = qt.expand_operator(U, dims=[2] * L, targets=[i, j])

        # Multiplicamos para ir acumulando todas las puertas de la capa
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
    # Parámetros
    L = 6       # Número de qubits
    T = 3 * L   # Número de capas de evolución
    N = 100     # Número de trayectorias (a promediar)  

    # Creamos el estado inicial |\psi_0> = |000000>
    qubit_0 = qt.basis(2, 0)
    initial_psi = qt.tensor([qubit_0] * L)  # función inicial psi_0

    # Definimos los qubits del subsistema A (la primera mitad de la cadena)
    subsystem_A = list(range(L // 2))

    # Matrices para guardar todas las trayectorias: filas = trayectoria n, columnas = tiempo t
    # (La columna t=0 ya queda automáticamente en 0.0)
    all_vn = np.zeros((N, T + 1))
    all_s2 = np.zeros((N, T + 1))

    for n in range(N):
        # Reiniciamos el estado al inicial en cada nueva trayectoria
        psi = initial_psi.copy()

        # Evolucionamos el estado a través de varias capas de puertas
        for t in range(1, T + 1):
            if t % 2 != 0:
                layer = build_odd_layer(L)
            else:
                layer = build_periodic_even_layer(L)
            
            # Evolucionamos el estado actual aplicándole la nueva capa
            psi = layer * psi

            # 1. Matriz densidad global del si ema 
            rho_total = qt.ket2dm(psi)

            # 2. Matriz densidad reducida del subsistema A trazando B
            rho_A = rho_total.ptrace(subsystem_A)

            # Comprobación de que Tr(rho) = 1 en todas las trayectorias y pasos
            assert np.isclose(np.real(rho_total.tr()), 1.0), f"Error at n={n}, t={t}: Tr(rho_total) != 1"
            assert np.isclose(np.real(rho_A.tr()), 1.0), f"Error at n={n}, t={t}: Tr(rho_A) != 1"

            # Cálculo de entropías (en base 10)
            s_vn = qt.entropy_vn(rho_A, base=np.e) / np.log(10)
            purity_A = np.real((rho_A * rho_A).tr())
            s_2 = -np.log10(purity_A)  # S_2 = -log10(Tr(rho_A^2))

            # Guardamos en la fila n, columna t
            all_vn[n, t] = s_vn
            all_s2[n, t] = s_2

    # Promedio de las N trayectorias y error estándar
    mean_vn = np.mean(all_vn, axis=0)
    error_vn = np.std(all_vn, axis=0) / np.sqrt(N)

    mean_s2 = np.mean(all_s2, axis=0)
    error_s2 = np.std(all_s2, axis=0) / np.sqrt(N)

    # Calculamos los valores teóricos y los comprobamos con el último paso (t = T)
    theo_vn, theo_s2 = haar_theoretical_entropies(L, len(subsystem_A))

    assert np.isclose(mean_vn[0], 0.0) and np.isclose(mean_s2[0], 0.0), "Error: t=0 must be 0"
    assert np.all(mean_vn >= mean_s2 - 1e-12), "Error: S_vN >= S_2 violated"
    assert np.isclose(mean_vn[-1], theo_vn, atol=0.05), "Warning: S_vN far from Haar limit"
    assert np.isclose(mean_s2[-1], theo_s2, atol=0.05), "Warning: S_2 far from Haar limit"

    print(f"Check OK at t={T}:")
    print(f"  Von Neumann -> Simulated: {mean_vn[-1]:.4f} +/- {error_vn[-1]:.4f} | Haar Theory: {theo_vn:.4f}")
    print(f"  Renyi-2     -> Simulated: {mean_s2[-1]:.4f} +/- {error_s2[-1]:.4f} | Haar Theory: {theo_s2:.4f}")


    times = np.arange(0, T + 1)
    data = np.column_stack((times, mean_vn, error_vn, mean_s2, error_s2))
    np.savetxt(
        "entropy_results_N.csv", 
        data, 
        delimiter=",", 
        header="t,mean_vn,error_vn,mean_s2,error_s2", 
        comments=""
    )
    print("Data saved to entropy_results_N.csv")

# Punto de entrada del programa 
if __name__ == "__main__":
    main()