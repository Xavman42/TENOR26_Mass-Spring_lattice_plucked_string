import numpy as np
import pennylane as qml
import soundfile as sf  # pip install soundfile

# Parameters: number of atoms, step size, total simulation time, and # of time steps
N = 63
dt = 1 / 44100
T = 1.5
steps = int(T / dt)

mass_distribution_widths = [0.0, 0.2, 0.4, 0.6, 0.8]
spring_stiffness_factors = [30000, 45000, 60000, 90000]
pluck_locations = [N-1, N//8, N//6, N//3, N//2]


for mass_distribution_width in mass_distribution_widths:
    for spring_stiffness_factor in spring_stiffness_factors:
        for x0 in pluck_locations:

            # TRIANGULAR PLUCK: one mass is maximally pulled back, linear to endpoints ---
            A = 1.0       # maximum displacement amplitude (range 1.0 to -1.0)

            # Initialize lists for mass index, mass velocity, and mass position
            v_initial = np.zeros(N)
            nu_initial = np.zeros(N)

            for i in range(N):
                if i <= x0:
                    # linear ramp from left endpoint (0) up to pluck_index (A)
                    nu_initial[i] = A * (i / x0)
                else:
                    # linear ramp from pluck_index (A) down to right endpoint (0)
                    nu_initial[i] = A * (1 - (i - x0) / (N - 1 - x0))

            # Construct the matrix Q for the factorization of D
            q0 = spring_stiffness_factor * (1 + 1 / np.sqrt(3)) / 2
            q1 = -1 * spring_stiffness_factor
            q2 = spring_stiffness_factor * (1 - 1 / np.sqrt(3)) / 2

            masses = np.random.uniform(1-mass_distribution_width, 1+mass_distribution_width, size=N)
            M_inv_sqrt = np.diag(1 / np.sqrt(masses))

            # Construct base Q (unit mass version)
            num_interactions = 2
            Q_base = np.zeros((N, N + num_interactions))
            for i in range(N):
                Q_base[i, i]     = q0
                Q_base[i, i + 1] = q1
                Q_base[i, i + 2] = q2

            # Apply mass scaling
            Q = M_inv_sqrt @ Q_base

            # construct the Hamiltonian matrix H
            zero_block = np.zeros((N + num_interactions, N + num_interactions))
            H_upper = np.hstack([np.zeros((N, N)), 1j * Q])
            H_lower = np.hstack([-1j * Q.T, zero_block])
            H = np.vstack([H_upper, H_lower])

            # Initial state |psi(0)>
            psi_initial = np.concatenate([v_initial, Q.T @ nu_initial])

            # PennyLane setup
            num_qubits = int(np.ceil(np.log2(len(psi_initial))))
            print("number of required qubits = ", num_qubits)
            total_dim = 2 ** num_qubits

            # Pad the initial state to match qubit dimension
            psi_padded = np.zeros(total_dim, dtype=complex)
            psi_padded[:len(psi_initial)] = psi_initial
            psi_padded = psi_padded / np.linalg.norm(psi_padded)

            # Create device and QNode
            dev = qml.device("default.qubit", wires=num_qubits)


            @qml.qnode(dev)
            def time_evolution_circuit(state_vector, time_step):
                # Initialize state - using StatePrep instead of QubitStateVector
                qml.StatePrep(state_vector, wires=range(num_qubits))

                # Time evolution using matrix exponential
                # Pad H to match qubit dimension
                H_padded = np.zeros((total_dim, total_dim), dtype=complex)
                H_padded[:H.shape[0], :H.shape[1]] = H

                # Apply time evolution
                qml.QubitUnitary(qml.math.expm(-1j * time_step * H_padded), wires=range(num_qubits))

                return qml.state()


            # Prepare the padded Hamiltonian
            H_padded = np.zeros((total_dim, total_dim), dtype=complex)
            H_padded[:H.shape[0], :H.shape[1]] = H

            velocity_history = [psi_initial[:N].real]
            velocity_history_shots = []
            position_history = [psi_initial[N:].real]
            current_state = psi_padded

            # Quantum time evolution
            for step in range(steps):
                # Evolve the state
                current_state = time_evolution_circuit(current_state, dt)

                # Extract the relevant part
                psi_current = current_state[:len(psi_initial)]

                # Enforce fixed-end boundary conditions (zero velocity at 0 and N-1)
                # psi_current[0] = 0
                # psi_current[N - 1] = 0

                # Renormalize the state vector
                psi_current = psi_current / np.linalg.norm(psi_current)

                # Store snapshot for visualization
                if step % 1 == 0:
                    velocity_history.append(psi_current[:N].real)
                    position_history.append(psi_current[N:].real)
                if step % 50 == 0:
                    print(f"Step {step}/{steps} completed")

                # Update current_state for next iteration
                current_state = np.zeros_like(current_state)
                current_state[:len(psi_initial)] = psi_current

            audio = np.array(velocity_history).sum(axis=1)
            audio -= audio.mean()
            audio /= np.max(np.abs(audio)) + 1e-12
            sf.write("audio/whole_string/N=" + str(N) + "_mass_sigma=" + str(mass_distribution_width)
                     + "stiff_coef=" + str(spring_stiffness_factor) + "pluck_index=" + str(x0) +
                     ".wav", audio, int(1 / dt))

            vh = np.asarray(velocity_history)
            pickup_1 = vh[:, int(N/8)]
            pickup_1 /= np.max(np.abs(pickup_1)) + 1e-12
            sf.write("audio/pickup1o8/N=" + str(N) + "_mass_sigma=" + str(mass_distribution_width)
                     + "stiff_coef=" + str(spring_stiffness_factor) + "pluck_index=" + str(x0) +
                     ".wav", pickup_1, int(1 / dt))
            pickup_2 = vh[:, int(N/5)]
            pickup_2 /= np.max(np.abs(pickup_2)) + 1e-12
            sf.write("audio/pickup1o5/N=" + str(N) + "_mass_sigma=" + str(mass_distribution_width)
                     + "stiff_coef=" + str(spring_stiffness_factor) + "pluck_index=" + str(x0) +
                     ".wav", pickup_2, int(1 / dt))
            pickup_3 = vh[:, int(N/3)]
            pickup_3 /= np.max(np.abs(pickup_3)) + 1e-12
            sf.write("audio/pickup1o3/N=" + str(N) + "_mass_sigma=" + str(mass_distribution_width)
                     + "stiff_coef=" + str(spring_stiffness_factor) + "pluck_index=" + str(x0) +
                     ".wav", pickup_3, int(1 / dt))
            pickup_4 = vh[:, int(N/2)]
            pickup_4 /= np.max(np.abs(pickup_4)) + 1e-12
            sf.write("audio/pickup1o2/N=" + str(N) + "_mass_sigma=" + str(mass_distribution_width)
                     + "stiff_coef=" + str(spring_stiffness_factor) + "pluck_index=" + str(x0) +
                     ".wav", pickup_4, int(1 / dt))
