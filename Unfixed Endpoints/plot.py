import numpy as np
import matplotlib.pyplot as plt
import pennylane as qml

# Parameters: number of atoms, step size, total simulation time, and # of time steps
N = 16
dt = 1
T = 300
steps = int(T / dt)

# TRIANGULAR PLUCK: one mass is maximally pulled back, linear to endpoints ---
# Change x0 and A to move or scale the pluck
x0 = N // 3   # pluck location (index of the maximally displaced mass)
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
spring_stiffness_factor = 0.1
q0 = spring_stiffness_factor * (1 + 1 / np.sqrt(3)) / 2
q1 = -1 * spring_stiffness_factor
q2 = spring_stiffness_factor * (1 - 1 / np.sqrt(3)) / 2

# Define random masses
masses = np.random.uniform(0.90, 1.1, size=N)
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

velocity_history = [psi_initial[:N].real.copy()]
position_history = [psi_initial[N:].real.copy()]
current_state = psi_padded

frames = [0, 10, 20]
colors = plt.cm.viridis(np.linspace(0, 0.8, len(frames)))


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
        velocity_history.append(psi_current[:N].real.copy())
        position_history.append(psi_current[N:].real.copy())
    if step % 50 == 0:
        print(f"Step {step}/{steps} completed")

    # Update current_state for next iteration
    current_state = np.zeros_like(current_state)
    current_state[:len(psi_initial)] = psi_current

fig, ax = plt.subplots()

x = np.arange(N)

for frame, color in zip(frames, colors):
    y = velocity_history[frame][:N]

    # Plot velocity dots
    ax.plot(
        x,
        y,
        # linestyle='none',
        marker='o',
        markersize=10,
        color=color,
        alpha=0.8,
        label=f't = {frame}'
    )

# line, = ax.plot(x, position_history[0][:N])
ax.set_ylim(-0.2, 0.4)
ax.set_xlabel('Mass index', fontsize=14)
ax.set_ylabel('Velocity', fontsize=14)
ax.set_title('Wave Packet Velocity', fontsize=16)


ax.legend(
    title="Timestamp",
    fontsize=11,
    title_fontsize=12,
    frameon=True
)

plt.show()
