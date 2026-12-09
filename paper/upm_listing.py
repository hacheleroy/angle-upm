# B: clutter-filtered per-angle IQ images from any DAS beamformer,
#    shape (n_frames, n_angles, nz, nx); theta: paired steering angles
v = np.sign(theta)                        # zero-sum angular weight
U = B.sum(axis=1)                         # standard compounding
Z = np.tensordot(B, v, axes=([1], [0]))   # angular null
S0, S1, S2 = Z, Z + c * U, -Z + c * U
a, b = slice(0, -1), slice(1, None)       # frames n and n+1
P1 = np.angle(S1[a] * np.conj(-S2[b])).sum(0)
P2 = np.angle(S2[a] * np.conj(-S1[b])).sum(0)
P3 = np.angle(S1[a] * np.conj(S0[b])).sum(0)
P4 = np.angle(S2[a] * np.conj(-S0[b])).sum(0)
P_upm = (P3 + P4) - (P1 + P2)
