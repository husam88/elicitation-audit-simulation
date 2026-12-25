"""pipeline.py - reward, value iteration, tabular Q-learning and evaluation.

The part of the pipeline that reads the expert's text is not included: the simulation never uses it, and the expert matrix
is an unpublished report that is not distributed.
"""
from collections import defaultdict

import numpy as np

from config import (SPECIES, PRODUCTION_FACTORS, WEATHER_HAZARDS, N_ACTIONS, ACTION_COSTS, REWARD_ALPHA, REWARD_BETA,
                    REWARD_GAMMA, HIGH_MORTALITY_HAZARDS, WEATHER_TRANSITION, RL_N_EPISODES, RL_EPISODE_LENGTH,
                    RL_ALPHA, RL_GAMMA_DISCOUNT, RL_EPSILON_START, RL_EPSILON_END, EVAL_N_EPISODES, RANDOM_SEED)

ACTION_MASKS = {}   # admissible actions per hazard; synth.install_masks() sets it for each simulated world

N_SP, N_PF, N_HZ, N_SL = len(SPECIES), len(PRODUCTION_FACTORS), len(WEATHER_HAZARDS), 3
N_STATES = N_SP * N_PF * N_HZ * N_SL
sp_idx = {s: i for i, s in enumerate(SPECIES)}
pf_idx = {p: i for i, p in enumerate(PRODUCTION_FACTORS)}
hz_idx = {h: i for i, h in enumerate(WEATHER_HAZARDS)}
STRESS_MULT = {0: 0.5, 1: 1.0, 2: 1.5}
EFF = {"primary": 0.95, "secondary": 0.30, "other": 0.10, "none": 0.0}
MAX_COST = max(ACTION_COSTS.values())
WT = np.array(WEATHER_TRANSITION)


def encode(sp, pf, hz, st):
    return sp_idx[sp] * N_PF * N_HZ * N_SL + pf_idx[pf] * N_HZ * N_SL + hz_idx[hz] * N_SL + st


def update_stress(stress, a, expert):
    if a == expert:
        return max(0, stress - 1)
    if a == 0:
        return min(2, stress + 1)
    return stress


# ----------------------------------------------------------------------------
# Reward table
# ----------------------------------------------------------------------------
def build_reward(clustered):
    R = np.zeros((N_STATES, N_ACTIONS))
    for sp in SPECIES:
        for pf in PRODUCTION_FACTORS:
            for hz in WEATHER_HAZARDS:
                e = clustered[(sp, pf, hz)]
                for st in range(3):
                    s = encode(sp, pf, hz, st)
                    base = min(e["loss_mid"] * STRESS_MULT[st], 1.0)
                    for a in range(N_ACTIONS):
                        if a == 0:
                            eff = EFF["none"]
                        elif a == e["primary_action"]:
                            eff = EFF["primary"]
                        elif a == e.get("secondary_action"):
                            eff = EFF["secondary"]
                        else:
                            eff = EFF["other"]
                        after = base * (1 - eff)
                        gain = REWARD_ALPHA * (1 - after)
                        cost = REWARD_BETA * (ACTION_COSTS[a] / MAX_COST)
                        mort = REWARD_GAMMA * base * (1 - eff) \
                            if (pf == "Newborn_Survival" and hz in HIGH_MORTALITY_HAZARDS) else 0.0
                        spen = {0: 0.0, 1: -0.02, 2: -0.10}[st]
                        R[s, a] = round(gain - cost - mort + spen, 5)
    return R


# ----------------------------------------------------------------------------
# Value iteration over the mode-marginal decision process
# ----------------------------------------------------------------------------
def stationary_extreme():
    w, v = np.linalg.eig(WT.T)
    pi = np.real(v[:, np.isclose(w, 1.0)].flatten())
    pi = np.abs(pi) / np.abs(pi).sum()
    return float(pi[1])


def run_vi(R, clustered, tol=1e-10, max_iter=100000):
    p_ext = stationary_extreme()
    g = RL_GAMMA_DISCOUNT
    # next-stress index NS[sp,pf,hz,st,a] and validity VM[hz,a]
    NS = np.zeros((N_SP, N_PF, N_HZ, N_SL, N_ACTIONS), dtype=int)
    VM = np.zeros((N_HZ, N_ACTIONS), dtype=bool)
    for hz in WEATHER_HAZARDS:
        for a in ACTION_MASKS[hz]:
            VM[hz_idx[hz], a] = True
    for sp in SPECIES:
        for pf in PRODUCTION_FACTORS:
            for hz in WEATHER_HAZARDS:
                ex = clustered[(sp, pf, hz)]["primary_action"]
                for st in range(3):
                    for a in range(N_ACTIONS):
                        NS[sp_idx[sp], pf_idx[pf], hz_idx[hz], st, a] = update_stress(st, a, ex)
    R5 = R.reshape(N_SP, N_PF, N_HZ, N_SL, N_ACTIONS)
    I_sp = np.arange(N_SP)[:, None, None, None, None]
    I_pf = np.arange(N_PF)[None, :, None, None, None]
    I_hz = np.arange(N_HZ)[None, None, :, None, None]
    V = np.zeros((N_SP, N_PF, N_HZ, N_SL))
    for it in range(max_iter):
        Vmean = V.mean(axis=2)                         # (sp,pf,st)
        EV = (1 - p_ext) * V[I_sp, I_pf, I_hz, NS] + p_ext * Vmean[I_sp, I_pf, NS]
        Q = R5 + g * EV
        Q = np.where(VM[None, None, :, None, :], Q, -np.inf)
        Vn = Q.max(axis=-1)
        if np.max(np.abs(Vn - V)) < tol:
            V = Vn
            break
        V = Vn
    Vmean = V.mean(axis=2)
    EV = (1 - p_ext) * V[I_sp, I_pf, I_hz, NS] + p_ext * Vmean[I_sp, I_pf, NS]
    Q = R5 + g * EV
    Q = np.where(VM[None, None, :, None, :], Q, -np.inf)
    policy = Q.argmax(axis=-1).reshape(-1)             # argmax -> lowest index on ties
    return policy, Q.reshape(N_STATES, N_ACTIONS), it


# ----------------------------------------------------------------------------
# Environment, Q-learning and evaluation
# ----------------------------------------------------------------------------
class FarmEnv:
    def __init__(self, R, clustered):
        self.R, self.clustered = R, clustered
        self.visitation = defaultdict(int)

    def reset(self):
        self.sp = np.random.choice(SPECIES)
        self.pf = np.random.choice(PRODUCTION_FACTORS)
        self.hz = np.random.choice(WEATHER_HAZARDS)
        self.stress, self.wmode, self.t = 0, 0, 0
        return encode(self.sp, self.pf, self.hz, self.stress)

    def step(self, action):
        s = encode(self.sp, self.pf, self.hz, self.stress)
        reward = self.R[s, action]
        self.visitation[self.hz] += 1
        expert = self.clustered[(self.sp, self.pf, self.hz)]["primary_action"]
        self.stress = update_stress(self.stress, action, expert)
        self.wmode = int(np.random.choice([0, 1, 2], p=WT[self.wmode]))
        if self.wmode == 1:
            self.hz = np.random.choice(WEATHER_HAZARDS)
        self.t += 1
        return encode(self.sp, self.pf, self.hz, self.stress), reward, self.t >= RL_EPISODE_LENGTH

    def valid_actions(self):
        return ACTION_MASKS[self.hz]


def get_epsilon(ep, total, decay=1.0):
    decay_end = decay * total
    if ep >= decay_end:
        return RL_EPSILON_END
    return RL_EPSILON_START - (RL_EPSILON_START - RL_EPSILON_END) / decay_end * ep


def train_q(R, clustered, seed=RANDOM_SEED, n_episodes=RL_N_EPISODES, snapshots_at=(10000, 11000, 12000)):
    np.random.seed(seed)
    Q = np.zeros((N_STATES, N_ACTIONS))
    env = FarmEnv(R, clustered)
    snaps = {}
    for ep in range(n_episodes):
        s = env.reset()
        eps = get_epsilon(ep, n_episodes)
        done = False
        while not done:
            valid = env.valid_actions()
            if np.random.rand() < eps:
                a = int(np.random.choice(valid))
            else:
                a = valid[int(np.argmax(Q[s, valid]))]
            ns, r, done = env.step(a)
            nv = env.valid_actions()
            Q[s, a] += RL_ALPHA * (r + RL_GAMMA_DISCOUNT * np.max(Q[ns, nv]) - Q[s, a])
            s = ns
        if ep + 1 in snapshots_at:
            snaps[ep + 1] = Q.copy()
    return Q, env.visitation, snaps


def greedy_policy(Q):
    return np.array([ACTION_MASKS[WEATHER_HAZARDS[(s // 3) % N_HZ]][
        int(np.argmax(Q[s, ACTION_MASKS[WEATHER_HAZARDS[(s // 3) % N_HZ]]]))]
        for s in range(N_STATES)])


def eval_policy(policy, R, clustered, n_ep=EVAL_N_EPISODES, seed=42, random_actor=False):
    np.random.seed(seed)
    e = FarmEnv(R, clustered)
    out = []
    for _ in range(n_ep):
        s = e.reset()
        total, done = 0.0, False
        while not done:
            valid = e.valid_actions()
            if random_actor:
                a = int(np.random.choice(valid))
            else:
                a = policy[s]
                if a not in valid:
                    a = valid[0]
            s, r, done = e.step(a)
            total += r
        out.append(total)
    return float(np.mean(out)), float(np.std(out))


def masked(pol, s, hz):
    a = pol[s]
    return a if a in ACTION_MASKS[hz] else ACTION_MASKS[hz][0]
