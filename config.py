"""config.py - constants of the decision process, the reward and the learner."""

SPECIES = ["Goats", "Sheep", "Cows", "Calves", "Camels"]

PRODUCTION_FACTORS = [
    "Meat",
    "Milk",
    "Growth",
    "Newborn_Survival",
    "Fiber",
    "Diseases",
]

WEATHER_HAZARDS = [
    "Low_Humidity",        # RH < 40%
    "High_Humidity",       # RH > 80%
    "Khamasin_Wind",       # 50–70 km/h at 35°C (MENA-specific)
    "Hail",                # 0.5–15 cm
    "Drought",             # < 50% precipitation
    "Flash_Flood",
    "Fog",                 # RH > 98% for > 3 hrs
    "Frost",               # < 7°C
    "Heat_Wave",           # > 35°C for > 3 days
    "Cold_Wave",           # < 7°C for > 3 days
    "Snow_Light",          # 1–5 cm
    "Snow_Moderate",       # 5–15 cm
    "Snow_Heavy",          # > 15 cm
    "Strong_Wind",         # > 40 km/h
]


# ── Weather mode (3-state Markov chain) ──────────────────────────────────────

# Transition matrix rows = current mode, cols = next mode
# [Normal→, Extreme→, Recovery→]
WEATHER_TRANSITION = [
    [0.70, 0.25, 0.05],   # Normal
    [0.05, 0.35, 0.60],   # Extreme
    [0.60, 0.10, 0.30],   # Recovery
]

# ── Action bundles ────────────────────────────────────────────────────────────
ACTION_BUNDLES = {
    0: "None",
    1: "Shelter",
    2: "Nutrition",
    3: "Ventilation",
    4: "Veterinary",
    5: "Timing",
    6: "Hygiene",
}
N_ACTIONS = len(ACTION_BUNDLES)

# Cost per action (0–1 normalized), used in reward shaping
ACTION_COSTS = {
    0: 0.0,   # None
    1: 0.3,   # Shelter
    2: 0.4,   # Nutrition
    3: 0.5,   # Ventilation
    4: 0.6,   # Veterinary
    5: 0.2,   # Timing
    6: 0.2,   # Hygiene
}

# ── Reward function weights (α + β + γ = 1.0) ────────────────────────────────
REWARD_ALPHA = 0.75   # production loss prevention
REWARD_BETA  = 0.05   # action cost penalty
REWARD_GAMMA = 0.20   # neonatal mortality penalty

# Hazards with high neonatal mortality risk (extra penalty on Newborn_Survival)
HIGH_MORTALITY_HAZARDS = {
    "Frost", "Cold_Wave", "Snow_Heavy", "Snow_Moderate", "Flash_Flood"
}

# ── RL hyperparameters ────────────────────────────────────────────────────────
RL_N_EPISODES      = 12000     # training episodes
RL_EPISODE_LENGTH  = 90       # steps per episode (~1 biological season)
RL_ALPHA           = 0.05     # learning rate
RL_GAMMA_DISCOUNT  = 0.99     # discount factor
RL_EPSILON_START   = 1.00     # exploration start
RL_EPSILON_END     = 0.05     # exploration floor

# ── Evaluation ────────────────────────────────────────────────────────────────
EVAL_N_EPISODES    = 200      # episodes for policy evaluation

# ── Reproducibility ───────────────────────────────────────────────────────────
RANDOM_SEED = 42
