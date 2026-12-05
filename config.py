from pathlib import Path


NUM_REPLICATIONS = 5
NUM_EPISODES = 500
SEEDS = [42, 43, 44, 45, 46]
ENABLE_CPU_AFFINITY = True

MAX_STOPS = 8
MAX_ROUTES = 8

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"
ROAD_NETWORK_PATH = DATA_DIR / "mandl_links.csv"
DEMAND_PATH = DATA_DIR / "mandl_od_matrix.csv"
HOURLY_DEMAND_DIR = DATA_DIR / "od"
INITIAL_NETWORK_PATH = DATA_DIR / "initial_network.json"
